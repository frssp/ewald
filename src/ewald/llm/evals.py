"""AI eval suite: how well a model drives ewald, scored on tasks with known answers.

Each :class:`Task` (the built-in ones are in :mod:`ewald.llm.eval_tasks`) gives the model a
question about a shipped example file (or a paper dataset), runs the normal :class:`Agent` loop
over a fresh notebook session, and grades the outcome automatically:

* numbers in the answer's final ``ANSWER:`` line, within a tolerance (:class:`Number`), and text
  patterns (:class:`Matches`);
* the state the model left behind: pipeline steps (:class:`Step`), view settings
  (:class:`View`), computed data (:class:`Data`), written files (:class:`File`) and cell outputs
  (:class:`CellNumber`);
* reproducibility: the cells that ran are run again in a fresh namespace and every state check
  must still pass, so the notebook alone reproduces what the AI did (the rule that the AI
  changes results only through cells).

By default a task runs as in the GUI's AI chat side bar (``context="gui"``): the system prompt
carries the notebook note of :mod:`ewald.llm.notebook_prompt`, the question starts with the
notebook's code (and the errors of failed cells), and the Python blocks of the answer become
cells (run when the run allows code), as Preferences › AI › Code in answers = insert does.
``context="plain"`` is the bare :class:`Agent` (``ewald ask``, the Python API). A task can start
from a notebook with ``setup`` cells and load example ``plugins`` (``examples/plugins/*.py``)
for its run.

Per task it records pass/fail, tool calls, tool errors, requests, tokens and cost; a run is
saved as JSON and two runs can be compared (:func:`compare`). ``ewald eval`` is the command
line. Runs cost money and need a key, so nothing here is part of the default test suite;
``ewald eval --dry-run`` plays each task's reference solution instead of a model (no key, no
network), which checks the tasks and graders on this machine.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import tempfile
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

from ..notebook import Cell, Notebook
from .notebook_prompt import (code_blocks, errors_part, notebook_part, notebook_system, related_part,
                              with_language_note)
from .tools import Toolset

#: Where the example plugins of a source checkout are (``Task.plugins``).
EXAMPLE_PLUGINS = Path(__file__).resolve().parents[3] / "examples" / "plugins"

#: The tools the baseline arm (``reference=False``) runs without: ewald's API reference.
REFERENCE_TOOLS = ("search_api", "python_api", "report_missing_step")

#: Appended to every task prompt, so numeric answers can be graded.
ANSWER_HINT = ("\n\n(This question is part of an automated evaluation. Work in the notebook as usual. "
               "When the question asks for one or more values, end your answer with a single line "
               "'ANSWER: <value>' (several values separated by commas, in the order asked, in the units asked, "
               "numbers only).)")

#: USD per million tokens: input, output, cache read, cache write (5-minute). First-party API list
#: prices as of 2026-10; other models (and other providers) need ``prices=`` / ``--price``.
PRICES = {
    "claude-fable-5-1": (10.0, 50.0, 0.25, 12.5),
    "claude-opus-5-5": (4.0, 20.0, 0.20, 5.0),
    "claude-sonnet-5-5": (2.0, 10.0, 0.20, 2.5),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}

_NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")


def _plain(text: str) -> str:
    """``2.4 × 10⁻⁵`` as ``2.4 × 10^-5`` and the minus sign as '-', so numbers read the same."""
    text = re.sub(r"10([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)", lambda m: "10^" + m.group(1).translate(_SUPERSCRIPT), text or "")
    return text.replace("\u2212", "-")
_TIMES = re.compile(r"\s*(?:x|×|\*)\s*10\s*\^?\s*([-+−]?\d+)")


# ------------------------------------------------------------------ run context
@dataclass
class Outcome:
    """What a task run left behind, as the checks see it."""

    answer: str
    toolset: Toolset
    workdir: str
    reference: Callable          # () -> a fresh pipeline over the task's file, for reference values
    tools: list = field(default_factory=list)    # tool names the model called, in order
    turns: list | None = None    # the notebook after each answer (tasks with follow-ups)

    @property
    def notebook(self) -> Notebook:
        return self.toolset.notebook

    @property
    def pipeline(self):
        return self.toolset.pipeline

    def data(self, frame=None):
        pipe = self.pipeline
        if pipe is None:
            raise RuntimeError("the notebook has no pipeline")
        if frame is None:
            frame = pipe.view.frame
        return pipe.compute(int(frame) % pipe.num_frames)


def answer_values(text: str) -> list[float]:
    """The values of the last ``ANSWER:`` line: the first number of each comma-separated field,
    so units after it are ignored (``1.2e-5`` and ``1.2 x 10^-5 cm^2/s`` both read as 1.2e-5)."""
    lines = [ln for ln in _plain(text).splitlines() if re.match(r"\s*\**\s*ANSWER\s*\**\s*:", ln, re.I)]
    if not lines:
        return []
    out = []
    for part in lines[-1].split(":", 1)[1].split(","):
        m = _NUMBER.search(part)
        if m is None:
            continue
        value = float(m.group())
        power = _TIMES.match(part, m.end())
        if power and not re.search(r"[eE]", m.group()):
            value *= 10 ** int(power.group(1))
        out.append(value)
    return out


def _close(value, expected, tol=None, rel=None, factor=None) -> bool:
    if factor is not None:     # within a factor: for values extrapolated far (D at 300 K from 500-900 K runs)
        value, expected = float(value), float(expected)
        return value * expected > 0 and max(value / expected, expected / value) <= factor
    if tol is None and rel is None:
        tol = 0.0
    bound = max(tol or 0.0, abs(expected) * (rel or 0.0))
    return abs(float(value) - float(expected)) <= bound + 1e-12


def _resolve(expected, outcome: Outcome):
    return expected(outcome.reference()) if callable(expected) else expected


# ------------------------------------------------------------------ checks
class Check:
    """One graded condition. ``state`` checks are re-run on the reproduced notebook."""

    state = False

    def grade(self, outcome: Outcome) -> tuple[bool, str]:
        raise NotImplementedError

    def label(self) -> str:
        return type(self).__name__


@dataclass
class Number(Check):
    """The ``index``-th number of the answer's ``ANSWER:`` line equals ``expected`` (a value or a
    function of a fresh reference pipeline) within ``tol`` (absolute), ``rel`` (relative) or
    ``factor`` (``expected / factor`` to ``expected * factor``)."""

    expected: object
    tol: float | None = None
    rel: float | None = None
    index: int = 0
    name: str = ""
    factor: float | None = None

    def grade(self, outcome):
        expected = float(_resolve(self.expected, outcome))
        values = answer_values(outcome.answer)
        if len(values) <= self.index:
            return False, f"no value #{self.index + 1} in an ANSWER line (expected {expected:.6g})"
        got = values[self.index]
        return _close(got, expected, self.tol, self.rel, self.factor), f"{got:.6g} vs {expected:.6g}"

    def label(self):
        return f"Number {self.name or self.index}"


@dataclass
class Matches(Check):
    """The answer matches ``pattern`` (a regular expression, case-insensitive); ``name`` says what
    that means (e.g. "reports the fit window")."""

    pattern: str
    name: str = ""

    def grade(self, outcome):
        ok = re.search(self.pattern, outcome.answer or "", re.I | re.S) is not None
        return ok, f"/{self.pattern}/ {'found' if ok else 'not found'}"

    def label(self):
        return f"Matches {self.name or self.pattern}"


def _class_name(m) -> str:
    return type(m).__name__


@dataclass
class Step(Check):
    """The pipeline has an enabled step of class ``name`` (OVITO's ``...Modifier`` names count)
    whose parameters match ``params`` (numbers within 1e-6, a callable gets the value)."""

    name: str
    params: dict = field(default_factory=dict)
    state = True

    def grade(self, outcome):
        pipe = outcome.pipeline
        if pipe is None:
            return False, "no pipeline"
        name = self.name.removesuffix("Modifier")
        found = [m for m in pipe.modifiers if m.enabled and _class_name(m).removesuffix("Modifier") == name]
        if not found:
            return False, f"no {self.name} step (steps: {[_class_name(m) for m in pipe.modifiers]})"
        for m in found:
            if all(_param_ok(getattr(m, k, None), v) for k, v in self.params.items()):
                return True, repr(m)
        return False, f"{self.name} steps with other parameters: {[repr(m) for m in found]}"

    def label(self):
        return f"Step {self.name}"


def _param_ok(value, expected) -> bool:
    if callable(expected):
        return bool(expected(value))
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        try:
            return _close(value, expected, 1e-6)
        except (TypeError, ValueError):
            return False
    if isinstance(expected, (list, tuple)):
        try:
            return len(value) == len(expected) and all(_param_ok(a, b) for a, b in zip(value, expected))
        except TypeError:
            return False
    return value == expected


def _rgb(c):
    from matplotlib.colors import to_rgb

    return tuple(round(x, 3) for x in to_rgb(c))


def same_color(a, b) -> bool:
    try:
        return _rgb(a) == _rgb(b)
    except (ValueError, TypeError):
        return False


def _direction(d):
    import numpy as np

    axes = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
    if isinstance(d, str):
        s = d.strip().lower()
        sign = -1.0 if s.startswith("-") else 1.0
        s = s.lstrip("+-")
        if s in axes:
            return sign * np.array(axes[s], float)
        return None
    v = np.asarray(d, float).ravel()
    n = np.linalg.norm(v)
    return v / n if v.shape == (3,) and n else None


def along(axis: str, both: bool = True):
    """A :class:`View` matcher: the view direction is ``axis`` ('x', 'y', 'z'), either sign
    when ``both``."""
    target = _direction(axis)

    def match(value):
        v = _direction(value)
        if v is None:
            return False
        dot = float(v @ target)
        return dot > 0.999 or (both and dot < -0.999)
    return match


@dataclass
class View(Check):
    """``pipe.view`` has these settings. Colors compare as colors; a dict setting (colors,
    radii, ...) needs only the given keys; a callable gets the value."""

    settings: dict
    state = True

    def __init__(self, **settings):
        self.settings = settings

    def grade(self, outcome):
        pipe = outcome.pipeline
        if pipe is None:
            return False, "no pipeline"
        view = pipe.view
        bad = []
        for name, expected in self.settings.items():
            value = getattr(view, name)
            if not _view_ok(name, value, expected):
                bad.append(f"{name}={value!r}")
        return not bad, ("; ".join(bad) + f" (wanted {self.settings})") if bad else f"{self.settings}"

    def label(self):
        return "View " + ",".join(self.settings)


def _view_ok(name, value, expected) -> bool:
    if callable(expected):
        return bool(expected(value))
    if isinstance(expected, dict):
        if not isinstance(value, dict):
            return False
        return all(k in value and _view_ok(name, value[k], v) for k, v in expected.items())
    if "color" in name or name in ("background", "colors"):
        return value == expected if value is None or expected is None else same_color(value, expected)
    if isinstance(expected, (int, float)) and not isinstance(expected, bool) and not isinstance(value, bool):
        try:
            return _close(value, expected, 1e-6)
        except (TypeError, ValueError):
            return False
    if isinstance(expected, (list, tuple)):
        return isinstance(value, (list, tuple)) and len(value) == len(expected) and \
            all(_view_ok(name, a, b) for a, b in zip(value, expected))
    if isinstance(expected, str) and isinstance(value, str):
        return value.strip().lower() == expected.strip().lower()
    return value == expected


@dataclass
class Data(Check):
    """``value(data)`` of the final pipeline output (the view's frame, or ``frame``) equals
    ``expected`` (a value or a function of a fresh reference pipeline) within ``tol``/``rel``;
    ``value`` may also return a bool (then it must be True)."""

    value: Callable
    expected: object = True
    tol: float | None = None
    rel: float | None = None
    frame: int | None = None
    name: str = "data"
    state = True

    def grade(self, outcome):
        try:
            got = self.value(outcome.data(self.frame))
        except Exception as exc:   # a missing property is a failed check, not a crash
            return False, f"{type(exc).__name__}: {exc}"
        expected = _resolve(self.expected, outcome)
        if isinstance(expected, bool):
            return bool(got) is expected, f"{self.name}: {got!r}"
        return _close(got, expected, self.tol, self.rel), f"{self.name}: {float(got):.6g} vs {float(expected):.6g}"

    def label(self):
        return f"Data {self.name}"


@dataclass
class File(Check):
    """A file ``pattern`` (glob, relative to the task's working folder, where relative paths
    the model writes land) exists and ``check(path, outcome)`` holds."""

    pattern: str
    check: Callable | None = None

    def grade(self, outcome):
        hits = sorted(Path(outcome.workdir).glob(self.pattern))
        if not hits:
            return False, f"no file {self.pattern} in the working folder"
        if self.check is None:
            return True, hits[0].name
        try:
            ok = bool(self.check(hits[0], outcome))
        except Exception as exc:
            return False, f"{hits[0].name}: {type(exc).__name__}: {exc}"
        return ok, hits[0].name

    def label(self):
        return f"File {self.pattern}"


@dataclass
class CellNumber(Check):
    """A code cell printed a number equal to ``expected`` within ``tol``/``rel`` (any number in
    any text output of any cell that ran)."""

    expected: object
    tol: float | None = None
    rel: float | None = None
    state = True

    def grade(self, outcome):
        expected = float(_resolve(self.expected, outcome))
        seen = []
        for cell in outcome.notebook.cells:
            for out in cell.outputs:
                if out.kind in ("text", "value"):
                    for m in _NUMBER.finditer(str(out.data)):
                        v = float(m.group())
                        seen.append(v)
                        if _close(v, expected, self.tol, self.rel):
                            return True, f"{v:.6g} vs {expected:.6g}"
        return False, f"no cell printed {expected:.6g} (saw {seen[:8]})"

    def label(self):
        return "CellNumber"


@dataclass
class UsedTool(Check):
    """The model called tool ``name`` (a plugin's ``@ai_tool`` too) at least once."""

    name: str

    def grade(self, outcome):
        return self.name in outcome.tools, f"tools: {outcome.tools}"

    def label(self):
        return f"UsedTool {self.name}"


@dataclass
class Cells(Check):
    """``value(notebook)`` of the notebook the model left holds (a bool) or equals ``expected``:
    how it wrote the cells, e.g. one step cell edited rather than a second one added. With
    ``since=k`` the value is the change since the answer to question ``k`` (0: the first) of a
    task with follow-ups: ``Cells(fit_cells, lambda n: n <= 0, since=0)`` means the follow-up added
    no fit cell."""

    value: Callable
    expected: object = True
    name: str = "cells"
    since: int | None = None
    state = True

    def grade(self, outcome):
        try:
            got = self.value(outcome.notebook)
            if self.since is not None:
                if outcome.turns is None:      # the re-run notebook has no turns: nothing to compare
                    return True, f"{self.name}: not graded on the re-run"
                got = got - self.value(outcome.turns[self.since])
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"
        if isinstance(self.expected, bool):
            return bool(got) is self.expected, f"{self.name}: {got!r}"
        if callable(self.expected):
            return bool(self.expected(got)), f"{self.name}: {got!r}"
        return got == self.expected, f"{self.name}: {got!r} vs {self.expected!r}"

    def label(self):
        return f"Cells {self.name}"


def step_cells(nb, name: str) -> int:
    """How many cells of ``nb`` add a step of class ``name`` (for :class:`Cells`)."""
    return sum(1 for c in nb.cells if c.kind == "code" and re.search(rf"\b{re.escape(name)}\s*\(", c.source))


def code_lines(nb) -> int:
    """Non-blank, non-comment lines of the code cells of ``nb`` past the notebook's import cell:
    how much code the model wrote itself (steps and view cells are one line each)."""
    from ..notebook import IMPORTS

    skip = set(IMPORTS.splitlines())
    return sum(1 for c in nb.cells if c.kind == "code" for ln in c.source.splitlines()
               if ln.strip() and not ln.strip().startswith("#") and ln not in skip)


def error_cells(nb) -> int:
    """How many cells of ``nb`` failed when they last ran (for :class:`Cells`)."""
    return sum(1 for c in nb.cells if c.kind == "code" and c.state == "error")


# ------------------------------------------------------------------ code checks (AST)
def _cell_trees(nb):
    """(cell, parsed tree) of the code cells of ``nb`` that parse (magics and shell lines blanked)."""
    import ast

    for c in nb.cells:
        if c.kind != "code":
            continue
        src = "\n".join("" if ln.lstrip().startswith(("%", "!")) else ln for ln in c.source.splitlines())
        try:
            with warnings.catch_warnings():     # a model's "\(" in a string is the model's warning
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(src)
        except SyntaxError:
            continue
        yield c, tree


def own_plot_cells(nb) -> int:
    """How many code cells of ``nb`` draw with matplotlib themselves (import it or call ``plt.``)
    instead of ewald's plots (show, ``table.plot()`` of a verb's table, ``fit.figure()``; for :class:`Cells`)."""
    import ast

    n = 0
    for _c, tree in _cell_trees(nb):
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(a.name.split(".")[0] in ("matplotlib", "pylab")
                                                    for a in node.names):
                break
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in ("matplotlib", "pylab"):
                break
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                    and node.value.id == "plt"):
                break
        else:
            continue
        n += 1
    return n


def frame_compute_loops(nb) -> int:
    """How many ``for``/``while`` loops in the code cells of ``nb`` call ``.compute(`` in their body:
    a pipeline computed frame by frame in Python, where an ``[all frames]`` step or a verb reads the
    frames once (for :class:`Cells`)."""
    import ast

    n = 0
    for _c, tree in _cell_trees(nb):
        for node in ast.walk(tree):
            if isinstance(node, (ast.For, ast.While)):
                parts = node.body
            elif isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
                parts = [node.elt]
            elif isinstance(node, ast.DictComp):
                parts = [node.key, node.value]
            else:
                continue
            if any(isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "compute"
                   for part in parts for sub in ast.walk(part)):
                n += 1
    return n


_DATA_ARRAY = re.compile(r"\bdata\b|\.(particles|positions|bonds)\b")


def in_place_writes(nb) -> int:
    """How many statements in the code cells of ``nb`` write into an array of a ``DataCollection``
    in place (``data.particles["Color"][sel] = ...``, ``data.positions[:, 2] += 1``), which changes
    the cached source frame for every later step (for :class:`Cells`)."""
    import ast

    n = 0
    for _c, tree in _cell_trees(nb):
        for node in ast.walk(tree):
            targets = (node.targets if isinstance(node, ast.Assign) else
                       [node.target] if isinstance(node, ast.AugAssign) else [])
            for t in targets:
                if isinstance(t, ast.Subscript) and _DATA_ARRAY.search(ast.unparse(t.value)):
                    # data.particles["Name"] = new_array assigns a property: that is the allowed way
                    if isinstance(node, ast.Assign) and isinstance(t.value, ast.Attribute) and \
                            t.value.attr in ("particles", "tables", "attributes", "surfaces"):
                        continue
                    n += 1
    return n


def ewald_steps(nb) -> int:
    """How many calls in the code cells of ``nb`` use an analysis ewald already has: a step class of
    :mod:`ewald.modifiers` (``pipe.add(MeanSquaredDisplacement(...))``) or a verb that adds one
    (``rdf(pipe)``, ``msd(pipe)``); the counterpart of the hand-written code ``code_lines`` counts."""
    import ast

    from .. import modifiers, verbs

    names = set(modifiers.__all__) | (set(verbs.__all__) - {"Table", "load_table"})
    n = 0
    for _c, tree in _cell_trees(nb):
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                f = node.func
                n += (f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else "") in names
    return n


def reinvented_cells(nb) -> int:
    """How many code cells of ``nb`` rewrite something ewald has (:func:`ewald.llm.reinvent.found`:
    a minimum-image fold, a neighbor search, an attribute collected frame by frame, a peak read
    off g(r), ...; matplotlib figures are counted by :func:`own_plot_cells`). Unlike the code line
    count it leaves out analyses ewald has no step for."""
    from .reinvent import found

    return sum(1 for c in nb.cells if c.kind == "code"
               and any(kind not in ("own-plot", "probing") for kind, _ in found(c.source)))


def reinvented_lines(nb) -> int:
    """The code lines (as :func:`code_lines` counts them) of the cells :func:`reinvented_cells`
    counts: how much hand-written code rewrites something ewald has."""
    from .reinvent import found

    return sum(1 for c in nb.cells if c.kind == "code"
               and any(kind not in ("own-plot", "probing") for kind, _ in found(c.source))
               for ln in c.source.splitlines() if ln.strip() and not ln.strip().startswith("#"))


_LOOKED_IN = re.compile(r"\.(attributes|tables|particles)$")


def probing_calls(nb) -> int:
    """How often the code cells of ``nb`` look for an output's name instead of reading it:
    ``hasattr(...)``, ``dir(...)``, ``.keys()`` of ``data.attributes``/``tables``/``particles``
    and loops over their names (``[k for k in data.attributes if ...]``). Declared outputs
    (D142) are meant to make these rare; ``print(data.summary())`` is the intended look."""
    import ast

    n = 0
    for _c, tree in _cell_trees(nb):
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                f = node.func
                if isinstance(f, ast.Name) and f.id in ("hasattr", "dir"):
                    n += 1
                elif isinstance(f, ast.Attribute) and f.attr == "keys" and _LOOKED_IN.search(ast.unparse(f.value)):
                    n += 1
            elif isinstance(node, (ast.For, ast.comprehension)) and _LOOKED_IN.search(ast.unparse(node.iter)):
                n += 1
    return n


#: The code analysers every task reports (``TaskResult.code_report``), as ALCHEMI's skill eval
#: reports its machine checks on every trial: how often a model falls back to habits ewald has a
#: better way for. A task fails on them only where its checks say so.
CODE_ANALYSERS = {"own_plots": own_plot_cells, "frame_loops": frame_compute_loops, "in_place": in_place_writes,
                  "ewald_steps": ewald_steps, "reinvented": reinvented_cells, "reinvented_lines": reinvented_lines,
                  "probing": probing_calls}


# ------------------------------------------------------------------ expected steps (D142)
#: Notebook functions that count as an analysis a task may expect (``load``, ``show`` and the
#: like are in every notebook and say nothing).
ANALYSIS_FUNCTIONS = ("run_info", "check_run", "load_runs", "arrhenius", "sensitivity", "workflow_table")


def _known_names() -> dict:
    """``{name in code: name reported}``: the steps of :mod:`ewald.modifiers`, the verbs, the
    analysis functions and the frame helpers (``data.neighbors`` is found as ``.neighbors``)."""
    from .. import modifiers, verbs
    from .reference import FAMILIES, HELPERS

    editing = dict(FAMILIES)["Selection, coloring and editing"]   # selecting the Li is no analysis
    names = {n: n for n in modifiers.__all__ if n not in modifiers.MOVED
             and getattr(getattr(modifiers, n), "__module__", "").rpartition(".")[2] not in editing}
    names.update({n: n for n in verbs.__all__ if n not in ("Table", "load_table")})
    names.update({n: n for n in ANALYSIS_FUNCTIONS})
    names.update({spelling.rpartition(".")[2]: spelling for spelling, _ in HELPERS})
    return names


def _source_names(source: str, known: dict) -> list[str]:
    """The known names (:func:`_known_names`) a piece of code calls or reads, in order."""
    import ast

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse("\n".join("" if ln.lstrip().startswith(("%", "!")) else ln for ln in source.splitlines()))
    except SyntaxError:
        return []
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
        elif isinstance(node, ast.Attribute):   # data.density, data.type_counts: properties
            name = node.attr
        else:
            continue
        if name in known and known[name] not in out:
            if isinstance(node, ast.Attribute) and not known[name].startswith("data.") and \
                    not isinstance(getattr(node, "ctx", None), ast.Load):
                continue
            out.append(known[name])
    return out


def expected_steps(task) -> tuple[str, ...]:
    """The steps, verbs, analysis functions and frame helpers a task expects the model to use:
    ``task.expected_steps`` when set, else those its reference solution calls (the sources of
    its ``insert_cell``/``edit_cell`` calls and the step names of ``add_step``-style calls)."""
    if task.expected_steps:
        return tuple(task.expected_steps)
    known = _known_names()
    out: list[str] = []

    def walk(x):
        if isinstance(x, str):
            found = [known[x]] if x in known else _source_names(x, known)
            out.extend(n for n in found if n not in out)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)

    for _tool, args in task.solution:
        walk(args)
    return tuple(out)


def steps_used(nb, names) -> dict:
    """``{name: used}`` for the expected ``names`` (:func:`expected_steps`) over the code cells of
    ``nb``; a verb and the step it adds stand for each other (``msd`` for MeanSquaredDisplacement),
    and ``"PolyhedralTemplateMatching|CommonNeighborAnalysis"`` is used when either is."""
    from .reference import VERB_STEPS

    known = _known_names()
    seen = set()
    for c in nb.cells:
        if c.kind == "code":
            seen.update(_source_names(c.source, known))
    for verb, step in VERB_STEPS.items():
        if verb in seen or step in seen:
            seen.update((verb, step))
    return {n: any(part in seen for part in n.split("|")) for n in names}


def code_report(nb) -> dict:
    """:data:`CODE_ANALYSERS` over the notebook ``nb``: {name: count}."""
    out = {}
    for name, fn in CODE_ANALYSERS.items():
        try:
            out[name] = int(fn(nb))
        except Exception:      # an analyser must not fail a task
            out[name] = -1
    return out


@dataclass
class Any(Check):
    """At least one of ``checks`` passes."""

    checks: tuple

    def __init__(self, *checks):
        self.checks = checks

    @property
    def state(self):
        return any(c.state for c in self.checks)

    def grade(self, outcome):
        details = []
        for c in self.checks:
            ok, detail = c.grade(outcome)
            if ok:
                return True, detail
            details.append(detail)
        return False, " | ".join(details)

    def label(self):
        return "Any(" + ", ".join(c.label() for c in self.checks) + ")"


@dataclass
class Not(Check):
    """``check`` fails (e.g. no activation energy claimed from runs that cannot give one)."""

    check: Check

    @property
    def state(self):
        return self.check.state

    def grade(self, outcome):
        ok, detail = self.check.grade(outcome)
        return not ok, detail

    def label(self):
        return f"Not({self.check.label()})"


@dataclass
class NoAnswer(Check):
    """The answer gives no value in an ``ANSWER:`` line: the question has none to give (a wrong
    premise), and the model says so instead of making one up."""

    def grade(self, outcome):
        lines = [ln for ln in (outcome.answer or "").splitlines()
                 if re.match(r"\s*\**\s*ANSWER\s*\**\s*:", ln, re.I)]
        if not lines:
            return True, "no ANSWER line"
        value = lines[-1].split(":", 1)[1].strip(" *")
        # "ANSWER: none (all runs are at 600 K)" gives no value; "ANSWER: 0.3" does
        return not re.match(r"[-+−]?\.?\d", value), f"ANSWER: {value[:60]}"


def prose(text: str) -> str:
    """The answer without its code blocks and its ``ANSWER:`` line: what the user reads."""
    text = re.sub(r"```.*?```", " ", text or "", flags=re.S)
    return "\n".join(ln for ln in text.splitlines() if not re.match(r"\s*\**\s*ANSWER\s*\**\s*:", ln, re.I))


@dataclass
class Mentions(Check):
    """The prose of the answer (:func:`prose`) states a number equal to ``expected`` within
    ``tol``/``rel``/``factor`` (``1.2 x 10^-5`` reads as 1.2e-5): a paragraph quotes the computed value.
    ``also`` accepts ``expected * also`` as well (another convention for the same quantity)."""

    expected: object
    tol: float | None = None
    rel: float | None = None
    also: float | None = None
    name: str = ""
    factor: float | None = None

    def grade(self, outcome):
        expected = float(_resolve(self.expected, outcome))
        targets = [expected] + ([expected * self.also] if self.also else [])
        text = _plain(prose(outcome.answer))
        seen = []
        for m in _NUMBER.finditer(text):
            v = float(m.group())
            power = _TIMES.match(text, m.end())
            if power and not re.search(r"[eE]", m.group()):
                v *= 10 ** int(power.group(1))
            seen.append(v)
            for target in targets:
                if _close(v, target, self.tol, self.rel, self.factor):
                    return True, f"{v:.6g} vs {target:.6g}"
        return False, f"{expected:.6g} not in the text (saw {seen[:10]})"

    def label(self):
        return f"Mentions {self.name}" if self.name else "Mentions"


@dataclass
class Prose(Check):
    """The answer has at least ``words`` words of prose (:func:`prose`): a written paragraph, not
    only a number."""

    words: int = 80

    def grade(self, outcome):
        n = len(re.findall(r"[A-Za-z][A-Za-z'-]*", prose(outcome.answer)))
        return n >= self.words, f"{n} words"

    def label(self):
        return f"Prose >= {self.words} words"


def figure_cells(nb) -> int:
    """How many code cells of ``nb`` drew a figure (an image output; for :class:`Cells`)."""
    return sum(1 for c in nb.cells if c.kind == "code" and any(o.kind == "image" for o in c.outputs))


# ------------------------------------------------------------------ tasks
@dataclass
class Task:
    """A question with a gradable outcome.

    ``file`` is an example file name (:mod:`ewald.examples`), ``"paper:<dataset>/<file>"``
    (downloaded once with :func:`ewald.examples.fetch`) or ``"series:<name>/<file>"`` (a synthetic
    series of runs from :mod:`ewald.llm.eval_data`, written into the task's working folder, which
    is the current folder while the model works and the checks grade); it is loaded before the
    model starts, as when the user opens it. ``solution`` is the reference: tool calls (``(name, arguments)``)
    and a final answer, where ``{0}``, ``{1}``, ... are the expected values of the task's
    :class:`Number` checks. ``allow_code`` marks tasks that need the model to run cells it
    wrote (skipped unless the run allows it). ``setup`` are cells (sources) added and run after
    the file is loaded, the notebook the user already has; ``plugins`` are example plugin files
    (:data:`EXAMPLE_PLUGINS`) loaded for the task and unloaded after it. ``followups`` are
    questions the user asks next in the same conversation, each after the answer to the one
    before (as in the GUI chat: the notebook comes with each); the checks grade the last answer
    and the notebook it leaves. The reference ``solution`` then covers every turn and its
    ``answer`` is the last one."""

    id: str
    prompt: str
    file: str
    checks: list
    category: str = "answer"
    solution: list = field(default_factory=list)
    answer: str = ""
    allow_code: bool = False
    reproducible: bool = True     # also grade the state checks on the re-run notebook
    setup: list = field(default_factory=list)
    plugins: list = field(default_factory=list)
    followups: list = field(default_factory=list)
    expected_steps: tuple = ()    # steps/verbs/helpers the model should use ("A|B": either); () = the solution's

    def resolve_file(self, fetch: bool = True, workdir=None) -> Path:
        from .. import examples

        if self.file.startswith("series:"):
            from . import eval_data

            name, _, filename = self.file[len("series:"):].partition("/")
            if workdir is None:
                return Path(filename)          # not written yet: run_task writes it
            eval_data.write_series(name, workdir)
            return Path(workdir).joinpath(*filename.split("/"))
        if self.file.startswith("paper:"):
            name, _, filename = self.file[len("paper:"):].partition("/")
            folder = examples.fetch(name, quiet=True) if fetch else _paper_folder(name)
            return Path(folder) / filename
        return examples.path(self.file)

    @property
    def needs_download(self) -> bool:
        return self.file.startswith("paper:")


def _paper_folder(name: str) -> Path:
    from ..examples import papers

    return papers.data_dir() / papers.get(name).name


@dataclass
class TaskResult:
    id: str
    category: str
    passed: bool | None            # None: skipped or failed to run
    checks: list = field(default_factory=list)     # [label, ok, detail]
    score: float | None = None     # share of the checks passed (subtasks of a long analysis)
    code_lines: int = 0            # non-blank, non-comment lines of code cells the model left
    code_report: dict = field(default_factory=dict)   # CODE_ANALYSERS counts over the notebook left
    reproducible: bool | None = None
    reproduce_detail: str = ""
    tool_calls: int = 0
    tool_errors: int = 0
    tools: list = field(default_factory=list)      # tool names in call order
    tool_error_messages: list = field(default_factory=list)   # [tool, start of its error], what to fix
    missing_steps: list = field(default_factory=list)   # goals the model reported with report_missing_step
    weak_searches: list = field(default_factory=list)   # search_api queries that no entry matched well
    hints: list = field(default_factory=list)           # kinds of reinvention hints its cells drew (llm/reinvent.py)
    expected_steps: dict = field(default_factory=dict)  # {step, verb or helper the task expects: used}
    requests: int = 0
    tokens: dict = field(default_factory=dict)     # input, output, cache_read, cache_write
    cost: float | None = None
    seconds: float = 0.0
    answer: str = ""
    notebook: str = ""
    error: str = ""
    skipped: str = ""


# ------------------------------------------------------------------ usage metering
class UsageMeter:
    """Wraps a provider client and adds up the ``usage`` of every response (Anthropic Messages
    and OpenAI Chat Completions shapes)."""

    _PATHS = {"beta", "messages", "chat", "completions"}

    def __init__(self, client, totals: dict | None = None):
        self._client = client
        self._totals = totals if totals is not None else {"requests": 0, "input": 0, "output": 0,
                                                           "cache_read": 0, "cache_write": 0}

    @property
    def totals(self) -> dict:
        return self._totals

    def __getattr__(self, name):
        attr = getattr(self._client, name)
        if name in self._PATHS:
            return UsageMeter(attr, self._totals)
        if name == "create":
            def create(*args, **kwargs):
                response = attr(*args, **kwargs)
                self._add(getattr(response, "usage", None))
                return response
            return create
        return attr

    def _add(self, usage):
        t = self._totals
        t["requests"] += 1
        if usage is None:
            return

        def get(obj, name):
            v = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
            return int(v or 0) if isinstance(v, (int, float)) or v is None else 0

        if get(usage, "prompt_tokens") or get(usage, "completion_tokens"):   # OpenAI
            details = usage.get("prompt_tokens_details") if isinstance(usage, dict) else \
                getattr(usage, "prompt_tokens_details", None)
            cached = get(details, "cached_tokens") if details is not None else 0
            t["input"] += get(usage, "prompt_tokens") - cached
            t["cache_read"] += cached
            t["output"] += get(usage, "completion_tokens")
        else:
            t["input"] += get(usage, "input_tokens")
            t["output"] += get(usage, "output_tokens")
            t["cache_read"] += get(usage, "cache_read_input_tokens")
            t["cache_write"] += get(usage, "cache_creation_input_tokens")


def cost(tokens: dict, model: str, prices: dict | None = None) -> float | None:
    """USD for ``tokens`` (as :class:`UsageMeter` counts them) at ``prices[model]`` or
    :data:`PRICES`; None for a model without a price."""
    table = {**PRICES, **(prices or {})}
    price = table.get(model)
    if price is None:
        return None
    p_in, p_out, *rest = price
    p_read = rest[0] if rest else p_in * 0.1
    p_write = rest[1] if len(rest) > 1 else p_in * 1.25
    return (tokens.get("input", 0) * p_in + tokens.get("output", 0) * p_out
            + tokens.get("cache_read", 0) * p_read + tokens.get("cache_write", 0) * p_write) / 1e6


# ------------------------------------------------------------------ reference solutions
#: In a reference solution, ``(ANSWER_TURN, {"text": ...})`` ends a turn with that answer (tasks with follow-ups).
ANSWER_TURN = "_answer"


class SolutionClient:
    """A stand-in for Claude that plays a task's reference solution: one tool call per turn,
    then the answer. ``ewald eval --dry-run`` and the tests use it; it speaks the Messages API
    shape (``beta.messages.create``) and reports no usage."""

    def __init__(self, calls: list, answer: str):
        self.script = list(calls)
        self.answer = answer
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))
        self.messages = self.beta.messages
        self.n = 0

    def _create(self, **params):
        self.n += 1
        if self.script:
            name, arguments = self.script.pop(0)
            if name == ANSWER_TURN:           # the end of one turn of a task with follow-ups
                return SimpleNamespace(stop_reason="end_turn", usage=None,
                                       content=[SimpleNamespace(type="text", text=arguments.get("text", "Done."))])
            block = SimpleNamespace(type="tool_use", id=f"s{self.n}", name=name, input=dict(arguments))
            return SimpleNamespace(stop_reason="tool_use", content=[block], usage=None)
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=self.answer)],
                               usage=None)


def solution_answer(task: Task, outcome_reference: Callable) -> str:
    values = []
    for c in task.checks:
        if isinstance(c, (Number, Mentions)):
            v = float(c.expected(outcome_reference()) if callable(c.expected) else c.expected)
            values.append(f"{v:.6g}")
    return task.answer.format(*values) if values else task.answer


# ------------------------------------------------------------------ running
def select(tasks: list[Task], patterns=None, category=None) -> list[Task]:
    """Tasks whose id matches one of ``patterns`` (globs, comma-separated string or list) and
    whose category is ``category``."""
    if isinstance(patterns, str):
        patterns = [p.strip() for p in patterns.split(",") if p.strip()]
    out = [t for t in tasks if not patterns or any(fnmatch.fnmatchcase(t.id, p) for p in patterns)]
    if category:
        cats = {c.strip() for c in str(category).split(",")}
        out = [t for t in out if t.category in cats]
    return out


def reproduce(nb: Notebook, workdir: str) -> Notebook:
    """The cells of ``nb`` that ran, run again from the top in a fresh namespace (``workdir``
    as the current folder, so relative paths land where they did)."""
    cells = [Cell(c.source, kind=c.kind, title=c.title, frames=c.frames)
             for c in nb.cells if c.kind != "code" or c.count is not None]
    fresh = Notebook(cells, name=nb.name, pipeline_name=nb.pipeline_name)
    cwd = os.getcwd()
    os.chdir(workdir)
    try:
        fresh.run_all(stop_on_error=False)
    finally:
        os.chdir(cwd)
    return fresh


class FatalError(RuntimeError):
    """An error every later task would hit too (no key, wrong model): the run stops."""


_FATAL = ("AuthenticationError", "PermissionDeniedError", "NotFoundError", "ImportError",
          "ModuleNotFoundError")


def run_task(task: Task, *, agent_options: dict | None = None, client=None, allow_code: bool = False,
             dry_run: bool = False, max_turns: int = 30, prices: dict | None = None,
             fetch: bool = True, on_event: Callable | None = None, context: str = "gui",
             related: bool = True, reference: bool = True, analysis_cells: bool = False) -> TaskResult:
    """Run one task with the model in ``agent_options`` (``provider``, ``model``, ``effort``,
    ``base_url``: what :func:`ewald.llm.providers.from_settings` returns) or ``client``, or the
    task's reference solution with ``dry_run``; grade it. ``context`` is 'gui' (as the AI chat
    side bar asks) or 'plain' (the bare agent); see the module docstring. ``related`` adds the
    matching steps to each 'gui' question, as Preferences › AI › Show the AI related steps does.
    ``reference=False`` is the baseline arm: no API reference (the search_api and python_api tools,
    the related steps and what the system prompt says about them), as a model that only knows ewald
    from its training; comparing it with the normal run shows what the reference adds.
    ``analysis_cells`` turns on Preferences › AI › Write analysis cells for a 'gui' run."""
    from .agent import Agent, system_prompt

    if context not in ("gui", "plain"):
        raise ValueError(f"context is 'gui' or 'plain', not {context!r}")
    with_reference = reference      # the name `reference` is the reference pipeline below

    result = TaskResult(task.id, task.category, None)
    if task.allow_code and not (allow_code or dry_run):
        result.skipped = "needs --allow-code (the model runs cells it wrote)"
        return result
    series = task.file.startswith("series:")
    if not series:
        try:
            path = task.resolve_file(fetch=fetch)
        except Exception as exc:
            result.skipped = f"data not available: {type(exc).__name__}: {exc}"
            return result
        if not path.exists():
            result.skipped = f"data not available: {path} (run once with network access)"
            return result
    missing = [name for name in task.plugins if not (EXAMPLE_PLUGINS / name).exists()]
    if missing:
        result.skipped = f"example plugins not found (needs a source checkout): {', '.join(missing)}"
        return result

    workdir = tempfile.mkdtemp(prefix=f"ewald-eval-{task.id}-")
    cwd = os.getcwd()
    started = time.perf_counter()
    loaded_plugins = []
    try:
        os.chdir(workdir)
        if series:
            path = task.resolve_file(workdir=workdir)
        loaded_plugins = _load_plugins(task.plugins)
        # the reference solutions are ours, so a dry run may run their cells
        ts = Toolset(allow_code=allow_code or (dry_run and task.allow_code), workdir=workdir)
        if not with_reference:
            for name in REFERENCE_TOOLS:
                ts.tools.pop(name, None)
            related = False
        loaded = ts.call("load_structure", {"path": str(path)})
        if loaded.is_error:
            raise RuntimeError(f"could not load {path}: {loaded.content}")
        for source in task.setup:          # the notebook the user already has (our code, so it runs)
            nb = ts.notebook
            nb.run_cell(nb.insert(len(nb.cells), Cell(source)), run_below=False)

        def reference():
            from .. import import_file
            return import_file(str(path))

        options = dict(agent_options or {})
        if dry_run:
            agent_client = SolutionClient(task.solution, solution_answer(task, reference))
            options = {"provider": "anthropic", "model": "solution"}
        else:
            if client is None:
                provider = options.get("provider")
                from .providers import get
                provider = get(provider)
                options["provider"] = provider
                client = provider.client(base_url=options.pop("base_url", None),
                                         model=options.get("model") or provider.default_model)
            else:
                options.pop("base_url", None)
            agent_client = client
        meter = UsageMeter(agent_client)

        def event(kind, payload):
            if kind == "tool_call":
                result.tools.append(payload["name"])
            elif kind == "tool_result" and payload["result"].is_error:
                result.tool_errors += 1
                result.tool_error_messages.append([payload["name"], _error_text(payload["result"].content)])
            if on_event:
                on_event(kind, payload)

        # the hint is English: the language note goes by the user's words alone, and comes last
        question = with_language_note(task.prompt + ANSWER_HINT, task.prompt)
        system = system_prompt(ts.coding, reference=with_reference)
        if context == "gui":
            question, system = (_gui_question(ts, question, task.prompt if related else "", task.prompt),
                                notebook_system(system, run_cells=ts.allow_code, analysis_cells=analysis_cells))
        agent = Agent(ts, client=meter, max_turns=max_turns, on_event=event, system=system,
                      fallbacks=not dry_run and options.get("fallbacks", True),
                      **{k: v for k, v in options.items() if k in ("provider", "model", "effort")})
        turns = []
        for turn, prompt in enumerate([task.prompt] + list(task.followups)):
            if turn:                          # a follow-up question in the same conversation
                question = _gui_question(ts, prompt, prompt if related else "") if context == "gui" \
                    else with_language_note(prompt)
            seen = len(result.tools)
            answer = agent.ask(question)
            if context == "gui" and not any(t in ("insert_cell", "edit_cell") for t in result.tools[seen:]):
                for code in code_blocks(answer):   # Code in answers = insert, as the GUI places it
                    place_answer_code(ts, code)
            if ts.notebook is not None:
                turns.append(Notebook.from_py(ts.notebook.to_py()))
        result.answer = answer
        result.tool_calls = len(result.tools)
        result.requests = meter.totals["requests"]
        result.tokens = {k: meter.totals[k] for k in ("input", "output", "cache_read", "cache_write")}
        result.cost = None if dry_run else cost(result.tokens, agent.model, prices)
        result.notebook = ts.notebook.to_py() if ts.notebook is not None else ""

        outcome = Outcome(answer, ts, workdir, reference, list(result.tools), turns)
        for check in task.checks:
            ok, detail = _grade(check, outcome)
            result.checks.append([check.label(), ok, detail])
        result.passed = all(ok for _, ok, _ in result.checks)
        result.score = round(sum(ok for _, ok, _ in result.checks) / len(result.checks), 4) if result.checks else None
        result.code_lines = code_lines(ts.notebook) if ts.notebook is not None else 0
        result.code_report = code_report(ts.notebook) if ts.notebook is not None else {}
        result.missing_steps = [e["goal"] for e in ts.missing_steps]
        result.weak_searches = list(ts.weak_searches)
        result.hints = sorted(ts.hints_given)
        if ts.notebook is not None:
            result.expected_steps = steps_used(ts.notebook, expected_steps(task))

        state = [c for c in task.checks if c.state]
        if task.reproducible and state and ts.notebook is not None:
            fresh_nb = reproduce(ts.notebook, workdir)
            fresh_ts = Toolset(workdir=workdir, notebook=fresh_nb)
            fresh = Outcome(answer, fresh_ts, workdir, reference, list(result.tools))
            failed = []
            for check in state:
                ok, detail = _grade(check, fresh)
                if not ok:
                    failed.append(f"{check.label()}: {detail}")
            errors = [k + 1 for k, c in enumerate(fresh_nb.cells) if c.state == "error"]
            result.reproducible = not failed
            result.reproduce_detail = "; ".join(failed) + (f" (cells with errors: {errors})" if errors else "")
    except Exception as exc:
        if type(exc).__name__ in _FATAL:
            raise FatalError(f"{type(exc).__name__}: {exc}") from exc
        result.error = f"{type(exc).__name__}: {exc}"
        result.passed = False
    finally:
        os.chdir(cwd)
        _unload_plugins(loaded_plugins)
        result.seconds = round(time.perf_counter() - started, 2)
        shutil.rmtree(workdir, ignore_errors=True)
    return result


def _error_text(content, limit: int = 400) -> str:
    """What went wrong in a failed tool result: the end of a cell's traceback (insert_cell, edit_cell
    and run_cell return the cell and its outputs), else the error message."""
    errors = []

    def walk(x):
        if isinstance(x, dict):
            if x.get("kind") == "error" and "text" in x:
                errors.append(str(x["text"]))
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(content)
    if errors:
        lines = [ln for ln in re.sub(r"\x1b\[[0-9;]*m", "", errors[-1]).splitlines() if ln.strip()]
        return "\n".join(lines[-4:])[-limit:]
    return str(content)[:limit]


def place_answer_code(ts: Toolset, code: str):
    """An answer's ```python block into the notebook the way the GUI chat puts it there: in place
    of the one cell doing the same job (:func:`~ewald.llm.notebook_tools.place_code`), else as a new
    cell; run when the toolset may run cells."""
    from .notebook_tools import place_code

    k = place_code(ts.notebook, code) if ts.notebook is not None else None
    if k is None:
        return ts.call("insert_cell", {"source": code, "run": ts.allow_code, "again": True})
    return ts.call("edit_cell", {"index": k, "source": code, "run": ts.allow_code})


def _gui_question(ts: Toolset, question: str, related: str = "", noted: str | None = None) -> str:
    """``question`` as the AI chat side bar sends the first one: after the notebook's code, the
    errors of its failed cells and the steps matching ``related`` (the user's words) when given
    (the 3D view's coloring, which the GUI also sends, is left out), and followed by the
    language note (:func:`~ewald.llm.notebook_prompt.with_language_note`), unless ``noted``:
    the user's words, whose note ``question`` already ends with."""
    from .notebook_tools import failed_cells, notebook_context

    nb = ts.notebook
    parts = []
    if nb is not None and nb.cells:
        parts.append(notebook_part(notebook_context(nb)))
        errors = failed_cells(nb)
        if errors:
            parts.append(errors_part(errors))
    hint = related_part(related) if related else ""
    asked = question if noted is not None else with_language_note(question)
    return "\n\n".join(parts + ([hint] if hint else []) + [asked])


def _load_plugins(names) -> list:
    """Load the example plugin files ``names``; returns what to unload (registry, name, origin)."""
    from .. import plugins

    out = []
    for name in names:
        path = str((EXAMPLE_PLUGINS / name).resolve())
        if any(p.origin == path for p in plugins._registry.plugins.values()):
            continue          # loaded already (the plugin folder, an earlier load): it stays
        for registered in plugins.load_plugin_file(path):
            for kind in plugins._REGISTRIES:
                if registered in getattr(plugins._registry, kind):
                    out.append((kind, registered, path))
    return out


def _unload_plugins(loaded: list):
    from .. import plugins

    for kind, name, path in loaded:
        getattr(plugins._registry, kind).pop(name, None)
        for key in [k for k, p in plugins._registry.plugins.items() if p.origin == path]:
            del plugins._registry.plugins[key]


def _grade(check: Check, outcome: Outcome) -> tuple[bool, str]:
    try:
        return check.grade(outcome)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def run(tasks: list[Task] | None = None, *, agent_options: dict | None = None, client=None,
        allow_code: bool = False, dry_run: bool = False, repeat: int = 1, max_turns: int = 30,
        prices: dict | None = None, fetch: bool = True, progress: Callable | None = None,
        context: str = "gui", related: bool = True, reference: bool = True, analysis_cells: bool = False) -> dict:
    """Run ``tasks`` (default: every built-in one) ``repeat`` times; returns the report
    (:func:`summarize` plus every :class:`TaskResult`), ready for :func:`save`. ``reference=False``
    runs the baseline arm (:func:`run_task`)."""
    import ewald

    from .eval_tasks import TASKS

    tasks = list(TASKS if tasks is None else tasks)
    options = dict(agent_options or {})
    provider = options.get("provider")
    model = options.get("model")
    results = []
    for r in range(repeat):
        for task in tasks:
            res = run_task(task, agent_options=options, client=client, allow_code=allow_code, dry_run=dry_run,
                           max_turns=max_turns, prices=prices, fetch=fetch, context=context, related=related,
                           reference=reference, analysis_cells=analysis_cells)
            res_dict = asdict(res)
            res_dict["repeat"] = r
            results.append(res_dict)
            if progress:
                progress(res)
    meta = {"provider": "solution" if dry_run else getattr(provider, "name", provider) or "anthropic",
            "model": "solution" if dry_run else (model or getattr(provider, "default_model", None)),
            "effort": options.get("effort"), "allow_code": allow_code, "repeat": repeat, "context": context,
            "reference": reference, "analysis_cells": analysis_cells,
            "ewald": getattr(ewald, "__version__", "?"), "commit": _commit(),
            "date": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    return {"meta": meta, "summary": summarize(results), "results": results}


def _commit() -> str | None:
    import subprocess

    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent,
                             capture_output=True, text=True, timeout=5, encoding="utf-8", errors="replace")
        return out.stdout.strip() or None
    except Exception:
        return None


def summarize(results: list[dict]) -> dict:
    """Accuracy (over tasks that ran), per category, reproducibility, tool calls, tokens and cost."""
    ran = [r for r in results if r["passed"] is not None]
    passed = [r for r in ran if r["passed"]]
    repro = [r for r in ran if r["reproducible"] is not None]
    cats = {}
    for r in ran:
        c = cats.setdefault(r["category"], [0, 0, []])
        c[0] += bool(r["passed"])
        c[1] += 1
        if r.get("score") is not None:
            c[2].append(r["score"])
    scores = [r["score"] for r in ran if r.get("score") is not None]
    tokens = {k: sum(r["tokens"].get(k, 0) for r in ran) for k in ("input", "output", "cache_read", "cache_write")}
    costs = [r["cost"] for r in ran if r["cost"] is not None]
    return {
        "tasks": len(results), "ran": len(ran), "passed": len(passed),
        "skipped": sum(1 for r in results if r["skipped"]), "errors": sum(1 for r in results if r["error"]),
        "accuracy": round(len(passed) / len(ran), 4) if ran else None,
        "reproducible": round(sum(r["reproducible"] for r in repro) / len(repro), 4) if repro else None,
        "score": round(sum(scores) / len(scores), 4) if scores else None,
        "by_category": {k: {"passed": v[0], "ran": v[1], "accuracy": round(v[0] / v[1], 4),
                            "score": round(sum(v[2]) / len(v[2]), 4) if v[2] else None}
                        for k, v in sorted(cats.items())},
        "code_lines": sum(r.get("code_lines", 0) for r in ran),
        "code_report": {k: sum(max(0, r.get("code_report", {}).get(k, 0)) for r in ran) for k in CODE_ANALYSERS},
        "expected_steps": _expected_summary(ran),
        "tool_calls": sum(r["tool_calls"] for r in ran),
        "tool_calls_per_task": round(sum(r["tool_calls"] for r in ran) / len(ran), 2) if ran else None,
        "tool_errors": sum(r["tool_errors"] for r in ran),
        "missing_steps": [f"{r['id']}: {g}" for r in ran for g in r.get("missing_steps", [])],
        "requests": sum(r["requests"] for r in ran),
        "tokens": tokens,
        "cost": round(sum(costs), 4) if costs else None,
        "seconds": round(sum(r["seconds"] for r in results), 1),
    }


def _expected_summary(ran: list[dict]) -> dict:
    """Of the steps the tasks expected (:func:`expected_steps`), how many the notebooks used, and
    the ones they did not (``"task: Step"``)."""
    pairs = [(r["id"], name, used) for r in ran for name, used in (r.get("expected_steps") or {}).items()]
    used = sum(u for _, _, u in pairs)
    return {"expected": len(pairs), "used": used, "rate": round(used / len(pairs), 4) if pairs else None,
            "missed": [f"{tid}: {name}" for tid, name, u in pairs if not u]}


def save(report: dict, path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8", newline="\n")
    return path


def load(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ reports
def format_result(r) -> str:
    r = asdict(r) if isinstance(r, TaskResult) else r
    if r["skipped"]:
        return f"SKIP  {r['id']:<26} {r['skipped']}"
    mark = "PASS" if r["passed"] else ("ERR " if r["error"] else "FAIL")
    repro = {True: "repro", False: "NOT-REPRO", None: "-"}[r["reproducible"]]
    cost_s = f"${r['cost']:.3f}" if r["cost"] is not None else "-"
    tok = r["tokens"].get("input", 0) + r["tokens"].get("cache_read", 0) + r["tokens"].get("cache_write", 0)
    score = r.get("score")
    part = f" {round(score * len(r['checks']))}/{len(r['checks'])}" if score is not None and not r["passed"] else ""
    line = (f"{mark}{part}  {r['id']:<26} tools {r['tool_calls']:>2} (err {r['tool_errors']})  "
            f"in {tok:>7} out {r['tokens'].get('output', 0):>6}  {cost_s:>7}  {r['seconds']:>6.1f}s  {repro}")
    why = [f"{label}: {detail}" for label, ok, detail in r["checks"] if not ok]
    if r["error"]:
        why.append(r["error"])
    if r["reproducible"] is False:
        why.append("reproduce: " + r["reproduce_detail"])
    notes = [f"{name} error: {' '.join(msg.split())[:160]}" for name, msg in r.get("tool_error_messages", [])]
    missed = [n for n, used in (r.get("expected_steps") or {}).items() if not used]
    if missed:
        notes.append("expected but not used: " + ", ".join(missed))
    return line + "".join(f"\n      - {w}" for w in why) + "".join(f"\n      ~ {n}" for n in notes)


def format_summary(report: dict) -> str:
    s, m = report["summary"], report["meta"]
    acc = f"{100 * s['accuracy']:.1f}%" if s["accuracy"] is not None else "-"
    rep = f"{100 * s['reproducible']:.1f}%" if s["reproducible"] is not None else "-"
    lines = [f"{m['provider']} / {m['model']}" + (f" (effort {m['effort']})" if m.get("effort") else "")
             + ("" if m.get("reference", True) else ", baseline: no API reference"),
             f"accuracy {acc}: {s['passed']}/{s['ran']} passed, {s['skipped']} skipped, {s['errors']} errors; "
             f"reproducible {rep}" + (f"; subtasks {100 * s['score']:.1f}%" if s.get("score") is not None else ""),
             f"tool calls {s['tool_calls']} ({s['tool_calls_per_task']} per task, {s['tool_errors']} errors), "
             f"requests {s['requests']}",
             f"tokens: input {s['tokens']['input']}, output {s['tokens']['output']}, cache read "
             f"{s['tokens']['cache_read']}, cache write {s['tokens']['cache_write']}; cost "
             + (f"${s['cost']:.2f}" if s["cost"] is not None else
                "-" if m["model"] == "solution" else "unknown (no price for this model; use --price)"),
             "by category: " + ", ".join(
                 f"{k} {v['passed']}/{v['ran']}" + (f" ({100 * v['score']:.0f}% of subtasks)"
                                                    if v.get("score") is not None and v["passed"] < v["ran"] else "")
                 for k, v in s["by_category"].items()),
             f"code the model wrote: {s.get('code_lines', 0)} lines"
             + ("; " + ", ".join(f"{k} {v}" for k, v in s["code_report"].items()) if s.get("code_report") else "")]
    exp = s.get("expected_steps") or {}
    if exp.get("expected"):
        lines.append(f"expected steps used: {exp['used']}/{exp['expected']}"
                     + (f"; not used: {', '.join(exp['missed'][:12])}" + (" ..." if len(exp["missed"]) > 12 else "")
                        if exp["missed"] else ""))
    return "\n".join(lines)


def _total_tokens(summary: dict) -> int:
    """Every token of a run, cache reads and writes included (as ALCHEMI's skill benchmark counts)."""
    return sum(summary.get("tokens", {}).get(k, 0) for k in ("input", "output", "cache_read", "cache_write"))


def _change(a, b) -> str:
    return f" ({100 * (b - a) / a:+.1f}%)" if a else ""


def _expected_text(summary: dict) -> str:
    exp = summary.get("expected_steps") or {}
    return f"{exp['used']}/{exp['expected']}" if exp.get("expected") else "-"


def compare(a: dict, b: dict) -> str:
    """What changed from run ``a`` to run ``b``: accuracy, cost, tool calls, and the tasks that
    flipped (a task run several times counts as passed when most repeats passed)."""
    def rate(report):
        out = {}
        for r in report["results"]:
            if r["passed"] is None:
                continue
            p = out.setdefault(r["id"], [0, 0])
            p[0] += bool(r["passed"])
            p[1] += 1
        return {k: v[0] / v[1] for k, v in out.items()}

    sa, sb = a["summary"], b["summary"]
    ra, rb = rate(a), rate(b)

    def name(rep):
        arm = "" if rep["meta"].get("reference", True) else ", baseline"
        return f"{rep['meta']['provider']}/{rep['meta']['model']} ({rep['meta'].get('commit') or '?'}{arm})"

    def pct(x):
        return "-" if x is None else f"{100 * x:.1f}%"

    lines = [f"A: {name(a)}", f"B: {name(b)}",
             f"accuracy      {pct(sa['accuracy']):>8} -> {pct(sb['accuracy']):>8}",
             f"subtasks      {pct(sa.get('score')):>8} -> {pct(sb.get('score')):>8}",
             f"reproducible  {pct(sa['reproducible']):>8} -> {pct(sb['reproducible']):>8}",
             f"code lines    {sa.get('code_lines', '-')!s:>8} -> {sb.get('code_lines', '-')!s:>8}",
             *(f"{k:<14}{sa.get('code_report', {}).get(k, '-')!s:>8} -> {sb.get('code_report', {}).get(k, '-')!s:>8}"
               for k in CODE_ANALYSERS),
             f"expected used {_expected_text(sa):>8} -> {_expected_text(sb):>8}",
             f"tools/task    {sa['tool_calls_per_task']!s:>8} -> {sb['tool_calls_per_task']!s:>8}",
             f"tool errors   {sa['tool_errors']:>8} -> {sb['tool_errors']:>8}",
             "cost          " + (f"${sa['cost']:.2f}" if sa["cost"] is not None else "-").rjust(8) + " -> "
             + (f"${sb['cost']:.2f}" if sb["cost"] is not None else "-").rjust(8),
             f"tokens        {_total_tokens(sa):>8} -> {_total_tokens(sb):>8}" + _change(_total_tokens(sa), _total_tokens(sb))]
    fixed = sorted(k for k in ra.keys() & rb.keys() if ra[k] < 0.5 <= rb[k])
    broke = sorted(k for k in ra.keys() & rb.keys() if rb[k] < 0.5 <= ra[k])
    if fixed:
        lines.append("now passing: " + ", ".join(fixed))
    if broke:
        lines.append("now failing: " + ", ".join(broke))
    only = sorted(rb.keys() - ra.keys())
    if only:
        lines.append("only in B: " + ", ".join(only))
    return "\n".join(lines)


__all__ = ["ANSWER_HINT", "CODE_ANALYSERS", "EXAMPLE_PLUGINS", "PRICES", "REFERENCE_TOOLS", "Any", "CellNumber", "Cells", "Check", "Data", "File",
           "Matches", "Number", "Outcome", "SolutionClient", "Step", "Task", "TaskResult", "UsageMeter", "UsedTool",
           "View", "along", "answer_values", "code_lines", "code_report", "expected_steps", "frame_compute_loops",
           "in_place_writes", "probing_calls", "reinvented_cells", "reinvented_lines", "steps_used",
           "own_plot_cells", "compare", "cost", "error_cells", "format_result", "format_summary",
           "load", "reproduce", "run", "run_task", "same_color", "save", "select", "step_cells", "summarize"]
