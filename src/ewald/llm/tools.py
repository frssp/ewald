"""The ewald pipeline API as a set of LLM tools.

A :class:`Toolset` is a small stateful session: the loaded pipeline, its
modifier list, rendered figures and a provenance log. Each tool takes a JSON
object and returns a JSON-ready result (plus optional PNG images), so the same
toolset backs the Python :class:`~ewald.llm.Agent`, the MCP server and the GUI
chat panel.

Numbers are always computed by tools; the model only chooses what to compute
and interprets it. Arrays are summarized, never dumped.

The AI changes the structure and every other result only by running notebook
cells. Each Toolset works on a notebook (the GUI's current tab, one passed in,
or a session notebook of its own), and every tool that changes something writes
a cell and runs it: ``add_modifier`` a step cell, ``set_view`` (and
``add_visual``/``add_overlay``) the view cell, ``load_structure`` a
``pipe = load(...)`` cell, ``export_file`` an ``export_file(...)`` cell.
ewald writes those cells from a validated name and JSON literals, so they hold
no model-written code and run without ``allow_code``. ``remove_modifier``
deletes the step cell. The other tools only read; ``set_frame`` only picks the
frame later tools look at. So the notebook alone reproduces what the AI did
(:meth:`Toolset.to_script`).

>>> ts = Toolset()
>>> ts.call("load_structure", {"path": "XDATCAR"})
>>> ts.call("add_modifier", {"name": "CoordinationAnalysis", "params": {"cutoff": 2.8}})
>>> print(ts.to_script())
"""
from __future__ import annotations

import functools
import inspect
import json
import logging
import os
import pathlib
import tempfile
import textwrap
import traceback
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .. import modifiers as _modifiers
from ..notebook import Cell, Notebook
from ..pipeline import Modifier, Pipeline, PythonModifier
from . import describe as _describe
from .access import ReadAccess

log = logging.getLogger(__name__)


@dataclass
class ToolResult:
    """What a tool returns: JSON-ready ``content`` and optional PNG ``images``."""

    content: object
    images: list[bytes] = field(default_factory=list)
    is_error: bool = False

    def text(self) -> str:
        return self.content if isinstance(self.content, str) else json.dumps(_jsonable(self.content))


def _python_name(name: str) -> bool:
    """Whether ``name`` is a function or step of ewald's Python API (``show``, ``rdf``, ``Coordination...``)."""
    import ewald

    from .. import modifiers, verbs, views

    return any(name in getattr(m, "__all__", ()) or (m is views and name in ("show", "view", "snapshot", "figure"))
               for m in (ewald, verbs, views, modifiers))


def unknown_tool_message(name: str, offered: list, cells: bool = True) -> str:
    """What the model reads after calling a tool that does not exist: a Python function of ewald
    called as a tool (``show``) is told to go into a cell; otherwise the closest tool names first."""
    import difflib

    if _python_name(name):
        where = ("write it in a notebook cell (insert_cell or edit_cell) and run it" if cells
                 else "use it in Python code you give the user")
        return f"{name!r} is a Python function of ewald, not a tool: {where}, e.g. {name}(...). Tools: {', '.join(offered)}"
    close = difflib.get_close_matches(name, offered, n=3, cutoff=0.6)
    return (f"unknown tool {name!r}" + (f"; did you mean {' or '.join(map(repr, close))}?" if close else "")
            + f"; available: {', '.join(offered)}")


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    function: Callable
    available: Callable[[], bool] | None = None   # None: always offered; else asked on every send
    plugin: bool = False   # an @ai_tool function: checked for changes made outside cells (Toolset.call)

    def offered(self) -> bool:
        return self.available is None or bool(self.available())

    def definition(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


FRAME_P = {"type": "integer", "description": "frame index (default: current frame; negative counts from the end)"}


def _format_help() -> str:
    """The ``format`` parameter's description: the readers a model may name."""
    from .. import plugins

    formats = "; ".join(f"'{p.name}': {p.description}" for p in plugins.readers().values()
                        if p.priority is not None or p.origin != "built-in")
    return f"optional; detected from the file when omitted. Readers: {formats}"


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def _obj(properties: dict, required=()) -> dict:
    return {"type": "object", "properties": properties, "required": list(required)}


def downsample(table: dict, max_rows: int = 60) -> dict:
    """At most ``max_rows`` evenly spaced rows of a column table, 4 significant digits (for tool results)."""
    n = len(next(iter(table.values())))
    idx = np.unique(np.linspace(0, n - 1, min(n, max_rows)).astype(int))
    return {k: [float(f"{v:.4g}") for v in np.asarray(col)[idx]] for k, col in table.items()}


#: Tools that change something, each by writing a notebook cell and running it (module docstring).
CELL_WRITERS = frozenset({"load_structure", "open_workflow", "add_modifier", "remove_modifier", "set_view",
                          "add_visual", "remove_visual", "add_overlay", "remove_overlay", "export_file",
                          "add_analysis"})

#: The tools offered when the toolset may run cells (:attr:`Toolset.coding`): the model works as a
#: coding agent, computing and changing results by writing and running cells, so the tools that
#: compute or write fixed cells are left out (still callable, e.g. by plugin tools). Plugin tools stay.
CODING_TOOLS = frozenset({"list_cells", "read_cell", "insert_cell", "edit_cell", "run_cell", "delete_cell",
                          "move_cell", "search_api", "report_missing_step", "python_api", "render_image", "get_view",
                          "describe_trajectory", "describe_selection", "check_run"})

def hidden_tool_message(name: str, arguments: dict, pipe: str = "pipe") -> str:
    """What a coding agent hears when it calls a tool it is not offered (``add_modifier`` and the
    other fixed-cell tools, which ``Toolset.call`` runs by name for plugin tools): write the cell
    yourself, with the step it named when there is one."""
    step = arguments.get("name") if isinstance(arguments.get("name"), str) else None
    if name == "add_modifier" and step and step.isidentifier():
        params = arguments.get("params") if isinstance(arguments.get("params"), dict) else {}
        args = ", ".join(f"{k}={v!r}" for k, v in params.items() if isinstance(k, str) and k.isidentifier())
        cell = f"{pipe}.add({step}({args}))"
        return (f"add_modifier is not one of your tools: you work by writing cells. Write the step as a cell "
                f"with insert_cell and run it, e.g. `from ewald.modifiers import {step}` and `{cell}`; "
                f"search_api('{step}') gives its parameters.")
    return (f"{name} is not one of your tools: you work by writing cells (insert_cell, edit_cell, run_cell); "
            "search_api finds the step or function to write in them.")


#: Modifiers that run code or take Python objects: only PythonScript, and only with allow_code.
_CODE_MODIFIERS = {"PythonScript"}
_OBJECT_MODIFIERS = {"OvitoModifier"}


def _modifier_classes(allow_code: bool = False) -> dict[str, type]:
    """Every Modifier subclass exported by ``ewald.modifiers`` (new ones appear automatically)."""
    out = {}
    for name in getattr(_modifiers, "__all__", dir(_modifiers)):
        obj = getattr(_modifiers, name, None)
        if name in _OBJECT_MODIFIERS or (name in _CODE_MODIFIERS and not allow_code):
            continue
        if isinstance(obj, type) and issubclass(obj, Modifier) and obj not in (Modifier, PythonModifier):
            out[name] = obj
    from .. import plugins

    for name, plugin in plugins.modifiers().items():
        out.setdefault(name, plugin.cls)
    return out


def _signature(cls) -> dict:
    params = {}
    for p in list(inspect.signature(cls.__init__).parameters.values())[1:]:
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        params[p.name] = None if p.default is p.empty else _jsonable(p.default)
    return params


def _first_paragraph(doc: str | None) -> str:
    return " ".join(textwrap.dedent(doc or "").strip().split("\n\n")[0].split())


class Toolset:
    """Tools over one notebook session (see the module docstring: the AI changes results only
    through cells).

    ``notebook`` (a :class:`~ewald.notebook.Notebook`, a function returning the current one, or a
    :class:`~ewald.llm.notebook_tools.NotebookAccess`) is the notebook the tools work on; without
    one the toolset makes its own, around ``pipeline`` when given. :attr:`pipeline` is always
    that notebook's ``pipe``. The cell tools (:mod:`ewald.llm.notebook_tools`) are always there;
    ``run_cell``, which runs a cell the model wrote, only with ``allow_code=True`` or an access
    that allows running. ``allow_code`` also lets ``add_modifier`` add ``PythonScript`` steps.
    Leave it off unless you trust the model's output as you would your own scripts.
    """

    def __init__(self, pipeline: Pipeline | None = None, *, allow_code: bool = False,
                 workdir: str | None = None, render_size=(1200, 900), notebook=None):
        self.allow_code = allow_code
        self.workdir = workdir or tempfile.mkdtemp(prefix="ewald-llm-")
        self.render_size = tuple(render_size)
        self.frame = 0
        #: Particle indices the user picked (set by the GUI); describe_selection's default.
        self.selection: list[int] | None = None
        self.figures: list[str] = []
        self.tools: dict[str, Tool] = {}
        self.notebook_access = None
        #: Which local folders and SSH hosts the read tools may open (:mod:`ewald.llm.access`).
        self.read_access = ReadAccess()
        self.missing_steps: list[dict] = []   # report_missing_step entries of this session
        self.weak_searches: list[str] = []    # search_api queries no entry matched well
        self.hints_given: set[str] = set()    # reinvention hints already sent (llm/reinvent.py), once each
        self._register()
        self.attach_notebook(notebook if notebook is not None else session_notebook(pipeline))

    def check_read(self, path) -> None:
        """Raise ``PermissionError`` unless the tools may read ``path`` (``read_access``); plugin
        tools that open a path the model chose call it first."""
        self.read_access.check(path)

    @property
    def notebook(self) -> Notebook | None:
        """The notebook the tools work on (None when the GUI has no notebook open)."""
        return self.notebook_access.notebook() if self.notebook_access is not None else None

    @property
    def pipeline(self) -> Pipeline | None:
        """The notebook's pipeline (``pipe``)."""
        nb = self.notebook
        return nb.pipeline if nb is not None else None

    @pipeline.setter
    def pipeline(self, pipeline: Pipeline | None):
        """Start over on a session notebook of this toolset's own around ``pipeline``."""
        self.attach_notebook(session_notebook(pipeline))

    @property
    def pipeline_name(self) -> str:
        nb = self.notebook
        return nb.pipeline_name if nb is not None else "pipe"

    # ------------------------------------------------------------- public API
    @property
    def coding(self) -> bool:
        """Whether the model may run cells (``run_cell`` offered): then it works as a coding agent
        and only :data:`CODING_TOOLS` and plugin tools are offered."""
        tool = self.tools.get("run_cell")
        return tool is not None and tool.offered()

    def definitions(self) -> list[dict]:
        """Tool definitions in Anthropic Messages API format (fewer as a coding agent: :attr:`coding`)."""
        coding = self.coding
        return [t.definition() for name, t in self.tools.items()
                if t.offered() and (not coding or t.plugin or name in CODING_TOOLS)]

    def attach_notebook(self, notebook):
        """Add the notebook cell tools over ``notebook`` (see the class docstring); returns the access."""
        from .notebook_tools import NotebookAccess, register

        if not isinstance(notebook, NotebookAccess):
            notebook = NotebookAccess(notebook, can_run=lambda: self.allow_code)
        self.notebook_access = notebook
        register(self, notebook)   # replaces plugin tools of the same name: built-in names win
        return notebook

    def call(self, name: str, arguments: dict | None = None, *, model: bool = False) -> ToolResult:
        """Run tool ``name``; errors come back as ``is_error`` results, never raise. ``model``:
        the model asked for it (the agent loop), not a plugin tool: then an error of a built-in
        tool left out for a coding agent (:data:`CODING_TOOLS`) comes with the cell to write
        instead (the models called ``add_modifier`` with made-up arguments)."""
        tool = self.tools.get(name)
        out = self._call(name, tool, arguments)
        if model and out.is_error and tool is not None and tool.offered() and not tool.plugin \
                and name not in CODING_TOOLS and self.coding:
            # a tool it is not offered, with made-up arguments: the cell to write
            out = ToolResult(f"{out.text()}\n{hidden_tool_message(name, arguments or {}, self.pipeline_name)}",
                             out.images, True)
        return out

    def _call(self, name: str, tool, arguments: dict | None) -> ToolResult:
        if tool is not None and not tool.offered():
            return ToolResult(f"{name} is not offered in this session (the user has not allowed it)", is_error=True)
        if tool is None:
            coding = self.coding   # the tools the model sees
            offered = [n for n, t in self.tools.items()
                       if t.offered() and (not coding or t.plugin or n in CODING_TOOLS)]
            return ToolResult(unknown_tool_message(name, offered, cells="insert_cell" in offered), is_error=True)
        props = (tool.input_schema or {}).get("properties")
        if props is not None and tool.input_schema.get("additionalProperties") is not True:
            unknown = sorted(set(arguments or {}) - set(props))
            if unknown:   # say what it takes, not a Python TypeError about a closure
                hint = ""
                if name != "set_view" and "set_view" in self.tools:
                    viewish = [k for k in unknown if k in self.tools["set_view"].input_schema.get("properties", {})]
                    if viewish:
                        hint = f" ({', '.join(viewish)}: a view setting, set it with set_view first)"
                return ToolResult(f"{name} has no argument {', '.join(map(repr, unknown))}{hint}; it takes: "
                                  f"{', '.join(props) or 'no arguments'}", is_error=True)
        before = self._outside_cells_state() if tool.plugin else None
        try:
            out = tool.function(**(arguments or {}))
        except Exception as exc:  # the model reads the error and corrects itself
            out = ToolResult(f"{type(exc).__name__}: {exc}", is_error=True)
        if before is not None:
            undone = self._undo_outside_cells(before)
            if undone:
                return ToolResult(f"{name} changed {' and '.join(undone)} outside the notebook's cells, so ewald "
                                  "undid that (plugin tools must change results through toolset.call('add_modifier', "
                                  "...) or toolset.call('set_view', ...)); its result was dropped", is_error=True)
        return out if isinstance(out, ToolResult) else ToolResult(_jsonable(out))

    def to_script(self) -> str:
        """The notebook as a standalone percent-format Python script (it reproduces everything
        the tools did, since they act only through its cells), ending with the current frame."""
        nb = self.notebook
        text = nb.to_py() if nb is not None else ""
        if self.pipeline is not None:
            text = text.rstrip("\n") + f"\n\n# %%\ndata = {self.pipeline_name}.compute({self.frame})\n"
        return text

    # ---------------------------------------------------------- notebook cells
    def _need_notebook(self) -> Notebook:
        nb = self.notebook
        if nb is None:
            raise RuntimeError("no notebook is open")
        return nb

    def _code(self, nb: Notebook, body: str, *names) -> str:
        """``body`` after the import lines of ``names`` ((module, name, object)) the notebook's
        namespace does not have yet."""
        heads = [f"from {module} import {name}" for module, name, obj in names if nb.namespace.get(name) is not obj]
        return "\n".join(heads + [body])

    def _run_new_cell(self, source: str, label: str, index: int | None = None) -> tuple[Notebook, Cell]:
        """Insert a cell ewald wrote (from validated names and JSON literals, never model-written
        code) at ``index`` (default: the end) and run it. A cell that fails is removed again and
        its error raised."""
        access = self.notebook_access

        def insert():
            nb = self._need_notebook()
            if nb.restricted:
                raise PermissionError("the notebook is not trusted yet (an .ewd file); the user must trust it first")
            n = len(nb.cells)
            at = n if index is None else max(0, min(index, n))
            cell = nb.insert(at, Cell(source))
            access.changed(nb, label, cell)
            return nb, cell

        nb, cell = access.call(insert)
        if not access.run(nb, cell):
            error = _cell_error(cell)

            def remove():
                if cell in nb.cells:
                    nb.delete(cell)
                    access.changed(nb, f"{label} (failed)", None, pipeline=True)

            access.call(remove)
            raise RuntimeError(f"the cell failed and was removed again:\n{source}\n{error}")
        return nb, cell

    def _delete_cell(self, nb: Notebook, cell: Cell, label: str):
        def op():
            if cell in nb.cells:
                nb.delete(cell)
                access.changed(nb, label, None, pipeline=True)

        access = self.notebook_access
        access.call(op)

    def _cell_index(self, nb: Notebook, cell: Cell) -> int | None:
        return self.notebook_access.call(lambda: nb.cells.index(cell) if cell in nb.cells else None)

    def _cell_ref(self, nb: Notebook, cell: Cell) -> dict:
        """``{"cell": index, "cell_id": id}`` of the cell a tool wrote (the chat links to it by id)."""
        return {"cell": self._cell_index(nb, cell), "cell_id": cell.id}

    def _apply_view(self, settings: dict, reset=None, rotate=None, tab: str | None = None) -> dict:
        """Change view settings by writing the notebook's view cell (of view tab ``tab``) and running it."""
        from ..view3d import View, view_notes, view_source

        pipe = self._need_pipeline()
        if tab is not None:
            tab = str(tab).strip()
            if not tab:
                raise ValueError("tab needs a name")
        current = pipe.view if tab is None else (pipe.views.get(tab) or View.for_tab(pipe.view, tab))
        old = current.changed()
        new = current.copy()   # checked here first, so the cell does not fail on a bad value
        if reset is True:
            new.reset()
        elif reset:
            new.reset(*reset)
        new.update(**settings)
        if rotate is not None:
            new.rotate(*rotate)
        target = new.changed()
        # what the cell runs: the new settings, and None for each one going back to its default
        # (view() keeps the settings it is not given); the cell then keeps only the new settings
        run = {**target, **{k: None for k in old if k not in target}}
        access = self.notebook_access

        def write():
            nb = self._need_notebook()
            if nb.restricted:
                raise PermissionError("the notebook is not trusted yet (an .ewd file); the user must trust it first")
            cell = nb.view_cell(tab)
            before = None if cell is None else cell.source
            if cell is not None and nb.cells.index(cell) < _last_binding(nb):
                nb.move(cell, len(nb.cells))   # after the cell that made this pipe, so the notebook reproduces it
            cell = nb.set_view_cell(run, tab)
            if cell is not None:
                access.changed(nb, "AI: change view", cell)
            return nb, cell, before

        nb, cell, before = access.call(write)
        if cell is None:
            return {"changed": target, "code": view_source(self.pipeline_name, tab=tab, **target)}
        if not access.run(nb, cell):
            error = _cell_error(cell)

            def restore():
                if before is None:
                    if cell in nb.cells:
                        nb.delete(cell)
                else:
                    cell.source, cell.state = before, "ok"
                access.changed(nb, "AI: change view (failed)", None)

            access.call(restore)
            raise RuntimeError(f"the view cell failed:\n{error}")

        v = pipe.view if tab is None else pipe.views[tab]

        def tidy():
            nb.set_view_cell(v.changed(), tab)
            access.changed(nb, "AI: change view", cell)
            return nb.cells.index(cell) if cell in nb.cells else None

        k = access.call(tidy)
        out = {"changed": v.changed(), "code": view_source(self.pipeline_name, tab=tab, **v.changed())}
        same = {k: _jsonable(getattr(v, k)) for k in settings if k not in out["changed"] and hasattr(v, k)}
        if same:   # asked for, but already so (a default is not written into the cell): not ignored
            out["unchanged"] = same
        if tab is not None:
            out["tab"] = tab
        if k is not None:
            out["cell"], out["cell_id"] = k, cell.id
        notes = view_notes(v, pipe.modifiers)
        if notes:
            out["notes"] = notes
        return out

    # ----------------------------------------------------------- registration
    def tool(self, name: str, description: str, schema: dict):
        def deco(fn):
            self.tools[name] = Tool(name, description, schema, fn)
            return fn
        return deco

    def _selection_indices(self, data, indices=None, ids=None, expression=None) -> np.ndarray:
        """Particle indices from explicit indices, Particle Identifiers, an expression, else the user's picks."""
        if indices is not None:
            return np.asarray(indices, int)
        if ids is not None:
            pid = np.asarray(data["Particle Identifier"]) if "Particle Identifier" in data else np.arange(data.count)
            idx = np.nonzero(np.isin(pid, np.asarray(ids, int)))[0]
            if len(idx) < len(set(ids)):
                raise ValueError(f"unknown Particle Identifier(s): {sorted(set(ids) - set(pid[idx].tolist()))}")
            return idx
        if expression:
            from ..modifiers.expression import evaluate

            mask = np.broadcast_to(np.asarray(evaluate(expression, data), bool), (data.count,))
            return np.nonzero(mask)[0]
        if self.selection is not None and len(self.selection):
            return np.asarray(self.selection, int)
        if "Selection" in data and data.selection.any():
            return np.nonzero(data.selection)[0]
        raise ValueError("nothing is selected; pass indices, ids or expression")

    def selection_image(self, data, indices, radius=6.0) -> bytes | None:
        """PNG close-up of ``indices`` and their surroundings (None when rendering fails)."""
        from .selection import selection_scene

        path = os.path.join(self.workdir, f"selection_{len(self.figures):03d}.png")
        try:
            render_png(selection_scene(data, indices, radius), path, size=(900, 700), direction="iso",
                       show_cell=False, quality="standard")
        except Exception:  # an answer without the picture is still useful
            traceback.print_exc()
            return None
        self.figures.append(path)
        with open(path, "rb") as fh:
            return fh.read()

    def _need_pipeline(self) -> Pipeline:
        if self.pipeline is None:
            raise RuntimeError("no structure loaded; call load_structure first")
        return self.pipeline

    def _register(self):
        # one module per group, in the order the model sees the tools (part of the cached prompt)
        from .tooldefs import analysis, export, structure, view, workflows

        for group in (structure, analysis, view, export, workflows):
            group.register(self)
        from .. import plugins

        for plugin in plugins.tools().values():  # @claude_tool plugins; built-in names win
            if plugin.name not in self.tools:
                self.tools[plugin.name] = Tool(plugin.name, plugin.description, plugin.schema,
                                               functools.partial(plugin.function, self),
                                               plugin=plugin.origin != "built-in")

    # -------------------------------------------------------------- helpers
    def _outside_cells_state(self):
        """What a plugin tool might change by hand: the pipeline, its modifiers, view settings and
        the view cells' sources (None without a notebook or pipeline)."""
        def op():
            nb = self.notebook
            pipe = nb.pipeline if nb is not None else None
            if pipe is None:
                return None
            return (nb, pipe, list(pipe.modifiers), pipe.view.copy(), _view_sources(nb),
                    {id(m): _settings_of(m) for m in pipe.modifiers}, _cell_runs(nb))

        return self.notebook_access.call(op)   # the GUI's notebook is read on the GUI thread

    def _undo_outside_cells(self, before) -> list[str]:
        """Undo what a plugin tool changed without a cell (the AI changes results only through
        cells): modifiers that no cell added are taken out again, modifiers taken out while their
        cell is still there are put back, and view settings changed while no view cell changed go
        back, and so do the settings of steps (parameters, on/off) changed while no cell ran or
        changed. Returns what was undone (empty when the tool kept to cells)."""
        nb, pipe, mods, view, view_cells, settings, runs = before

        def op():
            if self.notebook is not nb or nb.pipeline is not pipe:
                return []   # a load cell made a new pipe: nothing here was changed by hand
            undone = []
            stray = [m for m in pipe.modifiers if not any(m is b for b in mods) and _owner(nb, m) is None]
            lost = [(k, m) for k, m in enumerate(mods)
                    if not any(m is x for x in pipe.modifiers) and _owner(nb, m) is not None]
            for m in stray:
                pipe.modifiers.remove(m)
            for k, m in lost:
                pipe.modifiers.insert(min(k, len(pipe.modifiers)), m)
            if stray or lost:
                undone.append("the pipeline (" + ", ".join(m.name for m in stray + [m for _, m in lost]) + ")")
            if _cell_runs(nb) == runs:   # no cell ran: a changed step setting was set by hand
                edited = []
                for m in pipe.modifiers:
                    old = settings.get(id(m))
                    if old is None:
                        continue
                    changed = [k for k, v in old.items() if _setting_changed(v, _settings_of(m).get(k, _MISSING))]
                    for k in changed:
                        setattr(m, k, old[k])
                    if changed:
                        edited.append(f"{m.name} ({', '.join(changed)})")
                if edited:
                    undone.append("step settings: " + "; ".join(edited))
            if pipe.view.changed() != view.changed() and _view_sources(nb) == view_cells:
                pipe.view = view
                undone.append("the view")
            if undone:
                self.notebook_access.changed(nb, "AI: undo a plugin tool's change", None, pipeline=True)
                log.warning("AI plugin tool changed %s outside notebook cells; undone", " and ".join(undone))
            return undone

        return self.notebook_access.call(op)

    def _view_list(self, name: str) -> list:
        return [dict(x) if isinstance(x, dict) else {"name": x} for x in getattr(self._need_pipeline().view, name)]

    def _frame(self, frame) -> int:
        n = self._need_pipeline().num_frames
        return self.frame if frame is None else int(frame) % n

    def _pipeline_list(self) -> list[str]:
        return [f"{i}: {m!r}" + ("" if m.enabled else " (disabled)")
                for i, m in enumerate(self._need_pipeline().modifiers)]


def atom_colors(view, data, frame: int = 0) -> dict:
    """How ``view`` colors the atoms of ``data`` (:mod:`ewald.color_rule`): ``{"text", "rule"}``."""
    from .. import color_rule

    shown = color_rule.apply(data, view.color_by, view.colormap, view.color_range, frame)
    r = color_rule.rule(shown, view.colors or None)
    return {"text": color_rule.describe(r), "rule": r}


def session_notebook(pipeline: Pipeline | None = None) -> Notebook:
    """The notebook a Toolset makes when it is given none: the usual imports (run), then
    ``pipeline`` as in :meth:`Notebook.from_pipeline` when one is given."""
    from ..notebook import IMPORTS

    if pipeline is not None:
        return Notebook.from_pipeline(pipeline, check=False, name="AI session")
    nb = Notebook([Cell(IMPORTS)], name="AI session")
    nb.run_cell(0)
    nb.dirty = False
    return nb


def _cell_error(cell: Cell) -> str:
    text = "\n".join(str(o.data) for o in cell.outputs if o.kind == "error").strip()
    return text[-3000:]


def _binds(source: str, name: str) -> bool:
    """Whether a cell assigns ``name`` at its top level (``pipe = load(...)``)."""
    import ast

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    return any(isinstance(t, ast.Name) and t.id == name
               for s in tree.body if isinstance(s, (ast.Assign, ast.AnnAssign))
               for t in (s.targets if isinstance(s, ast.Assign) else [s.target]))


def _last_binding(nb: Notebook) -> int:
    """Index of the last code cell that assigns the pipeline (-1 when none does)."""
    return max((k for k, c in enumerate(nb.cells) if c.kind == "code" and _binds(c.source, nb.pipeline_name)),
               default=-1)


_MISSING = object()


def _app_folders() -> list[str]:
    """Folders that hold settings, plugins and programs that start by themselves: ewald's config
    folder, and the per-user application data folders of each platform (``%APPDATA%`` holds the
    Windows Startup folder; ``~/Library/LaunchAgents`` starts programs on macOS). Not hidden by a leading dot, so
    the hidden-folder rule alone missed them."""
    from ..settings import config_dir

    home = pathlib.Path.home()
    library = home / "Library"   # not all of it: cloud folders (Dropbox, iCloud) live there too
    folders = [config_dir(), home / "AppData", library / "LaunchAgents", library / "Application Support",
               library / "Preferences"]
    folders += [pathlib.Path(os.environ[k]) for k in ("APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "XDG_CONFIG_HOME",
                                                       "XDG_DATA_HOME") if os.environ.get(k)]
    return [os.path.normcase(os.path.realpath(f)) for f in folders]


def _settings_folder(target: str) -> str | None:
    """The protected folder (:func:`_app_folders`) that ``target`` lies in, else None."""
    full = os.path.normcase(os.path.realpath(target))
    for folder in _app_folders():
        try:
            if os.path.commonpath([full, folder]) == folder:
                return folder
        except ValueError:   # another drive on Windows
            continue
    return None


def _settings_of(modifier) -> dict:
    """A step's settings as a plugin tool could change them: its parameters and whether it is on."""
    try:
        values = dict(modifier.parameters())
    except Exception:  # noqa: BLE001 - a plugin step whose parameters() fails: compare on/off only
        values = {}
    values["enabled"] = modifier.enabled
    return values


def _setting_changed(old, new) -> bool:
    if old is new:
        return False
    try:
        if isinstance(old, np.ndarray) or isinstance(new, np.ndarray):
            return not np.array_equal(old, new)
        return bool(old != new)
    except Exception:  # noqa: BLE001 - values that cannot be compared count as changed
        return True


def _cell_runs(nb: Notebook) -> list:
    """Which cells there are, what they hold and how often they ran: changes when any cell runs."""
    return [(c.id, c.count, c.source, c.state) for c in nb.cells]


def _view_sources(nb: Notebook) -> list[str]:
    """Sources of the notebook's view cells (``view(pipe, ...)``)."""
    return [c.source for c in nb.cells if c.is_view]


def _owner(nb: Notebook, modifier) -> int | None:
    """Index of the cell whose last run added ``modifier`` (the last one, after a reload of ``pipe``)."""
    return max((k for k, c in enumerate(nb.cells) if any(m is modifier for m in c.added)), default=None)


def _cell_before(nb: Notebook, index) -> int | None:
    """Where a step cell goes so its modifier lands at pipeline position ``index``: before the cell
    of the modifier now there (None: at the end of the notebook). When that cell also made the
    modifier before it (the load cell's own steps, e.g. a NEB folder's), the new cell goes right
    after it: a step never goes above the cell that loads ``pipe``."""
    if index is None:
        return None
    mods = nb.pipeline.modifiers if nb.pipeline is not None else []
    i = int(index)
    if i < 0:
        i = max(0, len(mods) + i)
    if i >= len(mods):
        return None
    k = _owner(nb, mods[i])
    if k is not None and i > 0 and any(m is mods[i - 1] for m in nb.cells[k].added):
        return k + 1
    return k


def _diff(before, after) -> dict:
    """What a modifier changed: particle count, new properties, selection, attributes."""
    out = {"num_particles": [before.count, after.count]}
    new = [k for k in after.particles if k not in before.particles]
    if new:
        out["new_properties"] = {k: _describe._property_summary(after).get(k) for k in new}
    if "Selection" in after.particles:
        out["selected"] = int(after.selection.sum())
    attrs = {k: v for k, v in after.attributes.items()
             if k not in before.attributes and (np.isscalar(v) or isinstance(v, tuple))}
    if attrs:
        out["new_attributes"] = attrs
    tables = [k for k in after.tables if k not in before.tables]
    if tables:
        out["new_tables"] = tables
    return out


def render_png(data, path, **kwargs):
    """Rendering hook (tests replace it; the GUI can point it at its own viewport)."""
    from ..render import render

    render(data, path, **kwargs)
