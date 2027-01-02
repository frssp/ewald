"""Edit a step cell's code for settings changed outside it, keeping what the user wrote.

A step cell is ``pipe.add(Name(...))``. When a setting of its step changes elsewhere (the
console, a menu, the AI's tools), :meth:`ewald.notebook.Notebook.sync` writes the change back
into the cell. It used to write the whole call again from the step's settings, so
``CoordinationAnalysis(cutoff=rc, number_of_bins=2*100)`` became
``CoordinationAnalysis(cutoff=3.5, bins=200, partial=False)``: the variable, the expression and
the old argument name were gone, and running the cell again no longer followed ``rc``.
:func:`edit_step_source` changes only the arguments whose value changed and leaves every other
character of the cell as it was.
"""
from __future__ import annotations

import ast
import copy
import inspect

from .pipeline import Modifier, PythonModifier, _aliases


def settings_of(modifier: Modifier) -> dict:
    """A copy of ``modifier.parameters()`` to compare against later (see :func:`edit_step_source`)."""
    try:
        return copy.deepcopy(modifier.parameters())
    except Exception:  # noqa: BLE001 - a setting that cannot be copied: compare by identity
        return dict(modifier.parameters())


def _same(a, b) -> bool:
    if a is b:
        return True
    import numbers

    import numpy as np

    try:
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return bool(np.array_equal(a, b))
        if isinstance(a, bool) or isinstance(b, bool):   # True == 1, but cutoff=1 is no switch
            return type(a) is type(b) and a == b
        if isinstance(a, numbers.Number) and isinstance(b, numbers.Number):
            return bool(a == b)
        return type(a) is type(b) and bool(a == b)
    except Exception:  # noqa: BLE001 - values that do not compare: changed
        return False


def _offsets(source: str):
    """``(line, column in UTF-8 bytes)`` of the ast -> index into ``source``."""
    lines = source.splitlines(keepends=True)
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))

    def at(lineno: int, col: int) -> int:
        line = lines[lineno - 1] if lineno - 1 < len(lines) else ""
        return starts[lineno - 1] + len(line.encode("utf-8")[:col].decode("utf-8", "ignore"))
    return at


def _literal(node):
    try:
        return True, ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False, None


def edit_step_source(source: str, modifier: Modifier, before: dict | None, name: str) -> str | None:
    """``source`` (a ``<name>.add(Cls(...))`` cell) with only the changed settings of
    ``modifier`` rewritten, or None when the cell is not such a call of ``modifier``'s class
    (the caller then writes the cell anew).

    ``before``: the settings the step had when the cell last ran (:func:`settings_of`). A setting
    differing from it is written as a literal in place of whatever the cell had there (the
    change made outside wins, or the cell would undo it when run again); a setting not in the
    call is added as a keyword. Without ``before`` an argument that is not a literal (a variable,
    an expression) counts as unchanged. Whether the step is switched off is written as
    :func:`~ewald.notebook.step_source` does.
    """
    from .notebook import _disables_last, step_call

    if isinstance(modifier, PythonModifier):
        return None
    node = step_call(source, name)
    cls = type(modifier)
    if not isinstance(node, ast.Call) or any(isinstance(a, ast.Starred) for a in node.args) \
            or any(k.arg is None for k in node.keywords):
        return None
    func = node.func
    called = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
    if called != cls.__name__:
        return None
    try:
        names = [p for p in list(inspect.signature(cls.__init__).parameters)[1:]]
    except (TypeError, ValueError):
        return None
    now = modifier.parameters()
    aliases = _aliases(cls)
    written = {}   # setting -> the ast node holding its value in the call
    for k, arg in enumerate(node.args):
        if k >= len(names):
            return None
        written[names[k]] = arg
    for kw in node.keywords:
        written[aliases.get(kw.arg, kw.arg)] = kw.value
    if any(k not in now for k in written):
        return None   # an argument the step does not report back: cannot tell what it became

    edits = []   # (start, end, text)
    at = _offsets(source)
    tail = []
    for key, value in now.items():
        old = written.get(key)
        if before is not None:
            changed = key not in before or not _same(value, before[key])
        elif old is not None:
            ok, lit = _literal(old)
            changed = ok and not _same(value, lit)
        else:
            changed = False
        if not changed:
            continue
        if old is not None:
            edits.append((at(old.lineno, old.col_offset), at(old.end_lineno, old.end_col_offset), repr(value)))
        else:
            tail.append(f"{key}={value!r}")
    if tail:
        close = at(node.end_lineno, node.end_col_offset) - 1   # the call's closing parenthesis
        before_close = source[:close].rstrip()
        sep = "" if not (node.args or node.keywords) else " " if before_close.endswith(",") else ", "
        edits.append((close, close, sep + ", ".join(tail)))
    out = source
    for start, end, text in sorted(edits, reverse=True):
        out = out[:start] + text + out[end:]

    tree = ast.parse(out)
    off = bool(tree.body) and _disables_last(tree.body[-1], name)
    if not modifier.enabled and not off:
        out = out.rstrip("\n") + f"\n{name}.modifiers[-1].enabled = False"
    elif modifier.enabled and off:
        last = tree.body[-1]
        out = (out[:at(last.lineno, last.col_offset)].rstrip() + out[at(last.end_lineno, last.end_col_offset):]).rstrip("\n")
    return out
