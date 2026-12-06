"""One notebook tab's state without its widgets: the :class:`~ewald.notebook.Notebook`, its undo
:class:`~ewald.notebook.History`, the cells a run waits on (:class:`~ewald.notebook_run.RunState`)
and :meth:`NotebookSession.edit`, the one way to change the cells.

Every change of the cells, from the cell keys and menus, the AI chat's notebook tools, the view
tabs or the Workflow panel, needs the same four things afterwards: the cell widgets follow the
cells, the change becomes one undo entry, the 3D view recomputes when the pipeline changed, and
the tab's title shows the unsaved mark. They used to be called by hand at each of about twenty
places, and a place that forgot one left a change that Ctrl+Z skipped or a view that did not
recompute. ``with session.edit("Insert cell"): ...`` does all four when the block ends.
"""

from __future__ import annotations

import contextlib

from PySide6 import QtCore

from ..notebook import History, Notebook
from ..notebook_run import RunState


_UNSET = object()


class Edit:
    """What :meth:`NotebookSession.edit` sends when its block ends; the block may change it."""

    def __init__(self, notebook, select=None, redraw: bool = True, recompute: bool = False):
        self.notebook = notebook
        self.select = select        # the cell to make current, or None: the current one stays
        self.redraw = redraw        # False: the cell widgets show the change already
        self.recompute = recompute  # the pipeline's steps changed: the 3D view recomputes
        self.cancelled = False

    def cancel(self):
        """Nothing changed after all: no redraw, undo entry or signal."""
        self.cancelled = True


class NotebookSession(QtCore.QObject):
    """The notebook of one tab and what goes with it; :class:`~ewald.gui.notebook_panel.NotebookView`
    draws it."""

    cellsChanged = QtCore.Signal(object)      # the cells changed: widgets follow (the cell to select, or None)
    changed = QtCore.Signal()                 # the pipeline's steps changed: recompute
    pipelineReplaced = QtCore.Signal(object)  # the cells bound 'pipe' to a new pipeline
    titleChanged = QtCore.Signal()            # unsaved mark, running icon

    def __init__(self, notebook: Notebook, parent=None):
        super().__init__(parent)
        self.notebook = notebook
        self.history = History(notebook)  # Edit › Undo/Redo, one entry per edit()
        self.run_state = RunState()       # which cells of this run wait and which one runs now
        notebook.run_state = self.run_state   # the AI's list_cells reads it too
        self._open: Edit | None = None   # the edit whose block runs now

    @contextlib.contextmanager
    def edit(self, label: str, *, merge=None, select=None, redraw: bool = True, recompute: bool = False,
             before=_UNSET):
        """Change the notebook inside the ``with`` block; when it ends: ``cellsChanged(select)`` (unless
        ``redraw`` is False: the cell widgets already show the change), one undo entry ``label``
        (edits with the same ``merge`` key in a row become one), ``pipelineReplaced`` when the cells
        bound ``pipe`` to another pipeline than ``before`` (default: the one at the start of the
        block) or else ``changed`` when ``recompute``, and ``titleChanged``.

        The block gets an :class:`Edit` whose ``select``, ``redraw`` and ``recompute`` it may still
        change, and whose :meth:`Edit.cancel` sends nothing (the edit did not happen). An edit
        inside another one hands what it would send to the outer one. Nothing is sent when the block raises."""
        e = Edit(self.notebook, select, redraw, recompute)
        outer = self._open
        if before is _UNSET:
            before = self.notebook.pipeline
        self._open = e
        try:
            yield e
        finally:
            self._open = outer
        if e.cancelled:
            return
        if outer is not None:   # the outer edit sends it all when it ends
            outer.redraw |= e.redraw
            outer.recompute |= e.recompute
            outer.select = e.select if e.select is not None else outer.select
            return
        if e.redraw:
            self.cellsChanged.emit(e.select)
        self.history.commit(label, merge=merge)
        self.pipeline_signal(before, e.recompute)
        self.titleChanged.emit()

    def pipeline_signal(self, before, recompute: bool = True):
        """``pipelineReplaced`` when the notebook's pipeline is no longer ``before``, else ``changed``
        when ``recompute`` (after an edit, undo or run)."""
        nb = self.notebook
        if nb.pipeline is not before and nb.pipeline is not None:
            self.pipelineReplaced.emit(nb.pipeline)
        elif recompute:
            self.changed.emit()
