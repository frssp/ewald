"""The cell widgets of one notebook tab, in the notebook's order (:class:`CellList`).

It keeps the widget of a cell that did not change when cells are added, removed, moved or
replaced (building every widget again took most of a second with a few plots), lets cells
past the first screens of a long notebook stand in (:class:`~ewald.gui.cell_widget.PendingCell`)
until they scroll into view or are asked for, and marks the current and selected cells. What
a widget shows besides its cell (the current frame's results, the run's marks) comes from one
``present(widget)`` callback of the notebook view, used for every widget built after the rest
were drawn, so a stand-in built during a run looks like its neighbours.
"""

from __future__ import annotations

from PySide6 import QtCore

from ..notebook_run import RUNNING
from .cell_widget import PendingCell, estimated_height


def _pending(w) -> bool:
    return getattr(w, "pending", False)


class CellList(QtCore.QObject):
    """``widgets`` (a :class:`~ewald.gui.cell_widget.CellWidget` or a stand-in per cell) in
    ``layout``, followed by ``tail`` (the add bar) and a stretch. ``make(cell)`` builds a
    connected widget; ``present(widget)`` gives a widget built late the notebook's state."""

    built = QtCore.Signal(object)   # a cell widget was built (not a stand-in): its plots are new

    #: a reconcile that makes more widgets than this builds those past :attr:`EAGER_PIXELS` (of
    #: estimated height) only when they scroll into view or are asked for
    LAZY_CELLS = 30
    EAGER_PIXELS = 1600

    def __init__(self, layout, make, present, tail=(), parent=None):
        super().__init__(parent)
        self.layout = layout
        self.make = make
        self.present = present
        self.tail = list(tail)
        self.widgets: list = []
        self._index: dict = {}       # id(cell) -> position in widgets
        self._marked: list = []      # widgets shown as current or selected now

    # ------------------------------------------------------------ order
    def reconcile(self, cells, keep=None, fresh: bool = False):
        """Make the widgets match ``cells``: a widget that still shows its cell
        (:meth:`CellWidget.fits`) is kept and only refolded, the others are built (``fresh``:
        all of them). When many are new, those below :attr:`EAGER_PIXELS` stand in, except
        ``keep`` (the current cell). Kept widgets keep their marks; new ones start unmarked."""
        old = {} if fresh else {id(w.cell): w for w in self.widgets}
        kept = set()
        widgets = []
        for cell in cells:
            w = old.get(id(cell))
            if w is not None and id(w) not in kept and w.fits(cell):
                kept.add(id(w))
                if _pending(w) or w.content.isHidden() != bool(cell.collapsed):
                    w.set_collapsed(cell.collapsed)
            else:
                w = None
            widgets.append(w)
        for w in self.widgets:
            if id(w) not in kept:
                w.setParent(None)
                w.deleteLater()
        self._marked = [w for w in self._marked if id(w) in kept]
        while self.layout.count():   # the stretch and every widget, kept ones to go back in order
            self.layout.takeAt(0)
        lazy = sum(w is None for w in widgets) > self.LAZY_CELLS
        self.widgets = []
        y = 0
        for cell, w in zip(cells, widgets):
            new = w is None
            if new:
                w = PendingCell(cell) if lazy and y > self.EAGER_PIXELS and cell is not keep else self.make(cell)
            y += estimated_height(cell)
            self.widgets.append(w)
            self.layout.addWidget(w)
            if new and not _pending(w):
                self.built.emit(w)
        for w in self.tail:
            self.layout.addWidget(w)
        # the spare height goes below the cells, not into them: a cell's gutter stretch makes it
        # count as vertically expanding, so a plain addStretch() would share the space with it
        self.layout.addStretch(1)
        self._index = {id(w.cell): i for i, w in enumerate(self.widgets)}

    @property
    def has_pending(self) -> bool:
        return any(_pending(w) for w in self.widgets)

    def widget_for(self, cell, build: bool = True):
        """The widget of ``cell`` (None when it is not in the list). A stand-in is built now,
        unless ``build`` is False (a question about where the cell is)."""
        i = self._index.get(id(cell)) if cell is not None else None
        if i is None or i >= len(self.widgets) or self.widgets[i].cell is not cell:
            return None
        w = self.widgets[i]
        return self.build_at(i) if build and _pending(w) else w

    def build_at(self, i: int):
        """Replace the stand-in at ``widgets[i]`` by the cell's widget, presented like the rest."""
        stand_in = self.widgets[i]
        w = self.make(stand_in.cell)
        self.layout.replaceWidget(stand_in, w)
        stand_in.setParent(None)
        stand_in.deleteLater()
        self.widgets[i] = w
        self.present(w)
        if w.property("current") or w.property("selected"):
            self._marked.append(w)
        self.built.emit(w)
        return w

    def build_visible(self, top: int, height: int) -> int:
        """Build the stand-ins within a screen of the part ``top .. top + height`` (page pixels)
        on screen; returns by how much the cells built above ``top`` grew, so the caller can
        scroll by as much and what you look at stays put."""
        if not self.has_pending:
            return 0
        self.layout.activate()
        lo, hi = top - height // 2, top + 2 * height
        built = []
        for i, w in enumerate(self.widgets):
            if not _pending(w):
                continue
            g = w.geometry()
            if g.bottom() >= lo and g.top() <= hi:
                built.append((self.build_at(i), g.height(), g.bottom() < top))
        if not built:
            return 0
        self.layout.activate()
        return sum(w.height() - old for w, old, above in built if above)

    # ------------------------------------------------------------ marks
    def mark_selection(self, current, selected):
        """Show ``current`` as the current cell and, when more than one, ``selected`` as the
        selection; only widgets whose marks change are touched (a long notebook repainted every
        cell on each arrow key)."""
        multi = len(selected) > 1
        want = {}
        for cell in (selected if multi else ()):
            w = self.widget_for(cell, build=False)
            if w is not None and not _pending(w):
                want[id(w)] = [w, False, True]
        w = self.widget_for(current, build=False)
        if w is not None and not _pending(w):
            want.setdefault(id(w), [w, False, False])[1] = True
        for w in self._marked:
            if id(w) not in want:
                w.set_current(False)
                w.set_selected(False)
        for w, cur, sel in want.values():
            if bool(w.property("current")) != cur:
                w.set_current(cur)
            w.set_selected(sel)
        self._marked = [v[0] for v in want.values()]

    def mark_run(self, run_state, widgets=None):
        """Show what ``run_state`` (:class:`~ewald.notebook_run.RunState`) says of the cells of
        ``widgets`` (default: the run's cells that are built): running or waiting (``*``, like
        Jupyter). A stand-in is marked when it is built."""
        if widgets is None:
            widgets = [self.widget_for(c, build=False) for c in [*run_state.queued, run_state.now] if c is not None]
        for w in widgets:
            if w is None or _pending(w):
                continue
            phase = run_state.phase(w.cell)
            if phase is not None:
                w.set_running(phase, run_state.started if phase == RUNNING else None)
