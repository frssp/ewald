"""Which cells of a notebook run are waiting and which one runs now (Qt-free).

A run (Run all, Shift+Enter on a selection, an AI's run_cell) is a list of cells run one after
the other. :class:`RunState` is the one place that knows where it is: the GUI marks cells,
fills the toolbar chip and builds stand-in cells from it, and the notebook's ``on_cell``
callback moves it on. It is changed on one thread only (the GUI's, through a queued signal),
so it needs no lock.
"""

from __future__ import annotations

import time

#: what :meth:`RunState.phase` says about a cell
RUNNING, QUEUED = "running", "queued"


def stopped_at(cells):
    """Where a run of ``cells`` (in order) stopped at an error: ``(failed cell, the cells after
    it that did not run)``, or None when it ran to its end or nothing was left to run."""
    code = [c for c in cells if getattr(c, "kind", "code") != "markdown"]
    for k, cell in enumerate(code):
        if getattr(cell, "state", None) == "error":
            count = getattr(cell, "count", None) or 0
            left = code[k + 1:]
            if left and all((getattr(c, "count", None) or 0) < count or getattr(c, "state", None) in ("new", "stale")
                            for c in left):
                return cell, left
            return None
    return None


class RunState:
    """The cells of the current run: ``queued`` (still waiting, in order), ``now`` (the cell
    running now, or None between two cells) and ``started`` (``time.monotonic()`` when ``now``
    started). ``active`` is True from :meth:`begin` to :meth:`end`."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.active = False
        self.queued: list = []
        self.now = None
        self.started: float | None = None
        self.cells: list = []
        self.stopped = None   # (failed cell, cells left) when the last run stopped at an error

    def begin(self, cells=()):
        """A run of ``cells`` starts: all of them wait (text cells never run, so never wait)."""
        self.active = True
        self.cells = list(cells)
        self.stopped = None
        self.queued = [c for c in cells if getattr(c, "kind", "code") != "markdown"]
        self.now, self.started = None, None

    def cell_started(self, cell):
        """``cell`` runs now (the notebook's ``on_cell(cell, True)``); it stops waiting."""
        self.queued = [c for c in self.queued if c is not cell]
        self.now, self.started = cell, self.clock()

    def cell_ended(self, cell):
        """``cell`` finished (``on_cell(cell, False)``)."""
        if self.now is cell:
            self.now, self.started = None, None

    def end(self):
        """The run is over: nothing waits or runs; ``stopped`` says whether an error ended it
        with cells left."""
        self.active = False
        self.stopped = stopped_at(self.cells) if len(self.cells) > 1 else None
        self.queued, self.now, self.started = [], None, None

    def phase(self, cell) -> str | None:
        """``"running"``, ``"queued"`` or None (not part of the run, or done)."""
        if cell is None:
            return None
        if cell is self.now:
            return RUNNING
        if any(c is cell for c in self.queued):
            return QUEUED
        return None

    @property
    def waiting(self) -> int:
        """How many cells still wait."""
        return len(self.queued)

    def elapsed(self) -> float:
        """Seconds the cell running now has run (0 between cells)."""
        return 0.0 if self.started is None else max(0.0, self.clock() - self.started)
