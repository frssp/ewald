"""Running a notebook tab's cells off the GUI thread (:class:`NotebookRunner`).

One run at a time per notebook: in-process cells execute on a worker thread (Interrupt raises
into it), kernel cells only wait there for the kernel's answers. A run that ends within
:data:`CELL_BUDGET` finishes before :meth:`NotebookRunner.execute` returns, so a quick cell
does not flash the running marks; a longer one goes on in the background while the window
keeps responding. The runner keeps the tab's :class:`~ewald.notebook_run.RunState` current
from the notebook's ``on_cell`` callback and says what happened through signals; drawing the
marks, the chip and the results is the notebook view's part.
"""

from __future__ import annotations

import time

from PySide6 import QtCore, QtWidgets

from . import workers

# Seconds the window waits for cells to finish before it goes on and lets them run in the
# background (Interrupt stops them); None waits for every run (tests that read results right away).
CELL_BUDGET: float | None = 0.1


class _CellWorker(QtCore.QThread):
    """Runs cells off the GUI thread: in-process cells execute here (Interrupt raises into this
    thread), kernel cells only wait here for the kernel's answers."""

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn

    def run(self):
        try:
            self.fn()
        except Exception:  # noqa: BLE001 - kernel errors land in the cell's outputs
            import traceback

            traceback.print_exc()


def run_time(seconds: float) -> str:
    """How long a cell has run, for the toolbar chip: ``3.2 s``, ``42 s``, ``2:05``, ``1:02:05``."""
    s = max(0.0, seconds)
    if s < 10:
        return f"{s:.1f} s"
    if s < 60:
        return f"{int(s)} s"
    m, sec = divmod(int(s), 60)
    return f"{m}:{sec:02d}" if m < 60 else f"{m // 60}:{m % 60:02d}:{sec:02d}"


def _cells_draw_off_screen():
    """pyplot in cells draws with Agg: the cells run on a worker thread, where a Qt figure window
    must not be created (plt.show() only marks figures for the cell's output anyway). The app's own
    plots use matplotlib's Qt canvas directly, not pyplot, so they are unaffected."""
    import matplotlib

    matplotlib.use("Agg", force=True)


class NotebookRunner(QtCore.QObject):
    """Runs the cells of ``notebook`` and keeps ``run_state`` current. Signals, all on the GUI
    thread: ``begun`` (the run's cells are marked in ``run_state``), ``runningChanged(True)``
    when a run goes on past :data:`CELL_BUDGET` and ``(False)`` when any run ends, then
    ``ended(before)`` (the pipeline before the run); ``cellStarted``/``cellEnded`` while a run
    goes on in the background, ``output(cell)`` when a running cell's outputs change and
    ``tick`` every 80 ms while it runs (for the elapsed time)."""

    begun = QtCore.Signal()
    runningChanged = QtCore.Signal(bool)
    ended = QtCore.Signal(object)
    cellStarted = QtCore.Signal(object)
    cellEnded = QtCore.Signal(object)
    output = QtCore.Signal(object)
    tick = QtCore.Signal()
    _cellRun = QtCore.Signal(object, bool)    # from the cell's thread: queued to the GUI thread

    def __init__(self, notebook, run_state, parent=None):
        super().__init__(parent)
        self.notebook = notebook
        self.run_state = run_state
        self.worker = None       # the run's thread while cells run
        # what a running cell prints or shows appears while it runs (progress bars, downloads)
        notebook.on_output = self.output.emit
        self._cellRun.connect(self.cell_run, QtCore.Qt.QueuedConnection)
        notebook.on_cell = self._cellRun.emit
        self._timer = QtCore.QTimer(self, interval=80)
        self._timer.timeout.connect(self.tick.emit)

    @property
    def running(self) -> bool:
        """Cells are running (on a worker thread or in the kernel; the GUI stays usable meanwhile)."""
        return self.worker is not None

    def execute(self, fn, before, then=None, marked=()) -> bool:
        """Run ``fn`` (cells; ``marked`` are the ones it runs) on a worker thread; ``then`` is
        called after ``ended``. False when cells are running already: one run at a time, and the
        caller says so (the AI's run_cell gets an error instead of the cell's old result)."""
        if self.running:
            return False
        if self.notebook.kernel is None:
            # pyvista imports IPython's completer while IPython is being imported: the cells'
            # shell must not import IPython while the 3D view's modules are still coming in
            from .viewport import wait_view_modules

            wait_view_modules()
            _cells_draw_off_screen()
        worker = self.worker = workers.detach(_CellWorker(fn))  # survives closing the tab
        self.run_state.begin(marked)
        self.begun.emit()
        done = []

        def finished():
            if done:   # already handled synchronously, or the queued signal after that
                return
            done.append(True)
            self.worker = None
            if not workers.alive(self):   # the tab was closed while its cells ran
                return
            self._timer.stop()
            self.run_state.end()
            self.runningChanged.emit(False)
            self.ended.emit(before)
            if then:
                then()

        worker.finished.connect(finished)
        worker.start()
        if CELL_BUDGET is None:
            worker.wait()
        else:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            try:
                worker.wait(int(CELL_BUDGET * 1000))
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
        if worker.isFinished():
            finished()
        else:
            self._timer.start()
            self.runningChanged.emit(True)
        return True

    def cell_run(self, cell, running: bool):
        """A cell of this run started or ended (:attr:`ewald.notebook.Notebook.on_cell`)."""
        if not self.running:   # a run that ended within CELL_BUDGET: its results are drawn already
            return
        if running:
            self.run_state.cell_started(cell)
            self.cellStarted.emit(cell)
        else:
            self.run_state.cell_ended(cell)
            self.cellEnded.emit(cell)

    def interrupt(self):
        """Stop the running cell, like Jupyter's ■ (:meth:`ewald.notebook.Notebook.interrupt`)."""
        if self.running:
            self.notebook.interrupt()

    def wait(self, timeout: float = 120.0) -> bool:
        """Process events until the run finishes (scripts and tests); False on timeout."""
        end = time.monotonic() + timeout
        while self.running and time.monotonic() < end:
            QtWidgets.QApplication.processEvents(QtCore.QEventLoop.AllEvents, 50)
            if self.worker is not None:
                self.worker.wait(20)
        QtWidgets.QApplication.processEvents()
        return not self.running
