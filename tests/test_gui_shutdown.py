"""The window never freezes waiting for a pipeline a cell computes, and closing it stops running
cells, AI answers and cancelled background calls instead of hanging or crashing at exit."""
import os
import threading
import time

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "xcb" if os.environ.get("DISPLAY") else "offscreen")
from PySide6 import QtCore, QtWidgets  # noqa: E402

from ewald import Pipeline, StaticSource  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from ewald.gui import compute, notebook_panel, notebook_runner

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    old = notebook_panel.CONFIRM_UNSAVED, compute.BUDGET, notebook_runner.CELL_BUDGET
    notebook_panel.CONFIRM_UNSAVED, compute.BUDGET, notebook_runner.CELL_BUDGET = False, None, None
    yield app
    notebook_panel.CONFIRM_UNSAVED, compute.BUDGET, notebook_runner.CELL_BUDGET = old
    for w in app.topLevelWidgets():
        w.close()
        w.deleteLater()
    app.processEvents()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


@pytest.fixture
def cu_path(tmp_path):
    from ase.build import bulk
    from ase.io import write

    path = tmp_path / "cu.extxyz"
    write(path, bulk("Cu", "fcc", a=3.615, cubic=True).repeat((3, 3, 3)))
    return str(path)


def _hold(lock, seconds, ready):
    with lock:
        ready.set()
        time.sleep(seconds)


def test_pipeline_free_gives_up_on_a_held_pipeline(cu_fcc):
    from ewald.gui.compute import pipeline_free

    pipe = Pipeline(StaticSource([cu_fcc]))
    with pipeline_free(pipe) as free:
        assert free
    ready = threading.Event()
    t = threading.Thread(target=_hold, args=(pipe._compute_lock, 2.0, ready))
    t.start()
    ready.wait()
    t0 = time.monotonic()
    with pipeline_free(pipe, timeout=0.1) as free:
        assert not free
    assert time.monotonic() - t0 < 1.0
    t.join()


def test_recompute_wait_does_not_freeze_while_a_cell_holds_the_pipeline(app, cu_fcc):
    from ewald.gui.app import MainWindow

    pipe = Pipeline(StaticSource([cu_fcc, cu_fcc]))
    w = MainWindow(pipe)
    try:
        ready = threading.Event()
        t = threading.Thread(target=_hold, args=(pipe._compute_lock, 4.0, ready))
        t.start()
        ready.wait()
        t0 = time.monotonic()
        w.recompute(wait=True)          # e.g. View › Redraw from scratch while a cell runs
        assert time.monotonic() - t0 < 2.5
        t.join()
        w.runner.wait(10)
    finally:
        w.close()


def test_closing_the_window_interrupts_running_cells(app, cu_path, tmp_path, monkeypatch):
    import ewald.gui.notebook_panel as npn
    from ewald import settings
    from ewald.gui.app import MainWindow
    from ewald.notebook import Notebook

    nb = Notebook.from_py(f"# %%\nfrom ewald import load\npipe = load({str(cu_path)!r})\n\n"
                          "# %%\nimport time\nwhile True:\n    time.sleep(0.01)\n")
    nb.save(tmp_path / "long.ipynb")
    s = settings.Settings()
    s["python.run_notebooks"] = "never"
    w = MainWindow(settings=s)
    view = w.open_notebook(str(tmp_path / "long.ipynb"))
    monkeypatch.setattr("ewald.gui.notebook_runner.CELL_BUDGET", 0.1)
    view.run_all()
    assert view.running
    t0 = time.monotonic()
    w.close()
    assert time.monotonic() - t0 < 10
    assert not view.running and view.notebook.cells[-1].state == "error"


def test_gui_calls_refuse_once_the_window_closes(app):
    from ewald.gui import workers
    from ewald.gui.window_links import _GuiCall
    from ewald.llm.notebook_tools import NotRun

    call = _GuiCall()
    out = {}

    def worker():
        try:
            out["value"] = call(lambda: 1)
        except NotRun as exc:
            out["error"] = exc

    workers.set_closing()
    try:
        t = threading.Thread(target=worker)
        t.start()
        t.join(5)
        assert not t.is_alive() and "error" in out    # no BlockingQueuedConnection into a dead loop
    finally:
        workers.set_closing(False)


def test_wait_all_answers_workers_that_call_the_gui_thread(app):
    """A worker blocked in a call to the GUI thread while the window closes gets its answer:
    wait_all processes events instead of waiting for a thread that waits for it."""
    from ewald.gui import workers
    from ewald.gui.window_links import _GuiCall

    call = _GuiCall()
    out = []

    class T(QtCore.QThread):
        def run(self):
            time.sleep(0.2)
            out.append(call(lambda: 42))

    t = workers.detach(T())
    t.start()
    assert workers.wait_all(5000)
    assert out == [42]


def test_finish_orphans_keeps_calls_that_still_run(app):
    from ewald.gui import busy, workers

    call = busy._Call(lambda: time.sleep(1.0))
    call.start()
    busy._orphans.add(call)
    workers.hold(call)
    assert busy.finish_orphans(10) is False
    assert call in busy._orphans and call in workers._RUNNING    # not destroyed while it runs
    assert workers.wait_all(5000)
    assert busy.finish_orphans(10) is True
