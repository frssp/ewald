"""GUI tests: work kept off the GUI thread: workers, background compute, waits and shutdown. Shared fixtures are in ``tests/gui/conftest.py``."""
import os

import numpy as np
import pytest

pytest.importorskip("PySide6")
# the main-window test needs a real X server (OpenGL widgets); everything else runs offscreen
os.environ.setdefault("QT_QPA_PLATFORM", "xcb" if os.environ.get("DISPLAY") else "offscreen")
from PySide6 import QtCore, QtWidgets  # noqa: E402

from ewald import Pipeline, StaticSource  # noqa: E402
from ewald import modifiers as mods  # noqa: E402


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_freeze_watch_starts_with_the_window_and_help_opens_its_log(app, pipe, monkeypatch, tmp_path):
    import faulthandler

    from ewald import settings
    from ewald.gui import app as appmod
    from ewald.gui import file_dialogs

    s = settings.Settings()
    w = appmod.MainWindow(pipe, settings=s)
    assert w.open_freeze_log() is None and "No freezes" in w.statusBar().currentMessage()
    watch = appmod.start_freeze_watch(w)
    try:
        assert watch.running and watch.path.exists()
        opened = []
        monkeypatch.setattr(file_dialogs, "open_in_editor", lambda p: opened.append(p) or True)
        assert w.open_freeze_log() == watch.path and opened == [watch.path]
        watch.froze.emit(12.0, str(watch.path))
        assert "did not respond for 12 s" in w.statusBar().currentMessage()
    finally:
        watch.stop()
        faulthandler.cancel_dump_traceback_later()
    s["general.freeze_report"] = 0
    assert not appmod.start_freeze_watch(w).running
    w.close()

def test_one_run_at_a_time_and_its_stops(app, cu_path, tmp_path, monkeypatch):
    """While cells run, another run does not start and says so: Shift+Enter returns False, the
    AI's run_cell gets an error (it used to get the cell's old state as this run's result); the
    chat's Stop interrupts the cell its run_cell waits for; closing the tab interrupts its cells."""
    import time

    import ewald.gui.notebook_panel as npn
    from ewald import settings
    from ewald.gui.app import MainWindow
    from ewald.notebook import Notebook

    nb = Notebook.from_py(f"# %%\nfrom ewald import load\npipe = load({str(cu_path)!r})\n\n"
                          "# %%\nimport time\nwhile True:\n    time.sleep(0.01)\n\n"
                          "# %%\nafter = 1\n")
    nb.save(tmp_path / "long.ipynb")
    s = settings.Settings()
    s["python.run_notebooks"] = "never"
    s["llm.run_cells"] = True
    w = MainWindow(settings=s)
    monkeypatch.setattr(npn, "CONFIRM_UNSAVED", False)

    def settle(view, seconds=30):
        end = time.monotonic() + seconds
        while view.runner.worker is not None and time.monotonic() < end:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()

    try:
        view = w.open_notebook(str(tmp_path / "long.ipynb"))
        view.trust(ask=False)
        monkeypatch.setattr("ewald.gui.notebook_runner.CELL_BUDGET", 0.1)
        loop, after = view.notebook.cells[1], view.notebook.cells[2]
        assert view.run_all() and view.running
        assert view.run(after) is False and "running" in view.toolbar.status.text()
        bridge = w.ask_panel.notebook_access(view.notebook)
        with pytest.raises(RuntimeError, match="running already"):
            bridge.run(view.notebook, after)
        bridge._waiting = (view, view.runner.worker)                  # as while its run_cell waits for the loop
        bridge.stop()                             # the chat's Stop
        assert view.wait(30)
        assert loop.state == "error" and "after" not in view.notebook.namespace
        with pytest.raises(RuntimeError, match="stopped"):
            bridge.run(view.notebook, after)      # no more cells for the stopped answer
        bridge.begin()                            # the next question may run cells again
        assert bridge.run(view.notebook, after) and view.notebook.namespace["after"] == 1

        assert view.run(loop) and view.running
        w.panel.close_tab(w.panel.tabs.indexOf(view))   # Ctrl+W while the loop runs
        settle(view)
        assert view.runner.worker is None and loop.state == "error"   # interrupted, not left running
        with pytest.raises(RuntimeError, match="closed"):
            bridge.run(view.notebook, after)
    finally:
        w.close()

def test_background_compute_keeps_the_window_responsive_and_cancels(app, cu_fcc, monkeypatch):
    import threading
    import time

    from ewald.gui import compute
    from ewald.gui.app import MainWindow

    gate, runs = threading.Event(), []

    class Slow(mods.Modifier):
        def __init__(self, scale=1.0):
            super().__init__()
            self.scale = scale

        def modify(self, data, ctx):
            runs.append((ctx.frame, self.scale))
            while not gate.is_set():  # a long analysis that checks for cancellation
                ctx.check_cancel()
                time.sleep(0.005)
            out = data.copy()
            out.attributes["Scale"] = self.scale
            return out

    gate.set()
    slow = Slow()
    w = MainWindow(Pipeline(StaticSource([cu_fcc] * 3), [slow]))
    assert w.data.attributes["Scale"] == 1.0  # opening a file still shows frame 0 right away
    monkeypatch.setattr(compute, "BUDGET", 0.01)
    gate.clear()
    runs.clear()
    w.timeline._set(1)
    assert w.data.attributes["Scale"] == 1.0  # still the previous result
    assert w.frame == 1 and w.runner.busy and "Computing frame 1" in w.status.text()
    slow.scale = 2.0
    w.recompute()  # a parameter change while frame 1 is still running cancels it
    gate.set()
    assert w.runner.wait(5)
    app.processEvents()
    assert not w.runner.busy and w.data.attributes["Scale"] == 2.0
    assert runs[0] == (1, 1.0) and runs[-1] == (1, 2.0)
    assert "frame 1/2" in w.status.text()
    w.settings["performance.background_compute"] = False
    gate.clear()
    threading.Timer(0.1, gate.set).start()
    w.timeline._set(2)  # synchronous when turned off
    assert w.data.attributes["Scale"] == 2.0 and w.frame == 2 and not w.runner.busy
    w.close()

def test_compute_runner_prepares_on_the_worker_and_reads_ahead(app):
    import threading
    import time

    from ewald.data import Cell, DataCollection
    from ewald.gui.compute import ComputeRunner

    data = DataCollection(np.random.default_rng(0).random((20, 3)) * 5, ["Cu"] * 20, Cell(np.eye(3) * 5))
    pipe = Pipeline(StaticSource([data] * 4))
    runner = ComputeRunner()
    where = []
    job = runner.request(pipe, 1, budget=None, prepare=lambda d: where.append(threading.current_thread().name),
                         prefetch=2)
    assert job.data is not None and where and where[0].startswith("ewald-compute")
    assert runner.wait(5)
    assert 2 in pipe._cache and len(where) == 2  # the read-ahead frame was computed and prepared too
    # a newer request for another frame cancels a read-ahead that is still running
    gate = threading.Event()
    slow = Pipeline(StaticSource([data] * 4), [_Gate(gate)])
    runner.request(slow, 0, budget=None, prefetch=3)
    deadline = time.time() + 5
    while runner._ahead is None and time.time() < deadline:
        time.sleep(0.005)
    ahead = runner._ahead
    runner.request(slow, 1, budget=0)
    assert ahead is not None and ahead.cancel.is_set()
    gate.set()
    assert runner.wait(5)
    # cancelling a job that runs past the budget ends the busy state (it used to stay on, so the
    # next slow frame showed no "Computing" note: clear_pipeline and phonon modes cancel)
    gate.clear()
    states = []
    runner.busyChanged.connect(states.append)
    assert runner.request(slow, 2, budget=0) is None and runner.busy
    runner.cancel()
    assert not runner.busy and states == [True, False]
    gate.set()
    assert runner.wait(5)
    runner.shutdown()

class _Gate(mods.Modifier):
    """Waits (cancellable) on frames above 0 until ``gate`` is set."""

    def __init__(self, gate=None):
        super().__init__()
        self.gate = gate

    def modify(self, data, ctx):
        import time

        while ctx.frame > 0 and not self.gate.is_set():
            ctx.check_cancel()
            time.sleep(0.005)

_OUTLIVE_SCRIPT = r"""
import threading, time
from PySide6 import QtCore, QtWidgets
app = QtWidgets.QApplication([])
from ewald import plugin_catalog as pc
from ewald.gui import live_reload, plugins_panel, workers

def flush():
    for _ in range(3):
        app.processEvents()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)

# the Plugins panel goes while its catalog loader still reads the indexes
gate = threading.Event()
real = pc.catalog
pc.catalog = lambda urls, *a, **k: (gate.wait(5), real(urls))[1]
panel = plugins_panel.PluginsPanel()
panel.close(); panel.deleteLater(); flush()
gate.set(); panel = None

# a live reload goes while its probe still asks the source for frames
class Slow:
    def refresh(self):
        gate2.wait(5)
        return 0
class Pipe:
    source, num_frames = Slow(), 1
    def refresh_source(self, source=None): return self.source.refresh()
gate2 = threading.Event()
got = []
gone, kept = live_reload.LiveReload(), live_reload.LiveReload()
gone.set_pipeline(Pipe()); kept.set_pipeline(Pipe())
kept.grew.connect(lambda first, n: got.append(n))
gone.poll(); kept.poll()
gone.deleteLater(); flush()
gate2.set()
end = time.monotonic() + 10
while (workers.running() or not got) and time.monotonic() < end:
    QtCore.QThreadPool.globalInstance().waitForDone(50)
    flush()
assert got == [1], got               # the survivor still hears back, the deleted one is skipped
assert workers.running() == 0        # the finished loader was released
print("ok")
"""

def test_worker_threads_outlive_the_widgets_that_started_them(tmp_path):
    """Closing a panel while its background thread runs must not abort the process (a running
    QThread destroyed with its parent) or write into the freed object (a pool thread emitting on a
    deleted LiveReload): both crashed the GUI suite at random (issue #145)."""
    import subprocess
    import sys

    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", EWALD_CONFIG_DIR=str(tmp_path), EWALD_PLUGIN_INDEX="")
    r = subprocess.run([sys.executable, "-c", _OUTLIVE_SCRIPT], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stdout + r.stderr

def test_wait_for_runs_off_the_gui_thread_with_cancel(app, pipe, tmp_path):
    import threading

    from ewald.gui import busy
    from ewald.gui.app import MainWindow

    said = []
    assert busy.wait_for(lambda: threading.current_thread() is threading.main_thread(), "Quick…", say=said.append) is False
    assert said == ["Quick…"]
    with pytest.raises(ZeroDivisionError):
        busy.wait_for(lambda: 1 / 0, "Failing…")
    release = threading.Event()
    seen = []

    def press_cancel():
        dialog = QtWidgets.QApplication.activeModalWidget() or next(
            w for w in QtWidgets.QApplication.topLevelWidgets() if w.objectName() == "waitDialog" and w.isVisible())
        seen.append(dialog.labelText())
        dialog.findChild(QtWidgets.QPushButton).click()

    QtCore.QTimer.singleShot(300, press_cancel)
    with pytest.raises(busy.Cancelled):          # a slow call gets a dialog with Cancel; Cancel returns at once
        busy.wait_for(lambda: release.wait(10), "Connecting to slow…", delay_ms=50)
    assert seen == ["Connecting to slow…"]
    release.set()                                # the abandoned call finishes in the background
    busy.finish_orphans(5000)
    assert not busy._orphans

    w = MainWindow()                             # File › Open goes through it
    path = tmp_path / "x.xyz"
    path.write_text("1\n\nH 0 0 0\n")
    assert w.open_file(str(path)).num_frames == 1
    w.close()

def test_wait_all_holds_the_exit_until_detached_threads_end(app):
    # ewald-gui waits for them after the event loop: exiting under a running thread crashed on Windows
    import threading

    from PySide6 import QtCore

    from ewald.gui import workers

    release = threading.Event()

    class Slow(QtCore.QThread):
        def run(self):
            release.wait(5)

    t = workers.detach(Slow())
    t.start()
    assert not workers.wait_all(50)            # still running: times out
    release.set()
    assert workers.wait_all(5000) and t.isFinished()
    app.processEvents()

def test_gui_thread_ssh_connects_warn_and_remote_files_get_no_auto_check(app, monkeypatch, tmp_path):
    # freezes.log 2026-11-05: opening a sim-agent job (a file on an SSH host) ran the new
    # notebook's check_run cell on the GUI thread, which connected to a host out of reach: 64 s
    import threading
    import warnings

    from ewald.gui import notebook_panel
    from ewald.gui.app import MainWindow
    from ewald.io import remote

    w = MainWindow()
    assert remote.gui_thread is threading.current_thread()
    made = []
    monkeypatch.setattr(remote, "_require_paramiko", lambda: None)
    monkeypatch.setattr(remote, "Connection", lambda *a: made.append(a) or type("C", (), {"is_active": lambda s: True})())
    monkeypatch.setattr(remote, "_connections", {})
    with pytest.raises(remote.GuiThreadWarning):   # the test suite turns it into an error
        remote.connect("hpc")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = threading.Thread(target=remote.connect, args=("hpc2",))
        t.start()
        t.join(5)
    assert ("hpc2", None, None) in made          # a worker may connect
    from types import SimpleNamespace

    far = SimpleNamespace(source=SimpleNamespace(path="hpc:/scratch/run/dump.lammpstrj"))
    near = SimpleNamespace(source=SimpleNamespace(path=str(tmp_path / "dump.lammpstrj")))
    assert not notebook_panel._may_check_here(far) and notebook_panel._may_check_here(near)
    w.close()

def test_open_file_reads_the_run_files_on_a_worker(app, tmp_path, monkeypatch):
    import threading

    from ewald import runinfo
    from ewald.gui.app import MainWindow

    path = tmp_path / "POSCAR"
    path.write_text("Cu\n1.0\n3.6 0 0\n0 3.6 0\n0 0 3.6\nCu\n1\nDirect\n0 0 0\n", encoding="utf-8", newline="\n")
    where = []
    real = runinfo.run_info
    monkeypatch.setattr(runinfo, "run_info", lambda *a, **k: (where.append(threading.current_thread()), real(*a, **k))[1])
    w = MainWindow()
    pipe = w.open_file(str(path))
    assert pipe is not None and pipe._run_info is not None
    assert where and where[0] is not threading.current_thread()
    w.close()

def test_numba_compiles_in_a_child_python_after_an_update(monkeypatch):
    import sys

    from ewald.gui import compute

    started = []

    class Child:
        def __init__(self, args, **kw):
            started.append(args)
            self.waited = False

        def wait(self, timeout=None):
            self.waited = True

    monkeypatch.setattr(compute, "_child", None)
    child = compute.start_child_compile(popen=Child)
    assert started == [[sys.executable, "-c", compute.WARM_UP_CODE]]
    assert compute.start_child_compile(popen=Child) is child and len(started) == 1   # once
    compute.wait_child_compile()
    assert child.waited
    monkeypatch.setattr(compute, "_child", None)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert compute.start_child_compile(popen=Child) is None   # a frozen app has no Python to start
    compute.wait_child_compile()
