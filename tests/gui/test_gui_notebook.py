"""GUI tests: the notebook tabs, cells, running, outputs, undo and the console. Shared fixtures are in ``tests/gui/conftest.py``."""
import os

import numpy as np
import pytest

pytest.importorskip("PySide6")
# the main-window test needs a real X server (OpenGL widgets); everything else runs offscreen
os.environ.setdefault("QT_QPA_PLATFORM", "xcb" if os.environ.get("DISPLAY") else "offscreen")
from gui_helpers import _dispose  # noqa: E402
from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

from ewald import Pipeline, StaticSource  # noqa: E402
from ewald import modifiers as mods  # noqa: E402


def test_view_tab_cards_and_notebook_marks(app, pipe):
    """The View tab shows the look as cards, marks what the notebook's view sets, and an edit there
    changes the style without rebuilding the card being edited."""
    from ewald import view
    from ewald.gui.pipeline_panel import DisplayPanel

    panel = DisplayPanel()
    panel.set_pipeline(pipe)
    panel.set_data(pipe.compute(0))
    assert list(panel.sections) == ["Atoms", "Colors", "Types", "Bonds", "Polyhedra", "Surfaces", "Cell", "Labels", "Camera", "Elements"]
    marked = lambda: {lab.text() if isinstance(lab, QtWidgets.QLabel) else lab.title() for lab, _ in panel._marks if lab.property("set")} - {""}
    assert not marked()
    view(pipe, radius_scale=0.4, boundary=[-0.1, 1.1], direction="z")
    panel.set_data(pipe.compute(0), refresh=True)
    assert {"Radius scale", "Boundary (VESTA)", "Direction", "in notebook"} <= marked()
    card = panel.sections["Atoms"]
    edited = []
    panel.styleChanged.connect(lambda: (edited.append(1), panel.refresh()))   # as the window does
    card.findChild(QtWidgets.QDoubleSpinBox).setValue(0.7)
    assert panel.style.radius_scale == 0.7 and edited and panel.sections["Atoms"] is card
    page = panel.scroll.widget()
    page.resize(260, page.height())                         # narrow: the cards stack
    page.layout().setGeometry(QtCore.QRect(0, 0, 260, page.layout().heightForWidth(260)))
    xs = {c.x() for c in panel.sections.values()}
    assert len(xs) == 1 and all(c.width() <= 260 for c in panel.sections.values())
    asked = []
    panel.modifierRequested.connect(asked.append)
    panel.add_modifier(mods.CoordinationAnalysis(3.0))  # a step goes to the notebook, not into the pipeline
    assert [type(m).__name__ for m in asked] == ["CoordinationAnalysis"] and pipe.modifiers == []
    _dispose(panel)

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_view_cards_fold_all_and_stay_folded_after_restart(app, pipe):
    """View › Fold all View cards (or right-click a card) folds every card; the folded cards
    come back folded in the next window (layout.json)."""
    from ewald import settings
    from ewald.gui.app import MainWindow
    from ewald.gui.preferences import save_layout

    s = settings.Settings()
    w = MainWindow(pipe, settings=s)
    acts = {a.text(): a for a in w.menuBar().findChildren(QtGui.QAction)}
    acts["Fold all View cards"].trigger()
    assert all(c.folded for c in w.display.sections.values())
    acts["Unfold all View cards"].trigger()
    assert not any(c.folded for c in w.display.sections.values())
    assert [a.text() for a in w.display.actions()] == ["Fold all cards", "Unfold all cards"]
    w.display.set_folded("Bonds", True)
    w.display.set_folded("Camera", True)
    save_layout(w, s)
    w.close()
    w2 = MainWindow(pipe, settings=s)
    assert {t for t, c in w2.display.sections.items() if c.folded} == {"Bonds", "Camera"}
    w2.close()

def test_python_script_modifier_and_error_skip(pipe):
    script = mods.PythonScript("def modify(frame, data):\n    data['F'] = np.full(data.count, frame)\n")
    bad = mods.ExpressionSelection("NoSuchProperty > 1")
    pipe.modifiers.extend([script, bad])
    d = pipe.compute(1, errors="skip")
    assert np.all(d["F"] == 1)
    assert bad.status and "NoSuchProperty" in bad.status
    with pytest.raises(NameError):
        pipe.compute(1)

def test_step_error_is_logged_once_not_every_frame(app, pipe):
    from ewald import Modifier
    from ewald.gui.app import MainWindow

    class NeedsPackage(Modifier):
        def modify(self, data, ctx):
            raise ImportError("NeedsPackage needs spglib")

    pipe.modifiers.append(NeedsPackage())
    w = MainWindow(pipe)
    for frame in (0, 1, 0, 1):
        w.frame = frame
        w.recompute(wait=True)
    assert w.log.toPlainText().count("NeedsPackage needs spglib") == 1

def test_side_bars_open_together_stand_in_columns_left_of_the_notebook(app):
    """A second (third) side bar gets a column between the open ones and the notebook; splitting
    the notebook stacked it and the notebook under the first side bar, the panels overlapping."""
    from ewald.gui.app import MainWindow

    w = MainWindow()
    w.resize(1600, 900)
    w.show()
    app.processEvents()
    for dock in (w.plugins_dock, w.remotes_dock, w.ask_dock):
        w._show_side_bar(dock)
        app.processEvents()
    docks = [w.plugins_dock, w.remotes_dock, w.ask_dock, w.notebook_dock]
    rects = [d.geometry() for d in docks]
    assert all(not d.isFloating() and w.dockWidgetArea(d) == QtCore.Qt.LeftDockWidgetArea for d in docks)
    assert len({r.top() for r in rects}) == 1 and len({r.height() for r in rects}) == 1   # one row
    assert all(a.right() < b.left() for a, b in zip(rects, rects[1:]))                   # left to right
    w.remotes_dock.hide()
    w._show_side_bar(w.remotes_dock)                       # shown again: back in a column, not stacked
    app.processEvents()
    assert w.remotes_dock.geometry().top() == w.notebook_dock.geometry().top()
    w.close()

def test_notebook_layout_tabs_steps_views_and_files(app, cu_path, tmp_path, monkeypatch):
    from ewald import settings
    from ewald.gui.app import MainWindow
    from ewald.notebook import Notebook

    w = MainWindow(settings=settings.Settings())
    menus = [a.text().replace("&", "") for a in w.menuBar().actions()]
    assert "Notebook" in menus and "Insert" in menus and "Pipeline" not in menus
    plugins_button = w.activity_buttons["Plugins"]
    w._plugin_updates(2)                                       # a count badge while plugins have updates
    assert plugins_button.property("updates") == 2 and "2 updates available" in plugins_button.toolTip()
    w._plugin_updates(0)
    assert plugins_button.toolTip() == "Plugins (Ctrl+Shift+X)"
    tabs = w.panel.tabs
    assert tabs.count() == 0 and w.panel.view is None                    # a new window: the welcome page
    assert "_empty" in w.viewport.plotter.actors and not w.viewport._viewbar.isEnabled()   # and a hint in the view
    assert tabs.body.currentWidget() is w.panel.welcome
    w.open_any(cu_path, ask_types=False)
    assert "_empty" not in w.viewport.plotter.actors and w.viewport._viewbar.isEnabled()
    assert tabs.count() == 1 and tabs.tabText(0) == "cu" and w.pipeline is w.panel.pipeline
    w.panel.add_modifier(mods.CoordinationAnalysis(cutoff=3.0))
    w.recompute()
    view = w.panel.view
    step = view.notebook.cells[-1]
    assert step.is_step and w.pipeline.modifiers == [step.modifier]
    assert "Coordination" in view.widget_for(step).chips.text()

    cell = view.add_view(table="coordination-rdf")             # a view cell: a live, linked plot
    w.recompute()
    plot = view.widget_for(cell).plot_panel
    assert plot in w.plot_panels() and plot.table.currentText() == "coordination-rdf"
    plot.hist.setCurrentText("Coordination")                   # switching the plot rewrites the cell
    assert cell.source.endswith("show(pipe, histogram='Coordination')")
    picked = []
    w.viewport.set_picks = picked.append                       # dragging on the plot selects atoms
    plot.atomsSelected.emit([1, 2])
    assert picked == [[1, 2]]
    plot.set_view(xlim=(10.5, 12.25))                          # zooming writes the range into the cell
    assert cell.source.endswith("show(pipe, histogram='Coordination', xlim=(10.5, 12.25))")
    assert plot._ax.get_xlim() == (10.5, 12.25)
    plot.reset_view()
    assert cell.source.endswith("show(pipe, histogram='Coordination')")

    path = tmp_path / "cu_nb.py"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
    assert w.save_notebook() == str(path) and tabs.tabText(0) == "cu_nb"
    again = Notebook.load(path)
    assert [c.is_step for c in again.cells].count(True) == 1 and again.cells[-1].view == {
        "source": "pipe", "histogram": "Coordination"}

    first = w.render_page.quality.currentText()
    w.panel.new_notebook()
    assert tabs.count() == 2 and tabs.currentIndex() == 1
    other = "Draft" if first != "Draft" else "Standard"
    w.render_page.quality.setCurrentText(other)               # render settings belong to the notebook
    tabs.setCurrentIndex(0)
    assert w.render_page.quality.currentText() == first
    tabs.setCurrentIndex(1)
    assert w.render_page.quality.currentText() == other
    w.panel.close_tab(1)
    w.settings["python.run_notebooks"] = "always"
    w.open_notebook(str(path))                                 # already open: back to its tab
    assert tabs.count() == 1
    w.panel.close_tab(0)                                       # the last tab: the welcome page, no new notebook
    assert tabs.count() == 0 and w.panel.view is None and tabs.body.currentWidget() is w.panel.welcome
    assert w.pipeline is None and w.data is None                   # the 3D view, plots and inspector are cleared
    assert "_empty" in w.viewport.plotter.actors and not w.viewport._rail.isEnabled()
    from ewald.gui import welcome
    assert welcome.load_recent()[0] == str(path)                    # listed under Recent
    w.panel.welcome.refresh()
    recent = w.panel.welcome.findChildren(QtWidgets.QToolButton, "welcomeRecent")
    assert recent and recent[0].toolTip() == str(path)
    w._update_notebook_menu()
    assert not any(a.isEnabled() for a in w.notebook_menu.actions())     # Notebook › ... greys out
    w.panel.welcome.newRequested.emit()                               # New notebook on the welcome page
    assert tabs.count() == 1 and tabs.body.currentWidget() is tabs.stack
    w.panel.close_tab(0)
    w.open_notebook(str(path))
    assert tabs.tabText(0) == "cu_nb" and [m.name for m in w.panel.pipeline.modifiers] == ["CoordinationAnalysis"]
    act = next(a for a in w.analysis_menu.actions() if a.text() == "Common neighbor analysis")
    act.trigger()                                              # Insert › Analysis: a verb cell, run at once
    cell = w.panel.view.current
    assert cell.source.startswith("from ewald import cna\n") and cell.state == "ok"
    assert cell.outputs[-1].kind == "image" and isinstance(cell.outputs[-1].data, bytes)
    assert [m.name for m in w.panel.pipeline.modifiers] == ["CoordinationAnalysis", "CommonNeighborAnalysis"]

    view = w.panel.view
    assert w.snapshot_code().startswith("from ewald.views import snapshot\nsnapshot(pipe, frame=0,\n         camera={")
    w._insert_snapshot()                                       # Insert › 3D snapshot: a picture of the view
    snap = view.current
    assert snap.state == "ok" and snap.outputs[-1].kind == "image"
    from PySide6 import QtGui

    mime = QtCore.QMimeData()                                  # drag the cell by its grip to the top
    mime.setData("application/x-ewald-cell", snap.id.encode())
    drop = QtGui.QDropEvent(QtCore.QPointF(20, -1), QtCore.Qt.MoveAction, mime, QtCore.Qt.LeftButton,
                            QtCore.Qt.NoModifier)
    assert view.drag.eventFilter(view.container, drop)              # Qt delivers synthetic drops only during a drag
    app.processEvents()
    assert view.notebook.cells[0] is snap and view.widgets[0].cell is snap
    view.move_cell(snap, len(view.notebook.cells))             # and back to the end
    assert view.notebook.cells[-1] is snap
    assert [m.name for m in w.panel.pipeline.modifiers] == ["CoordinationAnalysis", "CommonNeighborAnalysis"]
    w.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_ewd_notebook_saves_state_and_opens_restricted(app, cu_path, tmp_path, monkeypatch):
    from ewald import settings
    from ewald.gui.app import MainWindow

    w = MainWindow(settings=settings.Settings())
    w.open_any(cu_path, ask_types=False)
    w.panel.add_modifier(mods.CoordinationAnalysis(cutoff=3.0))
    w.panel.view.add_view(histogram="Coordination")
    w.panel.view.run_all()
    w.style.radius_scale = 0.8
    path = tmp_path / "cu.ewd"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "cu"),
                                                                                   "EWALD notebook with results and data (*.ewd)"))
    assert w.save_notebook() == str(path)                     # .ewd is the default format
    w.close()
    from ewald.trust import _trust_store, is_trusted_file

    assert is_trusted_file(path)                              # saved here: it would open trusted
    _trust_store().unlink()                                   # as if someone else had sent it

    def always():
        s = settings.Settings()
        s["python.run_notebooks"] = "always"                  # trusted files run; others ask
        return s

    asked = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        lambda *a, **k: asked.append(a[2]) or QtWidgets.QMessageBox.No)
    w2 = MainWindow(settings=always())
    view = w2.open_notebook(str(path))                        # asks, the answer is No: restricted
    assert asked and view.notebook.restricted and w2.style.radius_scale == 0.8
    hist = next(wd for wd in view.widgets if wd.cell.is_view)
    assert any(o.kind == "image" for o in hist.outputs.outputs)   # the saved figure, nothing ran
    assert not view.banner.isHidden() and "Restricted" in view.banner_text.text()
    view.run_all()                                            # asks again; No keeps it restricted
    view.run(view.notebook.cells[0])                          # so does running one cell
    assert view.notebook.restricted and len(asked) == 3 and view.notebook.cells[0].state != "error"
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.Yes)
    w2.trust_action.trigger()                                 # Notebook › Trust notebook…
    assert not view.notebook.restricted and "Not run yet" in view.banner_text.text()
    view.run_all()
    assert view.banner.isHidden()
    assert [m.name for m in w2.pipeline.modifiers] == ["CoordinationAnalysis"]
    w2.close()

    assert is_trusted_file(path)                              # trusting it remembers it
    _trust_store().unlink()
    w3 = MainWindow(settings=always())             # Yes when opening: trusted, the bar goes away
    view = w3.open_notebook(str(path))
    assert not view.notebook.restricted and view.banner.isHidden()
    assert view.notebook.cells[0].state == "ok" and [m.name for m in w3.pipeline.modifiers] == ["CoordinationAnalysis"]
    w3.close()
    asked.clear()
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: asked.append(a[2]))
    w3b = MainWindow(settings=always())            # trusted at w3's open: runs without asking
    view = w3b.open_notebook(str(path))
    assert not asked and not view.notebook.restricted and view.notebook.cells[0].state == "ok"
    w3b.close()
    _trust_store().unlink()

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.No)
    w4 = MainWindow(settings=always())             # No when opening, then the bar's Trust button
    view = w4.open_notebook(str(path))
    w4.show()
    app.processEvents()
    assert view.notebook.restricted and view.banner.isVisible()
    buttons = {b.text(): b for b in view.banner.findChildren(QtWidgets.QPushButton)}
    buttons["Trust and run all"].click()
    app.processEvents()
    assert not view.notebook.restricted and not view.banner.isVisible()
    assert view.notebook.cells[0].state == "ok" and [m.name for m in w4.pipeline.modifiers] == ["CoordinationAnalysis"]
    w4.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_opening_a_notebook_does_not_run_it_by_default(app, cu_path, tmp_path, monkeypatch):
    from ewald import settings
    from ewald.gui.app import MainWindow
    from ewald.notebook import Notebook
    from ewald.trust import is_trusted_file

    nb = Notebook.from_py(f"# %%\nfrom ewald import load\nfrom ewald.modifiers import *\npipe = load({str(cu_path)!r})\n\n"
                          "# %%\npipe.add(CoordinationAnalysis(cutoff=3.0))\n")
    path = tmp_path / "mine.ipynb"
    nb.save(path)
    assert is_trusted_file(path)                              # saved here: trusted
    asked = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        lambda *a, **k: asked.append(a[2]) or QtWidgets.QMessageBox.No)
    s = settings.Settings()
    assert s["python.run_notebooks"] == "never"
    w = MainWindow(settings=s)
    w.show()
    view = w.open_notebook(str(path))                         # nothing asked, nothing run
    app.processEvents()
    assert not asked and not view.notebook.restricted and view.awaiting_run
    assert all(c.state == "new" for c in view.notebook.cells) and w.pipeline is None
    assert view.banner.isVisible() and "Not run yet" in view.banner_text.text()
    buttons = {b.text(): b for b in view.banner.findChildren(QtWidgets.QPushButton)}
    assert buttons["Trust"].isHidden()
    buttons["Run all"].click()                                # the bar's Run all
    assert view.wait()
    app.processEvents()
    assert not view.awaiting_run and not view.banner.isVisible()
    assert [m.name for m in w.pipeline.modifiers] == ["CoordinationAnalysis"]
    w.close()

    s["python.run_notebooks"] = "ask"                         # asks even for a trusted file
    w = MainWindow(settings=s)
    view = w.open_notebook(str(path))
    assert asked and "Run the cells" in asked[-1] and view.awaiting_run and not view.notebook.restricted
    w.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_notebook_tab_runs_its_cells_in_another_kernel(app, cu_path, tmp_path, monkeypatch):
    pytest.importorskip("jupyter_client")
    import sys

    from ewald import settings
    from ewald.gui.app import MainWindow
    from ewald.notebook import Notebook

    nb = Notebook.from_py(f"# %%\nfrom ewald import load\nfrom ewald.modifiers import *\npipe = load({str(cu_path)!r})\n\n"
                          "# %%\npipe.add(CoordinationAnalysis(cutoff=3.0))\n")
    nb.save(tmp_path / "k.ipynb")
    s = settings.Settings()
    s["python.run_notebooks"] = "never"
    w = MainWindow(settings=s)
    view = w.open_notebook(str(tmp_path / "k.ipynb"))
    assert view.toolbar.kernel_button.text() == "This app"
    view.fill_kernel_menu(view.toolbar.kernel_menu)
    labels = [a.text() for a in view.toolbar.kernel_menu.actions()]
    assert labels[0] == "This app's Python" and labels[-1] == "Other Python…"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *a, **k: (sys.executable, ""))
    view.toolbar.kernel_menu.actions()[-1].trigger()                      # Other Python…
    k = view.notebook.kernel
    import ewald.gui.notebook_panel as npn

    monkeypatch.setattr("ewald.gui.notebook_runner.CELL_BUDGET", 0.1)
    try:
        assert k is not None and view.toolbar.kernel_button.text() == "This Python"
        view.run_all()
        assert view.running and not view.toolbar.interrupt_button.isHidden()  # on a thread: the window keeps responding
        assert view.wait()
        assert view.toolbar.interrupt_button.isHidden() and view.toolbar.run_all_button.isEnabled()
        assert k.alive and [c.state for c in view.notebook.cells] == ["ok", "ok"]
        assert w.pipeline is view.notebook.pipeline and "Coordination" in w.pipeline.compute(0).particles
        assert "1 step" in view.toolbar.status.text()
        view.notebook.save(tmp_path / "k2.ipynb")
        (tmp_path / "k3.ipynb").write_bytes((tmp_path / "k2.ipynb").read_bytes())
        reopened = w.open_notebook(str(tmp_path / "k3.ipynb"))      # the kernel choice is kept
        assert reopened.notebook.kernel is not None and not reopened.notebook.kernel.alive
        assert reopened.toolbar.kernel_button.text() == "This Python"
        w.panel.tabs.setCurrentWidget(view)
        view.add_cell("code")
        sleeper = view.notebook.cells[-1]
        sleeper.source = "import time\ntime.sleep(60)"
        view.run(sleeper)
        import time

        time.sleep(1.0)
        view.interrupt()                                           # ■ Interrupt
        assert view.wait(30)
        assert sleeper.state == "error" and "KeyboardInterrupt" in sleeper.outputs[-1].data
    finally:
        import ewald.gui.notebook_panel as npn

        monkeypatch.setattr(npn, "CONFIRM_UNSAVED", False)
        w.close()
    assert not k.alive                                             # closing the window stops it

def test_in_process_cells_run_off_the_gui_thread_and_interrupt(app, cu_path, tmp_path, monkeypatch):
    """A long cell in this app's Python runs on a worker thread: the window keeps responding,
    pyplot draws off screen, and Interrupt stops the cell (Run all stops there too)."""
    import threading
    import time

    import ewald.gui.notebook_panel as npn
    from ewald import settings
    from ewald.gui.app import MainWindow
    from ewald.notebook import Notebook

    nb = Notebook.from_py(f"# %%\nfrom ewald import load\npipe = load({str(cu_path)!r})\n\n"
                          "# %%\nimport threading, time\nimport matplotlib.pyplot as plt\n"
                          "where = threading.current_thread().name\nplt.plot([0, 1])\nplt.show()\n"
                          "while True:\n    time.sleep(0.01)\n\n"
                          "# %%\nafter = 1\n")
    nb.save(tmp_path / "long.ipynb")
    s = settings.Settings()
    s["python.run_notebooks"] = "never"
    w = MainWindow(settings=s)
    monkeypatch.setattr(npn, "CONFIRM_UNSAVED", False)
    try:
        view = w.open_notebook(str(tmp_path / "long.ipynb"))
        assert view.notebook.kernel is None
        monkeypatch.setattr("ewald.gui.notebook_runner.CELL_BUDGET", 0.1)
        t0 = time.monotonic()
        view.run_all()
        assert time.monotonic() - t0 < 5                       # run_all returned while the cell loops
        assert view.running and not view.toolbar.interrupt_button.isHidden()
        assert not view.wait(0.3)                              # still running, events keep flowing
        view.interrupt()                                       # ■ Interrupt
        assert view.wait(30)
        loop, after = view.notebook.cells[1], view.notebook.cells[2]
        errors = [o.data for o in loop.outputs if o.kind == "error"]
        assert loop.state == "error" and errors and "CellInterrupted" in errors[0]
        assert any(o.kind == "image" for o in loop.outputs)    # pyplot drew off screen (Agg)
        assert after.state != "ok" and "after" not in view.notebook.namespace   # Run all stopped
        assert view.notebook.namespace["where"] != threading.main_thread().name
        assert view.toolbar.interrupt_button.isHidden() and view.toolbar.run_all_button.isEnabled()
        assert not view.notebook.interrupt()                   # nothing running now
        view.run(after)                                        # quick cells still finish in run()
        assert after.state == "ok" and view.notebook.namespace["after"] == 1
    finally:
        w.close()

def test_the_running_cell_is_marked_while_the_rest_wait(app, tmp_path, monkeypatch):
    """Run all marks one cell as running (tinted card, stop button with a ring, its time in the
    counter) and the later ones as waiting; the toolbar chip names it and the tab shows a play
    icon, and the marks stay past CELL_BUDGET until each cell's result arrives."""
    import time

    import ewald.gui.notebook_panel as npn
    from ewald import settings
    from ewald.gui.app import MainWindow
    from ewald.gui.cell_widget import elapsed_text
    from ewald.gui.notebook_runner import run_time
    from ewald.notebook import Notebook

    assert [elapsed_text(t) for t in (0.04, 9.94, 42.5, 125, 725, 4000)] == ["0s", "9s", "42s", "125s", "12m", "1h"]
    assert [run_time(t) for t in (3.21, 42.5, 125, 3725)] == ["3.2 s", "42 s", "2:05", "1:02:05"]
    nb = Notebook.from_py("# %%\nimport threading, time\ngate = threading.Event()\n\n"
                          "# %%\nwhile not gate.is_set():\n    time.sleep(0.01)\n\n"
                          "# %%\n# a note\n\n# %%\ndone = 1\n")
    nb.save(tmp_path / "gate.ipynb")
    s = settings.Settings()
    s["python.run_notebooks"] = "never"
    w = MainWindow(settings=s)
    monkeypatch.setattr(npn, "CONFIRM_UNSAVED", False)
    try:
        view = w.open_notebook(str(tmp_path / "gate.ipynb"))
        first, loop, _, last = view.notebook.cells
        monkeypatch.setattr("ewald.gui.notebook_runner.CELL_BUDGET", 0.1)

        def until(test, timeout=10.0):
            end = time.monotonic() + timeout
            while not test() and time.monotonic() < end:
                app.processEvents(QtCore.QEventLoop.AllEvents, 20)
            return test()

        for stop_with_button in (False, True):
            view.run_all()
            assert until(lambda: view.run_state.now is loop)
            cw, waiting = view.widget_for(loop), view.widget_for(last)
            assert cw.property("state") == "running" and cw.run_button.property("ewald_icon") == "stop"
            assert not cw.ring.isHidden() and cw.counter.text().endswith("s")
            assert waiting.property("state") == "queued" and waiting.counter.text() == "*"
            assert view.widget_for(first).property("state") == "ok"
            assert until(lambda: view.toolbar.running_chip.text().startswith("Cell 2 · ") and view.toolbar.running_chip.text().endswith(" · 2 waiting"))
            assert not view.toolbar.running_chip.isHidden()
            i = w.panel.tabs.indexOf(view)
            assert not w.panel.tabs.tabBar().tabIcon(i).isNull()
            view.rebuild()                                        # e.g. the AI inserted a cell meanwhile
            assert view.widget_for(loop).property("state") == "running"
            assert view.widget_for(last).property("state") == "queued"
            if stop_with_button:
                view.widget_for(loop).run_button.click()          # the stop button interrupts
            else:
                view.notebook.namespace["gate"].set()
            assert view.wait(30)
            assert (loop.state == "error") is stop_with_button
            for c in (loop, last):
                assert view.widget_for(c).property("state") in ("ok", "error", "stale")
            cw = view.widget_for(loop)
            assert cw.run_button.property("ewald_icon") == "play" and cw.ring.isHidden()
            assert view.toolbar.running_chip.isHidden() and w.panel.tabs.tabBar().tabIcon(i).isNull()
    finally:
        w.close()

def test_follow_the_running_cell_scrolls_until_you_scroll(app, tmp_path, monkeypatch):
    """python.follow_running: a cell that starts off screen is scrolled to, until you scroll."""
    import ewald.gui.notebook_panel as npn
    from ewald import settings
    from ewald.gui.app import MainWindow
    from ewald.notebook import Notebook

    nb = Notebook.from_py("".join(f"# %%\nx{k} = {k}\n" + "\n" * 12 for k in range(12)))
    nb.save(tmp_path / "long.ipynb")
    s = settings.Settings()
    s["python.run_notebooks"] = "never"
    w = MainWindow(settings=s)
    monkeypatch.setattr(npn, "CONFIRM_UNSAVED", False)
    try:
        w.resize(900, 500)
        w.show()
        view = w.open_notebook(str(tmp_path / "long.ipynb"))
        app.processEvents()
        bar = view.scroll.verticalScrollBar()
        last = view.notebook.cells[-1]
        assert bar.maximum() > 0 and not view.ai_follow.visible(last)
        view.runner.worker = object()                                   # as while a run is on its way
        try:
            view.runner.cell_run(last, True)
            app.processEvents()
            assert view.ai_follow.visible(last)
            bar.setValue(0)
            view._scrolled_while_running()                        # you scrolled: it stops following
            view.runner.cell_run(view.notebook.cells[-2], True)
            app.processEvents()
            assert bar.value() == 0
            monkeypatch.setattr(npn.NotebookView, "follow_running", "never")
            view._run_following = True
            view.runner.cell_run(last, True)
            app.processEvents()
            assert bar.value() == 0
        finally:
            view.runner.worker = None
            view.run_state.end()
            view._set_running(False)
    finally:
        w.close()

def test_notebook_undo_redo_from_the_edit_menu(app, cu_path):
    from ewald import settings
    from ewald.gui.app import MainWindow

    w = MainWindow(settings=settings.Settings())
    w.open_any(cu_path, ask_types=False)
    view = w.panel.view
    assert not view.history.can_undo  # opening a file is not an edit
    w.panel.add_modifier(mods.CoordinationAnalysis(cutoff=3.0))
    step = view.notebook.cells[-1]
    form = view.widget_for(step)
    for cutoff in (2.0, 2.6):  # what the form does on each change, twice: one entry
        def change(cutoff=cutoff):
            step.modifier.cutoff = cutoff
            view.notebook.update_step(step)
        assert form.edit_cell(change)
    assert w.data["Coordination"].max() == 12
    w._update_undo_actions()
    assert w.undo_action.text() == "&Undo Edit CoordinationAnalysis" and not w.redo_action.isEnabled()
    w.undo()
    assert w.pipeline.modifiers[0].cutoff == 3.0 and w.data["Coordination"].max() == 12
    w.undo()
    assert w.pipeline.modifiers == [] and "Coordination" not in w.data
    w.undo()
    assert w.statusBar().currentMessage() == "Nothing to undo"
    w.redo()
    w.redo()
    assert w.pipeline.modifiers[0].cutoff == 2.6
    w.pipeline.modifiers.append(mods.ExpressionSelection("Coordination < 12"))  # e.g. from the console
    w.panel.refresh()
    w._update_undo_actions()
    assert w.undo_action.text() == "&Undo Change pipeline"
    w.undo()
    assert [m.name for m in w.pipeline.modifiers] == ["CoordinationAnalysis"]
    w.close()

def test_panels_and_cells_fold(app, cu_path, tmp_path):
    from ewald.gui.app import MainWindow
    from ewald.gui.collapsible import STRIP, DockTitleBar
    from ewald.notebook import Notebook

    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    bar = w.notebook_dock.titleBarWidget()
    assert isinstance(bar, DockTitleBar)
    bar.fold.click()
    app.processEvents()
    assert bar.collapsed and w.notebook_dock.width() == STRIP and not w.panel.isVisible()
    bar.toggle()
    app.processEvents()
    assert not bar.collapsed and w.notebook_dock.widget() is w.panel and w.panel.isVisible()
    assert w.notebook_dock.width() > 4 * STRIP
    w.workbench.set_panel_collapsed(True)                   # the panel folds to its tab bar
    app.processEvents()
    assert w.workbench.panel_host.maximumHeight() < 60 and not w.console.isVisible()
    w.workbench.set_panel_collapsed(False)
    w.addDockWidget(QtCore.Qt.RightDockWidgetArea, w.plugins_dock)
    w.addDockWidget(QtCore.Qt.RightDockWidgetArea, w.remotes_dock)
    w.plugins_dock.show()
    w.remotes_dock.show()
    w.tabifyDockWidget(w.plugins_dock, w.remotes_dock)
    app.processEvents()
    side = w.remotes_dock.titleBarWidget()                  # tabbed with Plugins: they fold together
    side.set_collapsed(True)
    assert all(d.maximumWidth() == STRIP for d in [w.remotes_dock] + w.tabifiedDockWidgets(w.remotes_dock))
    assert w.tabPosition(QtCore.Qt.RightDockWidgetArea) == QtWidgets.QTabWidget.East   # tabs turn sideways
    side.set_collapsed(False)
    assert w.tabPosition(QtCore.Qt.RightDockWidgetArea) == QtWidgets.QTabWidget.South

    view = w.panel.new_notebook()
    view.add_cell("code", "print('hi')\nx = 1")
    cw = view.widgets[-1]
    cw.fold_button.click()
    assert cw.cell.collapsed and cw.content.isHidden() and "print('hi')" in cw.folded_label.text()
    nb_path = tmp_path / "folded.ipynb"
    view.notebook.save(str(nb_path))
    assert Notebook.load(str(nb_path)).cells[-1].collapsed               # Jupyter's source_hidden
    cw.set_collapsed(False)
    assert not cw.content.isHidden()
    w.close()

def test_notebook_cells_sit_at_the_top(app):
    from ewald.gui.app import MainWindow

    w = MainWindow()
    w.panel.new_notebook()
    w.resize(1400, 900)
    w.show()
    for _ in range(3):
        app.processEvents()
    QtCore.QThread.msleep(100)  # let wrapped editors settle their height for the final width
    for _ in range(5):
        app.processEvents()
    view = w.panel.view
    for cell in view.widgets:                               # spare height goes below the cells
        assert cell.height() <= cell.sizeHint().height() + 2
    code = next(c for c in view.widgets if c.cell.kind == "code")
    w.resizeDocks([w.notebook_dock], [300], QtCore.Qt.Horizontal)   # narrow: lines wrap
    for _ in range(3):
        app.processEvents()
    ed = code.editor
    lines = sum(round(ed.blockBoundingRect(b).height() / ed.fontMetrics().lineSpacing())
                for b in (ed.document().findBlockByNumber(i) for i in range(ed.document().blockCount())))
    assert ed.viewport().height() >= lines * ed.fontMetrics().lineSpacing()   # no clipped last line
    w.close()

def test_notebook_drag_moves_the_selection_and_scrolls(app, monkeypatch):
    """Dragging a cell by its card or left column moves the whole selection as one block (one undo
    step), pressing a selected cell keeps the selection, the drag picture is capped and counts the cells, and holding the drag
    near the top or bottom edge scrolls the cells."""
    from PySide6.QtTest import QTest

    from ewald.gui.app import MainWindow
    from ewald.gui.cell_widget import CELL_MIME, drag_pixmap

    w = MainWindow()
    w.panel.new_notebook()
    w.resize(1200, 700)
    w.show()
    app.processEvents()
    view = w.panel.view
    for k in range(12):
        view.add_cell("code", "\n".join(f"x{k} = {j}" for j in range(6)))
    app.processEvents()
    cells = view.notebook.cells
    a, b = cells[2], cells[3]
    view.select(a)
    view.select(b, extend=True)
    assert view.selected_cells == [a, b] and view.drag_group(b) == [a, b] and view.drag_group(cells[0]) == [cells[0]]

    started = []                                       # a press and move on the card's margin starts a drag (D89)
    monkeypatch.setattr(QtGui.QDrag, "exec", lambda self, *args: started.append(self.mimeData()) or 0)

    def drag(widget, at):
        view.scroll.ensureWidgetVisible(widget)
        app.processEvents()
        for _ in range(5):
            QTest.qWait(20)
        p = widget.mapTo(w, at(widget))
        QTest.mousePress(w.windowHandle(), QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, p)
        for d in range(2, 40, 4):
            QTest.mouseMove(w.windowHandle(), p + QtCore.QPoint(0, d))
            app.processEvents()
        QTest.mouseRelease(w.windowHandle(), QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, p + QtCore.QPoint(0, 40))
        app.processEvents()

    card = view.widget_for(b)
    assert not hasattr(card, "drag_handle")            # no separate grip any more
    drag(card, lambda c: QtCore.QPoint(c.width() // 2, c.height() - 2))
    assert started and bytes(started[0].data(CELL_MIME)).decode() == b.id
    assert view.selected_cells == [a, b]               # the press did not collapse the selection
    started.clear()
    editor = view.widget_for(b).editor                 # a press in the code selects text, no drag
    drag(editor, lambda e: QtCore.QPoint(30, 8))
    assert not started
    view.select(a)
    view.select(b, extend=True)

    started.clear()                                    # the left column is a handle too (D87)
    gutter = view.widget_for(a).gutter
    assert gutter.cursor().shape() == QtCore.Qt.ArrowCursor and type(gutter) is QtWidgets.QWidget   # no hover mark (D90)
    drag(gutter, lambda g: QtCore.QPoint(g.width() // 2, g.height() - 4))   # under the counter
    assert started and bytes(started[0].data(CELL_MIME)).decode() == a.id
    assert view.selected_cells == [a, b]
    gutter = view.widget_for(cells[5]).gutter        # a click without a move selects the cell
    view.scroll.ensureWidgetVisible(gutter)
    app.processEvents()
    QTest.mouseClick(gutter, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, QtCore.QPoint(gutter.width() // 2, gutter.height() - 4))
    app.processEvents()
    assert view.current is cells[5] and view.selected_cells in ([], [cells[5]])
    view.select(a)
    view.select(b, extend=True)

    pix = drag_pixmap(view.widget_for(b).grab(), 2)
    assert pix.width() / pix.devicePixelRatio() <= 360 and pix.height() / pix.devicePixelRatio() <= 160

    order = list(cells)
    mime = QtCore.QMimeData()
    mime.setData(CELL_MIME, b.id.encode())
    y = view.widgets[-1].geometry().bottom() + 5       # dropped below the last cell
    drop = QtGui.QDropEvent(QtCore.QPointF(20, y), QtCore.Qt.MoveAction, mime, QtCore.Qt.LeftButton,
                            QtCore.Qt.NoModifier)
    assert view.drag.eventFilter(view.container, drop)
    app.processEvents()
    assert view.notebook.cells[-2:] == [a, b] and view.notebook.cells[:-2] == [c for c in order if c not in (a, b)]
    assert [x.cell for x in view.widgets] == view.notebook.cells and view.selected_cells == [a, b]
    assert view.undo() == "Move cells"
    app.processEvents()
    assert [c.source for c in view.notebook.cells] == [c.source for c in order]   # one undo puts both back

    bar = view.scroll.verticalScrollBar()
    for _ in range(40):                                # the rebuilt cells lay out on a later tick
        if bar.maximum() > 0:
            break
        QTest.qWait(25)
    assert bar.maximum() > 0
    bar.setValue(0)
    vp = view.scroll.viewport()
    bottom = view.container.mapFrom(vp, QtCore.QPoint(0, vp.height() - 4)).y()
    middle = view.container.mapFrom(vp, QtCore.QPoint(0, vp.height() // 2)).y()
    assert view.drag.scroll_step(middle) == 0 and view.drag.scroll_step(bottom) > 0
    move = QtGui.QDragMoveEvent(QtCore.QPoint(20, bottom), QtCore.Qt.MoveAction, mime, QtCore.Qt.LeftButton,
                                QtCore.Qt.NoModifier)
    assert view.drag.eventFilter(view.container, move) and view.drag.timer.isActive()
    view.drag.scroll_tick()
    assert bar.value() > 0 and view.drag.line.isVisible()
    view.drag.eventFilter(view.container, QtGui.QDragLeaveEvent())
    assert not view.drag.timer.isActive() and not view.drag.line.isVisible()
    w.close()

def test_cells_drag_into_another_notebook_tab(app, monkeypatch):
    """A cell held over another notebook's tab opens that tab; dropped among its cells (or on the
    tab itself, at the end) it moves there with the cells selected with it. Each notebook has one
    undo entry, and Z in the first notebook brings the cells back there."""
    from PySide6 import QtTest

    from ewald.gui.app import MainWindow
    from ewald.gui.cell_widget import CELL_MIME

    def wait_for(done, ms):
        """Process events until ``done()`` (a busy machine runs the timers late)."""
        import time

        end = time.monotonic() + ms / 1000
        while not done() and time.monotonic() < end:
            QtTest.QTest.qWait(10)
        return done()

    w = MainWindow()
    w.panel.new_notebook()
    w.resize(1200, 700)
    w.show()
    app.processEvents()
    first = w.panel.view
    for k in range(4):
        first.add_cell("code", f"a{k} = {k}")
    w.panel.new_notebook()
    second = w.panel.view
    second.add_cell("code", "b0 = 0")
    app.processEvents()
    assert first is not second and w.panel.tabs.currentWidget() is second
    src = first.notebook
    n0 = len(src.cells) - 4                               # a new notebook starts with a few cells
    start = [c.source for c in src.cells]
    moved = start[n0 + 1:n0 + 3]
    first.select(src.cells[n0 + 1])
    first.select(src.cells[n0 + 2], extend=True)
    from ewald.notebook import Output

    src.cells[n0 + 1].outputs = [Output("text", "printed in the first notebook\n")]   # moves with the cell
    src.cells[n0 + 1].count = 7

    mime = QtCore.QMimeData()
    mime.setData(CELL_MIME, src.cells[n0 + 2].id.encode())
    bar = w.panel.tabs.tabBar()
    monkeypatch.setattr(type(bar), "HOVER_MS", 1)
    bar._hover_timer.setInterval(1)
    at = QtCore.QPointF(bar.tabRect(0).center())
    enter = QtGui.QDragEnterEvent(at.toPoint(), QtCore.Qt.MoveAction, mime, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
    QtWidgets.QApplication.sendEvent(bar, enter)
    assert enter.isAccepted()
    # held over the tab: it opens (wait for it rather than a fixed time: a busy machine is slow)
    assert wait_for(lambda: w.panel.tabs.currentWidget() is first, 3000)
    w.panel.tabs.setCurrentWidget(second)

    before = len(second.notebook.cells)                   # dropped among the cells of the other notebook
    drop = QtGui.QDropEvent(QtCore.QPointF(20, 1), QtCore.Qt.MoveAction, mime, QtCore.Qt.LeftButton,
                            QtCore.Qt.NoModifier)
    assert second.drag.eventFilter(second.container, drop)
    assert wait_for(lambda: len(second.notebook.cells) == before + 2, 3000)   # after the drop event
    dst = second.notebook
    assert [c.source for c in dst.cells[:2]] == moved and len(dst.cells) == before + 2
    assert [c.source for c in src.cells] == [x for x in start if x not in moved]
    assert w.panel.tabs.currentWidget() is second and second.selected_cells == dst.cells[:2]
    assert [o.data for o in dst.cells[0].outputs] == ["printed in the first notebook\n"]
    assert dst.cells[0].count == 7 and dst.cells[0].state == "stale" and not dst.cells[1].outputs
    app.processEvents()
    shown = second.widget_for(dst.cells[0])
    texts = [getattr(x, "toPlainText", getattr(x, "text", lambda: ""))() for x in shown.findChildren(QtWidgets.QWidget)]
    assert any("printed in the first notebook" in str(t) for t in texts)
    assert second.undo() == "Move cells from " + src.name
    app.processEvents()
    assert len(second.notebook.cells) == before
    first.undelete()                                      # Z: back where they were
    app.processEvents()
    assert [c.source for c in first.notebook.cells] == start

    one = QtCore.QMimeData()                              # dropped on the tab: to the end of that notebook
    one.setData(CELL_MIME, first.notebook.cells[n0].id.encode())
    at = QtCore.QPointF(bar.tabRect(1).center())
    QtWidgets.QApplication.sendEvent(bar, QtGui.QDropEvent(at, QtCore.Qt.MoveAction, one, QtCore.Qt.LeftButton,
                                                           QtCore.Qt.NoModifier))
    assert wait_for(lambda: second.notebook.cells[-1].source == "a0 = 0", 3000)
    app.processEvents()
    assert len(first.notebook.cells) == len(start) - 1
    assert not w.panel.move_cells_between(second.notebook.cells[-1].id, second)   # same notebook: the drop moves it
    w.close()


def test_notebook_cell_controls_add_bar_and_running_mark(app):
    """The fold chevron shows on hover or on the current cell, the add-cell buttons wrap instead of
    clipping at a narrow width, and a cell shows ``*`` while it runs."""
    from ewald.gui.app import MainWindow

    w = MainWindow()
    w.panel.new_notebook()
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    view = w.panel.view
    cell = view.add_cell("code", "x = 1")
    cw = view.widget_for(cell)
    other = next(c for c in view.widgets if c is not cw and c.cell.kind == "code")
    other.set_current(False)
    assert other.fold_button.isHidden()
    app.sendEvent(other, QtGui.QEnterEvent(QtCore.QPointF(5, 5), QtCore.QPointF(5, 5), QtCore.QPointF(5, 5)))
    assert not other.fold_button.isHidden()
    app.sendEvent(other, QtCore.QEvent(QtCore.QEvent.Leave))
    assert other.fold_button.isHidden()

    bar = view.add_bar
    buttons = bar.findChildren(QtWidgets.QPushButton)
    for width in (900, 240):
        bar.resize(width, bar.layout().heightForWidth(width))
        bar.layout().setGeometry(QtCore.QRect(0, 0, width, bar.height()))
        assert all(b.geometry().right() <= width and b.width() >= b.sizeHint().width() for b in buttons)
    assert len({b.y() for b in buttons}) > 1                 # wrapped onto a second row

    cw.set_running("queued")
    assert cw.counter.text() == "*" and cw.property("state") == "queued"
    cw.set_running()
    assert cw.counter.text() == "0s" and cw.property("state") == "running"
    view.run(cell)
    cw = view.widget_for(cell)                               # a run may rebuild the cell widgets
    assert cw.counter.text() == str(cell.count) and cw.property("state") == "ok"

    printed = view.add_cell("code", "print('hi')")
    view.run(printed)
    assert not view.widget_for(printed).outputs.isHidden()
    view.select(printed)
    next(a for a in w.menuBar().findChildren(QtGui.QAction) if a.text() == "C&lear cell output").trigger()
    assert not printed.outputs and printed.count is None and view.widget_for(printed).counter.text() == ""
    assert view.widget_for(printed).outputs.isHidden() and cell.count is not None
    next(a for a in w.menuBar().findChildren(QtGui.QAction) if a.text() == "Clear all output&s").trigger()
    assert all(not c.outputs and c.count is None for c in view.notebook.cells)
    w.close()

def test_command_mode_cell_keys_like_jupyter(app, pipe):
    """Command mode (Esc): Shift+Down selects cells, C / X / V copy, cut and paste them, DD
    deletes and Z brings back, Shift+M merges, J / K move, Ctrl+Enter runs the selection."""
    from PySide6 import QtTest

    from ewald.gui import notebook_panel
    from ewald.gui.app import MainWindow

    w = MainWindow(pipe)
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    view = w.panel.view
    nb = view.notebook
    a = view.add_cell("code", "a = 1")
    b = view.add_cell("code", "b = 2")
    c = view.add_cell("code", "c = 3")
    key = lambda cell, k, mods=QtCore.Qt.NoModifier: QtTest.QTest.keyClick(view.widget_for(cell), k, mods)  # noqa: E731
    sources = lambda: [x.source for x in nb.cells][-3:]  # noqa: E731

    view.select(a)
    key(a, QtCore.Qt.Key_Down, QtCore.Qt.ShiftModifier)
    assert view.current is b and view.selected_cells == [a, b]
    assert view.widget_for(a).property("selected") and not view.widget_for(c).property("selected")
    key(b, QtCore.Qt.Key_C)
    assert [e[2] for e in notebook_panel.CELL_CLIPBOARD] == ["a = 1", "b = 2"]
    assert QtWidgets.QApplication.clipboard().text() == "a = 1\n\nb = 2\n"
    view.select(c)
    key(c, QtCore.Qt.Key_V)
    assert sources() == ["a = 1", "b = 2", "c = 3", "a = 1", "b = 2"][-3:] and len(nb.cells) >= 5
    assert [x.source for x in view.selected_cells] == ["a = 1", "b = 2"]   # the pasted cells
    assert view.history.undo_label == "Paste cells"

    view.select(c)
    key(c, QtCore.Qt.Key_D)
    key(c, QtCore.Qt.Key_D)                                   # DD
    assert c not in nb.cells and view.history.undo_label == "Delete cell"
    n = len(nb.cells)
    key(view.current, QtCore.Qt.Key_Z)
    assert len(nb.cells) == n + 1 and view.current.source == "c = 3"
    c = view.current

    key(c, QtCore.Qt.Key_K)                                   # K: the cell above
    assert view.current is b and view.anchor is b
    key(b, QtCore.Qt.Key_X)                                   # X: cut
    assert b not in nb.cells and notebook_panel.CELL_CLIPBOARD[0][2] == "b = 2"
    view.select(a)
    key(a, QtCore.Qt.Key_V, QtCore.Qt.ShiftModifier)          # Shift+V: paste above
    i = nb.cells.index(a)
    assert nb.cells[i - 1].source == "b = 2"

    view.select(a)
    key(a, QtCore.Qt.Key_M, QtCore.Qt.ShiftModifier)          # Shift+M: merge with the cell below
    assert view.current.source == "a = 1\n\nc = 3" and view.history.undo_label == "Merge cells"

    first = view.current
    view.select(nb.cells[nb.cells.index(first) - 1])
    view.select(first, extend=True)                           # two cells selected
    key(first, QtCore.Qt.Key_Return, QtCore.Qt.ControlModifier)
    assert all(x.state == "ok" and x.count for x in view.selected_cells)
    assert nb.namespace["c"] == 3 and nb.namespace["b"] == 2

    view.select(first)                                        # the ⋯ menu's Move up moves the selection
    view.select(nb.cells[nb.cells.index(first) - 1], extend=True)
    block = view.selected_cells
    k = nb.cells.index(block[0])
    view._cell_action(block[0], "up")
    assert nb.cells[k - 1:k + 1] == block
    w.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_notebook_keeps_the_widgets_of_cells_that_did_not_change(app):
    """Adding, deleting, moving a cell or undoing built every cell widget and plot again (most
    of a second with a few plots). A widget that still shows its cell is kept; one whose cell
    was replaced, retitled or rewritten from outside is built anew."""
    from ewald import settings
    from ewald.gui.app import MainWindow

    w = MainWindow(settings=settings.Settings())
    nb_path = os.path.join(os.path.dirname(__file__), "..", "..", "examples", "notebooks", "cu_md_trajectory.py")
    view = w.panel.open_notebook(nb_path, trusted=True)
    view.run_all()
    app.processEvents()
    nb = view.notebook
    before = {id(c): view.widget_for(c) for c in nb.cells}
    plots = [p for x in view.widgets for p in x.panels()]
    assert len(plots) >= 4
    made = []
    view.plotCreated.connect(made.append)

    def kept():
        return [c for c in nb.cells if view.widget_for(c) is before.get(id(c))]

    new = view.add_cell("code", "x = 1")
    assert len(kept()) == len(before) and view.widget_for(new) not in before.values()
    assert [x.cell for x in view.widgets] == nb.cells                       # in the notebook's order
    assert [view.cells_layout.itemAt(i).widget() for i in range(len(nb.cells))] == view.widgets
    assert made == [] and [p for x in view.widgets for p in x.panels()] == plots   # the plots were not rebuilt
    view.move_cells([new], -1)
    assert len(kept()) == len(before) and [x.cell for x in view.widgets] == nb.cells
    view.delete_cells([new])
    assert len(kept()) == len(before) == len(view.widgets)

    first, second, third = nb.cells[1], nb.cells[2], nb.cells[3]
    old = {c.id: view.widget_for(c) for c in (first, second, third)}
    first.source = first.source + "\n# changed by the AI"                    # rewritten from outside
    second.title = "renamed"
    third.collapsed = True
    view.rebuild()
    assert view.widget_for(first) is not old[first.id] and view.widget_for(second) is not old[second.id]
    assert view.widget_for(first).editor.toPlainText() == first.source
    assert view.widget_for(third) is old[third.id] and third.collapsed and old[third.id].content.isHidden()
    typed = view.widget_for(third)
    typed.editor.setPlainText(third.source + "\n")                           # typed into its own editor
    assert view.widget_for(third).fits(third)
    view.rebuild()
    assert view.widget_for(third) is typed

    kept_now = list(view.widgets)
    view.rebuild(fresh=True)
    assert not set(map(id, kept_now)) & set(map(id, view.widgets)) and [x.cell for x in view.widgets] == nb.cells
    view.undo()
    assert [x.cell for x in view.widgets] == nb.cells
    w.close()

def test_long_notebook_builds_the_cells_on_screen_first(app, tmp_path):
    """Opening a notebook of a few hundred cells built every cell widget at once (1.8 s for 212
    cells in the container). Cells past the first screens stand in (PendingCell) at about their
    height and are built as they scroll into view, or when something asks for their widget;
    running, saving and rebuilding work across stand-ins."""
    from ewald import settings
    from ewald.gui.app import MainWindow
    from ewald.gui.cell_widget import CellWidget, PendingCell

    path = tmp_path / "long.py"
    path.write_text("".join(f"# %%\nx{k} = {k}\n" if k % 4 else f"# %% [markdown]\n# Part {k}\n" for k in range(240)),
                    encoding="utf-8", newline="\n")
    w = MainWindow(settings=settings.Settings())
    w.resize(1200, 800)
    w.show()
    view = w.panel.open_notebook(str(path), trusted=True)
    app.processEvents()
    nb = view.notebook

    def built():
        return [x for x in view.widgets if isinstance(x, CellWidget)]

    assert [x.cell for x in view.widgets] == nb.cells
    assert 0 < len(built()) < 100 and isinstance(view.widgets[-1], PendingCell)
    assert view.widgets[0].editor is not None
    # what a notebook does to every widget passes over the stand-ins
    view.update_results()
    view.select(nb.cells[0])
    assert view.widget_for(nb.cells[-1], build=False) is view.widgets[-1]
    last = view.widget_for(nb.cells[-1])                       # asked for: built in its place
    assert isinstance(last, CellWidget) and view.widgets[-1] is last
    assert view.cells_layout.indexOf(last) == len(nb.cells) - 1
    assert last.editor.toPlainText() == nb.cells[-1].source

    count = len(built())
    bar = view.scroll.verticalScrollBar()
    bar.setValue(bar.maximum() // 2)
    for _ in range(5):
        app.processEvents()
    assert len(built()) > count                                # scrolled into view: built
    while bar.value() < bar.maximum() or any(isinstance(x, PendingCell) for x in view.widgets[:-1]):
        bar.setValue(bar.value() + view.scroll.viewport().height())
        for _ in range(3):
            app.processEvents()
        if bar.value() >= bar.maximum():
            break
    assert view.rebuild() is None and [x.cell for x in view.widgets] == nb.cells

    assert w.panel.open_notebook(str(path), trusted=True) is view   # the same file: its tab
    assert view.run_all()
    while view.running:
        app.processEvents()
    assert all(c.state == "ok" for c in nb.cells if c.kind == "code")
    nb.save(str(tmp_path / "saved.py"))
    from ewald.notebook import Notebook

    assert [c.source for c in Notebook.load(str(tmp_path / "saved.py")).cells] == [c.source for c in nb.cells]
    w.close()

def test_cell_type_switches_and_add_bar_like_jupyter(app, pipe):
    """+ Code, + Text, + Step (with Plugins), + View under the cells; Esc then M / Y turns a cell
    into text / code, A / B insert; the menu and the cell's ⋯ menu do the same; Ask AI about this cell."""
    from PySide6 import QtTest

    from ewald.gui.app import MainWindow

    w = MainWindow(pipe)
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    view = w.panel.view
    texts = [b.text() for b in view.add_bar.findChildren(QtWidgets.QPushButton)]
    assert texts == ["+ Code", "+ Text", "+ Step", "+ Plot"]
    view.step_menu.aboutToShow.emit()
    plugins = next(a for a in view.step_menu.actions() if a.text() == "Plugins").menu()
    assert any(a.text() == "Load plugin file…" for a in plugins.actions())

    cell = view.add_cell("code", "# Title")
    cw = view.widget_for(cell)
    QtTest.QTest.keyClick(cw.editor, QtCore.Qt.Key_Escape)
    assert view.current is cell                              # focus moved to the cell (command mode)
    QtTest.QTest.keyClick(cw, QtCore.Qt.Key_M)
    assert cell.kind == "markdown" and cell.source == "# Title"
    cw = view.widget_for(cell)
    assert not cw.view.isHidden() and cw.editor.isHidden()
    QtTest.QTest.keyClick(cw, QtCore.Qt.Key_Y)
    assert cell.kind == "code" and cell.state == "new"
    n = len(view.notebook.cells)
    QtTest.QTest.keyClick(view.widget_for(cell), QtCore.Qt.Key_B)
    i = view.notebook.cells.index(cell)
    assert len(view.notebook.cells) == n + 1 and view.current is view.notebook.cells[i + 1]
    view.select(cell)
    QtTest.QTest.keyClick(view.widget_for(cell), QtCore.Qt.Key_A)
    assert view.notebook.cells.index(cell) == i + 1 and view.current is view.notebook.cells[i]

    view.select(cell)
    acts = {a.text(): a for a in w.menuBar().findChildren(QtGui.QAction)}
    acts["Change cell to &text"].trigger()
    assert cell.kind == "markdown"
    acts["Change cell to c&ode"].trigger()
    assert cell.kind == "code"
    assert view.history.undo_label == "Change cell type"

    cw = view.widget_for(cell)
    menu = cw.findChild(QtWidgets.QToolButton, "cellMenu").menu()
    assert not menu.actions()   # filled when it first opens
    menu.aboutToShow.emit()
    names = [a.text() for a in menu.actions()]
    assert "Ask AI about this cell" in names and names.index("Cell type") < names.index("Ask AI about this cell")
    assert names[-1] == "Delete\tD, D"
    next(a for a in menu.actions() if a.text() == "Ask AI about this cell").trigger()
    app.processEvents()
    assert w.ask_dock.isVisible() and "# Title" in w.ask_panel.input.toPlainText()
    w.close()

def test_step_cells_edit_in_python_only(app, cu_fcc):
    """The owner dropped the step form ("python만으로 가자", D83): a step cell's header has Python
    and no Form button, a new step and View › Edit step open its code, and running edited code
    replaces the step."""
    from ewald.gui.app import MainWindow

    w = MainWindow(Pipeline(StaticSource([cu_fcc])))
    w.show()
    w.panel.add_modifier(mods.CoordinationAnalysis(cutoff=3.0))
    app.processEvents()
    view = w.panel.view
    cell = view.current
    cw = view.widget_for(cell)
    texts = [b.text() for b in cw.findChildren(QtWidgets.QToolButton)]
    assert "Python" in texts and "Form" not in texts
    assert not hasattr(cw, "form_button") and not hasattr(cw, "form_page")
    assert cw.editor.isVisible() and cw.code_button.isChecked()          # a new step shows its code
    cw.show_code(False)
    assert not cw.editor.isVisible() and not cw.code_button.isChecked()
    w.panel.show_step(cell.modifier)                                      # View › Edit step
    assert cw.editor.isVisible() and "cutoff=3" in cw.editor.toPlainText()
    cw.editor.setPlainText(cell.source.replace("cutoff=3.0", "cutoff=2.8"))
    view.run(cell)
    for _ in range(250):
        app.processEvents()
        if cell.state not in ("new", "queued", "running"):
            break
        QtCore.QThread.msleep(20)
    steps = [m for m in view.notebook.pipeline.modifiers if isinstance(m, mods.CoordinationAnalysis)]
    assert cell.state == "ok", (cell.state, cell.outputs)
    assert len(steps) == 1 and steps[0].cutoff == 2.8
    w.close()

def test_steps_follow_the_data(cu_fcc):
    """Insert › Step: why a step cannot run on the data, and what goes in before it."""
    from ewald.gui.pipeline_panel import prepare_step, step_unavailable

    pipe = Pipeline(StaticSource([cu_fcc, cu_fcc]))
    assert step_unavailable(mods.MeanSquaredDisplacement(), cu_fcc, pipe) is None
    assert "single frame" in step_unavailable(mods.MeanSquaredDisplacement(), cu_fcc, Pipeline(StaticSource(cu_fcc)))
    assert "grid" in step_unavailable(mods.CreateIsosurface(), cu_fcc, pipe)
    assert "vector" in step_unavailable(mods.VectorVis(), cu_fcc, pipe)
    assert "orientations" in step_unavailable(mods.GrainSegmentation(), cu_fcc, pipe)
    assert "Selection" in step_unavailable(mods.FreezeProperty(), cu_fcc, pipe)
    added = prepare_step(mods.BondAngleDistribution(), cu_fcc)
    assert [type(m).__name__ for m in added] == ["CreateBonds", "BondAngleDistribution"]
    srtio3 = cu_fcc.copy()
    types = np.array(["Sr"] * srtio3.count, dtype=object)
    types[: srtio3.count // 2] = "O"
    types[:4] = "Ti"
    srtio3.particles["Particle Type"] = types
    poly = prepare_step(mods.CoordinationPolyhedra(), srtio3)[0]
    assert poly.center_types == ["Ti"]                   # the smaller cation of the compound
    assert step_unavailable(mods.CoordinationPolyhedra(), srtio3, pipe) is None
    assert "center" in step_unavailable(mods.CoordinationPolyhedra(), cu_fcc, pipe)

def test_second_start_hands_links_to_the_running_ewald(app):
    """ewald-gui started by a browser while EWALD runs passes the link over the local socket."""
    import subprocess
    import sys

    from ewald.gui import links

    got = []
    server = links.LinkServer(got.append)
    assert server.listening
    try:
        code = ("import sys; from ewald.gui.links import forward; "
                "sys.exit(0 if forward(['ewald://open?location=fakeloc%3A9']) else 3)")
        proc = subprocess.Popen([sys.executable, "-c", code])
        deadline = QtCore.QDeadlineTimer(20000)
        while proc.poll() is None and not deadline.hasExpired():
            app.processEvents(QtCore.QEventLoop.AllEvents, 50)
        app.processEvents()
        assert proc.wait(5) == 0 and got == ["ewald://open?location=fakeloc%3A9"]
        assert not links.LinkServer(got.append).listening      # one listener per user
    finally:
        server.close()
    assert not links.forward(["ewald://open?location=fakeloc%3A9"], timeout_ms=300)

def test_notebook_status_drops_parts_instead_of_clipping(app):
    from ewald.gui.notebook_toolbar import _ElidedLabel

    label = _ElidedLabel("3 steps · not saved")
    fm = label.fontMetrics()
    label.resize(fm.horizontalAdvance("3 steps · not saved") + 4, 20)
    assert label.shown_text() == "3 steps · not saved"
    label.resize(fm.horizontalAdvance("3 steps") + 4, 20)
    assert label.shown_text() == "3 steps"           # not "3 st…ved"
    label.resize(4, 20)
    assert label.shown_text() == ""

def test_running_cell_shows_its_output_and_progress_bar_live(app, tmp_path, monkeypatch):
    """What a cell prints and its progress bars appear while it runs (a long download used to
    look frozen until it finished); afterwards the bar is full and the text is complete."""
    import ewald.gui.notebook_panel as npn
    from ewald import settings
    from ewald.gui.app import MainWindow
    from ewald.gui.cell_outputs import ProgressOutput
    from ewald.notebook import Notebook

    nb = Notebook.from_py("# %%\nimport time\nfrom ewald.progress import progress\nprint('start')\n"
                          "for i in progress(range(10), desc='steps', mininterval=0):\n    time.sleep(0.15)\n"
                          "print('end')\n")
    nb.save(tmp_path / "live.ipynb")
    s = settings.Settings()
    s["python.run_notebooks"] = "never"
    w = MainWindow(settings=s)
    monkeypatch.setattr(npn, "CONFIRM_UNSAVED", False)
    monkeypatch.setattr("ewald.gui.notebook_runner.CELL_BUDGET", 0.05)
    try:
        view = w.open_notebook(str(tmp_path / "live.ipynb"))
        view.run(view.notebook.cells[0])
        assert view.running
        assert not view.wait(0.8)                                      # still running ...
        area = view.widget_for(view.notebook.cells[0]).outputs
        bars = [x for x in area._widgets if isinstance(x, ProgressOutput)]
        assert bars and 0 < bars[0].bar.value() < bars[0].bar.maximum()   # ... and the bar is moving
        assert any(getattr(x, "text", lambda: "")() == "start" for x in area._widgets)
        assert view.wait(30)
        bars = [x for x in area._widgets if isinstance(x, ProgressOutput)]
        assert len(bars) == 1 and bars[0].bar.value() == bars[0].bar.maximum()
        assert "steps" in bars[0].label.text() and "10/10" in bars[0].label.text()
        assert [o.kind for o in view.notebook.cells[0].outputs] == ["text", "rich", "text"]
    finally:
        w.close()

def test_rich_outputs_render_in_cells(app):
    """HTML (a pandas-style table), Markdown, LaTeX and SVG outputs are drawn, not shown as text."""
    from PySide6 import QtCore

    from ewald.gui.cell_outputs import OutputArea
    from ewald.notebook import Cell, Notebook

    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20"><rect width="40" height="20" fill="red"/></svg>'
    nb = Notebook([Cell("from IPython.display import HTML, Markdown, Math, SVG, display\n"
                        "display(HTML('<table><tr><td>Cu</td><td>4</td></tr></table>'))\n"
                        "display(Markdown('**bold**'))\ndisplay(Math(r'\\alpha^2'))\n"
                        f"display(SVG({svg!r}))\n")])
    assert nb.run_all(), nb.cells[0].outputs
    assert [o.kind for o in nb.cells[0].outputs] == ["rich"] * 4
    area = OutputArea(live=False)
    area.resize(400, 300)
    area.set_outputs(nb.cells[0].outputs)
    table, md, latex, picture = area._widgets
    assert isinstance(table, QtWidgets.QScrollArea)          # a table scrolls sideways, never cut off
    html = table.widget()
    assert html.textFormat() == QtCore.Qt.RichText and "<table>" in html.text()
    assert md.textFormat() == QtCore.Qt.MarkdownText
    assert latex.objectName() == picture.objectName() == "cellImage"       # mathtext and SVG as pictures
    assert len(area._images) == 2 and all(not pix.isNull() for _, pix in area._images)

def test_long_cell_output_scrolls_and_the_rule_folds_it(app, monkeypatch):
    """Output longer than python.output_scroll_after scrolls in a box python.output_box_lines
    tall (Jupyter's scrolled output). The rule beside the outputs is Jupyter's output prompt: a
    click (Shift+O) shows every line or scrolls again, also a shorter output by hand; a click on
    one shorter than the box, a double-click or O hides the outputs. A traceback shows its end, a
    running cell's log follows its newest line, and 0 scrolls nothing by itself."""
    from PySide6 import QtTest

    from ewald.gui import theme
    from ewald.gui.cell_widget import CellWidget
    from ewald.gui.code_editor import OutputText
    from ewald.notebook import Cell, Notebook

    def pump(wait=False):
        if wait:   # a single click waits out the double-click interval
            QtTest.QTest.qWait(QtWidgets.QApplication.doubleClickInterval() + 50)
        for _ in range(5):
            app.processEvents()

    def click(rule, double=False):
        if double:
            QtTest.QTest.mouseDClick(rule, QtCore.Qt.LeftButton, pos=QtCore.QPoint(3, 5))
        else:
            QtTest.QTest.mouseClick(rule, QtCore.Qt.LeftButton, pos=QtCore.QPoint(3, 5))
        pump(wait=True)

    monkeypatch.setattr(OutputText, "scroll_after", 50)
    monkeypatch.setattr(OutputText, "box_lines", 20)
    nb = Notebook([Cell("for i in range(100):\n    print('step', i)"), Cell("print('\\n'.join(map(str, range(30))))"),
                   Cell("print('short')"), Cell("def f(n):\n    return f(n - 1) if n else 1/0\nf(30)")])
    nb.run_all(stop_on_error=False)
    theme.apply(app, "graphite", font_size=12)
    cells = [CellWidget(nb, c) for c in nb.cells]
    for w in cells:
        w.resize(480, 600)
        w.show()
    pump()
    w = cells[0]
    text, rule = w.outputs.texts()[0], w.outputs.rule
    ls = text.fontMetrics().lineSpacing()
    assert text.line_count() == 100 and text.is_scrolled()
    assert text.height() < 22 * ls and text.verticalScrollBar().maximum() > 0
    assert rule.property("state") == "scrolled" and "100 lines" in rule.toolTip()
    click(rule)
    assert text.height() > 99 * ls and rule.property("state") == "expanded"
    click(rule)
    assert text.height() < 22 * ls and rule.property("state") == "scrolled"
    w.setFocus()
    QtTest.QTest.keyClick(w, QtCore.Qt.Key_O, QtCore.Qt.ShiftModifier)   # Jupyter's command keys
    pump()
    assert text.height() > 99 * ls
    QtTest.QTest.keyClick(w, QtCore.Qt.Key_O)
    pump()
    assert w.outputs.hidden and not text.isVisible() and rule.property("state") == "hidden"
    assert "100 lines" in w.outputs.hidden_note.text() and w.outputs.hidden_note.isVisible()
    w.outputs.hidden_note.click()
    pump()
    assert text.isVisible() and not w.outputs.hidden_note.isVisible()
    click(rule, double=True)                       # a double-click hides, without a click first
    assert w.outputs.hidden and text.height() > 99 * ls
    click(rule)
    assert not w.outputs.hidden

    mid = cells[1].outputs                          # 30 lines: whole, but can be scrolled by hand
    assert mid.rule.property("state") == "expanded" and not mid.is_scrolled()
    assert nb.cells[1].scrolled is None
    click(mid.rule)
    assert mid.is_scrolled() and mid.texts()[0].height() < 22 * ls
    assert nb.cells[1].scrolled is True             # kept on the cell: saved as Jupyter's `scrolled`
    click(short_rule := cells[2].outputs.rule)
    assert nb.cells[2].outputs_hidden               # and Jupyter's `collapsed`
    again = CellWidget(nb, nb.cells[1]), CellWidget(nb, nb.cells[2])   # a reopened notebook shows them so
    for a in again:
        a.resize(480, 600)
        a.show()
    pump()
    assert again[0].outputs.is_scrolled() and again[1].outputs.hidden and again[1].outputs.hidden_note.isVisible()
    click(short_rule)

    short = cells[2].outputs                        # shorter than the box: a click hides it
    assert short.rule.property("state") == "short" and not short.can_scroll()
    click(short.rule)
    assert short.hidden and "(1 line)" in short.hidden_note.text()
    click(short.rule)
    assert not short.hidden

    box = cells[3].outputs._widgets[-1]             # an error: its traceback is folded until asked for (D117)
    assert cells[3].outputs.texts() == [] and box.trace.isHidden()
    box.set_expanded(True)
    pump()
    err = cells[3].outputs.texts()[0]
    bar = err.verticalScrollBar()
    if err.is_scrolled():
        assert bar.value() == bar.maximum() > 0
    err.set_scrolled(True)
    pump()
    assert err.objectName() == "cellError" and bar.value() == bar.maximum() > 0

    log = OutputText("line 0")   # a running cell printing: the box follows the newest line
    log.resize(400, 100)
    log.show()
    for n in range(1, 60):
        log.setText(log.text() + f"\nline {n}")
    pump()
    assert log.is_scrolled() and log.verticalScrollBar().value() == log.verticalScrollBar().maximum() > 0
    log.verticalScrollBar().triggerAction(QtWidgets.QAbstractSlider.SliderToMinimum)   # scrolled up: stays
    pump()
    log.setText(log.text() + "\nline 60")
    pump()
    assert log.verticalScrollBar().value() == 0

    monkeypatch.setattr(OutputText, "scroll_after", 0)   # Preferences: nothing scrolls by itself
    w.outputs.set_scrolled(None)
    pump()
    assert not text.is_scrolled() and text.height() > 99 * ls
    for x in (*cells, log):
        x.close()

def test_cell_code_and_output_never_overlap(app):
    """The editor and the outputs are as tall as their laid-out text in the font the style
    sheet gives them, also after that font changes (Windows at 200 %, the font size preference),
    and a traceback's unbreakable rule wraps instead of cutting the last lines off. The outputs
    sit in their own area (cellOutput) in a monospaced font."""
    from PySide6 import QtCore, QtGui

    from ewald.gui import theme
    from ewald.gui.cell_widget import CellWidget
    from ewald.gui.code_editor import OutputText
    from ewald.notebook import Cell, Notebook

    def pump():
        for _ in range(5):
            app.processEvents()

    def text_height(w):
        doc = w.document()
        return sum(w.blockBoundingRect(doc.findBlockByNumber(i)).height() for i in range(doc.blockCount())) \
            + 2 * doc.documentMargin()

    before = app.styleSheet()
    nb = Notebook([Cell("for i in range(3):\n    print('step', i)\nprint('-' * 200)\n1/0")])
    nb.run_all(stop_on_error=False)
    try:
        theme.apply(app, "graphite", font_size=12)
        w = CellWidget(nb, nb.cells[0])
        w.resize(420, 400)
        w.show()
        pump()
        box = w.outputs._widgets[1]   # the error: cause first, the traceback opened here (D117)
        assert box.cause.toPlainText() == "ZeroDivisionError: division by zero"
        box.set_expanded(True)
        pump()
        outs = [w.outputs._widgets[0], box.trace]
        assert [o.objectName() for o in outs] == ["cellText", "cellError"]
        assert all(isinstance(o, OutputText) for o in outs)
        assert all(QtGui.QFontInfo(t.font()).fixedPitch() for t in (w.editor, *outs))   # not the UI font
        assert w.content.objectName() == "cellContent" and w.outputs.testAttribute(QtCore.Qt.WA_StyledBackground)
        for size in (12, 20):     # a bigger font after the widgets exist: measured again
            theme.apply(app, "graphite", font_size=size)
            pump()
            for t in (w.editor, *outs):
                assert t.viewport().height() + 1 >= text_height(t), (size, t.objectName())
            top = w.outputs.mapTo(w, QtCore.QPoint(0, 0)).y()
            assert w.editor.mapTo(w, QtCore.QPoint(0, w.editor.height())).y() <= top
        assert "ZeroDivisionError: division by zero" in outs[1].text()
        w.close()
    finally:
        app.setStyleSheet(before)

def test_console_shares_the_notebook_namespace(app, tmp_path, monkeypatch):
    """The Python console runs in the notebook's IPython namespace: a cell's variables are there
    and what the console defines is seen by the next cell, without copying."""
    import ewald.gui.notebook_panel as npn
    from ewald import settings
    from ewald.gui.app import MainWindow
    from ewald.notebook import Notebook

    pytest.importorskip("qtconsole")
    nb = Notebook.from_py("# %%\nfrom_cell = 41\n\n# %%\nboth = from_cell + from_console\n")
    nb.save(tmp_path / "ns.ipynb")
    s = settings.Settings()
    s["python.run_notebooks"] = "never"
    w = MainWindow(settings=s)
    monkeypatch.setattr(npn, "CONFIRM_UNSAVED", False)
    monkeypatch.setattr("ewald.gui.notebook_runner.CELL_BUDGET", None)
    try:
        view = w.open_notebook(str(tmp_path / "ns.ipynb"))
        view.run(view.notebook.cells[0])
        con = w.console.widget()
        w._push_console()
        shell = con.shell
        assert shell.user_ns is view.notebook.namespace and shell.user_ns["from_cell"] == 41
        shell.run_cell("from_console = 1")
        assert view.notebook.run_cell(1) and view.notebook.namespace["both"] == 42
        assert "viewer" in shell.user_ns_hidden                     # console helpers stay out of %who
    finally:
        w.close()

def test_console_kernel_prints_no_debugger_warning(app, monkeypatch):
    """ipykernel imports debugpy, whose frozen-modules check printed four "Debugger warning"
    lines at every start on Windows; the console turns that check off before the import."""
    import os

    from ewald.gui.console import make_console

    pytest.importorskip("qtconsole")
    monkeypatch.setenv("PYDEVD_DISABLE_FILE_VALIDATION", "x")   # restored after the test
    monkeypatch.delenv("PYDEVD_DISABLE_FILE_VALIDATION")
    con = make_console({}, lambda *a: None)
    try:
        assert os.environ.get("PYDEVD_DISABLE_FILE_VALIDATION") == "1"
    finally:
        con.close()

def test_restart_keeps_outputs_and_restart_and_clear_drops_them(app):
    """Restart clears the namespace but keeps the outputs, as in Jupyter; the Restart button's
    menu and Notebook › Restart & clear outputs also remove them."""
    from ewald.gui.app import MainWindow

    w = MainWindow()
    w.panel.new_notebook()
    view = w.panel.view
    cell = view.add_cell("code", "x = 41\nprint('hello')\nx + 1")
    view.run(cell)
    view.wait()
    assert [o.kind for o in cell.outputs] == ["text", "value"] and cell.state == "ok"
    view.restart()
    assert "x" not in view.notebook.namespace and cell.state == "stale"
    assert [o.kind for o in cell.outputs] == ["text", "value"]
    assert view.widget_for(cell).outputs.outputs == cell.outputs
    assert [a.text() for a in view.toolbar.restart_button.menu().actions()] == ["Restart && clear outputs"]
    view.toolbar.restart_button.menu().actions()[0].trigger()
    assert cell.outputs == [] and not view.widget_for(cell).outputs.outputs
    labels = [a.text() for a in w.notebook_menu.actions()]
    assert labels[labels.index("&Restart") + 1] == "Restart && cl&ear outputs"
    w.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_next_notebook_does_not_inherit_the_previous_ones_bond_table(app, tmp_path):
    """MgB2 opened first, TiO2 next: the Display panel shows Ti-O bonds, not Mg-B (the window's style
    seeds an untouched view, but only with settings for the new structure's elements)."""
    from ase import Atoms
    from ase.io import write

    from ewald import settings
    from ewald.gui.app import MainWindow

    mgb2 = Atoms("MgB2", scaled_positions=[(0, 0, 0), (1 / 3, 2 / 3, 0.5), (2 / 3, 1 / 3, 0.5)],
                 cell=[[3.08, 0, 0], [-1.54, 2.667, 0], [0, 0, 3.52]], pbc=True)
    write(tmp_path / "POSCAR.MgB2", mgb2, format="vasp")
    u = 0.305   # rutile
    tio2 = Atoms("Ti2O4", scaled_positions=[(0, 0, 0), (.5, .5, .5), (u, u, 0), (1 - u, 1 - u, 0),
                                            (.5 + u, .5 - u, .5), (.5 - u, .5 + u, .5)], cell=[4.59, 4.59, 2.96], pbc=True)
    write(tmp_path / "POSCAR.TiO2", tio2, format="vasp")
    (tmp_path / "mgb2.py").write_text(f"# %%\nfrom ewald import load, view\npipe = load({str(tmp_path / 'POSCAR.MgB2')!r})\n"
                                      '\n# %%\nview(pipe, colors={"Mg": "#f2a33a", "B": "#3a6fd9"}, bonds=True)\n')
    (tmp_path / "tio2.py").write_text(f"# %%\nfrom ewald import load\npipe = load({str(tmp_path / 'POSCAR.TiO2')!r})\n")
    w = MainWindow(settings=settings.Settings())
    first = w.panel.open_notebook(str(tmp_path / "mgb2.py"), trusted=True)
    first.run_all()
    app.processEvents()
    assert any({a, b} == {"Mg", "B"} for a, b, *_ in w.style.bond_pairs)
    second = w.panel.open_notebook(str(tmp_path / "tio2.py"), trusted=True)
    second.run_all()
    app.processEvents()
    names = {s for a, b, *_ in w.style.bond_pairs for s in (a, b)}
    assert names and names <= {"Ti", "O"}, w.style.bond_pairs
    pipe = second.notebook.pipeline
    assert not {"Mg", "B"} & set(pipe.view.colors) and not pipe.view.bond_pairs
    w.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_new_notebook_starts_from_the_default_view_not_the_previous_tabs(app, tmp_path):
    """A radius scale, theme or color set in one notebook (View tab or view cell) does not reach the
    next notebook: an untouched view starts from Preferences' defaults; going back keeps the first's."""
    from ase.build import bulk
    from ase.io import write

    from ewald import settings
    from ewald.gui.app import MainWindow
    from ewald.view3d import STYLE_PRESETS

    write(tmp_path / "POSCAR.NaCl", bulk("NaCl", "rocksalt", a=5.64), format="vasp")
    write(tmp_path / "POSCAR.Si", bulk("Si", "diamond", a=5.43), format="vasp")
    for name, path in (("a", "POSCAR.NaCl"), ("b", "POSCAR.Si"), ("c", "POSCAR.Si")):
        (tmp_path / f"{name}.py").write_text(f"# %%\nfrom ewald import load\npipe = load({str(tmp_path / path)!r})\n",
                                             encoding="utf-8", newline="\n")
    s = settings.Settings()
    s["bonds.radius"] = 0.2
    w = MainWindow(settings=s)
    first = w.panel.open_notebook(str(tmp_path / "a.py"), trusted=True)
    first.run_all()
    app.processEvents()
    w.style.radius_scale, w.style.type_colors["Na"] = 1.3, (0.1, 0.9, 0.1)   # the user's edits in the View tab
    w.style.apply_theme("VESTA", w.data.types)
    w._style_changed()
    assert first.notebook.pipeline.view.radius_scale == 1.3
    second = w.panel.open_notebook(str(tmp_path / "b.py"), trusted=True)
    second.run_all()
    app.processEvents()
    default = STYLE_PRESETS[s["viewport.style_preset"]][0]
    assert w.style.radius_scale == default and not w.style.theme and w.style.bond_radius == 0.2
    v = second.notebook.pipeline.view
    assert v.radius_scale == default and v.theme is None and not v.colors
    w.style.radius_scale = 0.9     # an edit in the second notebook stays there too
    w._style_changed()
    w.panel.tabs.setCurrentWidget(first)
    app.processEvents()
    w.recompute()
    app.processEvents()
    assert w.style.radius_scale == 1.3 and w.style.theme == "VESTA"
    w.panel.tabs.setCurrentWidget(second)
    app.processEvents()
    w.recompute()
    app.processEvents()
    assert w.style.radius_scale == 0.9
    third = w.panel.open_notebook(str(tmp_path / "c.py"), trusted=True)
    third.run_all()
    app.processEvents()
    assert w.style.radius_scale == default
    w.close()

def test_notebook_tab_drag_stays_inside_the_tab_row(app):
    """A dragged notebook tab stops at the ends of the visible row (and before the scroll
    arrows), instead of following the mouse into the hidden area; reordering still works."""
    from PySide6.QtTest import QTest

    from ewald.gui.notebook_tabs import NotebookTabs

    def drag(bar, index, dx, dy=0):
        start = bar.tabRect(index).center()
        QTest.mousePress(bar, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, start)
        moving = []
        for step in range(0, dx + (1 if dx > 0 else -1) * 30, 30 if dx > 0 else -30)[1:]:  # mouse-like steps
            point = QtCore.QPointF(start.x() + step, start.y() + dy)
            event = QtGui.QMouseEvent(QtCore.QEvent.MouseMove, point, bar.mapToGlobal(point),
                                      QtCore.Qt.NoButton, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
            QtWidgets.QApplication.sendEvent(bar, event)
            app.processEvents()
            moving = [w.geometry() for w in bar.findChildren(QtWidgets.QWidget)
                      if w.parent() is bar and w.isVisible()
                      and not isinstance(w, QtWidgets.QAbstractButton)]
        QTest.mouseRelease(bar, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, point.toPoint())
        app.processEvents()
        return moving[0] if moving else None

    tabs = NotebookTabs()
    tabs.resize(400, 200)
    for name in "abc":
        tabs.addTab(QtWidgets.QLabel(name), f"notebook {name}")
    tabs.show()
    QTest.qWaitForWindowExposed(tabs)
    bar = tabs.bar
    grab = 2  # Qt's moving-tab widget overlaps the tab by a pixel on each side

    rect = drag(bar, 0, 5 * bar.width(), dy=300)
    assert rect is not None and rect.right() <= bar.width() - 1 + grab
    assert [bar.tabText(i) for i in range(3)] == ["notebook b", "notebook c", "notebook a"]
    rect = drag(bar, 2, -5 * bar.width())
    assert rect is not None and rect.left() >= -grab
    assert [bar.tabText(i) for i in range(3)] == ["notebook a", "notebook b", "notebook c"]

    for name in "defghijk":   # more tabs than fit: the scroll arrows show at the right end
        tabs.addTab(QtWidgets.QLabel(name), f"notebook {name}")
    app.processEvents()
    arrows = [b for b in bar.findChildren(QtWidgets.QToolButton) if b.isVisible() and b.parent() is bar]
    assert arrows
    rect = drag(bar, 0, 5 * bar.width(), dy=300)
    assert rect is not None and rect.right() <= min(b.x() for b in arrows) - 1 + grab
    tabs.close()
    tabs.deleteLater()

def test_inserting_a_cell_retitles_the_notebook_tab(app):
    """``NotebookView._insert`` emits ``titleChanged`` (it used to return before the emit)."""
    from ewald.gui.app import MainWindow

    w = MainWindow()
    w.panel.new_notebook()
    view = w.panel.view
    seen = []
    view.titleChanged.connect(lambda: seen.append(1))
    view.add_cell("code", "x = 1")
    assert seen
    w.close()


def test_each_notebook_edit_is_one_undo_step_and_tells_the_window(app, monkeypatch):
    """Every edit path (the cell keys and menus, and the AI chat's notebook tools) is one undo entry
    with its own label, keeps the cell widgets in the notebook's order and retitles the tab. Pins
    the behavior the notebook class split (refactor S3, one edit transaction) must keep."""
    import ewald.gui.notebook_panel as npn
    from ewald import settings
    from ewald.gui.app import MainWindow
    from ewald.gui.window_links import NotebookBridge
    from ewald.notebook import Cell

    monkeypatch.setattr(npn, "CONFIRM_UNSAVED", False)
    w = MainWindow(settings=settings.Settings())
    try:
        view = w.panel.new_notebook()
        nb = view.notebook
        titles = []
        view.titleChanged.connect(lambda: titles.append(1))

        def edit(label, fn):
            entries, n = len(view.history._undo), len(titles)
            fn()
            assert view.history.undo_label == label and len(view.history._undo) == entries + 1, label
            assert len(titles) > n, label
            assert [x.cell for x in view.widgets] == nb.cells, label

        edit("Insert cell", lambda: view.add_cell("code", "a = 1"))
        a = view.current
        edit("Insert cell", lambda: view._cell_action(a, "after"))
        b = view.current
        b.source = "b = 2"
        edit("Change cell type", lambda: view.set_kind(b, "markdown"))
        edit("Move cell", lambda: view.move_cells([b], -1))
        view.select(a)
        view.copy_cells([a])
        edit("Paste cells", lambda: view.paste_cells())
        edit("Merge cells", lambda: view.merge_cells([a, nb.cells[nb.cells.index(a) + 1]]))
        edit("Delete cell", lambda: view.delete_cells([b]))
        edit("Undo delete", view.undelete)
        edit("Move cell", lambda: view.move_cells_to([nb.cells[-1]], 0))   # dragged by its card

        bridge = NotebookBridge(w, nb)
        cell = Cell("c = 3")
        nb.insert(len(nb.cells), cell)
        edit("AI: insert cell", lambda: bridge.changed(nb, "AI: insert cell", cell))
        assert view.current is cell
        assert view.undo() == "AI: insert cell" and cell not in nb.cells
        assert [x.cell for x in view.widgets] == nb.cells
    finally:
        w.close()


def test_cells_built_during_a_run_show_its_marks(app, tmp_path, monkeypatch):
    """A long notebook's cells off screen stand in (PendingCell) until they are needed. One built
    while the cells run, or kept across a rebuild meanwhile, shows the run's marks (waiting or
    running) like the cells built before it; after the run every cell shows its result."""
    import time

    import ewald.gui.notebook_panel as npn
    from ewald import settings
    from ewald.gui.app import MainWindow
    from ewald.gui.cell_widget import CellWidget, PendingCell

    path = tmp_path / "long.py"
    path.write_text("# %%\nimport threading, time\ngate = threading.Event()\n\n"
                    "# %%\nwhile not gate.is_set():\n    time.sleep(0.01)\n\n"
                    + "".join(f"# %%\nx{k} = {k}\n" for k in range(80)), encoding="utf-8", newline="\n")
    monkeypatch.setattr(npn, "CONFIRM_UNSAVED", False)
    w = MainWindow(settings=settings.Settings())
    w.resize(1000, 600)
    w.show()
    try:
        view = w.panel.open_notebook(str(path), trusted=True)
        app.processEvents()
        nb = view.notebook
        loop, last = nb.cells[1], nb.cells[-1]
        assert isinstance(view.widget_for(last, build=False), PendingCell)
        monkeypatch.setattr("ewald.gui.notebook_runner.CELL_BUDGET", 0.1)

        def until(test, timeout=10.0):
            end = time.monotonic() + timeout
            while not test() and time.monotonic() < end:
                app.processEvents(QtCore.QEventLoop.AllEvents, 20)
            return test()

        view.run_all()
        assert until(lambda: view.run_state.now is loop)
        built = view.widget_for(last)                              # built while the cells run
        assert isinstance(built, CellWidget) and built.property("state") == "queued"
        middle = nb.cells[40]
        view.rebuild()                                             # e.g. the AI inserted a cell
        assert view.widget_for(loop).property("state") == "running"
        assert view.widget_for(last).property("state") == "queued"
        assert view.widget_for(middle).property("state") == "queued"
        nb.namespace["gate"].set()
        assert view.wait(30)
        assert all(c.state == "ok" for c in nb.cells)
        assert all(view.widget_for(c).property("state") == "ok" for c in (loop, middle, last))
    finally:
        w.close()


def test_session_edit_sends_redraw_undo_recompute_and_title_once(app):
    """NotebookSession.edit: one redraw, one undo entry, the pipeline signal and the title when the
    block ends; a nested edit hands its part to the outer one; cancel or an error sends nothing."""
    from ewald.gui.notebook_session import NotebookSession
    from ewald.notebook import Cell, Notebook

    nb = Notebook.from_py("# %%\na = 1\n")
    s = NotebookSession(nb)
    got = []
    s.cellsChanged.connect(lambda c: got.append(("cells", c)))
    s.changed.connect(lambda: got.append("changed"))
    s.pipelineReplaced.connect(lambda p: got.append("replaced"))
    s.titleChanged.connect(lambda: got.append("title"))

    new = Cell("b = 2")
    with s.edit("Insert cell", select=new):
        nb.insert(1, new)
    assert got == [("cells", new), "title"] and s.history.undo_label == "Insert cell"

    got.clear()
    with s.edit("Outer") as e:
        nb.cells[0].source = "a = 3"
        with s.edit("Inner", recompute=True, select=new):
            nb.cells[1].source = "b = 4"
        assert got == []                                   # nothing until the outer edit ends
        assert e.recompute and e.select is new
    assert got == [("cells", new), "changed", "title"]
    assert s.history.undo_label == "Outer" and len(s.history._undo) == 2

    got.clear()
    with s.edit("Nothing") as e:
        e.cancel()
    with pytest.raises(ValueError):
        with s.edit("Broken"):
            raise ValueError
    assert got == [] and s.history.undo_label == "Outer"

    with s.edit("Typed", merge="k", redraw=False):
        nb.cells[0].source = "a = 5"
    with s.edit("Typed", merge="k", redraw=False):
        nb.cells[0].source = "a = 6"
    assert got == ["title", "title"] and len(s.history._undo) == 3   # merged into one entry

    got.clear()
    nb.run_all()                                           # binds no pipeline: nothing replaced
    with s.edit("Run cell", recompute=True, before=object()):
        pass
    assert got == [("cells", None), "changed", "title"]


def test_cell_list_marks_only_the_current_and_selected_cells(app, monkeypatch):
    """CellList.mark_selection touches only the widgets whose marks change, and the marks stay
    right across a range selection, a single selection, a rebuild that drops the marked cell
    and stand-ins built later."""
    import ewald.gui.notebook_panel as npn
    from ewald import settings
    from ewald.gui.app import MainWindow
    from ewald.gui.cell_list import CellList

    monkeypatch.setattr(npn, "CONFIRM_UNSAVED", False)
    monkeypatch.setattr(CellList, "LAZY_CELLS", 3)
    monkeypatch.setattr(CellList, "EAGER_PIXELS", 0)
    w = MainWindow(settings=settings.Settings())
    try:
        view = w.panel.new_notebook()
        nb = view.notebook
        for k in range(8):
            view.add_cell("code", f"x{k} = {k}")
        view.rebuild(fresh=True)                                  # most cells stand in now
        cells = nb.cells

        def marks():
            return {i: (bool(x.property("current")), bool(x.property("selected")))
                    for i, x in enumerate(view.widgets) if not getattr(x, "pending", False)}

        def check():
            sel = view.selected_cells
            for i, (cur, selected) in marks().items():
                assert cur == (cells[i] is view.current), i
                assert selected == (len(sel) > 1 and cells[i] in sel), i

        view.select(cells[2])
        view.select(cells[5], extend=True)                        # builds nothing: stand-ins stay
        check()
        for c in cells[2:6]:
            view.widget_for(c)                                    # built later: presented as selected
        check()
        assert sum(sel for _, sel in marks().values()) == 4
        view.select(cells[1])
        check()
        assert sum(sel for _, sel in marks().values()) == 0
        calls = []
        x = view.widget_for(cells[7])
        monkeypatch.setattr(type(x), "set_current", lambda self, on, f=type(x).set_current: (calls.append(self), f(self, on)))
        view.select(cells[2])
        assert view.widget_for(cells[2], build=False) in calls and len(set(calls)) <= 2   # not all eight
        view.delete_cells([cells[2]])                             # the marked widget goes
        cells = nb.cells
        check()
    finally:
        w.close()


def test_runner_runs_one_run_at_a_time_and_says_when_it_ends(app, monkeypatch):
    """NotebookRunner (S5 of D112): a quick run ends before execute() returns; a long one goes on
    in the background, refuses a second run, reports its cells and ends with run_state cleared."""
    import threading

    from ewald.gui.notebook_runner import NotebookRunner
    from ewald.notebook import Notebook
    from ewald.notebook_run import RunState

    nb = Notebook.from_py("# %%\nx = 1\n\n# %%\ny = x + 1\n")
    runner = NotebookRunner(nb, RunState())
    seen = []
    runner.begun.connect(lambda: seen.append("begun"))
    runner.runningChanged.connect(lambda on: seen.append(("running", on)))
    runner.ended.connect(lambda before: seen.append(("ended", before)))
    runner.cellStarted.connect(lambda c: seen.append(("start", nb.cells.index(c))))
    runner.cellEnded.connect(lambda c: seen.append(("end", nb.cells.index(c))))

    monkeypatch.setattr("ewald.gui.notebook_runner.CELL_BUDGET", None)
    assert runner.execute(nb.run_all, "before", lambda: seen.append("then"), marked=nb.cells)
    app.processEvents()
    assert seen == ["begun", ("running", False), ("ended", "before"), "then"]
    assert nb.namespace["y"] == 2 and not runner.running and runner.run_state.now is None

    seen.clear()
    monkeypatch.setattr("ewald.gui.notebook_runner.CELL_BUDGET", 0.05)
    go = threading.Event()
    assert runner.execute(lambda: (go.wait(10), nb.run_all()), None, marked=nb.cells)
    assert runner.running and seen == ["begun", ("running", True)]
    assert runner.run_state.waiting == 2
    assert not runner.execute(lambda: None, None)         # one run at a time
    go.set()
    assert runner.wait(30)
    assert seen[2:] == [("start", 0), ("end", 0), ("start", 1), ("end", 1), ("running", False), ("ended", None)]
    assert not runner.run_state.active


def test_cell_bodies_change_their_cell_only_through_the_view(app, cu_path):
    """S5 of D112: each kind of cell has its body (cell_bodies.py), and what a body changes (a
    step's checkbox, a view's plot settings) runs in the view's session.edit(): one undo step,
    none for a change that leaves the cell as it was. Without a view the change just runs."""
    from ewald import settings
    from ewald.gui.app import MainWindow
    from ewald.gui.cell_bodies import CodeBody, MarkdownBody, StepBody, ViewBody
    from ewald.gui.cell_widget import CellWidget
    from ewald.notebook import Notebook

    nb = Notebook.from_py("# %%\nx = 1\n\n# %% [markdown]\n# Title\n")
    widgets = [CellWidget(nb, c) for c in nb.cells]
    assert [type(w.part) for w in widgets] == [CodeBody, MarkdownBody]
    assert "Title" in widgets[1].view.text() and widgets[1].outputs is None and widgets[1].run_button.isHidden()
    assert widgets[0].edit_cell(lambda: setattr(nb.cells[0], "source", "x = 2")) and nb.cells[0].source == "x = 2"
    assert not widgets[0].edit_cell(lambda: False)

    w = MainWindow(settings=settings.Settings())
    try:
        w.open_any(cu_path, ask_types=False)
        view = w.panel.view
        w.panel.add_modifier(mods.CoordinationAnalysis(cutoff=3.0))
        step = view.notebook.cells[-1]
        sw = view.widget_for(step)
        assert isinstance(sw.part, StepBody)
        sw.enabled_box.setChecked(False)                     # the step's checkbox
        assert not step.modifier.enabled and "Coordination" not in w.data.particles
        w._update_undo_actions()
        assert w.undo_action.text() == "&Undo Edit CoordinationAnalysis"
        w.undo()
        assert view.notebook.cells[-1].modifier.enabled and "Coordination" in w.data.particles

        cell = view.add_view(histogram="Coordination")
        vw = view.widget_for(cell)
        assert isinstance(vw.part, ViewBody) and vw.panels() == [vw.plot_panel]
        undo = len(view.history._undo)
        vw.part.view_changed()                               # the plot shows what its call says: no edit
        assert len(view.history._undo) == undo
        vw.place_view(True)                                  # its menu › Show in Plots panel
        assert cell.source.endswith("panel=True)") and vw.editor.toPlainText() == cell.source
        assert len(view.history._undo) == undo + 1 and view.widget_for(cell) is vw
    finally:
        w.close()


def test_find_in_notebook_jumps_to_the_line(app):
    """Edit › Find in notebook (Ctrl+F) lists the cells' lines; the one picked is shown with its
    line selected, and finding is not a recent command of the palette."""
    from PySide6 import QtGui

    from ewald.gui import palette
    from ewald.gui.app import MainWindow

    w = MainWindow()
    w.panel.new_notebook()
    w.show()
    view = w.panel.view
    view.add_cell("code", "alpha = 1\nneedle_value = 42")
    view.add_cell("code", "beta = 2")
    app.processEvents()
    find = next(a for a in w.edit_menu.actions() if a.text() == "&Find in notebook…")
    assert find.shortcut() == QtGui.QKeySequence(QtGui.QKeySequence.Find)
    entries = view.find_entries()
    hit = next(e for e in entries if e[0] == "needle_value = 42")
    assert hit[1].startswith("Cell ")
    before = list(palette.RECENT)
    pal = palette.CommandPalette(entries, view, remember=False)
    pal.edit.setText("needle")
    assert pal.list.currentItem().text() == "needle_value = 42"
    pal._run()
    cell = next(c for c in view.notebook.cells if "needle_value" in c.source)
    assert view.current is cell and palette.RECENT == before
    editor = view.widget_for(cell).editor
    assert editor.textCursor().selectedText() == "needle_value = 42"
    w.close()
