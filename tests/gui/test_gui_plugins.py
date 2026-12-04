"""GUI tests: the Plugins side bar, plugin panels, menu items and settings pages, and pip installs. Shared fixtures are in ``tests/gui/conftest.py``."""
import os

import numpy as np
import pytest

pytest.importorskip("PySide6")
# the main-window test needs a real X server (OpenGL widgets); everything else runs offscreen
os.environ.setdefault("QT_QPA_PLATFORM", "xcb" if os.environ.get("DISPLAY") else "offscreen")
from PySide6 import QtCore, QtWidgets  # noqa: E402

from ewald import Pipeline, StaticSource  # noqa: E402
from ewald import modifiers as mods  # noqa: E402


def test_plugin_visual_element_in_panel_and_viewport(app, monkeypatch):
    import shutil
    from pathlib import Path

    from ewald import plugins
    from ewald.data import Cell, DataCollection
    from ewald.gui.pipeline_panel import DisplayPanel
    from ewald.gui.style import ViewStyle
    from ewald.gui.viewport import Viewport

    monkeypatch.setattr(plugins, "_registry", plugins._Registry())
    folder = plugins.plugin_dir()
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__).parents[2] / "examples" / "plugins" / "cell_axes.py", folder)
    data = DataCollection([[1, 1, 1], [3, 3, 3]], ["Fe", "Fe"], Cell(np.eye(3) * 4))
    style = ViewStyle()
    panel = DisplayPanel(style)
    panel.set_pipeline(Pipeline(StaticSource(data)))
    panel._fill_visual_menu()
    assert [a.text() for a in panel.visual_menu.actions()] == ["Cell axes", "Selection halo"]
    redraws = []
    panel.styleChanged.connect(lambda: redraws.append(1))
    panel.add_visual("Cell axes")
    assert style.visuals == [{"name": "Cell axes", "params": {"length": 2.0, "width": 0.25}, "enabled": True}]
    form = panel._form  # the new element's form is open in the Elements card
    form.editors["length"][0].setValue(3.0)
    [b for b in panel.sections["Elements"].findChildren(QtWidgets.QPushButton) if b.text().startswith("Apply")][0].click()
    assert style.visuals[0]["params"]["length"] == 3.0 and redraws
    v = Viewport(style)
    v.set_data(data)
    assert "visual:cell-axes" in v.plotter.actors
    switch = [c for c in panel.sections["Elements"].findChildren(QtWidgets.QCheckBox) if c.text() == "Cell axes"][0]
    switch.setChecked(False)
    assert style.visuals[0]["enabled"] is False
    v.redraw()
    assert "visual:cell-axes" not in v.plotter.actors
    panel.remove_visual(0)
    assert style.visuals == []
    v.close()

def test_colormap_combo_lists_plugins(app, monkeypatch):
    from ewald import plugins
    from ewald.gui.params import ParameterForm

    monkeypatch.setattr(plugins, "_registry", plugins._Registry())
    plugins.register_colormap("two", ["navy", "gold"])
    form = ParameterForm(mods.ColorCoding("Position.Z", cmap="two"))
    combo = form.editors["cmap"][0]
    items = [combo.itemText(k) for k in range(combo.count())]
    assert items[0] == "viridis" and items[-1] == "two" and combo.currentText() == "two"
    assert not combo.itemIcon(0).isNull()
    assert "grayscale" in combo.itemData(0, QtCore.Qt.ToolTipRole)

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_ewd_offers_to_install_the_pip_packages_it_needs(app, cu_path, tmp_path, monkeypatch):
    from test_notebook_io import add_package_plugin

    from ewald import notebook_io, plugins, settings
    from ewald.gui.app import MainWindow
    from ewald.notebook import Notebook

    nb = Notebook.from_py(f"# %%\nfrom ewald import load\npipe = load({str(cu_path)!r})\n")
    notebook_io.save_ewd(nb, tmp_path / "p.ewd", figures=False)
    add_package_plugin(tmp_path / "p.ewd")
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.No)
    w = MainWindow(settings=settings.Settings())
    view = w.open_notebook(str(tmp_path / "p.ewd"))
    assert not view.packages_bar.isHidden() and "ewald-cp2k==0.2" in view.packages_text.text()
    ran = []
    monkeypatch.setattr(w.plugins_panel, "_run_pip", lambda action, req: ran.append((action, req)))
    view.packages_button.click()
    assert ran == [("install", ["ewald-cp2k==0.2"])] and not w.plugins_dock.isHidden()
    monkeypatch.setattr(plugins, "modifiers", lambda: {"Cp2kCharges": object()})   # pip installed it
    w.plugins_panel.changed.emit()
    assert view.packages_bar.isHidden()
    w.close()

def test_plugins_side_bar_installs_adds_a_step_and_removes(app, cu_path, tmp_path, monkeypatch):
    from ewald import settings
    from ewald.gui import plugins_panel
    from ewald.gui.app import MainWindow

    src = tmp_path / "bar_shift.py"
    src.write_text('"""Shift along z."""\nfrom ewald.pipeline import Modifier\nfrom ewald.plugins import modifier\n\n\n'
                   '@modifier(category="Test")\nclass BarShift(Modifier):\n    def __init__(self, dz: float = 1.0):\n'
                   '        self.dz = dz\n\n    def modify(self, data, ctx):\n        return None\n')
    index = tmp_path / "index.json"
    index.write_text('{"plugins": [{"name": "Bar shift", "kinds": ["modifier"], "source": "bar_shift.py"}]}')
    s = settings.Settings()
    s["python.plugin_catalogs"] = str(index)
    monkeypatch.setattr(plugins_panel.QtWidgets.QMessageBox, "question",
                        lambda *a, **k: plugins_panel.QtWidgets.QMessageBox.Yes)
    w = MainWindow(settings=s)
    assert not w.plugins_dock.isVisible() and "Plugins" in w.activity_buttons
    panel = w.plugins_panel
    panel.wait()
    entry = next(e for e in panel.entries if e.name == "Bar shift")
    panel.install(entry)
    panel.wait()
    fresh = [r for r in panel.findChildren(plugins_panel.PluginRow) if r.property("fresh")]
    assert [r.item.path.endswith("bar_shift.py") for r in fresh] == [True]     # scrolled to and marked
    item = next(i for i in panel.items if i.path.endswith("bar_shift.py"))
    panel.show_details(item)
    assert not panel.use_button.isHidden()
    w.open_any(cu_path, ask_types=False)
    panel._use()
    assert type(w.panel.view.notebook.cells[-1].modifier).__name__ == "BarShift"
    panel.remove(item)
    assert not any(i.path.endswith("bar_shift.py") for i in panel.items)
    panel.search.setText("@installed bar")
    assert panel.list_layout.count() > 0
    w.set_minimal(True)
    assert w.menuBar().isHidden() and w.minimal
    w.set_minimal(False)
    w.close()

def test_plugins_from_file_sends_archives_to_pip_and_py_files_to_the_plugin_folder(app, tmp_path, monkeypatch):
    from ewald import settings
    from ewald.gui import plugins_panel

    panel = plugins_panel.PluginsPanel(settings=settings.Settings())
    panel.wait()
    (tmp_path / "one.py").write_text("x = 1\n")
    pip_calls, installs = [], []
    monkeypatch.setattr(panel, "_run_pip", lambda action, req: pip_calls.append((action, req)))
    monkeypatch.setattr(panel, "install", lambda entry, update=False: installs.append(entry))
    for name in ("repo-main.zip", "x-0.1-py3-none-any.whl", "x-0.1.tar.gz", "one.py"):
        monkeypatch.setattr(plugins_panel.QtWidgets.QFileDialog, "getOpenFileName",
                            staticmethod(lambda *a, _n=name, **k: (str(tmp_path / _n), "")))
        panel.install_from_file()
    assert [r for _, r in pip_calls] == [str(tmp_path / n) for n in ("repo-main.zip", "x-0.1-py3-none-any.whl", "x-0.1.tar.gz")]
    assert len(installs) == 1 and installs[0].source.endswith("one.py")

def test_plugins_side_bar_keeps_the_window_responsive_around_pip(app, monkeypatch):
    """pip runs in its own process, and the slow package bookkeeping before and after it (every
    installed package's metadata, gh auth token) in a thread: the GUI thread never waits for it."""
    import sys
    import threading
    import time

    from ewald import plugin_catalog as pc
    from ewald import settings
    from ewald.gui import plugins_panel

    panel = plugins_panel.PluginsPanel(settings=settings.Settings())
    panel.wait()
    gui = threading.get_ident()
    threads = []

    def slow(result):
        def fn(*a, **k):
            threads.append(threading.get_ident())
            time.sleep(0.5)
            return result
        return fn

    monkeypatch.setattr(pc, "loaded_versions", slow({"numpy": "0.0.1"}))
    monkeypatch.setattr(pc, "pip_env", slow({"EWALD_TEST_PIP_ENV": "1"}))
    monkeypatch.setattr(pc, "restart_reason", slow("pip changed numpy"))
    monkeypatch.setattr(pc, "pip_command", lambda action, req: [
        sys.executable, "-c", "import os; print('pip env', os.environ.get('EWALD_TEST_PIP_ENV'))"])
    monkeypatch.setattr(plugins_panel.QtWidgets.QMessageBox, "question",
                        lambda *a, **k: plugins_panel.QtWidgets.QMessageBox.Yes)
    changed = []
    panel.changed.connect(lambda: changed.append(True))
    t0 = time.monotonic()
    panel._run_pip("install", "ewald-something", key="k", busy="Installing…")
    assert time.monotonic() - t0 < 0.4                          # returned at once, pip not even started yet
    assert panel.busy == {"k": "Installing…"} and not panel.busy_bar.isHidden()
    assert not panel.cancel_button.isHidden()
    panel._run_pip("install", "other")                          # one pip at a time
    assert "still running" in panel.log.toPlainText()
    panel.wait(20000)
    assert threads and gui not in threads
    assert "pip env 1" in panel.log.toPlainText()               # the environment from the thread reached pip
    assert changed == [True] and panel.busy == {} and panel.busy_bar.isHidden()
    assert "pip changed numpy" in panel.restart_label.text() and not panel.restart_bar.isHidden()

    # Cancel while it is still getting ready: pip never starts
    panel._run_pip("install", "ewald-something", key="k", busy="Installing…")
    panel.cancel()
    assert panel.busy == {} and panel._pip_job is None
    panel.wait(5000)
    assert "failed (exit -1)" in panel.log.toPlainText() and "pip env" not in panel.log.toPlainText()
    assert changed == [True]
    panel.close()

def _slow_pip(monkeypatch, plugins_panel, pc):
    import sys

    monkeypatch.setattr(pc, "loaded_versions", lambda: {})
    monkeypatch.setattr(pc, "pip_env", lambda req: {})
    monkeypatch.setattr(pc, "pip_command", lambda action, req: [sys.executable, "-c", "import time; time.sleep(60)"])
    monkeypatch.setattr(plugins_panel.QtWidgets.QMessageBox, "question",
                        lambda *a, **k: plugins_panel.QtWidgets.QMessageBox.Yes)

def _until(app, cond, seconds=10):
    import time

    deadline = time.monotonic() + seconds
    while not cond() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    return cond()

def test_plugins_side_bar_deleted_while_pip_runs(app, monkeypatch):
    """Owner's Windows traceback: the window went away while uv still ran, Qt destroyed the
    QProcess, its finished signal reached _pip_done, which called deleteLater on the deleted
    QProcess. stop_pip kills and waits for pip first; a teardown without it raises nothing."""
    import sys

    import shiboken6

    from ewald import plugin_catalog as pc
    from ewald import settings
    from ewald.gui import plugins_panel

    _slow_pip(monkeypatch, plugins_panel, pc)
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *exc: errors.append(exc))

    # torn down without stop_pip (a parent deleted by Qt): no exception from the signal
    holder = QtWidgets.QWidget()
    panel = plugins_panel.PluginsPanel(settings=settings.Settings(), parent=holder)
    panel.wait()
    panel._run_pip("install", "ewald-something")
    assert _until(app, lambda: panel._process is not None
                  and panel._process.state() == QtCore.QProcess.Running)
    shiboken6.delete(holder)
    app.processEvents()
    assert errors == []

    # stop_pip (Quit, Restart now): the process is killed and gone before the panel is
    panel = plugins_panel.PluginsPanel(settings=settings.Settings())
    panel.wait()
    panel._run_pip("install", ["ewald-a", "ewald-b"], key="ewald-a", busy="Installing…")
    assert panel.pip_running and panel.pip_description() == "install ewald-a ewald-b"
    assert panel.busy == {"ewald-a": "Installing…"}
    assert _until(app, lambda: panel._process.state() == QtCore.QProcess.Running)
    process = panel._process
    panel.stop_pip()
    assert process.state() == QtCore.QProcess.NotRunning
    assert not panel.pip_running and panel.pip_description() == "" and panel._pip_job is None
    assert panel.busy == {}                                        # its row no longer spins
    panel.stop_pip()                                               # nothing running: no-op
    app.processEvents()
    assert errors == [] and "failed" not in panel.log.toPlainText()  # its finished never arrived
    panel.close()

def test_quit_asks_before_stopping_a_running_pip(app, monkeypatch):
    """Quit (and Restart now, which closes the window) while pip runs: Cancel keeps the window
    and pip; Yes stops pip before the window goes away."""
    from ewald import plugin_catalog as pc
    from ewald.gui import plugins_panel, window_plugins
    from ewald.gui.app import MainWindow

    _slow_pip(monkeypatch, plugins_panel, pc)
    w = MainWindow()
    w.show()
    w.plugins_panel.wait()
    w.plugins_panel._run_pip("update", "ewald-mp")
    assert _until(app, lambda: w.plugins_panel._process.state() == QtCore.QProcess.Running)
    asked = []

    def answer(reply):
        def question(parent, title, text, *a, **k):
            asked.append(text)
            return reply
        return question

    monkeypatch.setattr(window_plugins.QtWidgets.QMessageBox, "question", answer(QtWidgets.QMessageBox.Cancel))
    assert not w.close()
    assert "pip update ewald-mp" in asked[-1] and w.plugins_panel.pip_running
    process = w.plugins_panel._process
    monkeypatch.setattr(window_plugins.QtWidgets.QMessageBox, "question", answer(QtWidgets.QMessageBox.Yes))
    assert w.close()
    assert len(asked) == 2 and process.state() == QtCore.QProcess.NotRunning
    assert not w.plugins_panel.pip_running

def test_plugins_side_bar_reads_old_catalogs_again_when_shown(app, monkeypatch):
    """A side bar left open for hours learns about a newer plugin version (ewald-mp 0.1.1)."""
    from ewald import plugin_catalog as pc
    from ewald import settings
    from ewald.gui import plugins_panel

    versions = ["0.1.0"]
    monkeypatch.setattr(pc, "catalog", lambda urls, timeout=10.0: (
        [pc.Entry(name="Materials Project", id="mp", version=versions[0], source="pip:ewald-mp")], {}))
    panel = plugins_panel.PluginsPanel(settings=settings.Settings())
    panel.wait()
    assert panel.entries[0].version == "0.1.0"
    versions[0] = "0.1.1"                                        # published in the meantime
    panel.show()
    panel.wait()
    assert panel.entries[0].version == "0.1.0"                   # read moments ago: kept
    panel.hide()
    panel._catalog_time -= plugins_panel.CATALOG_MAX_AGE + 1
    panel.show()
    panel.wait()
    assert panel.entries[0].version == "0.1.1"
    panel.close()

def test_plugins_side_bar_stays_narrow_while_pip_runs(app, tmp_path):
    """A long pip requirement in the busy line, or a long plugin name, must not widen the side bar."""
    import json

    from ewald import settings
    from ewald.gui import plugins_panel

    index = tmp_path / "index.json"
    index.write_text(json.dumps({"format": 1, "plugins": [
        {"id": "long", "name": "A plugin with a very long name that goes on and on " * 3, "version": "1.0",
         "kinds": ["reader", "modifier", "visual", "overlay", "colormap", "theme", "tool"],
         "source": "pip:git+https://github.com/frssp/ewald-plugins@" + "0" * 40 + "#subdirectory=packages/ewald-long"}]}))
    s = settings.Settings()
    s["python.plugin_catalogs"] = str(index)
    panel = plugins_panel.PluginsPanel(settings=s)
    panel.wait()
    panel.resize(300, 600)
    panel.show()
    app.processEvents()
    narrow = panel.minimumSizeHint().width()
    assert narrow < 400
    req = "git+https://github.com/frssp/ewald-plugins@" + "0" * 40 + "#subdirectory=packages/ewald-long"
    panel._set_busy("long", "Installing…", f"Installing {req} with pip…")
    app.processEvents()
    assert panel.minimumSizeHint().width() <= narrow
    assert panel.busy_label.text().startswith("Installing git+") and req in panel.busy_label.label.toolTip()
    assert "…" in plugins_panel.QtWidgets.QLabel.text(panel.busy_label.label)    # what is drawn is shortened
    panel._set_busy("long")
    panel.close()

def test_plugins_side_bar_offers_updates_and_greys_out_incompatible_plugins(app, tmp_path):
    import json

    from ewald import plugin_catalog as pc
    from ewald import settings
    from ewald.gui import plugins_panel

    def plugin(folder, version):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "up_shift.py").write_text(
            f"from ewald.pipeline import Modifier\nfrom ewald.plugins import modifier\n__ewald__ = {{'version': '{version}'}}\n\n"
            "@modifier(category='Test')\nclass UpShift(Modifier):\n    def modify(self, data, ctx):\n        return None\n")
        return str(tmp_path / folder / "up_shift.py")

    pc.install_file(plugin("old", "0.1"))
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"format": 1, "plugins": [
        {"id": "up_shift", "name": "Up shift", "version": "0.3", "source": plugin("new", "0.3"), "kinds": ["modifier"]},
        {"id": "future", "name": "Future plugin", "version": "1.0", "requires_ewald": ">=99",
         "source": "future.py", "kinds": ["reader"]}]}))
    s = settings.Settings()
    s["python.plugin_catalogs"] = f"{index}; {tmp_path / 'not-yet.json'}"
    panel = plugins_panel.PluginsPanel(settings=s)
    counts = []
    panel.updatesChanged.connect(counts.append)
    assert panel.loading                                                 # a spinner, not "Nothing more to install"
    labels = [b.text() for b in panel.list_widget.findChildren(plugins_panel.BusyLabel)]
    assert labels == ["Loading plugin catalogs…"]
    panel.wait()
    assert not panel.loading
    assert counts == [1] and [(i.id, e.version) for i, e in panel.updates()] == [("up_shift", "0.3")]
    panel.search.setText("@updates")                                     # only what has an update
    app.sendPostedEvents(None, plugins_panel.QtCore.QEvent.DeferredDelete)
    assert [r.item.id for r in panel.findChildren(plugins_panel.PluginRow)] == ["up_shift"]
    panel.search.clear()
    app.sendPostedEvents(None, plugins_panel.QtCore.QEvent.DeferredDelete)
    rows = {r.item.name: r for r in panel.findChildren(plugins_panel.PluginRow)}
    buttons = {b.text(): b for r in rows.values() for b in r.findChildren(plugins_panel.QtWidgets.QPushButton)}
    assert "Up shift" not in rows and "Update to 0.3" in buttons          # matched by id, not listed twice
    assert not buttons["Install"].isEnabled() and rows["Future plugin"].property("incompatible")
    texts = [w.text() for w in panel.findChildren(plugins_panel.QtWidgets.QLabel)]
    assert any("needs ewald >=99" in t for t in texts)
    assert any(t.startswith("No plugin index at") and "not-yet.json" in t for t in texts)   # muted, not an error
    buttons["Update to 0.3"].click()                                     # runs in the background
    app.sendPostedEvents(None, plugins_panel.QtCore.QEvent.DeferredDelete)
    spinning = [r for r in panel.findChildren(plugins_panel.PluginRow) if r.busy is not None]
    assert [(r.item.id, r.busy.text()) for r in spinning] == [("up_shift", "Updating…")]    # a spinner, no buttons
    assert not any(b.text().startswith("Update") for r in spinning for b in r.findChildren(plugins_panel.QtWidgets.QPushButton))
    assert not panel.busy_bar.isHidden() and "Updating Up shift" in panel.busy_label.text()
    panel.wait()
    assert not panel.busy and panel.busy_bar.isHidden()
    assert next(i for i in panel.items if i.id == "up_shift").version == "0.3"
    app.sendPostedEvents(None, plugins_panel.QtCore.QEvent.DeferredDelete)    # the old rows go
    assert not any(b.text().startswith("Update") for b in panel.findChildren(plugins_panel.QtWidgets.QPushButton))
    assert counts == [1, 0]                                              # the activity bar badge goes away
    panel.close()

def test_plugin_panel_on_activity_bar_and_preferences_page(app, pipe, monkeypatch):
    """Installing a plugin with @panel and @settings_page adds an activity-bar button that opens
    its side bar (built on first open) and a page in Preferences; switching it off removes both."""
    import shutil
    from pathlib import Path

    from ewald import plugins
    from ewald.gui import preferences as prefs
    from ewald.gui.app import MainWindow

    monkeypatch.setattr(plugins, "_registry", plugins._Registry())
    folder = plugins.plugin_dir()
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__).parents[2] / "examples" / "plugins" / "sim_agent_panel.py", folder)
    built = []

    def broken(context):
        built.append(context)
        raise RuntimeError("no server")

    plugins.register_panel("broken", broken, title="Broken")
    w = MainWindow(pipe)
    titles = [a.text() for a in w.activity_bar.actions() if a.text() and a is not w.activity_more]   # work on top
    assert titles[:2] == ["Notebook", "AI chat"] and titles[-3:] == ["Remotes", "Plugins", "Preferences"]
    assert sorted(titles[2:-3]) == ["Broken", "OPTIMADE", "Sim agent", "Workflows"]
    assert w.plugin_panels["sim_agent"]["dock"] is None          # nothing built before it opens
    assert sorted(a.text() for a in w.plugin_panel_actions) == ["Agent jobs", "Broken", "OPTIMADE", "Sim agent", "Workflows"]
    window = [a.text() for a in w.window_menu.actions()]            # with the side bars, before Remotes
    assert window.index("Workflows") < window.index("Re&motes") and "Plugin panels" not in window
    w.plugin_panels["sim_agent"]["action"].trigger()
    dock = w.plugin_panels["sim_agent"]["dock"]
    assert dock is not None and not dock.isHidden() and w.plugin_panels["sim_agent"]["action"].isChecked()
    labels = [lab.text() for lab in dock.widget().findChildren(QtWidgets.QLabel)]
    assert "Server: http://localhost:8000  (default)  no token" in labels and any("atoms, frame 0" in t for t in labels)
    edit = dock.widget().findChild(QtWidgets.QLineEdit)
    edit.setText("relax")
    edit.returnPressed.emit()
    assert "sim-agent task: relax" in w.panel.view.notebook.cells[-1].source
    w.set_frame(1)
    assert any("frame 1" in lab.text() for lab in dock.widget().findChildren(QtWidgets.QLabel))
    w.show_plugin_panel("sim_agent", False)
    assert dock.isHidden()
    w.show_plugin_panel("broken")
    assert built and isinstance(w.plugin_panels["broken"]["dock"].widget(), QtWidgets.QPlainTextEdit)
    assert "no server" in w.plugin_panels["broken"]["dock"].widget().toPlainText()

    dlg = prefs.PreferencesDialog(w.settings, w, page="Sim agent")
    assert dlg.page_names[-1] == "Sim agent" and dlg.stack.currentIndex() == len(dlg.page_names) - 1
    fields = dlg.plugin_pages["Sim agent"]["widgets"]
    assert fields["server"].text() == "http://localhost:8000" and fields["insert_cells"].isChecked()
    fields["server"].setText("http://hpc:9000")
    fields["insert_cells"].setChecked(False)
    dlg.restore_page()
    assert fields["server"].text() == "http://localhost:8000" and fields["insert_cells"].isChecked()
    fields["server"].setText("http://hpc:9000")
    dlg.applied.connect(lambda s: w._plugin_event("settings", s))     # as MainWindow.preferences does
    assert dlg.apply()
    assert plugins.plugin_settings("sim-agent")["server"] == "http://hpc:9000"
    assert any("http://hpc:9000" in lab.text() for lab in dock.widget().findChildren(QtWidgets.QLabel))
    dlg._search("access token")
    assert not dlg.pages.item(dlg.page_names.index("Sim agent")).isHidden()
    assert dlg.pages.item(0).isHidden()
    dlg.close()

    plugins.set_enabled("sim-agent-example", False)
    w.refresh_plugin_panels()
    assert sorted([a.text() for a in w.activity_bar.actions() if a.text() and a is not w.activity_more][2:-3]) \
        == ["Broken", "OPTIMADE", "Workflows"]
    assert "sim_agent" not in w.plugin_panels
    w.close()

def test_plugin_menu_items_bottom_tab_and_layout_restore(app, pipe, monkeypatch, tmp_path):
    """@menu_item entries land in the menu bar (greyed out until their `when` holds) and the 3D
    view's right-click menu; a bottom @panel is a closable tab under the 3D view; open plugin
    side bars and tabs come back with the saved layout."""
    import shutil
    from pathlib import Path

    from ewald import plugins, settings
    from ewald.gui import prefs_apply
    from ewald.gui.app import MainWindow

    monkeypatch.setattr(plugins, "_registry", plugins._Registry())
    folder = plugins.plugin_dir()
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__).parents[2] / "examples" / "plugins" / "sim_agent_panel.py", folder)
    calls = []
    plugins.register_menu_item("boom", lambda ctx: 1 / 0, title="Boom", menu="Help")
    plugins.register_menu_item("count", lambda ctx: calls.append(ctx.data.count), title="Count atoms",
                               menu="View/Plugin tools", when="data", shortcut="Ctrl+Alt+Shift+C")
    s = settings.Settings(path=tmp_path / "settings.json")
    s["general.restore_layout"] = True
    w = MainWindow(settings=s)

    tools = w._menu_bar_menu("Tools")
    sub = next(a.menu() for a in tools.actions() if a.menu() is not None and a.text() == "Sim agent")
    assert [a.text() for a in sub.actions()] == ["Send structure…", "Settings…"]
    send, _ = sub.actions()
    tools.aboutToShow.emit()
    assert not send.isEnabled()                # when="data" and nothing is loaded
    assert "Agent jobs" not in [a.text() for a in w.activity_bar.actions()]   # a bottom tab has no button
    menu = w.viewport_menu()
    assert not any(a.text() == "Send picked atoms to Sim agent" for a in menu.actions())
    w.set_pipeline(pipe)
    tools.aboutToShow.emit()
    assert send.isEnabled()
    view_sub = next(a.menu() for a in w._menu_bar_menu("View").actions() if a.text() == "Plugin tools")
    view_sub.actions()[0].trigger()
    assert calls == [w.data.count]
    next(a for a in w._menu_bar_menu("Help").actions() if a.text() == "Boom").trigger()   # error is reported
    assert not any(a.text() == "Send picked atoms to Sim agent" for a in w.viewport_menu().actions())
    w.viewport.set_picks([0, 2])
    menu = w.viewport_menu()
    act = next(a for a in menu.actions() if a.text() == "Send picked atoms to Sim agent")
    act.trigger()
    assert "relax atoms 0, 2" in w.panel.view.notebook.cells[-1].source
    w.viewport.set_picks([])

    # the bottom tab: built on first show, lists the jobs, closable, rebuilt on the next show
    table = w.show_plugin_panel("agent_jobs")
    assert isinstance(table, QtWidgets.QTableWidget) and w.workbench.is_shown("plugin:agent_jobs")
    assert table.rowCount() >= 1 and table.item(table.rowCount() - 1, 0).text() == "relax atoms 0, 2"
    w.workbench.close_view("plugin:agent_jobs")
    assert "plugin:agent_jobs" not in w.workbench.specs and w.plugin_panels["agent_jobs"]["widget"] is None
    w.show_plugin_panel("agent_jobs")
    dock = w.show_plugin_panel("sim_agent")
    w.resizeDocks([dock], [410], QtCore.Qt.Horizontal)
    app.processEvents()
    width = dock.width()
    prefs_apply.save_layout(w, s)
    w.close()

    w2 = MainWindow(settings=s)
    app.processEvents()
    entry = w2.plugin_panels["sim_agent"]
    assert entry["dock"] is not None and not entry["dock"].isHidden() and entry["action"].isChecked()
    assert abs(entry["dock"].width() - width) <= 20
    assert w2.plugin_panels["agent_jobs"]["widget"] is not None and "plugin:agent_jobs" in w2.workbench.specs
    plugins.set_enabled("sim-agent-example", False)
    w2.refresh_plugin_panels()
    assert "plugin:agent_jobs" not in w2.workbench.specs
    assert not any(a.menu() is not None and a.text() == "Sim agent" for a in w2._menu_bar_menu("Tools").actions())
    w2.close()

def test_plugin_items_on_toolbar_cell_and_plot_menus(app, pipe, monkeypatch):
    """@menu_item(menu="Toolbar" | "Notebook cell" | "Plot"): a toolbar button (or drop-down),
    entries in a cell's ⋯ menu and in a plot's right-click menu, with context.target."""
    import shutil
    from pathlib import Path

    from ewald import plugins
    from ewald.gui.app import MainWindow

    monkeypatch.setattr(plugins, "_registry", plugins._Registry())
    folder = plugins.plugin_dir()
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__).parents[2] / "examples" / "plugins" / "sim_agent_panel.py", folder)
    seen = []
    plugins.register_menu_item("a", lambda ctx: seen.append("a"), title="Alpha", menu="Toolbar/Tools+", when="picks")
    plugins.register_menu_item("b", lambda ctx: seen.append(ctx.target), title="Cell kind",
                               menu="Notebook cell/More")
    w = MainWindow(pipe)
    tb = w.findChild(QtWidgets.QToolBar, "main-toolbar")
    button = next(a for a in tb.actions() if a.text() == "Sim agent")
    assert not button.icon().isNull()
    button.trigger()                                   # shows the side bar
    assert w.plugin_panels["sim_agent"]["dock"] is not None
    drop = next(b for b in tb.findChildren(QtWidgets.QToolButton, "pluginToolButton") if b.text() == "Tools+")
    alpha = drop.menu().actions()[0]
    assert alpha.text() == "Alpha" and not alpha.isEnabled()     # nothing picked
    w.viewport.set_picks([1])
    assert alpha.isEnabled()
    alpha.trigger()
    assert seen == ["a"]

    cell_widget = w.panel.view.widgets[0]
    menu = cell_widget.findChild(QtWidgets.QToolButton, "cellMenu").menu()
    menu.aboutToShow.emit()
    titles = [a.text() for a in menu.actions()]
    assert "Send cell to Sim agent" in titles and "More" in titles
    menu.aboutToShow.emit()                            # rebuilt, not doubled
    assert [a.text() for a in menu.actions()].count("Send cell to Sim agent") == 1
    more = next(a.menu() for a in menu.actions() if a.text() == "More")
    more.actions()[0].trigger()
    assert seen[-1] is cell_widget.cell
    next(a for a in menu.actions() if a.text() == "Send cell to Sim agent").trigger()
    assert "sim-agent task: run cell:" in w.panel.view.notebook.cells[-1].source

    plot = w.plots
    target = plot.target()
    assert isinstance(target, plugins.PlotTarget)
    pmenu = plot.context_menu()
    ptitles = [a.text() for a in pmenu.actions()]
    assert ptitles[:2] == ["Save plot…", "Reset view"] and ptitles[-1] == "Send plotted data to Sim agent"
    pmenu.actions()[-1].trigger()
    assert "sim-agent task: analyze" in w.panel.view.notebook.cells[-1].source

    plugins.set_enabled("sim-agent-example", False)
    w.refresh_plugin_panels()
    assert not any(a.text() == "Sim agent" for a in tb.actions())
    w.close()

def test_plugin_settings_page_dialog(app, monkeypatch):
    from test_plugins import SETTINGS_PLUGIN

    from ewald import plugins, settings
    from ewald.gui.app import MainWindow

    folder = plugins.plugin_dir()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "demo_service.py").write_text(SETTINGS_PLUGIN)
    plugins.load_plugins(force=True)
    try:
        w = MainWindow(settings=settings.Settings())
        assert "Plugin &settings" not in [a.text() for a in w.edit_menu.actions()]   # Preferences has the page
        item = next(i for i in w.plugins_panel.items if i.id == "demo_service")
        dlg = w.plugins_panel.edit_settings(item, exec_=False)
        assert dlg.widgets["url"].text() == "http://old" and dlg.widgets["verify"].isChecked()
        assert dlg.widgets["key"].text() == "" and dlg.widgets["key"].placeholderText() == "not set"
        assert dlg.widgets["url"].toolTip() == "Where it runs"          # help as a tooltip, not a row
        assert dlg.advanced.isHidden()                  # "mode" is advanced and at its default: folded
        dlg.advanced_button.click()
        assert not dlg.advanced.isHidden() and dlg.advanced.isAncestorOf(dlg.widgets["mode"])
        dlg.widgets["url"].setText("ftp://nope")
        dlg.buttons.accepted.emit()
        assert dlg.isVisible() and "starts with http" in dlg.status.text()      # stays open to fix it
        dlg.widgets["url"].setText("http://new")
        dlg.widgets["key"].setText("sa_pat_2")
        dlg.buttons.accepted.emit()
        assert not dlg.isVisible() and dlg.message == "Saved" and dlg.widgets["key"].text() == ""
        dlg = w.edit_plugin_settings("demo-service", exec_=False)
        assert dlg.widgets["url"].text() == "http://new" and dlg.widgets["key"].placeholderText().startswith("saved")
        test = next(b for b in dlg.buttons.buttons() if b.text() == "Test")
        test.click()
        assert dlg.status.text() == "reachable" and dlg.isVisible()
        dlg.close()
        w.close()
    finally:
        (folder / "demo_service.py").unlink()
        plugins.load_plugins(force=True)

def test_plugin_settings_page_in_preferences_refuses_bad_values(app, monkeypatch):
    """A plugin page's save() raising ValueError keeps Preferences open on that page with the message."""
    from test_plugins import SETTINGS_PLUGIN

    from ewald import plugins, settings
    from ewald.gui import preferences as prefs

    monkeypatch.setattr(plugins, "_registry", plugins._Registry())
    folder = plugins.plugin_dir()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "demo_service.py").write_text(SETTINGS_PLUGIN)
    dlg = prefs.PreferencesDialog(settings.Settings())
    entry = dlg.plugin_pages["Demo service"]
    assert entry["widgets"]["key"].placeholderText() == "not set"
    fold = next(b for b in entry["card"].parent().findChildren(QtWidgets.QToolButton) if b.text().startswith("Advanced"))
    assert entry["rows"]["mode"].parent().isHidden()        # the advanced card starts folded
    fold.click()
    assert not entry["rows"]["mode"].parent().isHidden()
    assert dlg.apply()                                    # nothing changed: save() is not called
    entry["widgets"]["url"].setText("ftp://nope")
    dlg.show_page("General")
    dlg.accept()
    assert dlg.result() == 0 and dlg.page_names[dlg.stack.currentIndex()] == "Demo service"
    assert "starts with http" in entry["status"].text()
    entry["widgets"]["url"].setText("http://new")
    entry["widgets"]["key"].setText("sa_pat_3")
    assert dlg.apply() and entry["status"].text() == "Saved" and entry["widgets"]["key"].text() == ""
    assert plugins.settings_pages()["demo-service"].values()["key"] is True
    test = next(b for b in entry["card"].parent().findChildren(QtWidgets.QPushButton) if b.text() == "Test")
    test.click()
    assert entry["status"].text() == "reachable"
    dlg.close()

def test_plugins_side_bar_recommends_a_restart_when_pip_replaced_loaded_code(app):
    from ewald import settings
    from ewald.gui import plugins_panel

    panel = plugins_panel.PluginsPanel(settings=settings.Settings())
    panel.wait()
    asked = []
    panel.restartRequested.connect(lambda: asked.append(True))
    panel.recommend_restart("")                               # nothing to finish
    assert panel.restart_bar.isHidden()

    class Done:
        def deleteLater(self):
            pass

    panel._process, panel._before = Done(), {"numpy": "0.0.1"}   # pip upgraded numpy, which is loaded
    panel._pip_job = ("install", "ewald-something")
    panel._pip_done("install", "ewald-something", 0)
    panel.wait()                                              # the package metadata is read in a thread
    assert not panel.restart_bar.isHidden() and "numpy 0.0.1 -> " in panel.restart_label.text()
    restart = next(b for b in panel.restart_bar.findChildren(plugins_panel.QtWidgets.QPushButton)
                   if b.text() == "Restart now")
    restart.click()
    assert asked == [True]
    later = next(b for b in panel.restart_bar.findChildren(plugins_panel.QtWidgets.QToolButton) if b.text() == "Later")
    later.click()
    assert panel.restart_bar.isHidden()
    panel.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_plugins_side_bar_uses_an_installed_ui_theme_and_the_window_restarts(app, tmp_path, monkeypatch):
    import sys

    from ewald import plugin_catalog as pc
    from ewald import settings
    from ewald.gui import app as app_mod
    from ewald.gui.app import MainWindow

    src = tmp_path / "glow_theme.py"
    src.write_text('from ewald.plugin_api import ui_theme\n\n\n@ui_theme(name="Glow", base="graphite")\n'
                   'def glow():\n    """Green."""\n    return {"accent": "#33FF66", "font": "JetBrains Mono"}\n',
                   encoding="utf-8")
    w = MainWindow(settings=settings.Settings())
    panel = w.plugins_panel
    panel.install(pc.describe_file(src))
    panel.wait()
    assert not panel.theme_button.isHidden() and panel.theme_button.text() == "Use theme Glow"
    assert panel.restart_bar.isHidden()                       # a new file plugin works at once
    panel.theme_button.click()
    assert w.settings["general.ui_theme"] == "Glow" and settings.load()["general.ui_theme"] == "Glow"
    from ewald.gui import theme

    assert theme.TOKENS["accent"] == "#33FF66" and theme.STYLE["font"] == "JetBrains Mono"

    nb = tmp_path / "saved.py"
    nb.write_text("# %%\nx = 1\n", encoding="utf-8")
    w.panel.open_notebook(str(nb), trusted=True)
    started, quit_ = [], []
    monkeypatch.setattr(app_mod.QtCore.QProcess, "startDetached",
                        staticmethod(lambda prog, args, cwd: started.append([prog, *args]) or True))
    monkeypatch.setattr(app_mod.QtWidgets.QApplication, "quit", staticmethod(lambda: quit_.append(True)))
    panel.recommend_restart("test")
    panel.restartRequested.emit()
    assert quit_ == [True] and not w.isVisible()
    assert started and started[0][:4] == [sys.executable, "-m", "ewald", "gui"] and str(nb) in started[0]
    theme.use("graphite")
