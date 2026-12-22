"""GUI tests: the main window: menus, preferences, activity bar, themes, fonts, render page, sessions and links. Shared fixtures are in ``tests/gui/conftest.py``."""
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


def test_classic_layout_setting_is_retired(tmp_path, caplog):
    """The OVITO-like classic layout is gone: an old settings file asking for it loads quietly."""
    import json

    from ewald import settings

    p = tmp_path / "settings.json"
    p.write_text(json.dumps({"general.layout": "classic", "general.startup_workspace": "Analyze"}))
    with caplog.at_level("WARNING"):
        s = settings.load(p)
    assert not caplog.records and "general.layout" not in settings.OPTION
    assert s["general.startup_workspace"] == "Notebook" and s.changed() == {}

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_startup_shows_no_window_but_the_main_window(app, tmp_path):
    """Small windows flashed up at every start on Windows: the dock title bars, the workbench tab
    groups and the notebook's banner were made visible before they had a parent, so each was its
    own window for a moment. Building the window, opening a notebook and showing it shows only
    the main window."""
    from ewald import examples, settings
    from ewald.gui.app import MainWindow

    shown = []

    class Spy(QtCore.QObject):
        def eventFilter(self, obj, ev):
            if ev.type() == QtCore.QEvent.Show and isinstance(obj, QtWidgets.QWidget) and obj.isWindow():
                shown.append(f"{type(obj).__name__} {obj.objectName()!r}")
            return False

    path = tmp_path / "nb.py"
    path.write_text(f"# %%\nfrom ewald import load\npipe = load({str(examples.path('Cu_md.extxyz'))!r})\n",
                    encoding="utf-8")
    spy = Spy()
    app.installEventFilter(spy)
    try:
        w = MainWindow(settings=settings.Settings())
        view = w.panel.open_notebook(str(path))          # restricted: shows its banner
        w.show()
        app.processEvents()
    finally:
        app.removeEventFilter(spy)
    assert view.banner.isVisible()
    assert shown == ["MainWindow ''"], shown

def test_command_palette_fuzzy():
    from ewald.gui.palette import fuzzy_score

    assert fuzzy_score("coord", "Coordination analysis / RDF") > fuzzy_score("coord", "Color coding")
    assert fuzzy_score("xyz", "Slice") is None

def test_app_icon_ships_and_loads(app):
    from pathlib import Path

    from ewald.gui.icons import APP_ICON_DIR, APP_ICON_SIZES, app_icon

    sizes = {s.width() for s in app_icon().availableSizes()}
    assert set(APP_ICON_SIZES) <= sizes
    tomllib = pytest.importorskip("tomllib")
    root = Path(__file__).resolve().parents[2]
    data = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]["ewald"]
    shipped = {p for pattern in data for p in (root / "src" / "ewald").glob(pattern)}
    assert {*APP_ICON_DIR.glob("ewald*.*")} <= shipped

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_opening_one_neb_image_offers_the_whole_band(app, vasp_dir, monkeypatch):
    from ewald.gui.app import MainWindow

    w = MainWindow()
    asked = []

    def answer(reply):
        def question(*args, **kwargs):
            asked.append(args[2])
            return reply
        monkeypatch.setattr(QtWidgets.QMessageBox, "question", question)

    answer(QtWidgets.QMessageBox.No)
    w.open_any(str(vasp_dir / "neb" / "02" / "OUTCAR"))
    assert asked[0].startswith("OUTCAR is one image of the NEB run")
    assert w.pipeline.num_frames == 1  # just that image
    answer(QtWidgets.QMessageBox.Yes)
    w.open_any(str(vasp_dir / "neb" / "02" / "OUTCAR"))
    assert w.pipeline.num_frames == 5 and any(type(m).__name__ == "NebEnergyProfile" for m in w.pipeline.modifiers)
    w.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_dropping_a_neb_folder_opens_the_band(app, vasp_dir):
    from ewald.gui.app import MainWindow

    w = MainWindow()
    assert w.acceptDrops()
    w.open_dropped([str(vasp_dir / "neb")])
    assert w.pipeline.num_frames == 5
    w.close()

def test_join_dialog_names_files_from_any_platform():
    import ntpath
    import posixpath

    from ewald.gui.join_dialog import display_names

    assert display_names(["/a/run1/dump", "/a/run2/dump"], posixpath) == ["run1/dump", "run2/dump"]
    assert display_names(["C:\\md\\run1\\XDATCAR", "c:\\md\\run2\\XDATCAR"], ntpath) == \
        ["run1\\XDATCAR", "run2\\XDATCAR"]
    across = ["C:\\md\\XDATCAR", "D:\\md\\XDATCAR"]   # no common folder across drives
    assert display_names(across, ntpath) == across
    assert display_names(["/x/dump.200", "/x/dump.1000"], posixpath) == ["dump.200", "dump.1000"]

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_open_several_files_as_one_trajectory(app, tmp_path, monkeypatch):
    """File › Open with several data files: one trajectory in natural order, as load([...])."""
    from ewald.data import Cell, DataCollection
    from ewald.gui.app import MainWindow
    from ewald.io import write_lammps_dump

    def frame(step):
        data = DataCollection(np.random.default_rng(step).random((4, 3)) * 5, cell=Cell(np.eye(3) * 5))
        data.particles["Particle Identifier"] = np.arange(1, 5)
        data.particles["Particle Type"] = np.array(["1"] * 4)
        data.attributes["Timestep"] = step
        return data

    write_lammps_dump(tmp_path / "dump.200", [frame(200), frame(300)])
    write_lammps_dump(tmp_path / "dump.1000", [frame(1000), frame(1100)])
    nb_path = tmp_path / "other.py"
    nb_path.write_text("# %%\nx = 1\n")
    chosen = [str(tmp_path / "dump.1000"), str(tmp_path / "dump.200")]
    monkeypatch.setattr("ewald.gui.open_dialog.ask_open", lambda *a, **k: (chosen, None))
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *a, **k: ("", False))
    asked = []

    def ask_join(parent, paths, join="timestep"):   # the dialog, accepted as shown
        asked.append(list(paths))
        return list(paths), join

    monkeypatch.setattr("ewald.gui.join_dialog.ask_join", ask_join)
    w = MainWindow()
    w.open_dialog()
    assert asked == [[str(tmp_path / "dump.200"), str(tmp_path / "dump.1000")]]   # shown in natural order
    pipe = w.pipeline
    assert [pipe.compute(i).attributes["Timestep"] for i in range(pipe.num_frames)] == [200, 300, 1000, 1100]
    assert "dump.200 + 1 more" in w.windowTitle()
    code = w.panel.notebook.to_py()
    assert "dump.200" in code and "dump.1000" in code and code.index("dump.200") < code.index("dump.1000")
    assert "join=" not in code

    # reordered in the dialog with every frame kept: load([...], join='concat') in that order
    monkeypatch.setattr("ewald.gui.join_dialog.ask_join", lambda parent, paths, join="timestep": (paths[::-1], "concat"))
    w.open_dialog()
    pipe = w.pipeline
    assert [pipe.compute(i).attributes["Timestep"] for i in range(pipe.num_frames)] == [1000, 1100, 200, 300]
    code = w.panel.notebook.to_py()
    assert "join='concat'" in code and code.index("dump.1000") < code.index("dump.200")
    monkeypatch.setattr("ewald.gui.join_dialog.ask_join", lambda *a, **k: None)   # cancelled: nothing opens
    w.open_dialog()
    assert w.pipeline is pipe

    monkeypatch.setattr(w, "_ask_trust", lambda path: False)
    chosen[:] = [str(nb_path), str(tmp_path / "dump.200")]   # a notebook opens in a tab, the data file as usual
    w.open_dialog()
    assert any(str(v.notebook.path).endswith("other.py") for v in w.panel.views()) and w.pipeline.num_frames == 2
    w.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_main_window_smoke(app, pipe, tmp_path):
    from ewald.gui.app import MainWindow

    w = MainWindow(pipe)
    w.panel.add_modifier(mods.CoordinationAnalysis(3.0))
    w.timeline._set(1)
    assert w.data.count == pipe.compute(1).count and "Coordination" in w.data
    w.viewport.view_along("c*")
    w.viewport.rotate("azimuth", 15)
    w.viewport.set_tool("angle")
    w.viewport._picks = [0, 1, 2]
    assert "°" in w.viewport.describe_picks()
    w.render_page.output.setText(str(tmp_path / "x.png"))
    w.render_page.preset.setCurrentText("Custom (px)")
    w.render_page.width.setValue(320)
    w.render_page.height.setValue(240)
    w.render_from_page()                    # the ray tracer: on a worker thread, a spinner meanwhile
    button = w.render_page.render_button    # ... and Render turns into Cancel
    assert w.rendering and button.isEnabled() and button.text() == "Cancel"
    assert not w.render_page.busy_label.isHidden() and w.render_page.busy_label.text().startswith("Ray tracing…")
    w.wait_render()
    assert not w.rendering and button.isEnabled() and button.text() == "Render" and w.render_page.busy_label.isHidden()
    assert os.path.getsize(tmp_path / "x.png") > 1000
    w.render_page.output.setText(str(tmp_path / "cancelled.png"))
    w.render_from_page()
    button.click()                          # Cancel: stops after the rows being traced, no file, no error box
    assert w.render_page.busy_label.text() == "Cancelling…" and not button.isEnabled()
    w.wait_render()
    assert not (tmp_path / "cancelled.png").exists() and "cancelled" in w.statusBar().currentMessage()
    assert button.text() == "Render" and button.isEnabled()
    code = w.render_page.code.toPlainText()
    assert "CoordinationAnalysis(cutoff=3.0" in code and "camera=" in code
    w.close()

def test_preferences_saved_connection_brings_its_own_key(app, monkeypatch):
    from ewald import settings
    from ewald.gui.preferences import PreferencesDialog
    from ewald.llm import credentials, providers

    monkeypatch.setattr(credentials, "_keyring", lambda: None)
    dlg = PreferencesDialog(settings.load())
    titles = [h.text() for h, _c, _k in dlg.cards]
    ai = [t for t in titles if t.upper() in ("SAVED CONNECTIONS", "PROVIDER")]
    assert [t.upper() for t in ai][:2] == ["SAVED CONNECTIONS", "PROVIDER"]   # saved connections first
    dlg.set_value("llm.provider", "openai-compatible")
    dlg.set_value("llm.base_url", "http://hub.example/v1")
    dlg.set_value("llm.headers", "X-Team: md")
    dlg.key_edit.setText("key-hub")
    dlg.save_profile("hub")
    dlg.set_value("llm.base_url", "http://other.example/v1")
    dlg.key_edit.setText("key-other")
    dlg.save_profile("other")
    dlg.apply()
    dlg.close()
    p = providers.get("openai-compatible")
    assert credentials.stored_api_key(p)[0] == "key-other"
    assert (credentials.profile_key("hub", p), credentials.profile_key("other", p)) == ("key-hub", "key-other")
    assert "key-hub" not in open(settings.load().path, encoding="utf-8").read()

    dlg = PreferencesDialog(settings.load())
    box = dlg.editors["llm.profiles"][0]
    i = box.combo.findData("hub")
    box.combo.setCurrentIndex(i)
    box.combo.activated.emit(i)
    assert dlg.work["llm.base_url"] == "http://hub.example/v1" and dlg.work["llm.headers"] == "X-Team: md"
    assert "saved connection hub" in dlg.key_status.text()
    dlg.apply()
    assert credentials.stored_api_key(p)[0] == "key-hub"
    box.remove("other")
    dlg.apply()
    assert credentials.profile_key("other", p) is None
    dlg.close()

def test_preferences_dialog_edit_search_restore(app, tmp_path):
    from ewald import settings
    from ewald.gui.preferences import ElementTable, PreferencesDialog

    s = settings.load()
    dlg = PreferencesDialog(s)
    from ewald import plugins

    extra = {p.title for p in plugins.settings_pages().values()}   # built-in plugin groups' pages (OPTIMADE)
    assert [t for t in (dlg.pages.item(i).text() for i in range(dlg.pages.count())) if t not in extra] == \
        list(settings.PAGES)
    dlg.set_value("viewport.rotation_step", 45.0)
    dlg.set_value("compute.device", "auto")
    assert s.is_default("viewport.rotation_step")           # untouched until Apply
    applied = []
    dlg.applied.connect(applied.append)
    dlg.apply()
    assert applied and s["viewport.rotation_step"] == 45.0
    assert settings.load()["compute.device"] == "auto"        # saved to disk
    dlg._search("radius")
    visible = {dlg.pages.item(i).text() for i in range(dlg.pages.count()) if not dlg.pages.item(i).isHidden()}
    assert visible == {"Atoms & bonds"}
    dlg._search("")
    dlg.show_page("3D view")
    dlg.restore_page()
    assert dlg.work.is_default("viewport.rotation_step") and not dlg.work.is_default("compute.device")

    ini = tmp_path / "elements.ini"
    ini.write_text("  29  Cu  1.28  1.40  0.73  0.13333  0.38039  0.66667\n")
    table = dlg.editors["elements.overrides"][0]
    assert isinstance(table, ElementTable)
    table.import_vesta(str(ini))
    assert dlg.work["elements.overrides"]["Cu"] == {"color": "#2261aa", "radius": 1.28}

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_main_window_applies_settings(app, pipe):
    from ewald import settings
    from ewald.gui.app import MainWindow
    from ewald.gui.preferences import apply_settings

    s = settings.Settings()
    s["viewport.follow_theme"] = False
    s["viewport.background"] = "#ffffff"
    s["viewport.style_preset"] = "Ball & stick"
    s["viewport.rotation_step"] = 30.0
    s["render.renderer"] = "opengl"
    s["elements.overrides"] = {"Cu": {"color": "#c8794a"}}
    w = MainWindow(pipe, settings=s)
    assert w.device == "cpu" and w.style.background == "#ffffff" and w.style.bonds_enabled
    assert w.viewport.rotation_step == 30.0 and not w.render_page.raytrace
    assert w.style.type_colors["Cu"] == "#c8794a"
    assert any(a.text() == "Pr&eferences…" for a in w.menuBar().actions()[1].menu().actions())
    s["bonds.length_factor"] = 1.0
    s["viewport.show_axes"] = False
    apply_settings(w, s)
    assert w.style.bond_pairs[0][3] == round(1.0 * 2 * 1.32, 2)
    # applying Preferences keeps the style picked in the view (Simple (ASE) went back to Ball & stick)
    w.style.apply_preset("Simple (ASE)", w.data.types)
    w.style.bond_radius = 0.3
    s["viewport.rotation_step"] = 15.0
    apply_settings(w, s)
    assert w.style.preset == "Simple (ASE)" and w.style.atom_style == "flat" and w.style.bond_radius == 0.3
    w.style.apply_preset("Ball & stick", w.data.types)
    w.style.background = "#123456"                    # picked for this view: other preferences keep it
    apply_settings(w, s)
    assert w.style.background == "#123456"
    s["viewport.style_preset"] = "Space-filling"       # the default itself changed: that is applied
    s["bonds.radius"] = 0.2
    apply_settings(w, s)
    assert w.style.preset == "Space-filling" and w.style.bond_radius == 0.2
    w.close()
    w.deleteLater()
    assert (s.path.parent / "layout.json").exists()

def test_preferences_layout_covers_every_option_once():
    from ewald.gui.preferences import LAYOUT
    from ewald.settings import OPTIONS, PAGES

    keys = [k for name in PAGES for _title, ks in LAYOUT[name][1] for k in ks]
    assert sorted(keys) == sorted(o.key for o in OPTIONS)
    for name in PAGES:
        for _title, ks in LAYOUT[name][1]:
            assert all(__import__("ewald.settings").settings.OPTION[k].page == name for k in ks)

def test_preferences_codes_page_is_drawn_from_the_registry(app, tmp_path):
    """One section per simulation code (VASP, LAMMPS, a plugin's), each with its own options."""
    from ewald import plugins, settings
    from ewald.codes import SimulationCode
    from ewald.gui.preferences import PreferencesDialog

    plugins.register_simulation_code(SimulationCode(
        "toycode", "Toy code", files=("*.toy",),
        options=[settings.Option("codes.toycode.flavour", "plain", "Flavour", choices=("plain", "spicy"))]))
    try:
        dlg = PreferencesDialog(settings.Settings({}, tmp_path / "s.json"), page="Codes")
        titles = [c[0].text() for c in dlg.code_cards]
        assert titles[:2] == ["VASP", "LAMMPS"] and "TOY CODE" in titles
        assert {"codes.lammps.type_prompt", "codes.toycode.flavour"} <= set(dlg.editors)
        dlg.set_value("codes.toycode.flavour", "spicy")
        dlg.apply()
        assert settings.load(tmp_path / "s.json")["codes.toycode.flavour"] == "spicy"
        dlg.search.setText("lammpstrj")
        visible = [c[0].text() for c in dlg.code_cards if not c[1].isHidden()]
        assert visible == ["LAMMPS"]
        dlg.close()
    finally:
        plugins._registry.codes.pop("toycode", None)

def test_preferences_codes_page_switches_a_code_off(app, tmp_path):
    """The switch on a code's card turns the code off on Apply; its readers stay."""
    from ewald import codes, plugins, settings
    from ewald.gui.preferences import PreferencesDialog

    dlg = PreferencesDialog(settings.Settings({}, tmp_path / "s.json"), page="Codes")
    switch, was_on = dlg.code_switches["lammps"]
    assert was_on and switch.isChecked() and "phonopy" in dlg.code_switches
    switch.setChecked(False)
    heading = next(c[0] for c in dlg.code_cards if c[0].text().startswith("LAMMPS"))
    assert heading.text() == "LAMMPS  ·  OFF"
    assert "lammps" in codes.codes()          # nothing changes before Apply
    dlg.apply()
    try:
        assert codes.switched_off() == {"lammps"} and "lammps-dump" in plugins.readers()
        dlg.close()
        dlg = PreferencesDialog(settings.Settings({}, tmp_path / "s.json"), page="Codes")
        assert not dlg.code_switches["lammps"][0].isChecked()
        dlg.close()
    finally:
        codes.set_enabled("lammps", True)

def test_remote_file_dialog_browse_and_open(app, server):
    from ewald.gui import remote_dialog
    from ewald.gui.remote_dialog import RemoteFileDialog

    dlg = RemoteFileDialog(host="hpc")
    assert "hpc" in [dlg.host.itemText(i) for i in range(dlg.host.count())]
    assert dlg.browse("")  # home
    assert dlg.cwd == "/home/alice"
    assert not dlg.browse("/nowhere") and dlg.status.text().startswith(("FileNotFoundError", "OSError"))
    assert dlg.browse("/data")
    names = [dlg.list.topLevelItem(i).text(0) for i in range(dlg.list.topLevelItemCount())]
    assert "XDATCAR" in names and "dump.custom.lammpstrj" in names
    item = dlg.list.findItems("XDATCAR", QtCore.Qt.MatchExactly)[0]
    dlg.list.setCurrentItem(item)
    dlg._accept()
    assert dlg.url == "hpc:/data/XDATCAR" and dlg.result() == QtWidgets.QDialog.Accepted
    assert remote_dialog.load_recent()[0] == "hpc:/data/XDATCAR"
    assert RemoteFileDialog().recent.count() == 2

    from ewald import import_file

    assert import_file(dlg.url).num_frames > 1

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_session_save_load_and_publication_output(app, pipe, tmp_path):
    from ewald.gui.app import MainWindow
    from ewald.render import camera_state

    w = MainWindow(pipe)
    w.panel.add_modifier(mods.ColorCoding("Position.Z", cmap="plasma"))
    w.style.apply_preset("Ball & stick")
    w.viewport.view_along("a")
    page = w.render_page
    page.set_renderer("vector")
    assert page.output.text().endswith(".svg")
    page.preset.setCurrentText("Custom (px)")
    page.width.setValue(200)
    page.height.setValue(150)
    page.type_legend.setChecked(True)
    page.scale_bar.setChecked(True)
    page.text.setText("frame [Frame]")
    page.output.setText(str(tmp_path / "fig.svg"))
    w.render_from_page()
    w.wait_render()
    assert "frame 0" in (tmp_path / "fig.svg").read_text()
    assert not page.preview.pixmap().isNull()
    page.movie_format.setCurrentText("GIF")
    assert page.is_movie and page.output.text().endswith(".gif")
    assert "render_animation(pipe" in page.code.toPlainText()
    assert w.export_movie(page.output.text()) and os.path.getsize(page.output.text()) > 100
    cam = camera_state(w.viewport.plotter)
    path = w.save_session(str(tmp_path / "s.ewald"))

    w2 = MainWindow()
    w2.load_session(path)
    assert [m.name for m in w2.pipeline.modifiers] == ["ColorCoding"]
    assert w2.style.preset == "Ball & stick" and w2.style.radius_scale == w.style.radius_scale
    assert w2.render_page.renderer_name == "vector" and w2.render_page.type_legend.isChecked()
    assert w2.render_page.text.text() == "frame [Frame]" and w2.render_page.width.value() == 200
    np.testing.assert_allclose(camera_state(w2.viewport.plotter)["position"], cam["position"], rtol=1e-6)
    w.close()
    w2.close()

def test_render_page_leaves_out_opengl_where_it_cannot_run(app, monkeypatch):
    """With EWALD_OPENGL=0 (set by the GUI on Windows below OpenGL 3.2) the Render page's OpenGL entry
    is disabled with the reason, and a session or view asking for it gets ray tracing."""
    from ewald.gui.render_page import RenderPage

    class Win:
        pipeline = None
        frame = 0
        device = None
        data = None

    monkeypatch.setenv("EWALD_OPENGL", "0")
    page = RenderPage.__new__(RenderPage)
    page.update_code = lambda *a: None
    RenderPage.__init__(page, Win())
    item = page.renderer.model().item(1)
    assert not item.isEnabled() and "OpenGL 3.2" in item.toolTip()
    page.set_renderer("opengl")
    assert page.renderer_name == "raytrace"
    page.set_renderer("vector")
    assert page.renderer_name == "vector"
    monkeypatch.setenv("EWALD_OPENGL", "1")
    page2 = RenderPage.__new__(RenderPage)
    page2.update_code = lambda *a: None
    RenderPage.__init__(page2, Win())
    page2.set_renderer("opengl")
    assert page2.renderer_name == "opengl"


def test_render_page_quality_presets(app):
    from ewald.gui.render_page import RenderPage
    from ewald.render import QUALITY_PRESETS

    class Win:  # the page only needs these for code generation
        pipeline = None
        frame = 0
        device = None
        data = None

    page = RenderPage.__new__(RenderPage)
    page.update_code = lambda *a: None
    RenderPage.__init__(page, Win())
    assert page.quality.currentText() == "Publication"
    assert page.samples.value() == QUALITY_PRESETS["publication"]["samples"]
    assert page.render_kwargs()["quality"] == "publication" and "samples" not in page.render_kwargs()
    page.quality.setCurrentText("Draft")
    assert page.samples.value() == 1 and not page.shadows.isChecked()
    page.samples.setValue(5)
    assert page.quality.currentText() == "Custom" and page.render_kwargs()["samples"] == 5
    page.movie_quality.setCurrentText("Standard")
    assert page.render_kwargs(movie=True) == {**page.render_kwargs(movie=True), "quality": "standard"}
    st = page.state()
    page.quality.setCurrentText("Publication")
    page.set_state(st)
    assert page.quality.currentText() == "Custom" and page.samples.value() == 5

def test_help_menu_and_late_registered_modifier(app, pipe, monkeypatch):
    from ewald import settings
    from ewald.gui import pipeline_panel
    from ewald.gui.app import MainWindow

    s = settings.Settings()
    s["general.docs_url"] = "https://example.org/ewald"
    w = MainWindow(pipe, settings=s)
    menus = {a.text().replace("&", ""): a.menu() for a in w.menuBar().actions()}
    labels = [a.text() for a in menus["Help"].actions()]
    assert "Writing plugins" in labels and "Open plugin folder" not in labels  # in Insert › Step › Plugins
    assert w.help_url("plugins/index.md") == "https://example.org/ewald/plugins/"

    # registered after the window exists (startup script, plugin): appears when the menus open
    monkeypatch.setitem(pipeline_panel.MODIFIER_MENU, "Plugins", {"Late wrap": mods.WrapAtoms})
    for menu in (w.panel.add_menu, w.step_menu):
        menu.aboutToShow.emit()
        groups = {a.text(): a.menu() for a in menu.actions()}
        assert [a.text() for a in groups["Plugins"].actions()][0] == "Late wrap"
    w.close()
    w.deleteLater()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_feature_inventory_gui_section_is_current(tmp_path):
    # in a fresh process: other tests register plugin modifiers in the (global) Pipeline menu
    import subprocess
    import sys
    from pathlib import Path

    from ewald import inventory

    env = dict(os.environ, EWALD_CONFIG_DIR=str(tmp_path))
    code = "from ewald import inventory; print(*inventory.live_gui_lines(), sep=chr(10))"
    live = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True,
                          timeout=300).stdout
    saved = inventory.saved_gui_lines((Path(__file__).parents[2] / "docs" / "features.md").read_text())
    assert saved == live.rstrip("\n").split("\n"), (
        "the GUI section of docs/features.md is stale; regenerate with: "
        "xvfb-run -a python -m ewald inventory -o docs/features.md --gui")

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_theme_menu_and_render_page_overlays(app, pipe, tmp_path):
    from ewald.gui.app import MainWindow
    from ewald.gui.params import ParameterForm

    w = MainWindow(pipe)
    w._fill_theme_menu()
    names = [a.text() for a in w.theme_menu.actions()]
    assert names[:2] == ["Default", "VESTA"] and "Dark slide" in names
    [a for a in w.theme_menu.actions() if a.text() == "Dark slide"][0].trigger()
    assert w.style.theme == "Dark slide" and w.style.background == "black" and "Cu" in w.style.type_colors
    w._fill_theme_menu()
    assert [a.text() for a in w.theme_menu.actions() if a.isChecked()] == ["Dark slide"]

    page = w.render_page
    page._fill_overlay_menu()
    assert [a.text() for a in page.overlay_menu.actions()][:2] == ["Coordinate tripod", "Attributes"]
    page.add_overlay("Coordinate tripod")
    form = page._overlay_form
    assert isinstance(form, ParameterForm) and isinstance(form.editors["axes"][0], QtWidgets.QComboBox)
    form.editors["axes"][0].setCurrentText("abc")
    page.overlay_form_holder.itemAt(1).widget().click()          # Apply overlay
    assert page.overlays == [{"name": "Coordinate tripod",
                              "params": {"axes": "abc", "corner": "bottom-right", "size": 0.09}, "enabled": True}]
    assert page.render_kwargs()["overlays"] == page.overlays and "Coordinate tripod" in page.code.toPlainText()
    page.overlay_list.item(0).setCheckState(QtCore.Qt.Unchecked)
    assert page.overlays[0]["enabled"] is False
    page.overlay_list.item(0).setCheckState(QtCore.Qt.Checked)
    page.set_renderer("vector")
    page.preset.setCurrentText("Custom (px)")
    page.width.setValue(200)
    page.height.setValue(150)
    page.output.setText(str(tmp_path / "fig.svg"))
    w.render_from_page()
    w.wait_render()
    svg = (tmp_path / "fig.svg").read_text()
    assert all(f"<!-- {c} -->" in svg for c in "abc")             # tripod labels drawn as text
    path = w.save_session(str(tmp_path / "s.ewald"))
    w2 = MainWindow()
    w2.load_session(path)
    assert w2.render_page.overlays == page.overlays and w2.render_page.overlay_list.count() == 1
    assert w2.style.theme == "Dark slide" and w2.style.cell_color == "#AEB4BE"
    page.remove_overlay(0)
    assert page.overlays == [] and page.overlay_list.count() == 0
    w.close()
    w2.close()

def test_open_example_menu(app):
    from ewald import examples
    from ewald.gui.app import MainWindow

    w = MainWindow()
    menus = {a.text().replace("&", ""): a.menu() for a in w.menuBar().actions()}
    sub = {a.text().replace("&", ""): a.menu() for a in menus["File"].actions() if a.menu()}["Open example"]
    acts = sub.actions()
    assert len(acts) == len(examples.EXAMPLES) and acts[0].toolTip() == examples.EXAMPLES[0].description
    acts[0].trigger()
    assert w.pipeline is not None and w.data.count == 40
    assert "POSCAR.SrTiO3" in w.windowTitle()
    w.close()
    w.deleteLater()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_toolbar_button_styles(app):
    from PySide6 import QtCore

    from ewald.gui.app import MainWindow

    w = MainWindow()
    analyze, orbit = w.ws_buttons[0], w.viewport.tool_buttons["orbit"]
    assert w.settings["general.toolbar_style"] == "Icons and text"
    assert analyze.toolButtonStyle() == QtCore.Qt.ToolButtonTextBesideIcon and not analyze.icon().isNull()
    assert orbit.toolButtonStyle() == QtCore.Qt.ToolButtonIconOnly and orbit.text() == "Orbit"
    w.set_button_style("Text")
    assert analyze.icon().isNull() and orbit.toolButtonStyle() == QtCore.Qt.ToolButtonTextOnly
    assert app.testAttribute(QtCore.Qt.AA_DontShowIconsInMenus)
    w.set_button_style("Icons")
    assert analyze.toolButtonStyle() == QtCore.Qt.ToolButtonIconOnly
    assert not app.testAttribute(QtCore.Qt.AA_DontShowIconsInMenus)
    w.close()

def test_theme_apply_restyles_the_open_preferences_dialog(app, monkeypatch):
    """Apply in Preferences restyles the main window and the open dialog itself (owner, Windows:
    the dialog kept the old theme), for built-in and plugin themes (font, mono font, qss)."""
    from ewald import plugins, settings
    from ewald.gui import prefs_apply, theme
    from ewald.gui.app import MainWindow
    from ewald.gui.preferences import ElementTable, PreferencesDialog

    monkeypatch.setattr(plugins._registry, "ui_themes", dict(plugins._registry.ui_themes))
    plugins.register_ui_theme("Glow", {"base": "graphite", "accent": "#33FF66", "mono_font": "JetBrains Mono",
                                       "qss": "QLabel#pageTitle { color: $accent; }"})
    s = settings.Settings({}, settings.config_dir() / "s.json")
    s["general.ui_theme"] = "paper"
    w = MainWindow(settings=s)
    prefs_apply.apply_settings(w, s)
    dlg = PreferencesDialog(s, w)
    dlg.applied.connect(lambda new: prefs_apply.apply_settings(w, new))   # as MainWindow.preferences
    dlg.show()
    table = dlg.findChildren(ElementTable)[0].table

    def icon_color(row):
        img = dlg.pages.item(row).icon().pixmap(36, 36).toImage()
        pixels = (img.pixelColor(x, y) for x in range(img.width()) for y in range(img.height()))
        return next(c for c in pixels if c.alpha() == 255).name().upper()

    try:
        assert theme.PALETTES["paper"]["bg"] in dlg.styleSheet()
        for name in ("graphite", "Glow", "paper"):
            dlg.set_value("general.ui_theme", name)
            dlg.apply()
            t = theme.palette(name)
            css = dlg.styleSheet()
            assert f"QDialog#prefs {{ background: {t['bg']}; }}" in css, name
            assert table.item(0, 0).foreground().color().name().upper() == t["muted"]
            assert icon_color(0) == t["secondary"]
            if name == "Glow":
                assert 'font-family: "JetBrains Mono"' in css   # the theme's mono font first
                assert "QLabel#pageTitle { color: #33FF66; }" in css            # its qss, last
            else:
                assert "JetBrains Mono" not in css and "UI theme" not in css
    finally:
        dlg.close()
        theme.use(theme.DEFAULT)
        w.close()

def test_panel_headers_line_up_and_buttons_use_icons(app, pipe):
    """Dock title bars and tab-group heads share one height and inset, and no button is labelled
    with a symbol glyph (their size and baseline depend on the platform's fallback font)."""
    import unicodedata

    from ewald.gui import header
    from ewald.gui.app import MainWindow

    w = MainWindow(pipe)
    w.resize(1300, 820)
    w.show()
    app.processEvents()
    bars = [d.titleBarWidget() for d in w.findChildren(QtWidgets.QDockWidget) if d.isVisible()]
    nb_bar = w.notebook_dock.titleBarWidget()
    tabs = w.panel.tabs
    assert tabs.row.parent() is nb_bar and not nb_bar.title.isVisible()  # the tab row is the title bar
    heads = bars + [tabs.tabBar()]
    heads += [g.head for g in w.workbench.findChildren(QtWidgets.QWidget) if hasattr(g, "head") and g.isVisible()]
    assert len(heads) >= 3
    assert {h.height() for h in heads} <= {header.height(), header.height() + 1}
    tops = {h.mapTo(w, QtCore.QPoint(0, 0)).y() for h in heads if h.mapTo(w, QtCore.QPoint(0, 0)).y() < 200}
    assert len(tops) == 1  # notebook, 3D view and Display headers start on one line
    for b in w.findChildren(QtWidgets.QAbstractButton):
        symbols = [c for c in b.text() if unicodedata.category(c) == "So" or 0x2190 <= ord(c) <= 0x2BFF]
        assert not symbols, (b.objectName(), b.toolTip(), b.text())
    bar = tabs.tabBar()
    empty = QtCore.QPointF(bar.width() - 5, bar.height() / 2)  # right of the last tab
    assert bar.tabAt(empty.toPoint()) < 0
    press = QtGui.QMouseEvent(QtCore.QEvent.MouseButtonPress, empty, bar.mapToGlobal(empty),
                              QtCore.Qt.LeftButton, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
    bar.mousePressEvent(press)
    assert not press.isAccepted()  # left to the dock title bar, which starts the panel drag
    w.panel.new_notebook()
    first, second = tabs.widget(0), tabs.widget(1)
    bar.moveTab(1, 0)  # reordering tabs reorders the pages with them
    assert tabs.widget(0) is second and tabs.currentWidget() is tabs.widget(bar.currentIndex())
    tabs.setCurrentWidget(first)
    assert tabs.currentWidget() is first and tabs.indexOf(first) == 1
    nb_bar.fold.click()  # folding leaves the strip with the name
    app.processEvents()
    assert nb_bar.collapsed and nb_bar.vtitle.isVisible() and not tabs.row.isVisible()
    nb_bar.toggle()
    app.processEvents()
    assert not nb_bar.collapsed and tabs.row.isVisible() and not nb_bar.vtitle.isVisible()
    tl = w.timeline
    tl.play.setChecked(True)
    assert tl.play.property("ewald_icon") == "pause"
    tl.play.setChecked(False)
    w.set_minimal(True)
    assert w.minimal_exit.isVisible() and w.minimal_note.isVisible()
    w.menuBar().show()  # what a tap on Alt does; the View menu entry must leave minimal mode
    view_menu = next(a.menu() for a in w.menuBar().actions() if a.text().replace("&", "") == "View")
    next(a for a in view_menu.actions() if a.text().replace("&", "").startswith("Minimal mode")).trigger()
    assert not w.minimal and not w.minimal_exit.isVisible() and w.statusBar().isVisible()
    w.close()

def test_menu_audit_fixes(app, cu_fcc):
    """Insert › Analysis greys out trajectory analyses for one frame; the palette lists each step
    once (Insert › Step), lists greyed-out ones greyed with the reason and has the menus filled on opening; Window ›
    Command palette carries Ctrl+K; one entry each for Ask Claude, Run all and the plugin file."""
    from PySide6 import QtGui

    from ewald.gui.app import MainWindow
    from ewald.gui.palette import menu_entries

    w = MainWindow(Pipeline(StaticSource([cu_fcc])))
    w.analysis_menu.aboutToShow.emit()
    state = {a.data(): a.isEnabled() for a in w.analysis_menu.actions()}
    assert state["msd"] is False and state["vacf"] is False and state["rdf"] is True
    labels = [label for label, path, _ in menu_entries(w.menuBar()) if path.startswith("Insert › Step")]
    assert labels and len(labels) == len(set(labels))
    acts = [a for a in w.menuBar().findChildren(QtGui.QAction) if a.text()]
    texts = [a.text().replace("&", "") for a in acts]
    pal = next(a for a in acts if a.text() == "Command &palette")
    assert pal.shortcut() == QtGui.QKeySequence("Ctrl+K")
    assert texts.count("AI chat") == 1 and "Ask AI about selection…" not in texts
    assert next(a for a in acts if a.text() == "&AI chat").shortcut() == QtGui.QKeySequence("Ctrl+J")
    assert "Restart and run all" not in texts and "Load plugin file…" not in texts
    assert "Dark background" not in [a.text() for a in w.menuBar().actions()[2].menu().actions()]
    assert "Structure theme" in texts and "Theme" not in texts
    w.step_menu.aboutToShow.emit()                       # one frame of Cu: no trajectory steps
    steps = {a.text(): a for sub in w.step_menu.actions() if sub.menu() for a in sub.menu().actions()}
    assert not steps["Mean squared displacement / diffusion"].isEnabled()
    assert "trajectory" in steps["Mean squared displacement / diffusion"].toolTip()
    assert not steps["Isosurface"].isEnabled() and steps["Common neighbor analysis"].isEnabled()
    # the palette (Ctrl+K and + Step) lists those greyed, with the reason, after the steps that work
    from ewald.gui.palette import UNAVAILABLE, CommandPalette, Unavailable

    entries = menu_entries(w.step_menu)
    msd = next(e for e in entries if e[0] == "Mean squared displacement / diffusion")
    assert isinstance(msd[2], Unavailable) and "trajectory" in msd[2].reason
    pal = CommandPalette(entries, w)
    pal.edit.setText("mean squared")
    rows = [pal.list.item(k) for k in range(pal.list.count())]
    grey = next(r for r in rows if r.text() == msd[0])
    assert grey.data(UNAVAILABLE) == msd[2].reason and pal.list.currentItem() is not grey
    pal.list.setCurrentItem(grey)
    count = len(w.pipeline.modifiers)
    pal._run()                                           # Enter on a greyed step adds nothing
    assert len(w.pipeline.modifiers) == count
    w.close()

def test_menu_ux_review(app, cu_fcc):
    """2026-10-23 menu review: Insert › Step › Plugins and the palette work before + Step was ever
    opened; Tools ticks the viewport tool in use; View › Orthographic follows the view; Window
    groups its entries; Notebook runs and interrupts the current cell; the palette shows shortcuts."""
    from PySide6 import QtGui

    from ewald.gui.app import MainWindow
    from ewald.gui.palette import menu_entries

    w = MainWindow(Pipeline(StaticSource([cu_fcc])))
    w.panel.new_notebook()
    w.step_menu.aboutToShow.emit()                # raised AttributeError before + Step was opened
    plug = next(a.menu() for a in w.step_menu.actions() if a.text() == "Plugins")
    assert "Load plugin file…" in [a.text() for a in plug.actions()]
    w.viewport.set_tool("distance")
    w.tools_menu.aboutToShow.emit()
    ticked = [a.data() for a in w.tools_menu.actions() if a.isChecked()]
    assert ticked == ["distance"]
    next(a for a in w.tools_menu.actions() if a.data() == "pick").trigger()
    assert w.viewport.tool == "pick"
    w.menuBar().actions()[2].menu().aboutToShow.emit()   # View: the tick follows the view
    assert w.ortho_action.isChecked() is w.viewport.ortho is True
    w.ortho_action.setChecked(False)
    assert w.viewport.ortho is False
    w.ortho_action.setChecked(True)
    assert w.viewport.ortho is True
    window = [a.text() for a in w.window_menu.actions()]
    assert window[2] == "" and window.index("&AI chat") < window.index("&Structure")
    notebook = [a.text().replace("&", "") for a in w.notebook_menu.actions()]
    assert "Run current cell" in notebook and "Interrupt" in notebook
    entries = {label: where for label, where, _ in menu_entries(w.menuBar())}
    assert entries["Command palette"].endswith(QtGui.QKeySequence("Ctrl+K").toString(QtGui.QKeySequence.NativeText))
    w.close()

def test_menu_reorganization(app, cu_fcc, tmp_path, monkeypatch):
    """The menu bar after the 2026-10-23 review (decisions D-menu): File › Open recent / Open from /
    Export, cell editing in Edit, Look along and Show in View, Quick analysis and Plot in Insert,
    side bars ticked in Window (Remotes with Ctrl+Alt+R), Help › Keyboard shortcuts, the
    Preferences pages, shortcuts written the macOS way and the palette's recent commands first."""
    from PySide6 import QtGui

    from ewald.gui import palette, welcome
    from ewald.gui.app import MainWindow
    from ewald.gui.palette import CommandPalette, menu_entries

    data = tmp_path / "POSCAR"
    data.write_text("x", encoding="utf-8")
    welcome.add_recent(str(data))
    w = MainWindow(Pipeline(StaticSource([cu_fcc])))
    menus = {a.text().replace("&", ""): a.menu() for a in w.menuBar().actions()}
    assert list(menus) == ["File", "Edit", "View", "Notebook", "Insert", "Tools", "Window", "Help"]

    def labels(menu):
        return [a.text().replace("&", "") for a in menu.actions() if a.text()]

    def sub(menu, title):
        return next(a.menu() for a in menu.actions() if a.menu() is not None and a.text().replace("&", "") == title)

    file_ = labels(menus["File"])
    assert {"Open recent", "Open from", "Export", "Import session (.ewald)…"} <= set(file_)
    assert "Remote computers (SSH profiles)…" not in file_ and "Session (.ewald)" not in file_
    new = next(a for a in menus["File"].actions() if a.text() == "&New notebook")
    assert QtGui.QKeySequence("Ctrl+N") in new.shortcuts() and QtGui.QKeySequence("Ctrl+T") in new.shortcuts()
    recent = sub(menus["File"], "Open recent")
    recent.aboutToShow.emit()
    assert labels(recent)[0] == "POSCAR" and "Clear recent files" in labels(recent)
    assert labels(sub(menus["File"], "Open from")) == ["Remote file (SSH)…", "Location…", "NEB folder…",
                                                       "Workflow folder…"]
    assert labels(sub(menus["File"], "Export"))[:3] == ["Image…", "Data…", "Movie…"]
    edit = labels(menus["Edit"])
    assert {"Cut cells", "Copy cells", "Paste cells below", "Delete cells", "Merge cells"} <= set(edit)
    assert "Plugin settings" not in edit
    assert not {"Cut cells", "Delete cells"} & set(labels(menus["Notebook"]))
    view = labels(menus["View"])
    assert view[:2] == ["Look along", "Orthographic"] and "Structure theme" in view and "Full screen" in view
    assert "View along a" not in view and "Fold all View cards" in labels(sub(menus["View"], "Layout"))
    assert labels(sub(menus["View"], "Show"))[:2] == ["Bonds", "Simulation cell"]
    insert = labels(menus["Insert"])
    assert {"Plot", "Quick analysis", "Cell above", "Cell below"} <= set(insert)
    assert "View" not in insert and "Analysis" not in insert and "Plugin step" not in insert
    assert "Command palette" in labels(menus["Tools"]) and "Command palette" not in labels(menus["Window"])
    window = labels(menus["Window"])
    assert window.index("Notebook") < window.index("AI chat") < window.index("Remotes") < window.index("Plugins")
    remotes = w.remotes_action
    assert remotes.shortcut() == QtGui.QKeySequence("Ctrl+Alt+R")
    remotes.trigger()
    menus["Window"].aboutToShow.emit()
    assert remotes.isChecked() and not w.remotes_dock.isHidden()
    remotes.trigger()
    assert w.remotes_dock.isHidden()
    help_ = labels(menus["Help"])
    assert help_[0] == "Tutorials" and "Keyboard shortcuts" in help_
    dlg = w.show_shortcuts()
    rows = dlg.rows()
    assert any(command == "Command palette" for _where, command, _keys in rows)
    assert any(where.startswith("Command mode") and command.startswith("Cut") for where, command, _keys in rows)
    dlg._filter("palette")
    assert dlg.tree.topLevelItem(0).isHidden() or "palette" in dlg.tree.topLevelItem(0).text(1).lower()
    dlg.close()
    w.analysis_menu.aboutToShow.emit()
    assert "table" in next(a for a in w.analysis_menu.actions() if a.data() == "rdf").toolTip()

    # shortcuts named in tooltips follow the platform
    monkeypatch.setattr(palette.sys, "platform", "darwin")
    monkeypatch.setattr(palette, "native_keys", lambda k: "<" + k + ">")
    assert palette.native_text("Run all (Ctrl+Shift+Enter)") == "Run all (<Ctrl+Shift+Enter>)"
    monkeypatch.setattr(palette.sys, "platform", "win32")
    assert palette.native_text("Run all (Ctrl+Shift+Enter)") == "Run all (Ctrl+Shift+Enter)"
    monkeypatch.undo()

    # the palette lists the commands run last first when nothing is typed
    monkeypatch.setattr(palette, "RECENT", [])
    entries = menu_entries(w.menuBar())
    pal = CommandPalette(entries, w)
    pal.edit.setText("zoom to fit")
    ran = []
    monkeypatch.setattr(pal, "entries", [(l, k, (lambda l=l: ran.append(l))) for l, k, _ in entries])
    pal._run()
    pal = CommandPalette(entries, w)
    assert pal.list.item(0).text().startswith("Zoom to fit") and palette.RECENT == ["Zoom to fit"]
    # ... and keeps them for the next session (recent_commands.json in the config folder)
    assert palette.recent_commands_path().read_text(encoding="utf-8") == '["Zoom to fit"]'
    monkeypatch.setattr(palette, "RECENT", [])
    monkeypatch.setattr(palette, "_RECENT_LOADED", False)
    assert palette.load_recent_commands() == ["Zoom to fit"]
    palette.recent_commands_path().write_text("not json", encoding="utf-8")
    monkeypatch.setattr(palette, "RECENT", [])
    monkeypatch.setattr(palette, "_RECENT_LOADED", False)
    assert palette.load_recent_commands() == []           # a broken file is no recent commands
    w.close()

def test_search_box_centered_and_step_button(app, cu_fcc, monkeypatch):
    """The search box sits in the middle of the window and the palette opens right below it; the
    notebook bar's + Step lists the steps to search and adds the picked one after the current
    cell; in minimal mode the Menus button keeps the bottom strip to itself."""
    from ewald.gui import palette
    from ewald.gui.app import MainWindow

    assert palette.fuzzy_score("msd", "Mean squared displacement / diffusion") > \
        palette.fuzzy_score("msd", "Combine datasets (add particles from a file)")
    w = MainWindow(Pipeline(StaticSource([cu_fcc])))
    w.resize(1400, 900)
    w.show()
    w.panel.new_notebook()
    app.processEvents()
    box = w.command_center.box
    center = box.mapTo(w, QtCore.QPoint(box.width() // 2, 0)).x()
    assert abs(center - w.width() // 2) <= 2 and box.width() == palette.CommandCenter.WIDTH
    opened = []
    monkeypatch.setattr(palette.CommandPalette, "exec", lambda self: opened.append(self))
    w.command_palette()
    pal = opened.pop()
    top_left = box.mapToGlobal(QtCore.QPoint(0, box.height()))
    assert pal.y() == top_left.y() + 2 and abs(pal.x() + pal.width() // 2 - (top_left.x() + box.width() // 2)) <= 1
    w.resize(700, 900)    # little room: the box moves right of the buttons, never over them
    app.processEvents()
    assert box.mapTo(w, QtCore.QPoint(0, 0)).x() >= w.command_center.mapTo(w, QtCore.QPoint(0, 0)).x()

    view = w.panel.view
    current = view.current
    view.toolbar.step_button.click()
    pal = opened.pop()
    labels = [label for label, _kind, fn in pal.entries if not isinstance(fn, palette.Unavailable)]
    greyed = [label for label, _kind, fn in pal.entries if isinstance(fn, palette.Unavailable)]
    assert "Common neighbor analysis" in labels and "Mean squared displacement / diffusion" in greyed  # one frame
    assert pal.edit.placeholderText() == "Search steps…"
    pal.edit.setText("common neighbor")
    pal._run()
    assert "CommonNeighborAnalysis" in view.current.source
    index = view.notebook.cells.index(view.current)
    assert current is None or view.notebook.cells.index(current) == index - 1

    w.set_minimal(True)
    app.processEvents()
    assert w.contentsMargins().bottom() >= w.minimal_exit.height()
    w.set_minimal(False)
    assert w.contentsMargins().bottom() == 0
    w.close()

def test_preferences_pages_after_menu_review(app):
    """Preferences: 3D view, Atoms & bonds, Plots, Notebooks and Plugins pages; old page names
    still open the right page; the AI page starts with the provider."""
    from ewald import settings
    from ewald.gui.preferences import LAYOUT, PreferencesDialog

    assert settings.PAGES == ("General", "Codes", "3D view", "Atoms & bonds", "Rendering", "Plots", "Notebooks",
                              "Compute", "Python", "AI", "Plugins")
    assert settings.OPTION["python.plot_style"].page == "Plots" == settings.OPTION["plots.size"].page
    assert settings.OPTION["python.run_notebooks"].page == "Notebooks"
    assert settings.OPTION["python.plugin_catalogs"].page == "Plugins"
    assert settings.OPTION["viewport.target_fps"].page == "3D view"
    assert [title for title, _keys in LAYOUT["AI"][1]][:2] == ["Saved connections", "Provider"]
    dlg = PreferencesDialog(settings.Settings(), page="Viewports")
    assert dlg.pages.currentItem().text() == "3D view"
    dlg.show_page("Elements")
    assert dlg.pages.currentItem().text() == "Atoms & bonds"
    dlg.close()

def test_side_bar_and_tab_menus_after_menu_review(app, tmp_path):
    """The Plugins side bar puts its install choices in a menu; a notebook tab can close the
    others and show its file's folder."""
    from ewald.gui.app import MainWindow
    from ewald.notebook import Notebook

    w = MainWindow()
    buttons = [b.text() for b in w.plugins_panel.findChildren(QtWidgets.QToolButton) if b.text()]
    assert "Install" in buttons and "Create with AI…" in buttons and "pip…" not in buttons
    install = next(b for b in w.plugins_panel.findChildren(QtWidgets.QToolButton) if b.text() == "Install")
    assert [a.text() for a in install.menu().actions()] == ["From file…", "With pip…"]
    path = tmp_path / "a.py"
    Notebook().save(str(path))
    w.open_notebook(str(path), run=False)
    w.panel.new_notebook()
    tabs = w.panel.tabs
    assert tabs.count() == 2
    tabs.close_others(1)
    QtWidgets.QApplication.processEvents()
    assert tabs.count() == 1
    w.close()

def test_layout_moves_grey_out_when_they_do_nothing(app, pipe):
    """View › Layout: a view alone in its group cannot split off itself; the menu says so."""
    from ewald.gui.app import MainWindow

    w = MainWindow(pipe)
    wb = w.workbench
    wb.active = wb.group_of(w.viewport)
    wb.update_actions()
    acts = {a.text(): a for a in wb.actions()}
    assert not acts["Split right"].isEnabled() and "alone" in acts["Split right"].toolTip()
    assert acts["Move tab down"].isEnabled()            # into the panel
    wb.enable_actions()
    assert acts["Split right"].isEnabled()
    groups = len(wb.layout.groups())
    acts["Split right"].trigger()                        # the shortcut path checks too: no change
    assert len(wb.layout.groups()) == groups
    w.close()

def test_render_frame_on_the_legacy_gl_view(app, pipe, monkeypatch):
    """The OpenGL 1.x viewport (ssh -X) shows the Render frame too: the dimmed outside, the outline and
    the handles drawn by its own paint, dragged through the same event filter on its GL window."""
    from ewald.gui.app import MainWindow
    from ewald.gui.legacy_gl import LegacyRenderer
    from ewald.gui.legacy_viewport import LegacyViewport

    monkeypatch.setenv("EWALD_VIEWPORT", "legacy-gl")
    w = MainWindow(pipe)
    w.resize(1200, 800)
    w.show()
    app.processEvents()
    vp, frame = w.viewport, w.render_frame
    assert isinstance(vp, LegacyViewport) and frame is not None and frame.widget is vp.view
    assert vp.frame_overlay is frame and frame.geometry() is None   # hidden off the Render page
    w.set_workspace(1)
    app.processEvents()
    assert frame.visible

    def paint():
        app.processEvents()
        vp.view.makeCurrent()
        vp.view.paintGL()
        vp.view.doneCurrent()
        return vp.view.grabFramebuffer()

    img = paint()
    ratio = vp.view.devicePixelRatio()
    g = frame.geometry(ratio)
    left, top, fw, fh = frame.rect()
    W, H = vp.view.width(), vp.view.height()
    acc = QtGui.QColor(*[round(255 * c) for c in g["accent"]])
    edge = img.pixelColor(round((left + fw / 2) * ratio), round(top * ratio))      # the north handle
    assert abs(edge.red() - acc.red()) + abs(edge.green() - acc.green()) + abs(edge.blue() - acc.blue()) < 40
    dim, loop, handles = LegacyRenderer.frame_quads(W, H, frame.geometry())
    assert dim.shape == (4, 4, 2) and handles.shape == (8, 4, 2) and loop.shape == (5, 2)
    assert np.abs(loop).max() <= 1.0 + 1e-9

    rect = frame.rect()
    x0, y0 = rect[0] + rect[2], rect[1] + rect[3]
    for kind, x, y, buttons in ((QtCore.QEvent.MouseButtonPress, x0, y0, QtCore.Qt.LeftButton),
                                (QtCore.QEvent.MouseMove, x0 - 40, y0 - 10, QtCore.Qt.LeftButton),
                                (QtCore.QEvent.MouseButtonRelease, x0 - 40, y0 - 10, QtCore.Qt.NoButton)):
        e = QtGui.QMouseEvent(kind, QtCore.QPointF(x, y), QtCore.QPointF(x, y), QtCore.Qt.LeftButton, buttons,
                              QtCore.Qt.NoModifier)
        assert frame.eventFilter(vp.view, e)
    assert frame.region is not None and frame.region[2] < 0.95
    assert w.pipeline.view.region == pytest.approx(list(frame.region), abs=1e-3)
    before = vp.plotter.camera.parallel_scale
    w.render_page.fit_frame()
    assert vp.plotter.camera.parallel_scale != before
    w.set_workspace(0)
    app.processEvents()
    assert not frame.visible and frame.geometry() is None
    w.close()


def test_render_page_frame_on_the_3d_view(app, pipe, tmp_path):
    """The Render page shows the live 3D view with the picture's frame; dragging the frame sets the
    region (written to pipe.view), a side changes the picture size, Fit zooms the view into the frame."""
    from ewald.gui.app import MainWindow
    from ewald.gui.render_frame import drag_rect, hit_test, keep_inside

    w = MainWindow(pipe)
    w.resize(1200, 800)
    w.show()
    app.processEvents()
    page, frame = w.render_page, w.render_frame
    assert frame is not None and not frame.visible
    w.set_workspace(1)
    app.processEvents()
    assert frame.visible and w.viewport.isVisible()
    assert w.viewport.geometry().size() == page.live_slot.size()      # the viewport sits in the page
    assert frame.aspect == pytest.approx(page.aspect)
    rect = frame.rect()
    assert hit_test(rect, rect[0], rect[1]) == "nw" and hit_test(rect, rect[0] + rect[2] / 2, rect[1]) == "n"
    assert hit_test(rect, rect[0] + rect[2] / 4, rect[1] + rect[3]) == "move"
    assert hit_test(rect, rect[0] + rect[2] / 2, rect[1] + rect[3] / 2) is None  # inside: turns the view

    def drag(part_pos, delta):
        widget = frame.widget
        x0, y0 = part_pos
        for kind, x, y, buttons in ((QtCore.QEvent.MouseButtonPress, x0, y0, QtCore.Qt.LeftButton),
                                    (QtCore.QEvent.MouseMove, x0 + delta[0], y0 + delta[1], QtCore.Qt.LeftButton),
                                    (QtCore.QEvent.MouseButtonRelease, x0 + delta[0], y0 + delta[1], QtCore.Qt.NoButton)):
            e = QtGui.QMouseEvent(kind, QtCore.QPointF(x, y), QtCore.QPointF(x, y), QtCore.Qt.LeftButton, buttons,
                                  QtCore.Qt.NoModifier)
            assert frame.eventFilter(widget, e)

    camera = tuple(w.viewport.plotter.camera.position)
    drag((rect[0] + rect[2], rect[1] + rect[3]), (-40, -10))        # se corner: smaller, same aspect
    assert tuple(w.viewport.plotter.camera.position) == camera      # the view did not turn
    assert frame.region is not None and frame.region[2] < 0.92
    assert frame.aspect == pytest.approx(page.aspect)
    assert w.pipeline.view.region == pytest.approx(list(frame.region), abs=1e-3)   # into the notebook view
    kw = page.render_kwargs()
    assert kw["region"] == pytest.approx(frame.region, abs=1e-3)
    width = page.width.value()
    rect = frame.rect()
    drag((rect[0] + rect[2], rect[1] + rect[3] / 2), (30, 0))      # east side: a wider picture
    assert page.preset.currentText() == "Custom (px)" and page.width.value() > width
    assert frame.aspect == pytest.approx(page.aspect, rel=0.02)
    assert keep_inside((-50, 10, 100, 80), (400, 300), "move")[0] == 0
    assert drag_rect((0, 0, 100, 50), "se", 20, 0, 2.0)[0][2:] == pytest.approx((120, 60))

    before = w.viewport.plotter.camera.parallel_scale
    page.fit_frame()
    assert w.viewport.plotter.camera.parallel_scale != before
    page.output.setText(str(tmp_path / "f.png"))
    page.quality.setCurrentText("Draft")
    page.set_renderer("opengl")
    w.render_from_page()
    w.wait_render()
    assert os.path.getsize(tmp_path / "f.png") > 1000 and page.left_stack.currentIndex() == 1
    assert not frame.visible                                         # the picture is shown, not the view
    assert "region=" in page.code.toPlainText()
    page.show_live(True)
    assert frame.visible
    state = page.state()
    page.set_region(None, write=True)
    assert frame.region is None and "region" not in w.pipeline.view.changed()
    page.set_state(state)
    assert frame.region == pytest.approx(state["region"])
    w.pipeline.view.update(region=(0.0, 0.0, 0.5))                   # a view cell sets the frame
    w.recompute()
    app.processEvents()
    assert frame.region == pytest.approx((0.0, 0.0, 0.5))
    w.set_workspace(0)
    assert not frame.visible
    w.settings["viewport.render_frame"] = True
    w._render_frame_visibility()
    assert frame.visible
    w.close()

def test_compute_device_lives_in_preferences(app, pipe):
    """No toolbar device switch: Preferences › Compute › Device (CPU by default) sets the window's
    device and the notebook pipe's, unless the pipe chose one itself."""
    from ewald import settings
    from ewald.gui.app import MainWindow
    from ewald.gui.preferences import apply_settings

    s = settings.Settings()
    w = MainWindow(pipe, settings=s)
    assert not hasattr(w, "device_combo") and w.device == "cpu" and w.pipeline.device == "cpu"
    s["compute.device"] = "auto"
    apply_settings(w, s)
    assert w.device == "auto" and w.pipeline.device == "auto"
    w.pipeline.device = "cuda"                      # chosen in a cell: kept
    s["compute.device"] = "cpu"
    apply_settings(w, s)
    assert w.device == "cpu" and w.pipeline.device == "cuda"
    w.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_activity_bar_order_icons_and_tooltips(app, pipe, monkeypatch):
    """Work side bars on top, Plugins and Preferences at the bottom, the Window menu in the same
    order, and every tooltip names its shortcut (D35)."""
    from ewald.gui.app import MainWindow
    from ewald.gui.icons import PATHS

    w = MainWindow(pipe)
    acts = w.activity_bar.actions()
    titles = [a.text() for a in acts]
    assert titles.index("AI chat") == 1 and titles[-2:] == ["Plugins", "Preferences"]
    spacer = w.activity_bar.widgetForAction(acts[titles.index("Plugins") - 1])
    assert spacer.objectName() == "activitySpacer"             # pushes the management group down
    assert [w.activity_buttons[n].property("ewald_icon") for n in ("AI chat", "Remotes", "Preferences")] \
        == ["ai", "remote", "settings"]
    assert PATHS["claude"] == PATHS["ai"]                      # old icon name still works for plugins
    assert w.plugin_panels["workflows"]["plugin"].icon == "workflow"
    tips = {n: w.activity_buttons[n].toolTip() for n in ("AI chat", "Remotes", "Plugins", "Preferences")}
    assert all("Ctrl+" in t or "\u2318" in t for t in tips.values()), tips
    side = [a.text().replace("&", "") for a in w.side_bar_actions]
    assert side == ["Notebook", "AI chat", "Remotes", "Plugins"]
    bar_order = [t for t in titles if t in side]
    assert bar_order == side
    opened = []
    monkeypatch.setattr(w, "preferences", lambda page=None: opened.append(page))
    w.activity_buttons["Preferences"].trigger()
    assert opened == [None] and not w.activity_buttons["Preferences"].isCheckable()
    w.close()

def test_preferences_pages_use_the_shared_icons():
    """Preferences pages draw their icons from icons.PATHS, so Notebooks, AI and Plugins look
    the same as on the activity bar."""
    from ewald.gui.icons import PATHS
    from ewald.gui.pref_widgets import PAGE_ICONS
    from ewald.settings import PAGES

    assert set(PAGE_ICONS) == set(PAGES) and all(name in PATHS for name in PAGE_ICONS.values())
    assert (PAGE_ICONS["Notebooks"], PAGE_ICONS["AI"], PAGE_ICONS["Plugins"]) == ("notebook", "ai", "plugins")

def test_activity_bar_overflow_and_hidden_buttons(app, pipe, monkeypatch):
    """Too many side bars for the window's height: the top group ends in "More side bars" with
    the rest, Plugins and Preferences stay, an open side bar keeps its button and buttons hidden
    from the right-click menu are saved (D38)."""
    from ewald import plugins
    from ewald.gui.app import MainWindow

    monkeypatch.setattr(plugins, "_registry", plugins._Registry())
    for i in range(14):
        plugins.register_panel(f"p{i}", lambda context: QtWidgets.QLabel("x"), title=f"Panel {i}")
    w = MainWindow(pipe)
    w.resize(900, 600)
    w.show()
    for _ in range(5):
        app.processEvents()
    w.arrange_activity_bar()
    bar = w.activity_bar
    shown = lambda name: bar.widgetForAction(w.activity_buttons[name]).isVisible()   # noqa: E731
    overflow = [a.text() for a in w._activity_overflow]
    assert w.activity_more.isVisible() and "Panel 13" in overflow and "Remotes" in overflow
    assert shown("Plugins") and shown("Preferences") and shown("Notebook")
    ext = [b for b in bar.findChildren(QtWidgets.QToolButton) if b.objectName() == "qt_toolbar_ext_button"]
    assert not any(b.isVisible() for b in ext)                  # Qt's own overflow arrow never shows
    w.show_plugin_panel("p13")
    app.processEvents()
    assert w.activity_buttons["plugin:p13"].isVisible()         # the open side bar keeps its button
    w.set_activity_hidden("Panel 0", True)
    assert "Panel 0" not in [a.text() for a in w._activity_overflow] and not w.activity_buttons["plugin:p0"].isVisible()
    assert w.settings["general.activity_hidden"] == "Panel 0"
    assert "Panel 0" in [a.text() for a in w.plugin_panel_actions]   # still in the Window menu
    w.set_activity_hidden(None)
    assert w.settings["general.activity_hidden"] == ""
    w.resize(900, 1400)
    for _ in range(5):
        app.processEvents()
    w.arrange_activity_bar()
    if bar.height() > 22 * 46:                                  # tall enough for every button
        assert not w.activity_more.isVisible() and not w._activity_overflow
    w.close()

def test_open_location_opens_a_scheme_path(app, cu_fcc, monkeypatch):
    from ewald import plugins, settings
    from ewald.gui.app import MainWindow

    seen = []

    def fake(path, **kwargs):
        seen.append(path)
        return [cu_fcc]

    plugins.register_reader("fake-scheme", fake, schemes=("fakeloc",), priority=None)
    try:
        w = MainWindow(settings=settings.Settings())
        assert "fakeloc" in w.location_schemes()
        monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *a, **k: ("fakeloc:1234/scf", True))
        assert w.open_location_dialog() is not None
        assert seen == ["fakeloc:1234/scf"] and w.pipeline.num_frames == 1
        assert w._last_location == "fakeloc:1234/scf"
        monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *a, **k: ("", False))
        assert w.open_location_dialog() is None
        w.close()
    finally:
        plugins._registry.readers.pop("fake-scheme", None)

def test_ewald_link_asks_then_opens_a_reader_location(app, cu_fcc, monkeypatch):
    """An ewald:// link from a web page shows what it opens, opens it on OK like Open location,
    and refuses what no installed reader serves (a local path) with a message."""
    from ewald import plugins, settings
    from ewald.gui import links
    from ewald.gui.app import MainWindow

    seen, asked, warned = [], [], []
    plugins.register_reader("fake-scheme", lambda path, **k: seen.append(path) or [cu_fcc],
                            schemes=("fakeloc",), priority=None)
    try:
        w = MainWindow(settings=settings.Settings())
        monkeypatch.setattr(links, "confirm", lambda win, link: asked.append(link) or False)
        assert w.open_from_os("ewald://open?location=fakeloc%3A42&title=Si%20bands") is None
        assert asked[0].title == "Si bands" and seen == []               # cancelled: nothing read
        monkeypatch.setattr(links, "confirm", lambda win, link: asked.append(link) or True)
        assert w.open_from_os("ewald://open?location=fakeloc%3A42") is not None
        assert seen == ["fakeloc:42"] and w.pipeline.num_frames == 1
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a: warned.append(a[2]))
        assert w.open_from_os("ewald://open?location=%2Fetc%2Fpasswd") is None
        assert "installed reader" in warned[0] and seen == ["fakeloc:42"]
        w.settings["general.confirm_links"] = False                        # "Don't ask again"
        n = len(asked)
        w.open_from_os("ewald://open?location=fakeloc%3A43")
        assert len(asked) == n and seen[-1] == "fakeloc:43"
        w.close()
    finally:
        plugins._registry.readers.pop("fake-scheme", None)

def test_ewald_link_to_a_workflow_opens_every_step(app, cu_fcc, monkeypatch):
    """A link (or Open location) naming a run that a workflow source describes opens it as the
    Workflows side bar does, a notebook with every step, not as the one result its reader loads
    (a work-function WorkGraph opened as its bulk step); a step inside a run, or a location the
    source does not describe as steps, still opens as a file."""
    from ewald import plugins, settings
    from ewald.gui import links
    from ewald.gui.app import MainWindow
    from ewald.workflow import Workflow, WorkflowStep

    seen, opened = [], []

    class Runs:
        def list(self, query=None, cursor=None):
            return None

        def describe(self, ref):
            if ref == "fakewf:9":
                raise LookupError("not a workflow")
            if ref == "fakewf:8":
                return Workflow("calc", id="8", path="fakewf:8")
            return Workflow("workfunction", id="7", path="fakewf:7", steps=[
                WorkflowStep("bulk", path="fakewf:7/bulk"), WorkflowStep("slab_100", path="fakewf:7/slab_100")])

    plugins.register_reader("fakewf-reader", lambda path, **k: seen.append(path) or [cu_fcc],
                            schemes=("fakewf",), priority=None)
    plugins.register_workflow_source("fakewf-src", Runs, schemes=("fakewf",))
    try:
        w = MainWindow(settings=settings.Settings())
        monkeypatch.setattr(links, "confirm", lambda win, link: True)
        monkeypatch.setattr(w, "open_workflow", lambda wf: opened.append(wf) or wf)
        w.open_from_os("ewald://open?location=fakewf%3A7&title=PK%207")
        assert [s.name for s in opened[0].steps] == ["bulk", "slab_100"] and seen == []
        w.open_location_dialog("fakewf:7")                       # Ctrl+L: the same
        assert len(opened) == 2 and seen == []
        for location in ("fakewf:7/slab_100", "fakewf:8", "fakewf:9"):   # a step, no steps, refused
            w.open_location_dialog(location)
        assert seen == ["fakewf:7/slab_100", "fakewf:8", "fakewf:9"] and len(opened) == 2
        w.close()
    finally:
        plugins._registry.readers.pop("fakewf-reader", None)
        plugins._registry.workflows.pop("fakewf-src", None)


def test_window_registers_links_at_start_only_when_allowed(app, monkeypatch):
    from ewald import deeplink, settings
    from ewald.gui import workers
    from ewald.gui.app import MainWindow

    calls = []
    monkeypatch.setattr(deeplink, "ensure_registered", lambda: calls.append(1) or "Registered")
    monkeypatch.setattr(workers, "start", lambda fn, then, **k: then(fn(), None))
    w = MainWindow(settings=settings.Settings())
    w.settings["general.register_links"] = False
    w.register_links_quietly()
    assert calls == []
    w.settings["general.register_links"] = True
    w.register_links_quietly()
    assert calls == [1]
    w.close()

def test_gui_main_forwards_only_link_starts(monkeypatch):
    from ewald import gui
    from ewald.gui import links

    sent = []
    monkeypatch.setattr(links, "forward", lambda args: sent.append(args) or True)
    assert not gui._forward_links(["POSCAR"]) and not gui._forward_links([])
    assert not gui._forward_links(["ewald://open?location=a:1", "POSCAR"])   # files: a window of its own
    assert gui._forward_links(["ewald://open?location=a:1"]) and sent == [["ewald://open?location=a:1"]]

def test_link_confirm_box_dont_ask_again(app, monkeypatch):
    from ewald import settings
    from ewald.deeplink import DeepLink
    from ewald.gui import links

    class Win(QtWidgets.QWidget):
        pass

    win = Win()
    win.settings = settings.Settings()
    shown = []

    def run(box):
        shown.append(box.text())
        box.checkBox().setChecked(True)
        next(b for b in box.buttons() if b.text() == "Open").click()

    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", run)
    assert links.confirm(win, DeepLink("fakeloc:1", "<b>x</b>"))
    assert "fakeloc:1" in shown[0] and "&lt;b&gt;x" in shown[0]            # the title is text, not HTML
    assert win.settings["general.confirm_links"] is False
    _dispose(win)

def test_pyside_does_not_scan_modules_imported_after_it(app):
    """PySide6's import hook read the source of every module imported after it, to look for
    ``__feature__`` options (1.3 s of the Windows start-up); the GUI turns that scan off."""
    import sys

    import ewald.gui.app  # noqa: F401  (switches the scan off once PySide6 is loaded)

    feature = sys.modules.get("shibokensupport.feature")
    if feature is None or not hasattr(feature, "_mod_uses_pyside"):
        pytest.skip("this PySide6 has no feature scan")
    assert feature._mod_uses_pyside(sys.modules["ewald.gui.app"]) is False

def test_resize_handles_are_visible_in_every_theme(app):
    """Dock separators and split handles show a rule that thickens into a pill grip, in a 7 px hit
    area (the owner could only find the notebook/structure boundary by hovering, then found the
    plain border rule too faint under the grip), in every UI theme."""
    from PySide6 import QtGui

    from ewald.gui import theme

    saved = dict(theme.TOKENS), dict(theme.STYLE)
    # images are cached in the temp folder by content: an older grip drawing there is not reused
    first = theme.image("grip_v")
    entry = theme._IMAGES["grip_v"]
    try:
        theme._IMAGES["grip_v"] = (entry[0], entry[1].replace("v24", "v20"), *entry[2:])
        assert theme.image("grip_v") != first
    finally:
        theme._IMAGES["grip_v"] = entry
    # the pointer, wherever an earlier test left it, must not hover a separator (the hover color differs)
    QtGui.QCursor.setPos(app.primaryScreen().geometry().bottomRight())
    try:
        for name in theme.PALETTES:
            t = theme.use(name)
            for img in ("grip_v", "grip_h", "grip_v_hover", "grip_h_hover"):
                path = theme.image(img)      # PNG (Qt squares SVG style-sheet images) with a @2x copy
                small, large = QtGui.QImage(path), QtGui.QImage(path.replace(".png", "@2x.png"))
                assert sorted((small.width(), small.height())) == [7, 32] and large.width() == 2 * small.width()
            rule = theme._mix(t["border"], t["muted"], theme.RULE)
            w = QtWidgets.QMainWindow()
            w.setStyleSheet(theme.stylesheet())
            w.resize(400, 300)
            split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
            split.addWidget(QtWidgets.QLabel("a"))
            split.addWidget(QtWidgets.QLabel("b"))
            w.setCentralWidget(split)
            dock = QtWidgets.QDockWidget("notebook")
            dock.setWidget(QtWidgets.QLabel("cells"))
            w.addDockWidget(QtCore.Qt.LeftDockWidgetArea, dock)
            w.show()
            app.processEvents()
            im = w.grab().toImage()
            left, right = dock.geometry().right() + 1, w.centralWidget().geometry().left()
            assert right - left == 7, name                         # the separator's hit area
            row = [im.pixelColor(x, 20).name().upper() for x in range(left, right)]
            assert row == [t["panel"]] * 3 + [rule] + [t["panel"]] * 3, (name, row)
            mid = dock.geometry().center().y()
            grip = [im.pixelColor(x, mid).name().upper() for x in range(left, right)]
            assert grip[2:5] == [t["muted"]] * 3, (name, grip)     # the pill sits on the rule
            pill = [im.pixelColor(left + 3, y).name().upper() for y in range(mid - 20, mid + 20)]
            assert 18 <= pill.count(t["muted"]) <= 26, (name, pill)
            handle = split.handle(1)
            assert handle.height() == 7, name
            corner = handle.mapTo(w, QtCore.QPoint(0, 0))
            col = [im.pixelColor(corner.x() + 20, y).name().upper() for y in range(corner.y(), corner.y() + 7)]
            assert col == [t["panel"]] * 3 + [rule] + [t["panel"]] * 3, (name, col)
            w.close()
            _dispose(w)
    finally:
        theme.TOKENS.clear()
        theme.TOKENS.update(saved[0])
        theme.STYLE.clear()
        theme.STYLE.update(saved[1])
    css = theme.stylesheet()     # hover: an accent rule and a wider accent grip
    assert "QSplitter::handle:horizontal:hover" in css and "grip_v_hover" in css

def test_bundled_ui_fonts_are_registered(app):
    from PySide6 import QtGui

    from ewald.gui.fonts import load_fonts

    families = load_fonts()
    assert {"IBM Plex Sans", "IBM Plex Mono", "JetBrains Mono"} <= set(families)
    assert load_fonts() == families                      # once per process
    for family in ("JetBrains Mono", "IBM Plex Sans"):   # Qt adds "[foundry]" when the system has it too
        assert QtGui.QFontInfo(QtGui.QFont(family)).family().startswith(family)

def test_style_sheets_name_only_installed_font_families(app):
    """A family Qt cannot find (as the first choice or as a glyph fallback) makes it build its
    alias table: ~200 ms on macOS and a "Replace uses of missing font family" warning. The
    fallback lists name fonts of every platform; what reaches Qt is cut to what is installed."""
    import re

    from PySide6 import QtGui

    from ewald.gui import fonts, theme

    sans = fonts._system("GeneralFont")
    mac = {"ibm plex sans", "helvetica neue", "menlo"}        # no Segoe UI, Consolas or Inter
    windows = {"ibm plex sans", "segoe ui", "consolas"}
    rule = 'font-family: "IBM Plex Sans", "Inter", "Segoe UI", "Helvetica Neue", sans-serif;'
    assert fonts.css(rule, mac) == f'font-family: "IBM Plex Sans", "Helvetica Neue", "{sans}";'
    assert fonts.css(rule, windows) == f'font-family: "IBM Plex Sans", "Segoe UI", "{sans}";'
    mono = 'font-family: "IBM Plex Mono", "Menlo", "Consolas", monospace; }'
    fixed = fonts._system("FixedFont")
    assert fonts.css(mono, mac) == f'font-family: "Menlo", "{fixed}"; }}'
    assert fonts.installed(["Inter", "Fira Code"], set()) == [sans]   # never empty
    assert fonts.installed(["Menlo", "menlo", "MENLO"], mac) == ["Menlo"]

    known = {re.sub(r"\s*\[.*\]$", "", f).lower() for f in QtGui.QFontDatabase.families()}
    theme.apply(app, "graphite")
    lists = re.findall(r"font-family:\s*([^;}]+)", app.styleSheet())
    assert lists
    for names in lists:
        for name in names.split(","):
            assert name.strip().strip('"').lower() in known, name
    assert "Inter" not in theme.QSS

def test_first_run_notice_stays_until_the_window_is_up(app):
    """The first start after an install or update shows a notice before gui.app is imported and
    closes it once the main window is on screen; the saved stamp keeps it away next time."""
    from ewald.gui import first_run

    assert first_run.is_first_run()
    notice = first_run.start([])
    assert notice is not None and notice.isVisible() and notice.objectName() == "firstRunNotice"
    assert "first start" in notice.findChild(QtWidgets.QLabel, "firstRunBody").text()
    first_run.finish()
    assert not notice.isVisible()
    assert not first_run.is_first_run()
    assert first_run.start([]) is None

def test_notice_comes_before_the_heavy_imports():
    """The notice needs only the QApplication: VTK, pyvista and matplotlib load after it is up."""
    import subprocess
    import sys

    code = ("import sys, ewald.gui.first_run, ewald.gui.application\n"
            "print([m for m in ('vtkmodules', 'pyvista', 'pyvistaqt', 'matplotlib', 'ewald.gui.app')"
            " if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, encoding="utf-8", check=True)
    assert out.stdout.strip() == "[]"

def test_preferences_install_button_for_gpu_compute(app, monkeypatch):
    """Compute › Optional components › Install (D80): applies the edits, closes, then asks the
    window to pip-install CuPy with the CUDA wheels in the Plugins side bar."""
    import importlib.util

    from ewald import settings
    from ewald.gui.preferences import PreferencesDialog

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "cupy" else real(name, *a))
    monkeypatch.setattr(settings.sys, "platform", "linux")
    dlg = PreferencesDialog(settings.load(), page="Compute")
    asked = []
    dlg.installRequested.connect(asked.append)
    row = dlg.component_rows["cupy"]
    button = next(b for b in row.findChildren(QtWidgets.QPushButton) if b.text() == "Install")
    assert "cupy-cuda12x[ctk]" in button.toolTip()
    button.click()
    for _ in range(5):
        app.processEvents()
    assert asked == [["cupy-cuda12x[ctk]"]] and dlg.result() == QtWidgets.QDialog.Accepted


def test_session_question_names_code_in_nested_steps(app, tmp_path, vasp_dir, monkeypatch):
    """The "Python code in session" question also comes for code nested in a step's settings,
    and lists the steps; answering No loads them disabled."""
    import json

    from ewald import import_file
    from ewald.gui.app import MainWindow
    from ewald.session import save_session

    path = tmp_path / "s.ewald"
    save_session(path, import_file(vasp_dir / "XDATCAR"))
    doc = json.loads(path.read_text(encoding="utf-8"))
    inner = {"type": "PythonScript", "module": "ewald.modifiers.script",
             "parameters": {"source": "def modify(frame, data):\n    pass\n", "title": "inner code"}}
    doc["modifiers"] = [{"type": "ExpressionSelection", "module": "ewald.modifiers.selection",
                         "parameters": {"expression": "Position.X > 0"}, "extra": {"x": {"__modifier__": inner}}}]
    path.write_text(json.dumps(doc), encoding="utf-8", newline="\n")
    asked = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        lambda *a, **k: asked.append(a[2]) or QtWidgets.QMessageBox.No)
    w = MainWindow()
    try:
        assert w.load_session(str(path)) is not None
        assert len(asked) == 1 and "inner code" in asked[0]
    finally:
        w.close()


def test_open_dialog_frames_field_parses_like_load(app):
    """File › Open's Frames field takes what load(frames=) takes; a wrong value keeps the dialog open."""
    from ewald.gui.open_dialog import OpenDialog, parse_frames

    assert parse_frames("") is None and parse_frames(" all ") is None and parse_frames("::") is None
    assert parse_frames("::10") == "::10" and parse_frames(" 100 : ") == "100:" and parse_frames("-1") == "-1"
    assert parse_frames("0, 5,10") == [0, 5, 10]
    for bad in ("1:2:3:4", "a:b", "::0", "1, x"):
        with pytest.raises(ValueError):
            parse_frames(bad)
    dlg = OpenDialog(None, "All files (*)")
    assert dlg.testOption(QtWidgets.QFileDialog.DontUseNativeDialog)   # Qt's dialog: it has the field
    assert dlg.findChild(QtWidgets.QLineEdit, "openFrames") is dlg.frames_edit
    dlg.frames_edit.setText("1:2:3:4")
    assert dlg.frames_error.text() and not dlg.frames_error.isHidden()
    dlg.accept()
    assert dlg.result() != QtWidgets.QDialog.Accepted    # not closed with a wrong value
    dlg.frames_edit.setText("::2")
    assert dlg.frames_error.isHidden() and dlg.frames() == "::2"
    # the side bar holds the drives (C:\, D:\ on Windows; / here) besides the home folder
    roots = {QtCore.QDir(d.absolutePath()).absolutePath() for d in QtCore.QDir.drives()}
    assert roots <= {QtCore.QDir(u.toLocalFile()).absolutePath() for u in dlg.sidebarUrls()}
    dlg.deleteLater()


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_open_dialog_frames_reach_load(app, tmp_path, monkeypatch):
    """Frames typed in File › Open open only those frames, and the load() cell says frames=."""
    from ewald.data import Cell, DataCollection
    from ewald.gui.app import MainWindow
    from ewald.io import write_lammps_dump

    def frame(step):
        data = DataCollection(np.random.default_rng(step).random((4, 3)) * 5, cell=Cell(np.eye(3) * 5))
        data.particles["Particle Identifier"] = np.arange(1, 5)
        data.particles["Particle Type"] = np.array(["1"] * 4)
        data.attributes["Timestep"] = step
        return data

    path = str(tmp_path / "dump.lammpstrj")
    write_lammps_dump(path, [frame(s) for s in range(0, 1000, 100)])
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *a, **k: ("", False))   # LAMMPS type map: none
    monkeypatch.setattr("ewald.gui.open_dialog.ask_open", lambda *a, **k: ([path], "::3"))
    w = MainWindow()
    w.open_dialog()
    pipe = w.pipeline
    assert [pipe.compute(i).attributes["Timestep"] for i in range(pipe.num_frames)] == [0, 300, 600, 900]
    assert "frames='::3'" in w.panel.notebook.to_py()
    monkeypatch.setattr("ewald.gui.open_dialog.ask_open", lambda *a, **k: None)   # cancelled: nothing opens
    w.open_dialog()
    assert w.pipeline is pipe
    w.close()
