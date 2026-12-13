"""GUI tests: the 3D view: drawing, level of detail, playback, picking, HUD chips and the legacy GL view. Shared fixtures are in ``tests/gui/conftest.py``."""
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


def test_view_tab_surfaces_labels_transparency(app, pipe):
    """The View tab's Polyhedra card restyles the polyhedra (the Surfaces card keeps the other meshes),
    and the Atoms and Types cards set atoms on/off, labels, the selection highlight and per-type
    transparency; all go into the view settings."""
    from ewald.gui.pipeline_panel import DisplayPanel

    pipe.modifiers.append(mods.CoordinationPolyhedra(center_types=["Cu"]))
    panel = DisplayPanel()
    panel.set_pipeline(pipe)
    panel.set_data(pipe.compute(0))
    assert not [c for c in panel.sections["Surfaces"].findChildren(QtWidgets.QCheckBox)
                if c.text() == "coordination-polyhedra"]
    card = panel.sections["Polyhedra"]
    shown = [c for c in card.findChildren(QtWidgets.QCheckBox) if c.text() == "Draw polyhedra"]
    assert shown and shown[0].isChecked()
    shown[0].setChecked(False)
    card.findChild(QtWidgets.QDoubleSpinBox).setValue(0.6)
    assert panel.style.surfaces == {"coordination-polyhedra": {"visible": False, "transparency": 0.6}}
    atoms = panel.sections["Atoms"]
    [c for c in atoms.findChildren(QtWidgets.QCheckBox) if c.text() == "Draw atoms"][0].setChecked(False)
    labels = panel.sections["Labels"]
    [c for c in labels.findChildren(QtWidgets.QCheckBox) if c.text() == "Highlight selection"][0].setChecked(False)
    field = [e for e in labels.findChildren(QtWidgets.QLineEdit) if "{type}{index}" in e.placeholderText()][0]
    field.setText("{type}{index}")
    field.editingFinished.emit()
    panel.set_type_transparency("Cu", 0.5)
    st = panel.style
    assert (st.show_atoms, st.selection, st.labels, st.type_transparency) == (False, False, "{type}{index}", {"Cu": 0.5})
    settings = st.view_settings(["Cu"])
    assert settings["atoms"] is False and settings["labels"] == "{type}{index}" and settings["transparency"] == {"Cu": 0.5}
    assert settings["surfaces"]["coordination-polyhedra"]["visible"] is False
    lw = panel.light_widgets
    assert not lw["box"].isChecked()
    lw["box"].setChecked(True)
    lw["azimuth"].setValue(60)
    lw["intensity"].setValue(1.5)
    assert st.light == {"azimuth": 60.0, "elevation": 29.0, "intensity": 1.5}   # default light: 29° up
    assert st.view_settings(["Cu"])["light"] == st.light and st.scene_kwargs()["light"] == st.light
    lw["box"].setChecked(False)
    assert st.light is None and "light" not in st.scene_kwargs()
    _dispose(panel)

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_redraw_drops_tube_caps_and_redraw_from_scratch(app, cu_fcc, rng):
    """Every actor a scene added goes with the next redraw: a tube's round caps ("trajectories:caps",
    sphere impostors) stayed on screen as dots after the tubes became lines or went away. View › Redraw
    from scratch clears every actor and cache and draws the frame again."""
    from ewald.gui.app import MainWindow

    frames = []
    for _ in range(4):   # every atom takes small random steps: bent joints get round caps
        d = cu_fcc.copy()
        d.positions = cu_fcc.positions + rng.normal(0, 0.2, cu_fcc.positions.shape)
        frames.append(d)
    pipe = Pipeline(StaticSource(frames))
    pipe.add(mods.GenerateTrajectoryLines(only_selected=False))
    pipe.view.trajectory_style = "tube"
    w = MainWindow(pipe)
    w.show()
    app.processEvents()
    vp = w.viewport
    vp.redraw()
    assert "trajectories:caps" in vp.plotter.actors   # tubes as stick impostors + sphere caps
    w.style.trajectory_style = "line"
    vp.redraw()
    assert "trajectories" in vp.plotter.actors and "trajectories:caps" not in vp.plotter.actors
    # from scratch: a foreign leftover goes, the scene comes back, the step is computed again
    import pyvista as pv

    vp.plotter.add_mesh(pv.Sphere(), name="leftover", render=False)
    traced = pipe.modifiers[0]
    old = traced.__dict__["_result"]
    acts = {a.text().replace("&", ""): a for a in w.menuBar().findChildren(QtGui.QAction)}
    assert acts["Redraw from scratch"].shortcut().toString() == "F5"
    acts["Redraw from scratch"].trigger()
    app.processEvents()
    assert "leftover" not in vp.plotter.actors and "trajectories" in vp.plotter.actors
    assert traced.__dict__["_result"] is not old
    w.close()
    w.deleteLater()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_redraw_removes_every_overlay_it_added(app, cu_fcc):
    """A redraw removes what the last one added, overlays too, without a list of actor names to keep
    in step. The orientation axes, the profile plane and actors added between redraws by others stay."""
    from ewald.gui.app import MainWindow

    pipe = Pipeline(StaticSource(cu_fcc))
    pipe.add(mods.ColorCoding("Position.Z"))
    w = MainWindow(pipe)
    w.show()
    app.processEvents()
    vp, p = w.viewport, w.viewport.plotter
    vp.redraw()
    plain = set(p.actors)
    assert vp._axes_actors and vp._axes_actors <= plain and not vp._axes_actors & vp._redraw_actors
    w.style.labels = True
    w.style.measurements = [[0, 1]]
    vp.show_type_legend = True
    vp.overlay_text = "frame caption"
    vp.redraw()
    added = set(p.actors) - plain
    assert {"_labels-labels", "_measurements-labels", "_type_legend", "_overlay"} <= added
    a = float(cu_fcc.cell.matrix[0, 0])
    vp.set_axis_plane(np.array([[0, 0, 1.0], [a, 0, 1], [a, a, 1], [0, a, 1]]))
    w.style.labels, w.style.measurements = None, []
    vp.show_type_legend, vp.overlay_text = False, ""
    vp.redraw()
    assert set(p.actors) == plain | {"_axis_plane", "_axis_plane-edge"}
    w.close()
    w.deleteLater()

def test_join_files_dialog_orders_files_and_picks_join(app):
    from ewald.gui.join_dialog import JoinFilesDialog

    paths = [os.path.join("data", "run2", "dump.lammpstrj"), os.path.join("data", "run10", "dump.lammpstrj"),
             os.path.join("data", "run1", "dump.lammpstrj")]
    d = JoinFilesDialog(paths)
    assert [d.list.item(i).text() for i in range(3)] == [os.path.join(f"run{n}", "dump.lammpstrj") for n in (2, 10, 1)]
    assert d.list.item(0).toolTip() == paths[0] and d.join() == "timestep"
    d.sort_natural()
    assert d.paths() == [paths[2], paths[0], paths[1]]
    d.list.setCurrentRow(2)
    d.move(-1)
    assert d.paths() == [paths[2], paths[1], paths[0]] and d.list.currentRow() == 1
    d.move(5)   # past the end: nothing moves
    d.list.setCurrentRow(0)
    d.move(-1)
    assert d.paths() == [paths[2], paths[1], paths[0]]
    d.reverse()
    assert d.paths() == [paths[0], paths[1], paths[2]]
    d.join_buttons["concat"].setChecked(True)
    assert d.join() == "concat" and "nothing left out" in d.hint.text()
    assert JoinFilesDialog(paths, join="concat").join() == "concat"
    assert list(d.join_buttons) == ["timestep", "restart", "files", "concat"]
    d.join_buttons["restart"].setChecked(True)
    assert d.join() == "restart" and "step 0" in d.hint.text()
    d.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_viewport_context_menu_toggles_frame_overlay(app, vasp_dir):
    from ewald import import_file
    from ewald.gui.app import MainWindow

    w = MainWindow(import_file(vasp_dir / "neb"))  # NEB sources start with OverlayFrames on
    w.timeline._set(2)
    n_real = w.pipeline.source.compute(2).count
    assert w.data.count > n_real
    def entries(menu):
        return {a.text(): a for a in menu.actions() if a.text()}

    menu = entries(w.viewport_menu())
    assert "NEB energy profile" in menu and "Add isosurface" not in menu and "Clear picks" not in menu
    overlay, transparency, moving = (menu[k] for k in ("Overlay other frames (see-through)", "Overlay transparency",
                                                       "Overlay only atoms that move"))
    assert overlay.isChecked() and transparency.menu().isEnabled() and moving.isChecked()
    overlay.setChecked(False)  # toggled -> off
    assert w.data.count == n_real and not w._overlay().enabled
    w.set_overlay(True, transparency=0.5)
    ghosts = w.data["Overlay Frame"] >= 0
    assert np.allclose(w.data["Transparency"][ghosts], 0.5)
    menu = entries(w.viewport_menu())
    assert [a.text() for a in menu["Overlay transparency"].menu().actions() if a.isChecked()] == ["50 %"]
    menu["Overlay only atoms that move"].setChecked(False)  # every atom, moving or not
    assert w.data.count == 5 * n_real
    menu["NEB energy profile"].trigger()
    assert w.workbench.is_shown(w.plots) and w.plots.table.currentText() == "NEB"
    w.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_viewport_context_menu_follows_data_and_picks(app, cu_fcc, tmp_path):
    from ewald.gui.app import MainWindow

    def entries(menu):
        return {a.text(): a for a in menu.actions() if a.text()}

    w = MainWindow()
    assert "Open file…" in entries(w.viewport_menu())  # nothing loaded yet
    w.set_pipeline(Pipeline(StaticSource([cu_fcc])))
    menu = entries(w.viewport_menu())
    assert "Open file…" not in menu and "Play" not in menu and "Clear picks" not in menu  # one frame, no picks
    assert "Look along" in menu and "Ask AI about this structure…" in menu
    w.viewport.set_tool("pick")
    w.viewport.add_pick(3)
    w.viewport.add_pick(5, extend=True)
    menu = entries(w.viewport_menu())
    assert "2 atoms picked" in menu and not menu["2 atoms picked"].isEnabled()
    menu["Delete picked atoms"].trigger()
    assert w.data.count == cu_fcc.count - 2 and w.viewport.picks == []
    assert [m.name for m in w.pipeline.modifiers] == ["ExpressionSelection", "DeleteSelected"]
    show = entries(entries(w.viewport_menu())["Show"].menu())
    show["Bonds"].setChecked(True)
    assert w.style.bonds_enabled
    w.open_example("CHGCAR.Si")
    entries(w.viewport_menu())["Add isosurface"].trigger()
    assert w.data.surfaces and "Edit isosurface" in entries(w.viewport_menu())
    w.close()  # the phonon entries: test_main_window_plays_phonon_mode

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_large_vector_render_asks_first(app, pipe, tmp_path, monkeypatch):
    """A vector figure of many shapes asks before drawing: PNG instead, vector anyway or cancel."""
    from ewald import vector
    from ewald.gui.app import MainWindow

    monkeypatch.setattr(vector, "LARGE_VECTOR_SECONDS", 0.0)  # every scene counts as large
    w = MainWindow(pipe)
    page = w.render_page
    page.set_renderer("vector")
    page.preset.setCurrentText("Custom (px)")
    page.width.setValue(160)
    page.height.setValue(120)
    answers, asked = ["cancel", "vector", "raster"], []

    def ask(big):
        asked.append(big.estimate)
        a = answers.pop(0)
        return None if a == "cancel" else a

    monkeypatch.setattr(w, "ask_large_vector", ask)
    page.output.setText(str(tmp_path / "fig.svg"))
    w.render_from_page()
    assert not (tmp_path / "fig.svg").exists() and "cancelled" in w.statusBar().currentMessage()
    assert asked[0]["atoms"] == w.data.count and asked[0]["format"] == "svg"
    w.render_from_page()                                   # draw it anyway
    assert (tmp_path / "fig.svg").read_bytes()[:200].find(b"<svg") >= 0 and len(asked) == 2
    w.render_from_page()                                   # PNG instead: the page follows
    assert (tmp_path / "fig.png").stat().st_size > 500 and len(asked) == 3
    assert page.renderer_name in ("opengl", "raytrace") and page.output.text().endswith("fig.png")

    from PySide6 import QtCore, QtWidgets

    def press(name):  # the real dialog: its buttons map to the answers
        def click():
            box = next(b for b in QtWidgets.QApplication.topLevelWidgets() if b.objectName() == "LargeVectorDialog"
                       and b.isVisible())
            next(b for b in box.buttons() if b.text().startswith(name)).click()
        QtCore.QTimer.singleShot(50, click)

    monkeypatch.undo()
    big = vector.LargeVectorError({"atoms": 9000, "sticks": 100000, "faces": 0, "shapes": 109000,
                                   "seconds": 52.0, "bytes": 6.2e7, "format": "svg", "large": True})
    for name, want in (("Render PNG", "raster"), ("Render SVG", "vector"), ("Cancel", None)):
        press(name)
        assert w.ask_large_vector(big) == want
    w.close()

def test_viewport_draws_and_clears_surfaces(app):
    from ewald.data import Cell, DataCollection, VoxelGrid
    from ewald.gui.style import ViewStyle
    from ewald.gui.viewport import Viewport

    cell = Cell(np.diag([5.0, 5.0, 5.0]))
    f = np.stack(np.meshgrid(*[np.arange(12) / 12] * 3, indexing="ij"), -1)
    data = DataCollection([[2.5, 2.5, 2.5]], ["Si"], cell)
    data.grids["g"] = VoxelGrid(cell.copy(), {"Charge Density": np.exp(-(((f - 0.5) * 5) ** 2).sum(-1))})
    pipe = Pipeline(StaticSource(data), [mods.CreateIsosurface(0.3, transparency=0.5), mods.GridSlice()])
    v = Viewport(ViewStyle())
    v.set_data(pipe.compute())
    assert {"surface:isosurface", "surface:slice"} <= set(v.plotter.actors)
    v.set_data(data)
    assert not any(str(k).startswith("surface:") for k in v.plotter.actors)
    v.close()

def test_viewport_draws_vector_arrows(app):
    from ewald.data import Cell, DataCollection
    from ewald.gui.params import ParameterForm
    from ewald.gui.pipeline_panel import MODIFIER_MENU
    from ewald.gui.style import ViewStyle
    from ewald.gui.viewport import Viewport

    menu = MODIFIER_MENU["Vectors (arrows)"]
    assert all(isinstance(f(), mods.VectorVis) for f in menu.values())
    data = DataCollection([[1, 1, 1], [3, 3, 3]], ["Fe", "Fe"], Cell(np.eye(3) * 4))
    data.particles["Force"] = np.array([[0, 0, 1.0], [1.0, 0, 0]])
    mod = mods.VectorVis()
    form = ParameterForm(mod)
    form.editors["alignment"][0].setCurrentText("center")  # choices, not free text
    form.apply()
    assert mod.alignment == "center"
    v = Viewport(ViewStyle())
    v.arrow_resolution = 5
    v.set_data(Pipeline(StaticSource(data), [mod]).compute())
    actor = v.plotter.actors["vectors:Force"]
    assert actor.GetMapper().GetInput().GetNumberOfPoints() == 2 * (6 * 5 + 2)
    v.set_data(data)
    assert not any(str(k).startswith("vectors:") for k in v.plotter.actors)
    v.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_opengl_check_skips_platforms_without_gl(app, pipe, monkeypatch):
    # QT_QPA_PLATFORM=offscreen has no GL context; on Windows asking VTK for the driver crashed
    from ewald.gui import viewport as vpmod
    from ewald.gui.app import MainWindow

    w = MainWindow(pipe)
    monkeypatch.setattr(vpmod.QtGui.QGuiApplication, "platformName", staticmethod(lambda: "offscreen"))
    import ewald.render
    monkeypatch.setattr(ewald.render, "opengl_info", lambda rw: pytest.fail("asked VTK without a GL context"))
    w.viewport._gl_info = None
    assert w.check_opengl() == {"vendor": "", "renderer": "", "version": "", "software": False}
    w.close()

def test_viewport_impostors_smooth_edges_and_opengl_check(app, pipe, monkeypatch):
    from ewald import gpu_select, settings
    from ewald.gui.app import MainWindow

    s = settings.Settings()
    w = MainWindow(pipe, settings=s)
    w.show()
    app.processEvents()
    vp = w.viewport
    assert "PointGaussian" in vp.plotter.actors["atoms"].GetMapper().GetClassName()  # default: impostors
    assert vp.anti_aliasing and vp.plotter.renderer.GetUseFXAA()
    gl = w.check_opengl()
    assert gl["renderer"] and "OpenGL" in w.hardware_summary()
    if gl["software"]:  # xvfb: Mesa llvmpipe
        assert "software OpenGL" in w.statusBar().currentMessage()
    # a hybrid laptop: the view on Intel Arc, an RTX next to it -> About says how to switch
    monkeypatch.setattr(gpu_select, "list_gpus", lambda: ["Intel(R) Arc(TM) Graphics", "NVIDIA GeForce RTX 4060"])
    monkeypatch.setattr(vp, "opengl_info", lambda: {"renderer": "Intel(R) Arc(TM) Graphics", "vendor": "Intel",
                                                    "version": "4.6", "software": False})
    monkeypatch.setattr(gpu_select, "power_source", lambda platform=None: "battery")
    about = w.hardware_summary()
    assert "NVIDIA GeForce RTX 4060" in about and "GPU for the 3D view" in about and "Power: on battery" in about
    # High performance asked for, but on battery the laptop gave the view the Arc: the status bar says so
    s["viewport.gpu"] = "high-performance"
    w.check_opengl()
    assert "not the high-performance GPU" in w.statusBar().currentMessage()
    s["viewport.gpu"] = "auto"
    monkeypatch.undo()
    # Preferences › GPU for the 3D view on Windows writes the per-app choice when it changes
    from ewald.gui import prefs_apply

    written = []
    monkeypatch.setattr(prefs_apply.sys, "platform", "win32")
    monkeypatch.setattr(gpu_select, "set_windows_preference", lambda c: written.append(c) or ["python.exe"])
    s["viewport.gpu"] = "high-performance"
    prefs_apply.apply_gpu_choice(w, s)
    prefs_apply.apply_gpu_choice(w, s)   # unchanged: nothing written
    assert written == ["high-performance"]
    monkeypatch.undo()
    s["viewport.gpu"] = "auto"
    s["viewport.sphere_drawing"], s["viewport.anti_aliasing"] = "mesh", False
    from ewald.gui import preferences as prefs

    prefs.apply_settings(w, s)
    vp.redraw()
    assert "PointGaussian" not in vp.plotter.actors["atoms"].GetMapper().GetClassName()
    assert not vp.plotter.renderer.GetUseFXAA()
    w.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_interactive_detail_coarse_then_refine(app, pipe):
    from ewald import settings
    from ewald.gui.app import MainWindow

    s = settings.Settings()
    s["viewport.interactive_detail"] = "coarse"
    s["performance.cache_memory"] = 64
    s["performance.result_memory"] = 32
    w = MainWindow(pipe, settings=s)
    vp, n = w.viewport, pipe.compute(0).count
    from ewald.result_store import shared

    assert shared.max_bytes == 32 * 2**20
    shared.resize(512 << 20)

    def impostors(name="atoms"):  # point-sprite actor -> its atom count, sphere mesh -> None
        # (the full scene is impostors too, by default: Sphere drawing = impostor)
        mapper = vp.plotter.actors[name].GetMapper()
        if "PointGaussian" not in mapper.GetClassName():
            return None
        source = mapper.GetInputAlgorithm()
        source.Update()
        return source.GetOutputDataObject(0).GetNumberOfPoints()

    assert pipe.cache_memory == 64 * 2**20
    vp.interactive_atoms = 100  # below the Preferences minimum, to subsample the 256-atom test cell
    assert not vp.coarse and impostors() == n
    # scrubbing: requests made while a frame is computed collapse into the latest one
    w.timeline.slider.setSliderDown(True)
    calls = []
    real = w.recompute
    w.recompute = lambda interactive=False: (calls.append(interactive), real(interactive))
    w.timeline._set(1)
    w.timeline._set(0)
    w.timeline._set(1)
    app.processEvents()
    assert calls.count(True) == 1 and calls[-1] and w.frame == 1 and vp.coarse
    assert 0 < impostors() <= 100 < n  # every k-th atom, as impostors
    vp.refine()
    assert not vp.coarse and impostors() == n
    # rotating: atoms swap for a subsampled impostor actor until the camera rests
    vp._go_coarse_for_motion()
    assert vp.coarse and not vp.plotter.actors["atoms"].GetVisibility()
    assert 0 < impostors("atoms_lod") <= 100
    vp.refine()
    assert "atoms_lod" not in vp.plotter.actors and vp.plotter.actors["atoms"].GetVisibility()
    # 'full' never goes coarse; 'auto' only when a full frame misses the target rate
    vp.detail_mode = "full"
    assert not vp.needs_coarse(scrub=True)
    vp.detail_mode, vp._render_time = "auto", 1.0
    assert vp.needs_coarse() and not (setattr(vp, "_render_time", 0.0) or vp.needs_coarse())
    w.timeline.slider.setSliderDown(False)
    w.close()
    w.deleteLater()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_playback_keeps_bonds_and_one_level_of_detail(app, pipe):
    """MD playback in Ball & stick flickered: frames near the frame-time budget went coarse (no bonds)
    and were refined (bonds) between frames. Now a coarse frame keeps its bonds unless the atoms are
    subsampled, playback keeps the detail its first frame got and refines only when it stops."""
    from ewald import settings
    from ewald.gui.app import MainWindow

    s = settings.Settings()
    w = MainWindow(pipe, settings=s)
    vp = w.viewport
    assert vp.style.bonds_enabled and "bonds" in vp.plotter.actors
    vp.detail_mode, vp._build_time = "auto", 1.0           # a full frame misses the budget: coarse
    w.timeline.play.setChecked(True)
    assert vp.playing
    w.timeline.timer.stop()                                  # step by hand
    w.timeline._set(1)
    app.processEvents()
    assert w.frame == 1 and vp.coarse and "bonds" in vp.plotter.actors   # coarse, bonds kept
    assert not vp._refine_timer.isActive()                   # no refine between frames
    vp._build_time = 0.0                                     # would be full now, but playback keeps coarse
    w.timeline._set(0)
    app.processEvents()
    assert w.frame == 0 and vp.coarse and "bonds" in vp.plotter.actors
    w.timeline.play.setChecked(False)
    assert not vp.playing and vp._refine_timer.isActive()   # stopping refines the last frame
    vp.refine()
    assert not vp.coarse and "bonds" in vp.plotter.actors
    # rotating keeps bonds too while the atoms are not subsampled
    vp._render_time = 1.0
    vp._go_coarse_for_motion()
    assert vp.coarse and vp.plotter.actors["bonds"].GetVisibility()
    vp.refine()
    # subsampled atoms drop their bonds (half of them would dangle)
    vp.interactive_atoms = 100
    vp.redraw(coarse=True)
    assert "bonds" not in vp.plotter.actors
    vp.refine()
    assert "bonds" in vp.plotter.actors
    w.close()
    w.deleteLater()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_viewport_renders_on_paint_and_falls_back(app, cu_fcc):
    from ewald.gui.app import MainWindow

    w = MainWindow(Pipeline(StaticSource([cu_fcc])))
    w.show()
    app.processEvents()
    vp = w.viewport
    assert vp._paint_driven and not vp.plotter.render_timer.isActive()  # no idle re-rendering
    renders = []
    tag = vp.plotter.render_window.AddObserver("StartEvent", lambda *_: renders.append(1))
    vp._paint_driven = False  # a pyvistaqt without the paint flag: render directly
    vp.render()
    vp.zoom_fit()
    assert len(renders) >= 2
    vp.plotter.render_window.RemoveObserver(tag)
    w.close()

def test_viewport_hover_shows_atom_type_index_and_coordinates(app):
    from ewald.data import Cell, DataCollection
    from ewald.gui.style import ViewStyle
    from ewald.gui.viewport import Viewport

    data = DataCollection([[2.0, 2.0, 2.0], [6.0, 6.0, 6.0], [6.0, 6.0, 2.0]], ["O", "Ti", "Sr"],
                          Cell(np.diag([8.0, 8.0, 8.0])))
    v = Viewport(ViewStyle())
    v.set_data(data)
    v.view_along("c")
    cam, w, h = v.plotter.camera, 400, 300

    def screen(p):  # world -> window pixel (y from the top), the inverse of camera_ray
        m = cam.GetCompositeProjectionTransformMatrix(w / h, -1, 1)
        m = np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])
        c = m @ [*p, 1]
        return (c[0] / c[3] + 1) * w / 2, (1 - c[1] / c[3]) * h / 2

    # viewed along c, Ti (z=3) sits in front of Sr (z=1) at the same x, y: the front one wins
    assert v.hover_index(*screen(data.positions[1]), w, h) in (1, 2)
    front = 1 if np.dot(data.positions[1] - data.positions[2], np.asarray(cam.position) - cam.focal_point) > 0 else 2
    assert v.hover_index(*screen(data.positions[1]), w, h) == front
    assert v.hover_index(*screen(data.positions[0]), w, h) == 0
    assert v.hover_index(*screen([2.0, 6.0, 4.0]), w, h) is None  # empty space between atoms

    seen = []
    v.hovered.connect(seen.append)
    v.hover_move(*screen(data.positions[0]), w, h)
    v._hover_fire()  # what the rest timer does
    assert seen[-1].startswith("O  index 0") and "2.0000  2.0000  2.0000 Å" in seen[-1]
    assert "frac 0.2500  0.2500  0.2500" in seen[-1]
    v._on_drag_start(None, "LeftButtonPressEvent")  # rotating clears it and stops hover
    assert seen[-1] == ""
    v.hover_move(*screen(data.positions[0]), w, h)
    assert not v._hover_timer.isActive()
    v._on_drag_end(None, "LeftButtonReleaseEvent")
    v.hover_info = False  # Preferences › Viewports › Hover
    v.hover_move(*screen(data.positions[0]), w, h)
    assert not v._hover_timer.isActive()
    v.close()

def test_right_click_menu_and_right_drag_leave_the_view_out_of_zoom(app, monkeypatch):
    """After a right-click menu (or a right-drag zoom) every mouse move kept zooming: pyvista
    observes right releases on the interactor style, so VTK skipped the style's own EndDolly."""
    import sys

    from PySide6 import QtTest

    from ewald.data import Cell, DataCollection
    from ewald.gui.style import ViewStyle
    from ewald.gui.viewport import Viewport

    v = Viewport(ViewStyle())
    v.resize(400, 300)
    v.show()
    v.ensure_view()
    v.set_data(DataCollection([[2.0, 2.0, 2.0], [6.0, 6.0, 6.0]], ["O", "Ti"], Cell(np.diag([8.0] * 3))))
    app.processEvents()
    menus = []
    v.contextMenuRequested.connect(lambda: menus.append(1))
    w, style, p = v.plotter.interactor, v.plotter.iren.style, QtCore.QPoint(200, 150)
    try:
        QtTest.QTest.mousePress(w, QtCore.Qt.RightButton, QtCore.Qt.NoModifier, p)
        assert style.GetState() == 4  # VTKIS_DOLLY while the button is down
        QtTest.QTest.mouseRelease(w, QtCore.Qt.RightButton, QtCore.Qt.NoModifier, p)
        assert menus == [1] and style.GetState() == 0  # menu shown, zoom over
        QtTest.QTest.mousePress(w, QtCore.Qt.RightButton, QtCore.Qt.NoModifier, p)
        QtGui.QCursor.setPos(w.mapToGlobal(p + QtCore.QPoint(0, 40)))  # the click test reads the cursor
        QtTest.QTest.mouseMove(w, p + QtCore.QPoint(0, 40))
        QtTest.QTest.mouseRelease(w, QtCore.Qt.RightButton, QtCore.Qt.NoModifier, p + QtCore.QPoint(0, 40))
        assert menus == [1] and style.GetState() == 0  # a zoom drag, no menu
        QtGui.QCursor.setPos(w.mapToGlobal(p))
        # macOS: Control+click (Qt's MetaModifier there) opens the menu instead of picking
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr(QtWidgets.QApplication, "keyboardModifiers",
                            staticmethod(lambda: QtCore.Qt.MetaModifier))
        QtTest.QTest.mouseClick(w, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, p)
        assert menus == [1, 1] and style.GetState() == 0 and not v.picks
    finally:
        _dispose(v)

def test_control_click_is_the_context_click_only_on_macos():
    from ewald.gui.viewport import control_click

    meta, ctrl = QtCore.Qt.MetaModifier, QtCore.Qt.ControlModifier
    assert control_click(meta, "darwin") and not control_click(ctrl, "darwin")
    assert not control_click(meta, "win32") and not control_click(ctrl, "win32")
    assert not control_click(meta, "linux") and not control_click(QtCore.Qt.NoModifier, "darwin")

def test_legacy_gl_view_right_click_and_macos_control_click_open_the_menu(monkeypatch):
    """The OpenGL 1.x view: a right click (or Control+click on macOS) asks for the menu, a right
    drag only zooms."""
    import sys
    from types import SimpleNamespace

    from ewald.gui.legacy_viewport import GLView

    menus, zooms = [], []
    viewport = SimpleNamespace(
        contextMenuRequested=SimpleNamespace(emit=lambda: menus.append(1)), hover_leave=lambda: None,
        zoom=zooms.append, click=lambda *a, **k: menus.append("pick"),
        plotter=SimpleNamespace(camera=None))
    view = SimpleNamespace(viewport=viewport, width=lambda: 400, height=lambda: 300, update=lambda: None)

    def event(kind, button, pos, mods=QtCore.Qt.NoModifier):
        return QtGui.QMouseEvent(kind, QtCore.QPointF(*pos), QtCore.QPointF(*pos), button, button, mods)

    def click(button, mods=QtCore.Qt.NoModifier, end=(10, 10)):
        GLView.mousePressEvent(view, event(QtCore.QEvent.MouseButtonPress, button, (10, 10), mods))
        if end != (10, 10):
            GLView.mouseMoveEvent(view, event(QtCore.QEvent.MouseMove, button, end, mods))
        GLView.mouseReleaseEvent(view, event(QtCore.QEvent.MouseButtonRelease, button, end, mods))

    click(QtCore.Qt.RightButton)
    assert menus == [1] and view._press is None
    click(QtCore.Qt.RightButton, end=(10, 60))  # a zoom drag, no menu
    assert menus == [1] and zooms
    monkeypatch.setattr(sys, "platform", "darwin")
    click(QtCore.Qt.LeftButton, QtCore.Qt.MetaModifier)
    assert menus == [1, 1]
    monkeypatch.setattr(sys, "platform", "win32")
    click(QtCore.Qt.LeftButton, QtCore.Qt.MetaModifier)
    assert menus == [1, 1, "pick"]

def test_main_window_legacy_gl_viewport(app, pipe, tmp_path, monkeypatch):
    """The OpenGL 1.x viewport (for ssh -X) draws, picks, measures and keeps the camera in sessions."""
    import time

    from ewald.gui.app import MainWindow
    from ewald.gui.legacy_viewport import LegacyViewport
    from ewald.render import camera_state

    monkeypatch.setenv("EWALD_VIEWPORT", "legacy-gl")
    w = MainWindow(pipe)
    vp = w.viewport
    assert isinstance(vp, LegacyViewport)
    w.resize(900, 700)
    w.show()
    for _ in range(20):
        app.processEvents()
        time.sleep(0.01)
    assert vp.opengl_info()["backend"] == "legacy-gl" and vp.opengl_info()["version"]
    img = vp.view.grabFramebuffer()
    W, H = vp.view.width(), vp.view.height()
    bg = img.pixelColor(2, 2)
    assert img.pixelColor(W // 2, H // 2) != bg  # atoms drawn in the middle
    assert not vp.caption.isVisibleTo(vp)   # the frame's timestep is in the timeline now (D63)
    snap = vp.snapshot().toImage()  # what a tab drag shows in place of the GL window
    gl = vp._gl_widget().mapTo(vp, vp._gl_widget().rect().center())
    assert snap.pixelColor(gl.x(), gl.y()) != snap.pixelColor(gl.x() - W // 2 + 2, gl.y() - H // 2 + 2)
    vp.set_tool("distance")
    vp.click(W / 2, H / 2, W, H)
    vp.click(W / 2 + 25, H / 2, W, H)
    assert len(vp.picks) == 2 and "Å" in w.pick_label.text()
    vp.click(2, 2, W, H)  # empty background: nothing picked
    assert len(vp.picks) == 2
    vp.hover_info = True
    assert vp.hover_index(W / 2, H / 2, W, H) is not None  # the hover readout shares the camera
    assert vp.hover_index(2, 2, W, H) is None
    # Simple (ASE) discs show only their outline: fine meshes, so they are round, not polygons
    w.style.apply_preset("Simple (ASE)", w.data.types)
    vp.redraw()
    assert vp.view.pending[1]["sphere_resolution"] >= 36 and vp.view.pending[1]["flat"]
    w.style.sphere_resolution = 20                      # View › Atoms › Sphere detail wins
    vp.redraw()
    assert vp.view.pending[1]["sphere_resolution"] == 20
    w.style.sphere_resolution = None
    w.style.apply_preset("Ball & stick", w.data.types)
    vp.redraw()
    assert vp.view.pending[1]["sphere_resolution"] <= 12   # lit spheres stay light over ssh -X
    vp.view_along("c")
    vp.rotate("azimuth", 15)
    w.set_frame(1)
    app.processEvents()
    cam = camera_state(vp.plotter)
    path = w.save_session(str(tmp_path / "s.ewald"))
    w2 = MainWindow()
    w2.load_session(path)
    np.testing.assert_allclose(camera_state(w2.viewport.plotter)["position"], cam["position"], rtol=1e-6)
    w.close()
    w2.close()

def test_playback_searches_bonds_off_the_gui_thread(app, monkeypatch):
    from ewald import bonds as bonds_mod
    from ewald.data import Cell, DataCollection
    from ewald.gui.app import MainWindow

    frames = [DataCollection(np.array([[0, 0, 0], [1.0 + 0.1 * k, 0, 0]]), ["Cu", "Cu"], Cell(np.eye(3) * 6))
              for k in range(3)]
    w = MainWindow(Pipeline(StaticSource(frames)))
    w.style.bonds_enabled, w.style.bond_pairs = True, [["Cu", "Cu", 0.0, 1.5]]
    import threading

    seen = []
    real = bonds_mod.find_bonds
    monkeypatch.setattr(bonds_mod, "find_bonds",
                        lambda *a, **k: (seen.append(threading.current_thread().name), real(*a, **k))[1])
    w.timeline.play.setChecked(True)
    w.timeline.timer.stop()  # advance by hand
    w.timeline._advance()
    app.processEvents()
    assert w.runner.wait(5)
    app.processEvents()
    assert seen and all(n.startswith("ewald-compute") for n in seen), seen  # frame 1 and the read-ahead 2
    w.timeline.play.setChecked(False)
    w.close()

def test_new_frames_build_their_scene_on_the_worker(app, monkeypatch):
    import threading

    from ewald import render
    from ewald.data import Cell, DataCollection
    from ewald.gui.app import MainWindow

    frames = [DataCollection(np.array([[0, 0, 0], [1.0 + 0.1 * k, 0, 0]]), ["Cu", "Cu"], Cell(np.eye(3) * 6))
              for k in range(3)]
    w = MainWindow(Pipeline(StaticSource(frames)))
    w.show()
    w.viewport.ensure_view()
    app.processEvents()
    w.style.bonds_enabled, w.style.bond_pairs = True, [["Cu", "Cu", 0.0, 1.5]]
    w.recompute(wait=True)
    seen = []
    real = render.make_scene
    monkeypatch.setattr(render, "make_scene",
                        lambda *a, **k: (seen.append(threading.current_thread().name), real(*a, **k))[1])
    w.timeline._set(1)
    assert w.runner.wait(5)
    app.processEvents()
    assert seen and all(n.startswith("ewald-compute") for n in seen), seen   # none on the GUI thread
    assert "bonds" in w.viewport.plotter.actors and w.frame == 1
    # the same picture as a scene built on the GUI thread
    worker = w.viewport.plotter.actors["bonds"].GetMapper().GetInput().GetNumberOfPoints()
    w.viewport.redraw()
    assert w.viewport.plotter.actors["bonds"].GetMapper().GetInput().GetNumberOfPoints() == worker
    assert seen[-1] == threading.current_thread().name
    # a setting changed after the frame was asked for: the GUI thread builds with the new one
    w.viewport._prebuilt.clear()
    prebuild = w.viewport.scene_prebuilder()
    prebuild(w.data)
    w.style.bonds_enabled = False
    seen.clear()
    w.viewport.redraw()
    assert seen == [threading.current_thread().name] and "bonds" not in w.viewport.plotter.actors
    assert not w.viewport._prebuilt
    w.close()

def test_prebuilt_scenes_keep_only_the_read_ahead(app):
    from ewald.gui.viewport import Viewport
    from ewald.view_style import ViewStyle

    v = Viewport(ViewStyle())
    a, b, c = object(), object(), object()
    v._prebuilt.extend([(a, "k", 1, a), (b, "k", 2, b)])
    assert v._take_prebuilt(a)[2] == 1 and [e[0] for e in v._prebuilt] == [b]
    assert v._take_prebuilt(c) is None and [e[0] for e in v._prebuilt] == [b]
    assert v._take_prebuilt(b)[2] == 2 and not v._prebuilt
    v.close()

def test_make_scene_matches_build_scene(cu_fcc):
    from ewald import render

    with pytest.raises(TypeError):
        render.make_scene(cu_fcc, no_such_option=1)
    scene = render.make_scene(cu_fcc, bond_pairs=[("Cu", "Cu", 0.0, 2.8)], atom_style="impostor", light="soft")
    assert [layer.name for layer in scene.layers][:2] == ["atoms", "bonds"]

def test_viewport_leaves_out_bonds_above_the_stick_limit(app, cu_fcc):
    from ewald.gui.viewport import Viewport
    from ewald.view_style import ViewStyle

    v = Viewport(ViewStyle())
    v.style.bonds_enabled, v.style.bond_pairs = True, [["Cu", "Cu", 0.0, 2.8]]
    v.sphere_drawing, v.mesh_limit = "impostor", 10   # sticks, as for a big system
    dropped = []
    v.bondsDropped.connect(dropped.append)
    v.set_data(cu_fcc)
    assert "bonds" in v.plotter.actors and not dropped
    v.max_bond_sticks = 5
    v.set_data(cu_fcc)
    assert "bonds" not in v.plotter.actors and dropped and dropped[0] > 5
    v.close()

def test_play_scale_choices():
    """viewport.play_resolution: fixed fractions, full, and auto lowering only when a full-resolution
    frame misses the budget (half, less when render time says so, never below a quarter)."""
    from ewald.gui.viewport import play_scale

    assert play_scale("full", 1.0, 0.033) == 1.0
    assert play_scale("75%", 0.0, 0.033) == 0.75 and play_scale("50%", 0.0, 0.033) == 0.5
    assert play_scale("auto", 0.020, 0.033) == 1.0          # fast enough: same look while playing
    assert play_scale("auto", 0.0, 0.033) == 1.0            # not measured yet
    assert play_scale("auto", 0.050, 0.033) == 0.5
    assert play_scale("auto", 0.300, 0.033) == 0.35
    assert play_scale("auto", 10.0, 0.033) == 0.25

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="viewport needs an X display with OpenGL (xvfb-run)")
def test_playback_lowers_resolution_and_restores_it_when_stopped(app, cu_fcc):
    """Playing draws into a smaller framebuffer that the widget stretches (viewport.play_resolution);
    mouse events and picks map into it; stopping restores the full resolution after refine_delay."""
    from ewald.gui.style import ViewStyle
    from ewald.gui.viewport import Viewport

    vp = Viewport(ViewStyle())
    vp.resize(400, 300)
    vp.show()
    vp.ensure_view()
    app.processEvents()
    vp.set_data(cu_fcc)
    app.processEvents()
    w, rw = vp.plotter.interactor, vp.plotter.render_window
    if not getattr(w, "supports_render_scale", False):
        pytest.skip("pyvistaqt without the FBO widget")
    full = tuple(rw.GetSize())
    vp.play_resolution = "auto"
    vp._render_time = 0.0                 # fast: auto keeps the full resolution
    vp.set_playing(True)
    assert vp.render_scale == 1.0 and tuple(rw.GetSize()) == full
    vp.set_playing(False)
    vp.refine()
    vp.play_resolution = "50%"
    vp.set_playing(True)
    vp.set_data(cu_fcc, interactive=True)
    app.processEvents()
    assert vp.render_scale == 0.5
    assert tuple(rw.GetSize()) == (round(full[0] / 2), round(full[1] / 2))
    assert vp._vtk_ratio() == pytest.approx(0.5 * (w.devicePixelRatioF() or 1.0))
    w._setEventInformation(100, 50, False, False, chr(0))
    x, y = vp._event_position()
    assert x == pytest.approx(100, abs=2) and y == pytest.approx(50, abs=2)   # whole VTK pixels
    vp._render_time = 5.0
    vp._render_ended()                    # a scaled frame does not change the full-resolution timing
    assert vp._render_time == 5.0
    vp.set_playing(False)
    assert vp._refine_timer.isActive() and vp.render_scale == 0.5   # still lowered until idle
    vp.refine()
    assert vp.render_scale == 1.0 and tuple(rw.GetSize()) == full
    vp._refine_timer.stop()
    vp.close()
    vp.deleteLater()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="viewport needs an X display with OpenGL (xvfb-run)")
def test_coarse_scene_refines_only_when_idle_shown_and_not_playing(app):
    """A coarse scene is refined after refine_delay of idle, but not during playback (a wheel zoom
    while playing used to schedule one, so bonds flickered) and not while parked (a full scene was
    built for a hidden tab); it is scheduled again when playback stops or the view is shown."""
    from ewald.gui.style import ViewStyle
    from ewald.gui.viewport import Viewport

    vp = Viewport(ViewStyle())
    vp.coarse = True
    vp.set_playing(True)
    vp._on_wheel(None, None)
    assert not vp._refine_timer.isActive()
    vp.set_playing(False)
    assert vp._refine_timer.isActive()
    vp.set_parked(True)
    assert not vp._refine_timer.isActive()
    vp._schedule_refine()
    assert not vp._refine_timer.isActive()
    vp.set_parked(False)
    assert vp._refine_timer.isActive()
    vp._refine_timer.stop()
    vp.deleteLater()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="viewport needs an X display with OpenGL (xvfb-run)")
def test_deleted_viewport_forgets_its_gl_surface(app, pipe):
    """pyvistaqt keeps a wrapper of the GL widget's surface, which Qt deletes with the widget. A
    QtInteractor object that outlives its widget must not keep it: PySide hands that stale wrapper
    out for whatever Qt allocates next at the address, and calls through it corrupt the heap
    (issue #145: random segfaults in menu building and widget teardown)."""
    from ewald.gui.style import ViewStyle
    from ewald.gui.viewport import Viewport

    vp = Viewport(ViewStyle())
    vp.resize(120, 90)
    vp.show()
    vp.set_data(pipe.compute(0))
    app.processEvents()
    vp.ensure_view()                             # built after the first paint; realized on the next
    app.processEvents()
    plotter = vp.plotter                         # outlives the widget, like a console reference
    assert plotter._surface is not None          # realized: pyvistaqt holds the surface
    plotter.close()                              # what MainWindow.closeEvent does first
    vp.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    assert plotter._surface is None and plotter._ctx is None

def test_viewport_boundary_images_hover_as_real_atom(app):
    from ewald.data import Cell, DataCollection
    from ewald.gui.style import ViewStyle
    from ewald.gui.viewport import Viewport

    data = DataCollection([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]], ["Ti", "Sr"], Cell(np.diag([4.0, 4.0, 4.0])))
    style = ViewStyle(boundary=[0.0, 1.0], bonds_enabled=False)
    v = Viewport(style)
    v.set_data(data)
    v.view_along("c")
    assert v._boundary_atoms[0].shape == (9, 3)  # Ti on every corner, Sr in the middle
    cam, w, h = v.plotter.camera, 400, 300

    def screen(p):
        m = cam.GetCompositeProjectionTransformMatrix(w / h, -1, 1)
        m = np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])
        c = m @ [*p, 1]
        return (c[0] / c[3] + 1) * w / 2, (1 - c[1] / c[3]) * h / 2

    assert v.hover_index(*screen([4.0, 4.0, 4.0]), w, h) == 0  # the corner image is Ti 0
    assert v.hover_index(*screen([2.0, 2.0, 2.0]), w, h) == 1

def test_viewport_tools_pick_and_measure_with_real_clicks(app, pipe):
    """Pick, Distance and Angle react to real mouse clicks in the VTK view (pyvista hands button
    release observers the interactor style, which has no event position; the picks must not
    depend on it) and show their result in the status bar over any status message."""
    import time

    from PySide6 import QtTest

    from ewald.gui.app import MainWindow

    w = MainWindow(pipe)
    w.resize(1100, 800)
    w.show()
    for _ in range(20):
        app.processEvents()
        time.sleep(0.01)
    vp = w.viewport
    view = vp.plotter.interactor
    W, H = view.width(), view.height()
    points = {}
    for y in range(10, H - 10, 6):
        for x in range(10, W - 10, 6):
            i = vp.hover_index(x, y, W, H)
            if i is not None and i not in points:
                points[i] = QtCore.QPoint(x, y)
    atoms = list(points)[:3]
    assert len(atoms) == 3

    def click(i, modifier=QtCore.Qt.NoModifier):
        QtTest.QTest.mouseClick(view, QtCore.Qt.LeftButton, modifier, points[i])
        app.processEvents()

    w.message("a status message that would hide the pick result")
    vp.set_tool("pick")
    click(atoms[0])
    assert vp.picks == [atoms[0]] and f"#{atoms[0]}" in w.pick_label.text()
    assert w.statusBar().currentMessage() == ""
    click(atoms[1], QtCore.Qt.ShiftModifier)  # Shift+click adds
    assert vp.picks == atoms[:2]
    vp.set_tool("distance")
    click(atoms[0])
    click(atoms[1])
    assert vp.picks == atoms[:2] and "Å" in w.pick_label.text() and "d(" in w.pick_label.text()
    vp.set_tool("angle")
    for i in atoms:
        click(i)
    assert vp.picks == atoms and "°" in w.pick_label.text()
    w.close()

@pytest.mark.parametrize("backend", ["vtk", "legacy-gl"])
def test_double_click_on_empty_space_or_esc_clears_picks(app, pipe, monkeypatch, backend):
    """After picking or measuring, a real double click on empty space (any tool, orbit included)
    or Esc clears the picks and the pick readout, in the VTK view and in the legacy GL view;
    a double click on an atom keeps them."""
    import time

    from PySide6 import QtTest

    from ewald.gui.app import MainWindow

    if backend == "legacy-gl":
        monkeypatch.setenv("EWALD_VIEWPORT", "legacy-gl")
    w = MainWindow(pipe)
    w.resize(1100, 800)
    w.show()
    for _ in range(20):
        app.processEvents()
        time.sleep(0.01)
    vp = w.viewport
    assert getattr(vp, "backend", "vtk") == backend
    view = vp.view if backend == "legacy-gl" else vp.plotter.interactor
    W, H = view.width(), view.height()
    points, empty = {}, None
    for y in range(10, H - 10, 6):
        for x in range(10, W - 10, 6):
            i = vp.pick_at(x, y) if backend == "legacy-gl" else vp.hover_index(x, y, W, H)
            if i is None:
                empty = empty or QtCore.QPoint(x, y)
            elif i not in points:
                points[i] = QtCore.QPoint(x, y)
    atoms = list(points)[:2]
    assert len(atoms) == 2 and empty is not None

    def click(point, double=False):
        # a real double click: press, release, double-click press, release
        QtTest.QTest.mouseClick(view, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, point)
        if double:
            QtTest.QTest.mouseDClick(view, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, point)
            QtTest.QTest.mouseRelease(view, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, point)
        app.processEvents()

    vp.set_tool("distance")
    click(points[atoms[0]])
    click(points[atoms[1]])
    assert vp.picks == atoms and "d(" in w.pick_label.text()
    click(empty)                                   # one click on empty space keeps them
    assert vp.picks == atoms
    time.sleep(QtWidgets.QApplication.doubleClickInterval() / 1000 + 0.05)
    click(points[atoms[1]], double=True)           # a double click on an atom keeps them
    assert atoms[1] in vp.picks
    vp.set_picks(atoms)
    click(empty, double=True)
    assert vp.picks == [] and w.pick_label.text() == ""
    vp.set_tool("orbit")                           # also while rotating, e.g. after a plot selection
    vp.set_picks(atoms)
    click(empty, double=True)
    assert vp.picks == []
    vp.set_picks(atoms)
    if backend == "legacy-gl":
        view.requestActivate()
    else:
        w.activateWindow()
        view.setFocus()
    app.processEvents()
    QtTest.QTest.keyClick(view, QtCore.Qt.Key_Escape)
    app.processEvents()
    assert vp.picks == []
    w.close()

def test_viewport_sets_vtk_surface_format_before_any_gl_widget(app, monkeypatch):
    """The placeholder (the window's first OpenGL widget) already gets VTK's 3.2 core format, so
    the window's compositing context can share with the VTK view's on macOS (black view otherwise)."""
    import sys

    from ewald.gui.legacy_viewport import LegacyViewport
    from ewald.gui.style import ViewStyle
    from ewald.gui.viewport import Viewport, vtk_surface_format

    QtGui.QSurfaceFormat.setDefaultFormat(QtGui.QSurfaceFormat())  # Qt's default: legacy profile
    monkeypatch.setattr(sys, "platform", "darwin")
    try:
        v = Viewport(ViewStyle())
        assert QtGui.QSurfaceFormat.defaultFormat() == vtk_surface_format()
        assert v._placeholder.format().profile() == QtGui.QSurfaceFormat.CoreProfile
        assert v._placeholder.format().version() == (3, 2)
        _dispose(v)
        assert Viewport.uses_vtk and not LegacyViewport.uses_vtk  # GLView asks for OpenGL 1.x itself
    finally:
        QtGui.QSurfaceFormat.setDefaultFormat(vtk_surface_format())

@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_vtk_surface_format_stays_off_the_window_outside_macos(app, monkeypatch, platform):
    """On Windows the VTK default format (alpha, 8-bit depth) on the window's compositing surface
    turned the whole window black after a maximize or resize; only macOS needs it up front."""
    import sys

    from ewald.gui.application import use_vtk_surface_format
    from ewald.gui.viewport import vtk_surface_format

    QtGui.QSurfaceFormat.setDefaultFormat(QtGui.QSurfaceFormat())
    monkeypatch.setattr(sys, "platform", platform)
    try:
        use_vtk_surface_format()
        assert QtGui.QSurfaceFormat.defaultFormat() == QtGui.QSurfaceFormat()
    finally:
        QtGui.QSurfaceFormat.setDefaultFormat(vtk_surface_format())

def test_viewport_has_no_msaa_so_depth_peeling_keeps_see_through_atoms(app):
    """With Smooth edges off the VTK view kept pyvista's 4x MSAA, and depth peeling into those
    framebuffers dropped every see-through layer: NEB overlays and Transparency vanished."""
    from ewald.gui.style import ViewStyle
    from ewald.gui.viewport import Viewport

    v = Viewport(ViewStyle())
    v._want_anti_aliasing = False
    v.ensure_view()
    try:
        assert v.plotter.render_window.GetMultiSamples() == 0
        v.set_anti_aliasing(True)
        v.set_anti_aliasing(False)
        assert v.plotter.render_window.GetMultiSamples() == 0
    finally:
        _dispose(v)

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_view_frame_minus_one_is_the_last_frame(app):
    """view(pipe, frame=-1) shows the last frame, as pipe.compute(-1) does (a model wrote it for "show
    the last frame" in the first real-model eval, and the window showed frame 0)."""
    from ewald import examples, import_file
    from ewald.gui.app import MainWindow

    w = MainWindow(import_file(examples.path("Cu_md.extxyz")))
    n = w.pipeline.num_frames
    w.pipeline.view.update(frame=-1)
    w.recompute()
    app.processEvents()
    assert w.frame == n - 1
    w.pipeline.view.update(frame=2)
    w.recompute()
    app.processEvents()
    assert w.frame == 2
    w.close()

def _hud_host(app, cls, data=None):
    """A viewport in a plain host widget, so tests can give it any size (the workbench sizes it
    with setGeometry too, below the controls' minimum width)."""
    from ewald.gui.icons import button_style
    from ewald.gui.style import ViewStyle

    host = QtWidgets.QWidget()
    host.resize(900, 700)
    v = cls(ViewStyle(), host)
    for b, text in v.styled_buttons:
        button_style(b, "Icons", text)
    v.set_button_style("Icons")
    host.show()
    v.show()
    for _ in range(100):   # the 3D widget is built after the first paint (Viewport.lazy_view)
        app.processEvents()
        if v.view_built:
            break
        QtCore.QThread.msleep(10)
    if data is not None:
        v.set_data(data)
    app.processEvents()
    return host, v

def _visible_rects(chip):
    return [w.geometry() for w in chip.findChildren(QtWidgets.QWidget) if w.isVisibleTo(chip) and w.parent() is chip]

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="3D view needs an X display with OpenGL (xvfb-run)")
@pytest.mark.parametrize("font_size", [12, 16])   # 16: a larger UI font, like Windows at 150-200 % with big text
def test_viewport_hud_folds_without_overlap(app, cu_fcc, font_size):
    """The view chips float over the 3D view and fold into menus as it gets small (D62): at no size do
    the two top chips overlap each other, nor their buttons each other, and Fit always stays."""
    from ewald.gui import theme
    from ewald.gui.viewport import Viewport

    theme.apply(app, font_size=font_size)
    try:
        host, v = _hud_host(app, Viewport, cu_fcc)
        levels = []
        for width in (900, 640, 480, 400, 320, 260, 220):
            v.setGeometry(0, 0, width, 360)
            app.processEvents()
            levels.append(v.hud_level)
            left, right = v._viewbar.geometry(), v._displaybar.geometry()
            assert left.right() < right.left(), (width, left, right)
            assert right.right() < width and left.left() >= 0
            for chip in (v._viewbar, v._displaybar):
                rects = _visible_rects(chip)
                assert all(not a.intersects(b) for i, a in enumerate(rects) for b in rects[i + 1:]), (width, chip)
            assert v.fit_button.isVisible()
            # the chips are over the GL widget, not beside it: the 3D view keeps the whole viewport
            v.layout().activate()
            assert v.plotter.interactor.geometry() == v.rect()
        assert levels == sorted(levels) and levels[0] == 0 and levels[-1] == len(v.HUD_LEVELS) - 1
        # folded: the a*/b*/c* and rotations are one click away in menus, the rest in ⋯
        assert not v.axis_buttons["a"].isVisible() and v.axis_menu.isVisible()
        assert [a.text() for a in v.axis_menu.menu().actions()] == [f"Look along {x}" for x in v.AXES]
        v.more_button.menu().aboutToShow.emit()
        titles = [a.text() for a in v.more_button.menu().actions()]
        assert titles == ["Rotate", "Orthographic projection", "Style"]
        ortho = v.more_button.menu().actions()[1]
        ortho.setChecked(False)
        assert not v.ortho and not v.ortho_button.isChecked()
        style = v.more_button.menu().actions()[2].menu()
        [a for a in style.actions() if a.text() == "Space-filling"][0].trigger()
        assert v.style_combo.currentText() == "Space-filling"
        v.setGeometry(0, 0, 900, 600)
        app.processEvents()
        assert v.hud_level == 0 and v.axis_buttons["c*"].isVisible() and not v.more_button.isVisible()
        # the fold widths come from size hints, without showing and hiding buttons (slow on Windows):
        # they must match the chips' real widths at every level
        for level in range(len(v.HUD_LEVELS)):
            v._set_hud_level(level)
            real = v._viewbar.sizeHint().width() + v._displaybar.sizeHint().width() + 3 * v.HUD_MARGIN
            assert v.hud_width(level) == real, (level, font_size)
        v.close()
        _dispose(host)
    finally:
        theme.apply(app, font_size=12)

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="3D view needs an X display with OpenGL (xvfb-run)")
def test_viewport_tool_chip_folds_into_more(app, cu_fcc):
    """A short view folds the last tools (Clear first) into ⋯, which looks checked while it holds
    the current tool; the tool chip ends above the orientation axes."""
    from ewald.gui.viewport import Viewport

    host, v = _hud_host(app, Viewport, cu_fcc)
    v.setGeometry(0, 0, 600, 600)
    app.processEvents()
    assert v.rail_tools == len(v.TOOLS) and v.clear_button.isVisible() and not v.rail_more.isVisible()
    v.setGeometry(0, 0, 600, 260)
    app.processEvents()
    assert 1 <= v.rail_tools < len(v.TOOLS) and not v.clear_button.isVisible() and v.rail_more.isVisible()
    assert v._rail.geometry().bottom() < 260 - 0.2 * 260
    hidden = v.TOOLS[-1][0]
    v.set_tool(hidden)
    assert v.rail_more.isChecked()
    v.rail_more.menu().aboutToShow.emit()
    texts = [a.text() for a in v.rail_more.menu().actions()]
    assert "Bond" in texts and "Clear picks and measurements" in texts
    v.set_tool("orbit")
    assert not v.rail_more.isChecked()
    v.close()
    _dispose(host)

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="3D view needs an X display with OpenGL (xvfb-run)")
def test_viewport_overlays_start_below_the_chips(app, cu_fcc):
    """Color bars, the color legend and the frame caption are drawn below the top chips, so the
    chips never cover them."""
    from ewald.gui.viewport import Viewport

    host, v = _hud_host(app, Viewport)
    v.setGeometry(0, 0, 640, 480)
    data = cu_fcc.copy()
    data["Potential Energy"] = np.linspace(-1, 1, data.count)
    v.style.color_by = "Potential Energy"
    v.overlay_text = "Frame 0"
    v.set_data(data)
    app.processEvents()
    left, top = v.hud_insets()
    assert top >= v._displaybar.geometry().bottom() and left >= v._rail.geometry().right()
    assert v._colorbar_box is not None and v._colorbar_box[1] >= top
    assert "_overlay" in v.plotter.actors
    v.close()
    _dispose(host)

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="GL window needs an X display (xvfb-run)")
def test_legacy_viewport_puts_the_chips_around_the_view(app, cu_fcc):
    """The OpenGL 1.x viewport's native GL window can't have widgets drawn over it: the same chips sit
    in a strip above it and a column left of it, fold the same way, and offset no overlay."""
    from ewald.gui.legacy_viewport import LegacyViewport

    host, v = _hud_host(app, LegacyViewport, cu_fcc)
    for width in (900, 300):
        v.setGeometry(0, 0, width, 400)
        app.processEvents()
        gl = v._gl_widget()
        origin = gl.mapTo(v, QtCore.QPoint(0, 0))
        area = QtCore.QRect(origin, gl.size())
        for chip in (v._viewbar, v._displaybar, v._rail):
            r = QtCore.QRect(chip.mapTo(v, QtCore.QPoint(0, 0)), chip.size())
            assert not r.intersects(area), (width, chip.property("hudName"))
    assert v.hud_level >= 2 and v.hud_insets() == (0, 0)
    v.close()
    _dispose(host)


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="GL window needs an X display (xvfb-run)")
def test_legacy_viewport_draws_the_legends_and_color_bar_cards(app, cu_fcc):
    """The OpenGL 1.x viewport shows the type legend (D127), the color bar cards and the color rule
    swatches as the VTK view's own pictures, drawn with glDrawPixels; a click on a card folds it."""
    from ewald.gui.legacy_viewport import LegacyViewport
    from ewald.overlays import type_legend_rgba

    host, v = _hud_host(app, LegacyViewport, cu_fcc)
    v.setGeometry(0, 0, 700, 500)
    app.processEvents()

    def frame():
        v.redraw()
        for _ in range(5):
            app.processEvents()
        v.view.makeCurrent()   # paint now: a queued update may not have painted yet
        v.view.paintGL()
        v.view.doneCurrent()
        return v.view.grabFramebuffer()

    v.show_type_legend = False
    bare = frame()
    assert v.view.renderer._images == [] and v._colorbar_box is None
    v.show_type_legend = True
    img = frame()
    (_, w, h, corner, dx, dy), = v.view.renderer._images
    ratio = v.view.devicePixelRatio()
    expect = type_legend_rgba(cu_fcc, round(v.COLORBAR_FONT * ratio), v.style.background)
    assert (h, w) == expect.shape[:2] and corner == "tl"
    inside = [(x, y) for x in range(int(dx), int(dx + w)) for y in range(int(dy), int(dy + h))]
    assert any(img.pixelColor(x, y) != bare.pixelColor(x, y) for x, y in inside[::7])   # drawn in the GL frame

    pipe = Pipeline(StaticSource(cu_fcc))
    pipe.add(mods.ColorCoding("Position.Z"))
    v.set_data(pipe.compute(0))
    frame()
    corners = sorted(c for _, _, _, c, _, _ in v.view.renderer._images)
    assert corners == ["tl", "tr"] and v._colorbar_box is not None
    box = v._colorbar_box
    x, y = v.view.width() + (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    assert v.on_colorbar(x, y) and not v.on_colorbar(5, v.view.height() - 5)
    folded = v.style.colorbar_collapsed
    v.click(x, y, v.view.width(), v.view.height())
    assert v.style.colorbar_collapsed != folded and v.picks == []
    v.close()
    _dispose(host)


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="GL window needs an X display (xvfb-run)")
def test_legacy_viewport_draws_atom_labels_measurements_and_profile_marks(app, cu_fcc):
    """Atom labels, measurement values (pictures at 3D points, one display list per distinct text)
    and a profile's see-through plane and slab show in the OpenGL 1.x viewport too."""
    from ewald.gui.legacy_viewport import LegacyViewport, text_picture

    host, v = _hud_host(app, LegacyViewport, cu_fcc)
    v.setGeometry(0, 0, 700, 500)
    app.processEvents()

    def frame():
        for _ in range(5):
            app.processEvents()
        v.view.makeCurrent()   # paint now: a queued update may not have painted yet
        v.view.paintGL()
        v.view.doneCurrent()
        return v.view.grabFramebuffer()

    v.redraw()
    bare = frame()
    assert v.view.renderer._labels is None
    v.style.labels = True
    v.style.measurements = [[0, 1]]
    v.redraw()
    frame()
    points, lists, sizes = v.view.renderer._labels
    assert len(points) == cu_fcc.count + 1
    assert len(set(lists)) == 2 == len(v.view.renderer._label_lists)   # "Cu" once, plus the distance
    pic = text_picture("Cu", 12, "white", shadow=True)
    assert pic.shape[2] == 4 and pic[..., 3].max() == 255 and pic.shape[1] > pic.shape[0]
    v.style.labels, v.style.measurements = None, []
    v.redraw()
    frame()
    assert v.view.renderer._labels is None and v.view.renderer._label_lists == []

    a = float(cu_fcc.cell.matrix[0, 0])
    quad = np.array([[0, 0, a / 2], [a, 0, a / 2], [a, a, a / 2], [0, a, a / 2]])
    v.set_axis_plane(quad)
    marked = frame()
    assert len(v.view.renderer._marks) == 1
    W, H = v.view.width(), v.view.height()
    changed = sum(marked.pixelColor(x, y) != bare.pixelColor(x, y) for x in range(0, W, 9) for y in range(0, H, 9))
    assert changed > 20
    v.set_axis_slab(np.vstack([quad, quad + [0, 0, 1.0]]))
    frame()
    v.set_axis_plane(None)
    v.set_axis_slab(None)
    frame()
    assert v.view.renderer._marks == []
    v.close()
    _dispose(host)

def test_view_waits_for_its_modules_imported_on_a_thread(app, monkeypatch):
    # a cold Windows start spent 9 s importing pyvistaqt/VTK on the GUI thread (freezes.log,
    # 2026-11-05): the window could not be resized meanwhile. Now a thread imports them and the
    # 3D widget is built once they are in.
    import threading

    from ewald.gui import viewport as vpmod
    from ewald.view_style import ViewStyle

    assert vpmod.preload_view_modules() is vpmod.preload_view_modules()   # one thread per process
    vpmod._preload_thread.join(30)
    gate = threading.Event()
    slow = threading.Thread(target=gate.wait, daemon=True)
    slow.start()
    monkeypatch.setattr(vpmod, "_preload_thread", slow)
    v = vpmod.Viewport(ViewStyle())
    v._build_when_ready()             # what the placeholder's first paint does
    for _ in range(5):
        app.processEvents()
    assert not v.view_built and not vpmod.view_modules_ready()
    gate.set()
    slow.join(5)
    deadline = __import__("time").time() + 5
    while not v.view_built and __import__("time").time() < deadline:
        app.processEvents()
    assert v.view_built
    v.close()
    _dispose(v)

def test_view_built_early_waits_for_the_preload_thread(app, monkeypatch):
    # the 3D view asked for (``plotter``) while the preload thread still imported pyvista got a
    # half-initialized module ("cannot import name 'global_theme' from 'pyvista'"), and every
    # later GUI test failed with it; matplotlib is imported first on that thread for the same
    # reason (cells and plots import it on other threads; they wait at the import gate)
    import sys
    import threading
    import time

    from ewald.gui import viewport as vpmod
    from ewald.view_style import ViewStyle

    vpmod.preload_view_modules()
    vpmod._preload_thread.join(30)
    assert "matplotlib.pyplot" in sys.modules
    done = threading.Event()
    slow = threading.Thread(target=lambda: (time.sleep(0.3), done.set()), daemon=True)
    monkeypatch.setattr(vpmod, "_preload_thread", slow)
    slow.start()
    v = vpmod.Viewport(ViewStyle())
    assert v.plotter is not None and done.is_set()
    v.close()
    _dispose(v)


def test_matplotlib_imports_elsewhere_wait_for_the_preload_thread():
    # matplotlib is imported on the preload thread now (0.3-0.5 s of every start on the GUI
    # thread before): another thread's first import of a matplotlib module waits at the gate
    # until that thread is through, instead of meeting half-imported modules
    import sys
    import threading
    import time

    from ewald.gui import viewport as vpmod

    owner = threading.Thread(target=lambda: None)
    gate = vpmod._ImportGate(owner)
    sys.meta_path.insert(0, gate)
    try:
        seen = []

        def other():
            seen.append(gate.find_spec("matplotlib.figure"))
            seen.append(time.perf_counter())

        t = threading.Thread(target=other, daemon=True)
        t.start()
        t.join(0.2)
        assert t.is_alive() and not seen                    # held
        assert gate.find_spec("numpy.linalg") is None       # other packages pass
        start = time.perf_counter()
        gate.open()
        t.join(5)
        assert not t.is_alive() and seen[0] is None and seen[1] - start < 1.0
        assert gate not in sys.meta_path
        gate.open()                                         # twice (the thread's two finally blocks) is fine
        assert gate.find_spec("matplotlib.pyplot") is None  # open: nobody waits
    finally:
        if gate in sys.meta_path:
            sys.meta_path.remove(gate)
    # the thread that imports matplotlib is never held itself
    gate2 = vpmod._ImportGate(threading.current_thread())
    assert gate2.find_spec("matplotlib") is None


def test_preload_imports_the_console_modules_and_leaves_no_gate(app):
    import sys

    from ewald.gui import viewport as vpmod

    vpmod.preload_view_modules()
    vpmod.wait_view_modules()
    assert vpmod.modules_ready() and vpmod.view_modules_ready()
    assert not any(isinstance(f, vpmod._ImportGate) for f in sys.meta_path)
    assert "matplotlib.pyplot" in sys.modules and "qtconsole.inprocess" in sys.modules
