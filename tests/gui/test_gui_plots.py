"""GUI tests: the Plots panel, plot view cells, the timeline and plot links to the 3D view. Shared fixtures are in ``tests/gui/conftest.py``."""
import os

import numpy as np
import pytest

pytest.importorskip("PySide6")
# the main-window test needs a real X server (OpenGL widgets); everything else runs offscreen
os.environ.setdefault("QT_QPA_PLATFORM", "xcb" if os.environ.get("DISPLAY") else "offscreen")
from gui_helpers import _dispose  # noqa: E402
from PySide6 import QtCore, QtWidgets  # noqa: E402

from ewald import Pipeline, StaticSource  # noqa: E402
from ewald import modifiers as mods  # noqa: E402


def test_multiline_parameter_and_fes_map(app):
    from ewald.gui.params import ParameterForm
    from ewald.gui.plots import PlotsPanel, _grid

    class Script(mods.Modifier):  # like the ewald-plumed plugin's Plumed: its input is a plumed.dat
        multiline_parameters = ("input",)

        def __init__(self, input: str = "d: DISTANCE ATOMS=1,2"):
            super().__init__()
            self.input = input

    mod = Script()
    form = ParameterForm(mod)
    editor = form.editors["input"][0]
    assert isinstance(editor, QtWidgets.QPlainTextEdit)     # a multi-line text, not one line
    editor.setPlainText("d: DISTANCE ATOMS=1,2\nt: TORSION ATOMS=1,2,3,4\n")
    form.apply()
    assert mod.input.count("\n") == 2
    x, y = np.meshgrid(np.linspace(0, 1, 4), np.linspace(-1, 1, 5), indexing="ij")
    table = {"d": x.ravel(), "t": y.ravel(), "Free Energy": (x + y).ravel()}
    names, (ux, uy, z) = _grid(table)
    assert z.shape == (5, 4) and z[0, 3] == pytest.approx(1 - 1)
    assert _grid({"r": [0, 1], "g": [1, 2]}) is None
    from ewald import DataCollection

    d = DataCollection(np.zeros((1, 3)), np.array(["C"]))
    d.tables["fes"] = table
    panel = PlotsPanel()
    panel.set_data(d)
    assert panel.figure.axes[0].get_ylabel() == "t"

def test_timeline(app):
    from ewald.gui.timeline import Timeline

    tl = Timeline()
    seen = []
    tl.frameChanged.connect(seen.append)
    tl.set_num_frames(5)
    tl._set(3)
    tl._advance()
    tl._advance()
    assert seen == [3, 4, 0]

def test_diffraction_form_and_plots(app, tmp_path):
    from ase.build import bulk

    from ewald import DataCollection
    from ewald.backend import CPU
    from ewald.gui.params import ParameterForm
    from ewald.gui.plots import PlotsPanel
    from ewald.pipeline import ComputeContext

    mod = mods.PowderDiffraction()
    form = ParameterForm(mod)
    radiation = form.editors["radiation"][0]
    assert isinstance(radiation, QtWidgets.QComboBox) and radiation.count() == 2
    radiation.setCurrentText("neutron")
    exp = tmp_path / "measured.xy"
    exp.write_text("20 1\n40 5\n60 2\n")
    form.editors["experimental"][0].setText(str(exp))   # line edit next to a "..." file button
    form.apply()
    assert mod.radiation == "neutron" and mod.experimental == str(exp)
    d = DataCollection.from_ase(bulk("Cu", "fcc", a=3.615))
    out = d.copy()
    mod.modify(out, ComputeContext(0, None, CPU))
    panel = PlotsPanel()
    panel.set_data(out)
    panel.table.setCurrentText("diffraction")
    ax = panel.figure.axes[0]
    assert [l.get_label() for l in ax.lines] == ["Intensity", "Experimental"]
    assert ax.lines[1].get_marker() == "."    # the measured pattern as points
    panel.table.setCurrentText("diffraction-peaks")
    ax = panel.figure.axes[0]
    assert len(ax.collections) == 1 and not ax.lines   # reflections as sticks

def test_plots_thermo_series_marker_follows_frame(app, lammps_dir):
    from ewald import import_file
    from ewald.gui.plots import PlotsPanel

    pipe = import_file(lammps_dir / "thermo" / "dump.lammpstrj")
    panel = PlotsPanel()
    panel.set_data(pipe.compute(0))
    assert panel.table.currentText() == "Steps"
    assert panel.column.currentText() == "Temp"  # one column at a time for a time series
    ax = panel.figure.axes[0]
    assert ax.get_xlabel() == "Step" and len(ax.lines) == 2  # Temp + frame marker
    panel.column.setCurrentText("Volume")  # only printed in run 2: NaNs dropped
    np.testing.assert_array_equal(panel.figure.axes[0].lines[0].get_xdata(), [20, 25, 30, 35, 40])
    ax = panel.figure.axes[0]
    panel.set_data(pipe.compute(3))
    assert panel.figure.axes[0] is ax  # frame change moves the marker, no full redraw
    assert list(panel._marker.get_xdata()) == [30, 30]

def test_plots_keep_a_frame_independent_plot_during_playback(app, cu_fcc):
    from ewald.gui.plots import PlotsPanel

    msd = {"Time": np.arange(5.0), "MSD": np.arange(5.0) ** 2}
    panel = PlotsPanel()
    d0 = cu_fcc.copy()
    d0.tables["msd"] = msd
    panel.set_data(d0)
    ax = panel.figure.axes[0]
    d1 = cu_fcc.copy()
    d1.tables["msd"] = dict(msd)          # a trajectory-wide result: the same arrays on every frame
    panel.set_data(d1)
    assert panel.figure.axes[0] is ax     # no fig.clear()
    d2 = cu_fcc.copy()
    d2.tables["msd"] = {k: v.copy() for k, v in msd.items()}   # recomputed (kernel), same values
    panel.set_data(d2)
    assert panel.figure.axes[0] is ax
    d3 = cu_fcc.copy()
    d3.tables["msd"] = {"Time": msd["Time"], "MSD": msd["MSD"] + 1}   # per-frame data: new line data
    panel.set_data(d3)
    assert panel.figure.axes[0] is ax and list(ax.lines[0].get_ydata()) == list(msd["MSD"] + 1)
    _dispose(panel)

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_playback_leaves_frame_independent_cells_alone(app, monkeypatch):
    from ewald import settings
    from ewald.gui import cell_widget
    from ewald.gui.app import MainWindow

    w = MainWindow(settings=settings.Settings())
    nb = os.path.join(os.path.dirname(__file__), "..", "..", "examples", "notebooks", "cu_md_trajectory.py")
    view = w.panel.open_notebook(nb, trusted=True)
    view.run_all()
    app.processEvents()
    rebuilt, cleared = [], []
    fit = cell_widget.OutputArea._fit_images
    monkeypatch.setattr(cell_widget.OutputArea, "_fit_images", lambda self: (rebuilt.append(self), fit(self)))
    panels = {p.figure: p for p in w.plot_panels()}
    import matplotlib.figure

    clear = matplotlib.figure.Figure.clear
    monkeypatch.setattr(matplotlib.figure.Figure, "clear",
                        lambda self, *a, **k: (cleared.append(panels.get(self)), clear(self, *a, **k))[1])
    w.timeline.play.setChecked(True)
    for f in (1, 2, 3):
        w.timeline._set(f)
        app.processEvents()
    w.timeline.play.setChecked(False)
    app.processEvents()
    assert w.frame >= 3                   # (the play timer may have moved on by one)
    assert rebuilt == []                  # no cell's outputs (the printed "10 frames") rebuilt per frame
    # the MSD plot is left alone, the per-frame histogram updates its bars in place: no figure clears
    assert [p for p in cleared if p is not None] == []
    hist = next(p for p in panels.values() if p.hist.currentText() == "Displacement Magnitude")
    counts, _ = np.histogram(np.asarray(hist.data["Displacement Magnitude"]), bins=len(hist._ax.patches))
    assert [r.get_height() for r in hist._ax.patches] == list(counts)   # the frame on screen
    w.close()

def test_plots_hidden_tab_waits_and_idle_frames_do_not_repaint(app, cu_fcc):
    """Playback gave every plot of the notebook each frame: a tab behind another one is drawn
    when it is shown, and a frame that changes nothing on a plot does not repaint its canvas."""
    from qtpy import QtWidgets

    from ewald.gui.plots import PlotsPanel

    def frame(shift):
        d = cu_fcc.copy()
        d.particles["E"] = np.linspace(0, 1, d.count) ** 2 + shift
        d.tables["msd"] = {"Time": np.arange(5.0), "MSD": np.arange(5.0) ** 2}   # the same on every frame
        return d

    tabs = QtWidgets.QTabWidget()
    front, back = PlotsPanel(), PlotsPanel()
    tabs.addTab(front, "front")
    tabs.addTab(back, "back")
    tabs.resize(700, 400)
    tabs.show()
    app.processEvents()
    for p in (front, back):
        p.set_data(frame(0.0))
    front.table.setCurrentText("msd")
    back.hist.setCurrentText("E")          # chosen while hidden: drawn when the tab shows
    assert back._redraw_stale and back._ax is None
    tabs.setCurrentWidget(back)
    app.processEvents()
    assert not back._redraw_stale
    edges = back._edges.copy()
    tabs.setCurrentWidget(front)
    app.processEvents()

    idle = []
    for p in (front, back):
        p.canvas.draw_idle = lambda p=p: idle.append(p)
    for k in (1, 2, 3):                     # frames of playback, nothing picked in the 3D view
        for p in (front, back):
            p.set_data(frame(float(k)))
            p.set_highlight([])
    assert idle == []                       # front: the same table; back: hidden
    assert back._redraw_stale and np.array_equal(back._edges, edges)
    front.set_highlight([0, 1])             # a pick is drawn
    assert idle == [front]
    tabs.setCurrentWidget(back)
    app.processEvents()
    assert not back._redraw_stale and back._edges[0] == pytest.approx(edges[0] + 3.0)   # the frame on screen
    back._range = (3.2, 3.5)                # a dragged range selects atoms: it follows the frames, shown or not
    tabs.setCurrentWidget(front)
    app.processEvents()
    back.set_data(frame(5.0))
    assert not back._redraw_stale and back._edges[0] == pytest.approx(edges[0] + 5.0)
    _dispose(tabs)

def test_plots_move_the_frame_marker_without_drawing_the_figure_again(app, cu_fcc):
    """During playback a time series only moves its current-frame marker: it is drawn over
    the picture kept from the last full drawing (blitting) instead of drawing the figure, and
    a per-frame histogram updates its axis limits from the bars without relim."""
    from ewald.gui.plots import PlotsPanel, _bars_limits

    def frame(step):
        d = cu_fcc.copy()
        d.attributes["Timestep"] = step
        d.particles["E"] = np.linspace(0, 1, d.count) ** 2 + step / 100
        d.tables["run"] = {"Timestep": np.arange(0.0, 1000.0, 100.0), "Energy": np.linspace(-5, -4, 10)}
        return d

    panel = PlotsPanel()
    panel.resize(600, 300)
    panel.show()
    panel.set_data(frame(0))
    panel.table.setCurrentText("run")
    panel.canvas.draw()                       # what the event loop does: keeps the picture
    app.processEvents()
    marker = panel._marker
    assert marker.get_animated() and panel._background is not None
    draws, blits = [], []
    real_blit = panel.canvas.blit
    panel.canvas.draw_idle = lambda: draws.append(1)
    panel.canvas.blit = lambda bbox=None: (blits.append(1), real_blit(bbox))
    for step in (100, 200, 300):
        panel.set_data(frame(step))
        panel.set_highlight([])
    assert draws == [] and len(blits) == 3 and panel._marker is marker
    assert list(marker.get_xdata()) == [300, 300]
    rgba = np.asarray(panel.canvas.buffer_rgba())
    panel.canvas.draw_idle = type(panel.canvas).draw_idle.__get__(panel.canvas)
    panel.canvas.draw()                       # a full drawing gives the same picture
    np.testing.assert_array_equal(np.asarray(panel.canvas.buffer_rgba()), rgba)

    panel.resize(500, 250)                    # another size: the kept picture no longer fits
    app.processEvents()
    panel._background = (panel._background[0], (0, 0, 1, 1))
    assert not panel._blit_marker()

    panel.table.setCurrentText("")
    panel.hist.setCurrentText("E")
    for step in (1, 2):
        panel.set_data(frame(step))
    ax = panel._ax
    got = ax.dataLim.get_points().copy()
    ax.relim()
    np.testing.assert_allclose(got, ax.dataLim.get_points())
    _bars_limits(ax, panel._live[1])
    np.testing.assert_allclose(got, ax.dataLim.get_points())
    _dispose(panel)

LEVELS = {"energy_axis": "E - E_F",
          "levels": [{"name": "E_F", "energy": 0.0, "z": None, "style": "dashed"},
                     {"name": "VBM", "energy": -1.0, "z": [12.0, 18.0], "style": "solid"}],
          "regions": [{"name": "film plateau", "z": [12.0, 18.0]}],
          "gaps": [{"name": "Φ = 1.00 eV", "lower": -1.0, "upper": 0.0}]}

def test_plots_draw_an_analysis_tables_levels_and_named_rows(app):
    """A table carrying levels, plateaus and barriers (an analysis result in a frame's tables)
    draws them in the Plots panel as under a cell, in the theme's colors; one value per named
    row draws as bars."""
    import matplotlib.colors

    from ewald import DataCollection
    from ewald.gui.plots import PlotsPanel
    from ewald.gui.theme import TOKENS
    from ewald.verbs import Table

    z = np.linspace(0, 20, 50)
    d = DataCollection(np.zeros((1, 3)), np.array(["Si"]))
    d.tables["Lineup"] = Table("Lineup", {"z (A)": z, "Planar average": np.sin(z)}, attributes=LEVELS)
    panel = PlotsPanel()
    panel.set_data(d.copy())
    ax = panel.figure.axes[0]
    texts = {t.get_text(): t for t in ax.texts}
    assert {"E_F", "VBM", "film plateau", "Φ = 1.00 eV"} <= set(texts)
    assert ax.get_ylabel() == "E - E_F (eV)" and len(ax.patches) == 1     # the plateau shaded
    ef = next(line for line in ax.lines if line.get_linestyle() == "--")
    assert matplotlib.colors.to_hex(ef.get_color()) == TOKENS["text"].lower()   # not black on a dark theme
    moved = dict(LEVELS, levels=[dict(LEVELS["levels"][0], energy=0.5)])
    d2 = d.copy()
    d2.tables["Lineup"] = Table("Lineup", dict(d.tables["Lineup"]), attributes=moved)   # same curve
    panel.set_data(d2)
    ax = panel.figure.axes[0]
    assert next(t for t in ax.texts if t.get_text() == "E_F").xy[1] == 0.5 and "VBM" not in {
        t.get_text() for t in ax.texts}
    d.tables["Work functions"] = Table("Work functions", {"Surface #": np.arange(3),
                                                          "Work function (eV)": [4.6, 4.9, 4.4]},
                                       labels=["111", "100", "110"])
    panel.set_data(d)
    panel.table.setCurrentText("Work functions")
    ax = panel.figure.axes[0]
    assert len(ax.patches) == 3 and [t.get_text() for t in ax.get_xticklabels()] == ["111", "100", "110"]
    assert ax.get_ylim()[0] > 0                    # 4.4 and 4.9 eV do not look alike
    _dispose(panel)

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_view_cell_of_an_analysis_table_is_a_live_plot_with_its_levels(app, tmp_path):
    from ewald import examples, settings
    from ewald.gui.app import MainWindow

    path = tmp_path / "analysis.py"
    path.write_text(
        "# %%\nimport numpy as np\nfrom ewald import load\nfrom ewald.verbs import Table\n"
        f"from ewald.views import show\npipe = load({str(examples.path('Cu_md.extxyz'))!r})\n"
        "z = np.linspace(0, 20, 50)\n"
        f"lineup = Table('Lineup', {{'z (A)': z, 'Planar average': np.sin(z)}}, attributes={LEVELS!r})\n\n"
        "# %%\nshow(lineup)\n", encoding="utf-8")
    w = MainWindow(settings=settings.Settings())
    view = w.panel.open_notebook(str(path), trusted=True)
    view.run_all()
    app.processEvents()
    cell = view.widgets[1]
    plot = cell.plot_panel
    assert list(plot.data.tables) == ["Lineup"] and plot.table.currentText() == "Lineup"   # not pipe's tables
    assert not cell.plot_slot.docked                                    # not linked: under the cell
    assert {"E_F", "VBM", "film plateau"} <= {t.get_text() for t in plot.figure.axes[0].texts}
    w.timeline._set(3)                                                  # another frame of pipe
    app.processEvents()
    assert list(cell.plot_panel.data.tables) == ["Lineup"]

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_profile_plot_aligns_the_3d_view_selects_slabs_and_marks_positions(app, tmp_path):
    """A profile along c shown on its own (an analysis table, ``attributes["axis"]``) links to the
    structure in the 3D view: Align 3D view turns it side-on with the plot's range, zooming either
    moves both, turning the view away lets go; a dragged range picks that slab, hovering puts a
    plane there and the picked atoms show as ticks."""
    from ewald import settings
    from ewald.gui.app import MainWindow

    data = os.path.join(os.path.dirname(__file__), "..", "data", "interface_tin_mgo_100.extxyz")
    path = tmp_path / "profile.py"
    path.write_text(
        "# %%\nimport numpy as np\nfrom ewald import load\nfrom ewald.verbs import Table\n"
        f"from ewald.views import show\npipe = load({data!r})\n"
        "z = np.linspace(0, 29.35, 200)\n"
        "profile = Table('Profile', {'z (A)': z, 'V': np.cos(z)}, attributes={'axis': 'c'})\n\n"
        "# %%\nshow(profile, panel=False)\n", encoding="utf-8")
    w = MainWindow(settings=settings.Settings())
    w.resize(1200, 800)
    w.show()
    view = w.panel.open_notebook(str(path), trusted=True)
    view.run_all()
    for _ in range(20):
        app.processEvents()
    plot = view.widgets[1].plot_panel
    assert plot.link.kind == "space" and plot.space_data() is w.data
    assert plot.sync.isVisibleTo(plot) and plot.sync.isEnabled()

    plot.set_view(xlim=(8.0, 18.0))
    plot.sync.setChecked(True)                                 # Align 3D view
    app.processEvents()
    vp = w.viewport
    assert w._aligned_plot is plot
    assert vp.axis_view_range(w.data.cell, "c") == pytest.approx((8.0, 18.0))
    plot.set_view(xlim=(10.0, 14.0))                           # the plot zooms: the view follows
    app.processEvents()
    assert vp.axis_view_range(w.data.cell, "c") == pytest.approx((10.0, 14.0))
    vp.plotter.camera.parallel_scale *= 2                      # the view zooms out: the plot follows
    vp._camera_check()
    assert plot.view_limits()[0] == pytest.approx((8.0, 16.0))
    vp.rotate("azimuth", 30)                                   # turned away: no longer aligned
    vp._camera_check()
    assert not plot.sync.isChecked() and w._aligned_plot is None

    plot.select(10.0, 14.0)                                    # a slab: those atoms picked
    z = w.data.cell.to_fractional(w.data.positions)[:, 2] % 1 * 29.35
    assert sorted(vp.picks) == sorted(np.nonzero((z >= 10) & (z <= 14))[0].tolist())
    slab = vp.plotter.actors["_axis_slab"].GetMapper().GetInput().points   # and drawn as a slab
    assert sorted(set(np.round(slab[:, 2], 6))) == pytest.approx([10.0, 14.0])
    w._on_pick("")                                             # the picks come back as ticks on the plot
    assert len(plot._overlays) >= len(vp.picks)
    plot._hover_axis(12.0)                                     # the cursor at z = 12: a plane there
    assert "_axis_plane" in vp.plotter.actors
    np.testing.assert_allclose(vp.plotter.actors["_axis_plane"].GetMapper().GetInput().points[:, 2], 12.0)
    vp.style.replicate = [2, 3, 1]                             # across the copies drawn side by side
    plot._hover_axis(12.5)
    pts = vp.plotter.actors["_axis_plane"].GetMapper().GetInput().points
    np.testing.assert_allclose(np.ptp(pts, axis=0)[:2], [2 * 2.998, 3 * 2.998], atol=0.01)
    plot._hover_axis(None)
    assert "_axis_plane" not in vp.plotter.actors
    plot.clear_selection()                                     # the range dropped: the slab goes
    assert "_axis_slab" not in vp.plotter.actors
    w.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_show_anywhere_in_a_cell_is_a_live_plot(app, tmp_path):
    from ewald import examples, settings
    from ewald.gui.app import MainWindow

    path = tmp_path / "live.py"
    path.write_text(
        "# %%\nimport numpy as np\nfrom ewald import all_frames, load\nfrom ewald.modifiers import *\n"
        f"from ewald.views import show\npipe = load({str(examples.path('Cu_md.extxyz'))!r})\n\n"
        "# %%\n@all_frames\ndef height(frames, data):\n"
        "    z = [d['Position'][:, 2].mean() for d in frames]\n"
        "    data.tables['height'] = {'Frame': np.arange(len(z)), 'Mean z': np.array(z)}\n"
        "pipe.add(height)\n\n"
        "# %%\npipe.add(CalculateDisplacements(reference_frame=0))\nprint('two plots')\n"
        "show(pipe, table='height')\nshow(pipe, histogram='Displacement Magnitude')\n")
    w = MainWindow(settings=settings.Settings())
    view = w.panel.open_notebook(str(path), trusted=True)
    view.run_all()
    app.processEvents()
    cell = view.widgets[2]
    height, hist = cell.panels()                       # live plots, not PNGs, though the cell does more
    assert height.table.currentText() == "height" and hist.hist.currentText() == "Displacement Magnitude"
    assert height in w.plot_panels() and hist in w.plot_panels()   # linked like the Plots tab
    ax = height.figure.axes[0]
    w.timeline._set(3)
    app.processEvents()
    assert hist.data.attributes["SourceFrame"] == 3   # follows the frame
    assert height.figure.axes[0] is ax                 # all_frames result: computed once, not redrawn
    w.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_deleting_the_window_with_a_docked_plot_in_a_split(app, tmp_path, monkeypatch):
    """Qt deletes the workbench (its splitters) before the notebook cells; the cell's docked plot
    then leaves the workbench, which must not touch the deleted splitters (seen on Windows:
    'Internal C++ object (QSplitter) already deleted' from Workbench._capture)."""
    import sys

    from ewald import examples, settings
    from ewald.gui.app import MainWindow

    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *exc: errors.append(exc[1]))
    path = tmp_path / "docked.py"
    path.write_text(
        "# %%\nfrom ewald import load\nfrom ewald.modifiers import *\nfrom ewald.views import show\n"
        f"pipe = load({str(examples.path('Cu_md.extxyz'))!r})\n\n"
        "# %%\npipe.add(CalculateDisplacements(reference_frame=0))\n"
        "show(pipe, histogram='Displacement Magnitude')\n", encoding="utf-8")
    w = MainWindow(settings=settings.Settings())
    view = w.panel.open_notebook(str(path), trusted=True)
    view.run_all()
    app.processEvents()
    (docked,) = w.docked_plots()
    w.workbench.split(docked, "right")              # a QSplitter in the workbench
    app.processEvents()
    w.close()
    w.deleteLater()
    for _ in range(3):
        app.processEvents()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    assert errors == []

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_linked_plots_open_in_the_plots_panel_others_stay_under_the_cell(app, tmp_path):
    from ewald import examples, settings
    from ewald.gui.app import MainWindow

    path = tmp_path / "placed.py"
    path.write_text(
        "# %%\nimport matplotlib.pyplot as plt\nfrom ewald import load\nfrom ewald.modifiers import *\n"
        f"from ewald.views import show\npipe = load({str(examples.path('Cu_md.extxyz'))!r})\n\n"
        "# %%\npipe.add(CalculateDisplacements(reference_frame=0))\n"
        "show(pipe, histogram='Displacement Magnitude')\n"
        "show(pipe, histogram='Displacement Magnitude', panel=False)\n\n"
        "# %%\nplt.plot([1, 2, 3])\nplt.show()\n\n"
        "# %%\nshow(pipe, histogram='Displacement Magnitude')\n")
    w = MainWindow(settings=settings.Settings())
    view = w.panel.open_notebook(str(path), trusted=True)
    view.run_all()
    app.processEvents()
    cell, mpl_cell, view_cell = view.widgets[1], view.widgets[2], view.widgets[3]
    linked, inline = cell.outputs.slots
    assert linked.docked and not inline.docked                  # per frame: the Plots panel; panel=False: here
    assert linked.card.isVisibleTo(cell) and not inline.card.isVisibleTo(cell)
    assert inline.panel.isVisibleTo(cell) and linked.panel.parent() is not linked
    assert view_cell.plot_slot.docked and view_cell.plot_slot.card.png is not None   # thumbnail of its run
    assert mpl_cell.outputs.slots == [] and mpl_cell.outputs._images                # any other figure: an image
    assert sorted(w.docked_plots()) == sorted([linked.view_id, view_cell.plot_slot.view_id])
    assert w.workbench.widget(linked.view_id) is linked.panel and linked.panel in w.plot_panels()
    assert w.workbench.group_of(linked.view_id) is w.workbench.group_of("plot:1")   # next to "Plots"
    w.timeline._set(3)
    app.processEvents()
    assert linked.panel.data.attributes["SourceFrame"] == 3      # still follows the frame there

    cell.place_output(0, False)                                 # right-click › Show under the cell
    assert "show(pipe, histogram='Displacement Magnitude', panel=False)\nshow(pipe, histogram=" in cell.cell.source
    assert not linked.docked and linked.panel.parent() is linked and linked.view_id not in w.docked_plots()
    cell.place_output(1, True)                                  # ... › Show in Plots panel
    assert cell.cell.source.endswith("show(pipe, histogram='Displacement Magnitude', panel=True)")
    assert inline.docked and inline.view_id in w.docked_plots()
    view_cell.place_view(False)                                 # a view cell writes it into its call
    assert view_cell.cell.source.endswith("show(pipe, histogram='Displacement Magnitude', panel=False)")
    assert not view_cell.plot_slot.docked and view_cell.plot_slot.view_id not in w.docked_plots()

    w.workbench.close_view(inline.view_id)                       # closing the tab keeps the plot
    assert inline.view_id not in w.docked_plots() and inline.panel.parent() is None and inline.card.isVisibleTo(cell)
    inline.card.opened.emit()                                    # the thumbnail opens it again
    assert w.docked_plots() == [inline.view_id] and w.workbench.is_shown(inline.view_id)

    other = w.panel.new_notebook()                               # another notebook: its plots only
    app.processEvents()
    assert w.docked_plots() == []
    w.panel.tabs.setCurrentWidget(view)
    app.processEvents()
    assert w.docked_plots() == [inline.view_id]
    view.run(cell.cell)                                          # run again: the new plot takes the tab
    app.processEvents()
    new = view.widgets[1].outputs.slots[1]
    assert new is not inline and new.view_id == inline.view_id and w.workbench.widget(new.view_id) is new.panel
    w.panel.close_tab(w.panel.tabs.indexOf(view))
    for _ in range(3):
        app.processEvents()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    assert w.docked_plots() == [] and w._plot_docks == {} and w.panel.view is other
    w.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_comparisons_and_a_cells_own_numbers_are_live_plots(app, tmp_path):
    """show() of numbers a cell computed and comparisons of frames are live plots under the cell
    (zoom written back into the call, a range on a linked comparison selects atoms); opened from
    the file, without their numbers, they are the saved pictures."""
    from ewald import examples, settings
    from ewald.gui.app import MainWindow
    from ewald.notebook import Notebook

    path = tmp_path / "own.py"
    path.write_text(
        "# %%\nimport numpy as np\nfrom ewald import load\nfrom ewald.modifiers import *\n"
        f"from ewald.views import show\npipe = load({str(examples.path('Cu_md.extxyz'))!r})\n\n"
        "# %%\nrho = np.array([1.0, 2.0, 3.0])\n"
        "show({'density': rho, 'sp3': rho ** 2, 'sp3 err': 0.1 * rho})\n\n"
        "# %%\npipe.add(CalculateDisplacements(reference_frame=0))\n"
        "show(pipe, histogram='Displacement Magnitude', frame=[1, -1], layout='stack')\n", encoding="utf-8")
    w = MainWindow(settings=settings.Settings())
    view = w.panel.open_notebook(str(path), trusted=True)
    view.run_all()
    app.processEvents()
    own_cell, cmp_cell = view.widgets[1], view.widgets[2]
    own, = own_cell.outputs.slots
    cmp, = cmp_cell.outputs.slots
    assert own.panel.drawing.kind == "plot" and cmp.panel.drawing.kind == "compare"
    assert not own.docked and not cmp.docked                     # fixed numbers stay under the cell
    assert own.panel.isVisibleTo(own_cell) and not own.panel.top_bar.isVisibleTo(own_cell)
    assert len(cmp.panel.figure.axes) == 2                       # stacked, one per frame
    assert own.panel.link is None and own.panel.data is None
    assert cmp.panel.link is not None and cmp.panel.link.selects_atoms   # linked like the histogram itself

    own.panel.set_view(xlim=(1.5, 2.5))                          # wheel, drag or pan: written into the call
    app.processEvents()
    assert "show({'density': rho, 'sp3': rho ** 2, 'sp3 err': 0.1 * rho}, xlim=(1.5, 2.5))" in own_cell.cell.source
    assert own.panel._ax.get_xlim() == (1.5, 2.5)
    cmp.panel.set_view(xlim=(0.0, 0.2))
    app.processEvents()
    assert "layout='stack', xlim=(0.0, 0.2))" in cmp_cell.cell.source
    assert all(ax.get_xlim() == (0.0, 0.2) for ax in cmp.panel.figure.axes)
    got = []
    cmp.panel.atomsSelected.connect(got.append)
    cmp.panel.select(0.0, 0.05)                                  # atoms of the 3D view's frame in that range
    assert len(got) == 1 and len(got[0]) > 0
    own.panel.reset_view()
    app.processEvents()
    assert "show({'density': rho, 'sp3': rho ** 2, 'sp3 err': 0.1 * rho})\n" in own_cell.cell.source + "\n"

    saved = tmp_path / "own.ipynb"                               # from a file: pictures, as before
    view.notebook.save(str(saved))
    nb = Notebook.load(str(saved), trusted=True)
    outs = [o for c in nb.cells for o in c.outputs if o.kind == "image"]
    assert len(outs) == 2 and all(o.drawing is None for o in outs)
    assert outs[0].view.get("own") and outs[1].view.get("frame") == [1, -1]
    copy = tmp_path / "copy.ipynb"                                # (saving made own.ipynb this tab's file)
    copy.write_bytes(saved.read_bytes())
    again = w.panel.open_notebook(str(copy), trusted=True)
    app.processEvents()
    assert again.widgets[1].outputs.slots == [] and again.widgets[1].outputs._images
    w.close()


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_each_frame_figures_follow_the_frame_in_the_plots_panel(app, tmp_path):
    from ewald import examples, settings
    from ewald.gui.app import MainWindow

    path = tmp_path / "figures.py"
    path.write_text(
        "# %%\nimport matplotlib.pyplot as plt\nfrom ewald import load, all_frames\n"
        f"pipe = load({str(examples.path('Cu_md.extxyz'))!r})\n\n"
        "# %% z histogram [each frame]\nplt.hist(data['Position'][:, 2], bins=20)\n\n"
        "# %%\n@all_frames\ndef mean_z(frames, data):\n    plt.plot([d['Position'][:, 2].mean() for d in frames])\n"
        "pipe.add(mean_z)\n")
    w = MainWindow(settings=settings.Settings())
    view = w.panel.open_notebook(str(path), trusted=True)
    view.run_all()
    app.processEvents()
    each = view.widgets[1]._figure_slots["Figure: z_histogram"]
    once = view.widgets[2]._figure_slots["Figure: mean_z"]
    assert each.docked and each.card.isVisibleTo(view.widgets[1]) and each.title == "z_histogram"
    assert w.docked_plots() == [each.view_id] and w.workbench.widget(each.view_id) is each.panel
    assert not once.docked and once.panel.isVisibleTo(view.widgets[2])    # all frames: under the cell
    png, kept = each.panel.png, once.panel.png
    w.timeline._set(4)
    app.processEvents()
    assert each.panel.png is not png and each.card.png is each.panel.png   # the frame on screen
    assert once.panel.png is kept                                           # drawn once
    once.placeRequested.emit(True)                                          # right-click › Plots panel
    assert once.docked and once.view_id in w.docked_plots()
    w.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_cell_runs_once_each_frame_or_all_frames(app, tmp_path):
    from ewald import examples, settings
    from ewald.gui.app import MainWindow

    path = tmp_path / "frames.py"
    path.write_text(f"# %%\nfrom ewald import load\npipe = load({str(examples.path('Cu_md.extxyz'))!r})\n\n"
                    "# %% height [each frame]\ndata.attributes['z'] = data['Position'][:, 2].mean()\n\n"
                    "# %%\ndata.attributes['w'] = 1 / 0\n")
    w = MainWindow(settings=settings.Settings())
    view = w.panel.open_notebook(str(path), trusted=True)
    view.run_all()
    app.processEvents()
    assert view.widgets[1].frames_badge.text() == "Each frame"
    assert w.data.attributes["z"] == pytest.approx(w.data["Position"][:, 2].mean())
    view._cell_action(view.notebook.cells[2], "frames:each")      # the cell's menu › Runs › Each frame
    app.processEvents()
    assert view.widgets[2].frames_badge.text() == "Each frame"
    assert [m.name for m in w.pipeline.modifiers] == ["height", "each_frame_cell"]
    assert [o.kind for o in view.widgets[2].outputs.outputs] == ["error"]   # the step's error at this frame
    view._cell_action(view.notebook.cells[2], "frames:")          # back to once: the step goes
    app.processEvents()
    assert [m.name for m in w.pipeline.modifiers] == ["height"] and not hasattr(view.widgets[2], "frames_badge")
    view.undo()
    app.processEvents()
    assert view.notebook.cells[2].frames == "each"
    w.close()

def test_timeline_frame_selection_playback(app):
    from ewald.gui.timeline import Timeline

    tl = Timeline()
    tl.set_num_frames(10)
    seen, cleared = [], []
    tl.frameChanged.connect(seen.append)
    tl.selectionChanged.connect(cleared.append)
    tl.set_selection([7, 2, 2, 5, 42])
    assert tl.selection == [2, 5, 7] and tl.sel.text() == "3 selected"
    tl._set(3)
    tl._advance(); tl._advance(); tl._advance()
    assert seen == [3, 5, 7, 2]  # playback steps through the selected frames, looping
    tl.grab()  # paints the selection ticks
    tl.sel.click()
    assert tl.selection == [] and cleared == [[]] and tl.sel.isHidden()

def test_plots_drag_selects_atoms_and_shows_viewport_selection(app, cu_fcc):
    from ewald.gui.plots import PlotsPanel

    pipe = Pipeline(StaticSource([cu_fcc]), [mods.CoordinationAnalysis(3.0), mods.CreateBonds(3.0),
                                             mods.BondLengthDistribution()])
    d = pipe.compute(0)
    panel = PlotsPanel()
    panel.pipeline = pipe
    panel.show()  # the highlight is only computed while the tab is visible
    got, exprs = [], []
    panel.atomsSelected.connect(got.append)
    panel.expressionRequested.connect(exprs.append)
    panel.set_data(d)
    panel.hist.setCurrentText("Coordination")
    assert panel.link.kind == "property" and panel.keep.isVisibleTo(panel) and not panel.keep.isEnabled()
    panel.select(11.5, 12.5)
    assert len(got[-1]) == d.count and panel.link_label.text().startswith(f"{d.count} particles")
    panel._keep()
    assert exprs == ["(Coordination >= 11.5) & (Coordination <= 12.5)"]
    panel.set_data(d)  # new frame: the range is re-applied
    assert len(got) == 2
    panel.set_highlight([0, 1, 2])
    bars = [a for a in panel._overlays if hasattr(a, "get_height") and round(a.get_alpha(), 2) == 0.85]
    assert sum(b.get_height() for b in bars) == 3 and panel._ax2 is None  # counts: same axis
    # the g(r) plot: pairs at the first-neighbour distance
    panel.hist.setCurrentText("")
    panel.table.setCurrentText("coordination-rdf")
    assert panel.link.kind == "pairs" and panel._range is None  # a new plot drops the old range
    panel.select(2.4, 2.7)
    assert len(got[-1]) == d.count
    assert panel._ax2 is not None and panel._ax2.get_visible()  # g(r): selection on a second axis
    panel.select(0.5, 1.0)
    assert len(got[-1]) == 0
    panel.clear_selection()
    assert panel._range is None and len(got[-1]) == 0 and not panel.clear.isEnabled()

def test_plots_time_series_selects_and_jumps_to_frames(app, lammps_dir):
    from matplotlib.backend_bases import MouseEvent

    from ewald import import_file
    from ewald.gui.plots import PlotsPanel

    pipe = import_file(lammps_dir / "thermo" / "dump.lammpstrj")
    panel = PlotsPanel()
    panel.resize(600, 400)
    panel.pipeline = pipe
    frames, jumps = [], []
    panel.framesSelected.connect(frames.append)
    panel.frameRequested.connect(jumps.append)
    panel.set_data(pipe.compute(0))
    assert panel.link.kind == "frames" and not panel.keep.isVisibleTo(panel)
    panel.select(15, 32)
    assert frames == [[2, 3]] and "2 frames selected" in panel.link_label.text()
    marks = [ln for ln in panel._overlays if hasattr(ln, "get_xdata") and ln.get_marker() == "o"]
    assert list(marks[0].get_xdata()) == [20, 30]
    panel.set_frame_selection([0, 4])  # from the timeline: marks only
    assert frames == [[2, 3]]
    # mouse: a click jumps, a drag selects
    panel.canvas.draw()
    ax = panel._ax

    def event(kind, x, y):
        px, py = ax.transData.transform((x, y))
        return MouseEvent(kind, panel.canvas, px, py, button=1)

    for kind in ("button_press_event", "button_release_event"):
        panel.canvas.callbacks.process(kind, event(kind, 21, ax.get_ylim()[0] + 1))
    assert jumps == [2]
    panel.canvas.callbacks.process("button_press_event", event("button_press_event", 5, ax.get_ylim()[0] + 1))
    panel.canvas.callbacks.process("motion_notify_event", event("motion_notify_event", 22, ax.get_ylim()[0] + 1))
    panel.canvas.callbacks.process("button_release_event", event("button_release_event", 22, ax.get_ylim()[0] + 1))
    assert frames[-1] == [1, 2]

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_main_window_links_plots_and_viewport(app, cu_fcc, lammps_dir):
    from ewald import import_file
    from ewald.gui.app import MainWindow

    w = MainWindow(Pipeline(StaticSource([cu_fcc, cu_fcc]), [mods.CoordinationAnalysis(3.0)]))
    assert w.plots.data is None  # a hidden tab is filled when it is opened
    w.workbench.show(w.plots)
    w.plots.table.setCurrentText("coordination-rdf")
    w.plots.select(2.4, 2.7)
    assert len(w.viewport.picks) == cu_fcc.count and w._ask_context()[2] == w.viewport.picks
    assert f"{cu_fcc.count} atoms picked" in w.pick_label.text()
    w.timeline._set(1)  # the plot range follows the frame
    assert len(w.viewport.picks) == cu_fcc.count
    w.viewport.set_tool("pick")
    w.viewport.add_pick(3)  # a click in the view replaces the plot range ...
    assert w.plots._range is None and w.plots.highlight == [3]  # ... and shows on the plot
    w.plots.table.setCurrentText("")
    w.plots.hist.setCurrentText("Coordination")
    w.plots.select(11, 13)
    w.plots._keep()
    assert w.pipeline.modifiers[-1].name == "ExpressionSelection" and w.viewport.picks == []
    assert len(w.plots.highlight) == cu_fcc.count  # the Selection property is drawn on the plot
    w.close()
    w = MainWindow(import_file(lammps_dir / "thermo" / "dump.lammpstrj"))
    w.workbench.show(w.plots)
    w.plots.select(15, 32)
    assert w.timeline.selection == [2, 3] and w.frame == 2
    w.plots.frameRequested.emit(4)
    assert w.frame == 4
    w.timeline.sel.click()
    assert w.plots.frame_selection == []
    w.close()

def test_plots_neb_profile_marks_image_and_jumps(app, vasp_dir):
    from matplotlib.backend_bases import MouseEvent

    from ewald import import_file
    from ewald.gui.plots import PlotsPanel

    pipe = import_file(vasp_dir / "neb")
    panel = PlotsPanel()
    panel.resize(600, 400)
    panel.pipeline = pipe
    panel.set_data(pipe.compute(1))
    assert panel.table.currentText() == "NEB" and panel.column.currentText() == "Energy"
    ax = panel.figure.axes[0]
    assert ax.get_xlabel().startswith("Reaction coordinate") and "Ea →" in ax.texts[0].get_text()
    spline, points = ax.lines[:2]
    assert len(spline.get_xdata()) == 200 and len(points.get_xdata()) == 4  # image 04 has no energy
    d = pipe.compute(2)
    panel.set_data(d)
    assert panel.figure.axes[0] is ax  # frame change moves the marker only
    assert list(panel._marker.get_xdata()) == [d.attributes["NebEnergyProfile.Reaction Coordinate"]]
    assert panel.link.kind == "frames"  # linked by the table's Frame column
    jumps = []
    panel.frameRequested.connect(jumps.append)
    panel.canvas.draw()
    ax = panel._ax
    x3 = d.tables["NEB"]["Reaction Coordinate"][3]
    px, py = ax.transData.transform((x3, 0.4))
    for kind in ("button_press_event", "button_release_event"):
        panel.canvas.callbacks.process(kind, MouseEvent(kind, panel.canvas, px, py, button=1))
    assert jumps == [3]
    panel.set_data(pipe.compute(4))
    assert not panel._marker.get_visible()

def _mouse(panel, kind, x, y, button=1, key=None, step=0, dblclick=False):
    """Send a matplotlib mouse event at data point (x, y) of the panel's plot."""
    from matplotlib.backend_bases import MouseEvent

    px, py = panel._ax.transData.transform((x, y))
    ev = MouseEvent(kind, panel.canvas, px, py, button=button, key=key, step=step, dblclick=dblclick)
    panel.canvas.callbacks.process(kind, ev)

def test_plots_update_per_frame_data_in_place(app):
    from ewald.gui.plots import PlotsPanel

    rng = np.random.default_rng(0)

    def frame(i, ints=False):
        from ewald import DataCollection
        from ewald.data import Cell

        d = DataCollection(rng.random((500, 3)) * 10, ["Cu"] * 500, Cell(np.eye(3) * 10))
        d.particles["E"] = rng.normal(-3 + 0.5 * i, 0.2 + 0.1 * i, 500)
        d.particles["N"] = rng.integers(10, 13, 500)
        r = np.linspace(0.05, 8, 100)
        d.tables["rdf"] = {"r": r, "g(r)": 1 + np.sin(3 * r + i) * np.exp(-r / (2 + i))}
        return d

    a, b = frame(0), frame(1)
    for choice in (("hist", "E"), ("hist", "N"), ("table", "rdf")):
        live, fresh = PlotsPanel(), PlotsPanel()
        for p in (live, fresh):
            p.resize(600, 400)
            p.set_data(a if p is live else b)
            getattr(p, choice[0]).setCurrentText(choice[1])
        axes = live._ax
        live.set_data(b)
        assert live._ax is axes, choice   # the same axes: updated, not rebuilt
        for p in (live, fresh):
            p.canvas.draw()
        np.testing.assert_allclose(live._ax.get_xlim(), fresh._ax.get_xlim())
        np.testing.assert_allclose(live._ax.get_ylim(), fresh._ax.get_ylim())
        if choice[0] == "hist":
            heights = [[r.get_height() for r in p._ax.patches] for p in (live, fresh)]
            np.testing.assert_allclose(*heights)
            np.testing.assert_allclose(live._edges, fresh._edges)
        else:
            np.testing.assert_allclose(live._ax.lines[0].get_ydata(), fresh._ax.lines[0].get_ydata())
    live.table.setCurrentText("")
    live.hist.setCurrentText("N")
    c = frame(2)
    c.particles["N"] = np.full(500, 7)   # other integer values: other bars, a full redraw
    axes = live._ax
    live.set_data(c)
    assert live._ax is not axes and [r.get_x() + 0.5 * r.get_width() for r in live._ax.patches] == [7]

def test_plots_zoom_pan_reset_and_hover(app, lammps_dir):
    from ewald import import_file
    from ewald.gui.plots import PlotsPanel

    pipe = import_file(lammps_dir / "thermo" / "dump.lammpstrj")
    panel = PlotsPanel()
    panel.resize(600, 400)
    panel.pipeline = pipe
    views = []
    panel.viewChanged.connect(lambda x, y: views.append((x, y)))
    panel.set_data(pipe.compute(0))
    panel.canvas.draw()
    ax = panel._ax
    x0, x1 = full = ax.get_xlim()
    y = sum(ax.get_ylim()) / 2
    _mouse(panel, "scroll_event", 20, y, button="up", step=1)           # wheel up: zoom in around x = 20
    lo, hi = ax.get_xlim()
    assert hi - lo == pytest.approx((x1 - x0) / 1.25) and lo < 20 < hi
    assert views[-1][0] == (lo, hi) and views[-1][1] is None
    panel.set_data(pipe.compute(2))                                     # the zoom stays while frames change
    assert panel._ax.get_xlim() == (lo, hi)
    panel._drawn = None
    panel.set_data(pipe.compute(3))                                     # also through a full redraw
    assert panel._ax.get_xlim() == (lo, hi)
    ax = panel._ax
    panel.canvas.draw()
    _mouse(panel, "button_press_event", 20, y, button=3)                # right drag pans
    _mouse(panel, "motion_notify_event", 25, y, button=3)
    _mouse(panel, "button_release_event", 25, y, button=3)
    assert ax.get_xlim() == pytest.approx((lo - 5, hi - 5), abs=0.1)  # whole pixels
    assert panel._range is None and panel.frame_selection == []         # a pan selects nothing
    _mouse(panel, "motion_notify_event", 21, y, button=None)            # hover: values and the frame
    assert panel.readout.text().endswith("frame 2: 273.4")
    _mouse(panel, "button_press_event", 21, y, dblclick=True)           # double-click: full range
    _mouse(panel, "button_release_event", 21, y)
    assert panel._ax.get_xlim() == pytest.approx(full) and views[-1] == (None, None)
    panel.set_view(ylim=(0, 1), emit=False)
    assert panel.view_limits() == (None, (0.0, 1.0))
    panel.table.setCurrentText("")                                      # another plot: full range again
    panel.hist.setCurrentText(next(k for k in pipe.compute(0).particles if k != "Position"))
    assert panel.view_limits() == (None, None)

def test_plots_click_on_two_cv_plot_goes_to_nearest_frame(app, cu_fcc):
    from ewald.gui.plots import PlotsPanel

    def cvs(frame, data):
        data.tables["colvar"] = {"Frame": np.arange(3), "d1": np.array([0.1, 0.5, 0.9]),
                                 "d2": np.array([0.2, 0.6, 0.8])}
        x, y = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 5))
        data.tables["fes"] = {"d1": x.ravel(), "d2": y.ravel(), "Free Energy": (x + y).ravel()}

    pipe = Pipeline(StaticSource([cu_fcc] * 3), [mods.PythonModifier(cvs)])
    panel = PlotsPanel()
    panel.resize(600, 400)
    panel.pipeline = pipe
    panel.set_data(pipe.compute(0))
    panel.table.setCurrentText("fes")
    assert panel.link.kind == "frames2d"
    panel.canvas.draw()
    jumps = []
    panel.frameRequested.connect(jumps.append)
    for x, y in ((0.51, 0.59), (0.3, 0.95)):   # near frame 1 (a few px, whatever the fonts make the axes); far from every frame
        _mouse(panel, "button_press_event", x, y)
        _mouse(panel, "button_release_event", x, y)
    assert jumps == [1]
    _mouse(panel, "motion_notify_event", 0.895, 0.8, button=None)
    assert "frame 2" in panel.readout.text()

def test_dos_and_band_plots_show_selected_atoms(app):
    from pathlib import Path

    from ewald import import_file
    from ewald.gui.plots import E_FERMI, PlotsPanel

    data = import_file(Path(__file__).parents[1] / "data" / "vasp" / "electronic" / "vasprun.xml").compute(0)
    es = data.attributes["Electronic Structure"]
    panel = PlotsPanel()
    panel.resize(600, 400)
    panel.set_data(data)
    assert panel.table.currentText() == "DOS" and panel.link is None
    ax = panel.figure.axes[0]
    assert ax.get_xlabel() == E_FERMI and [t.get_text() for t in ax.get_legend().get_texts()] == \
        ["Total", "Ga", "As"]
    assert "Select atoms" in panel.link_label.text() and not panel._overlays
    panel.set_highlight([1])                                    # As selected in the viewport
    assert panel.link_label.text() == "PDOS of 1 selected atom"
    up = next(a for a in panel._overlays if hasattr(a, "get_ydata"))
    np.testing.assert_allclose(up.get_ydata(), es.pdos_of([1])[0])
    panel.column.setCurrentText("As p (up)")                    # one orbital: the selection follows it
    assert panel.link_label.text() == "p PDOS of 1 selected atom"
    up = next(a for a in panel._overlays if hasattr(a, "get_ydata"))
    np.testing.assert_allclose(up.get_ydata(), es.pdos_of([1], "p")[0])
    panel.table.setCurrentText("Bands")
    ax = panel.figure.axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Γ", "X", "W|K", "Γ"]
    assert panel.link_label.text().startswith("Fat bands: weight of 1 selected atom")
    sizes = np.concatenate([a.get_sizes() for a in panel._overlays])
    assert sizes.max() <= 60 and len(sizes) > 100
    panel.set_highlight([])
    assert not panel._overlays and "Select atoms" in panel.link_label.text()
    # one energy window for DOS and bands: typed, dragged or zoomed with the wheel
    assert panel.e_max.isVisibleTo(panel)
    panel.e_max.setValue(2.0)
    assert panel._ax.get_ylim()[1] == 2.0 and panel.view_limits()[1][1] == 2.0
    panel.table.setCurrentText("DOS")
    assert panel._ax.get_xlim()[1] == 2.0 and panel.e_max.value() == 2.0
    panel.canvas.draw()
    _mouse(panel, "button_press_event", -1.0, 0.5)                      # left drag on the DOS: zoom to it
    _mouse(panel, "motion_notify_event", 1.0, 0.5)
    _mouse(panel, "button_release_event", 1.0, 0.5)
    assert panel._ax.get_xlim() == pytest.approx((-1.0, 1.0), abs=0.02) and panel.e_min.value() == pytest.approx(-1.0, abs=0.02)
    panel.table.setCurrentText("Bands")
    assert panel._ax.get_ylim() == pytest.approx((-1.0, 1.0), abs=0.02)
    panel.canvas.draw()
    _mouse(panel, "scroll_event", panel._ax.get_xlim()[0] + 0.01, 0.0, button="down", step=-1)  # zoom out E
    assert panel._ax.get_ylim() == pytest.approx((-1.25, 1.25), abs=0.03)
    _mouse(panel, "motion_notify_event", 0.01, 0.5, button=None)
    assert panel.readout.text().startswith("E − E_F = 0.4") or panel.readout.text().startswith("E − E_F = 0.5")
    panel.reset_view()
    assert panel.view_limits() == (None, None) and not panel.figure.axes[0].get_ylim()[1] > 6.0

def test_workbench_drag_plot_over_3d_view(app, pipe):
    """Drag the Plots tab onto the 3D view: it opens large there, the 3D view waits behind its
    tab (parked, no scene builds) and comes back where its slot is; splits, extra plot views,
    the keyboard actions and the saved layout."""
    import time

    from PySide6 import QtCore, QtGui, QtTest

    from ewald import settings
    from ewald.gui.app import MainWindow
    from ewald.gui.preferences import save_layout

    def settle():
        for _ in range(10):
            app.processEvents()
            time.sleep(0.01)

    s = settings.Settings()
    w = MainWindow(pipe, settings=s)
    w.resize(1400, 900)
    w.show()
    settle()
    wb, vp = w.workbench, w.viewport
    assert wb.titles("editor") == ["Structure"] and wb.titles("panel") == ["Python console", "View", "Data inspector", "Plots", "Log"]
    slot = wb.slot("viewport")
    assert vp.parent() is wb and vp.geometry() == QtCore.QRect(slot.mapTo(wb, QtCore.QPoint()), slot.size())

    bar = wb.tab_group(wb.group_of(w.plots)).bar          # a real mouse drag of the Plots tab
    start = bar.tabRect(3).center()
    QtTest.QTest.mousePress(bar, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, start)
    QtTest.QTest.mouseMove(bar, start + QtCore.QPoint(40, 0))
    assert wb._drag is not None and not vp.isVisible()    # a snapshot stands in for the GL widget
    over = bar.mapFromGlobal(slot.mapToGlobal(slot.rect().center()))
    QtTest.QTest.mouseMove(bar, over)
    assert wb._drag["target"][1] == "center" and wb.marks.rect_ is not None
    QtTest.QTest.mouseRelease(bar, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, over)
    settle()
    assert wb.titles("editor") == ["Structure", "Plots"] and wb.is_shown(w.plots) and w.plots.data is not None
    assert vp.parked and not vp.isVisible() and wb.can_close("plot:1")
    built = vp._build_time
    w.set_frame(1)
    settle()
    assert vp._parked_stale and vp.data is w.data           # the frame waits for the 3D view
    wb.show(vp)
    settle()
    assert not vp.parked and not vp._parked_stale and vp.isVisible() and vp._build_time != built

    g = wb.split(w.plots, "right")                         # side by side
    settle()
    assert wb.is_shown(vp) and wb.is_shown(w.plots) and wb.layout.area_of(g) == "editor"
    assert abs(vp.width() - w.plots.width()) < 0.3 * vp.width()
    edge = slot.mapToGlobal(QtCore.QPoint(slot.width() - 3, slot.height() // 2))
    wb.begin_drag("log")
    assert wb.target_at(edge)[1:] == ("right", None)
    QtTest.QTest.keyClick(w, QtCore.Qt.Key_Escape)        # Esc cancels
    assert wb._drag is None and vp.isVisible() and wb.titles("panel")[-1] == "Log"

    p2 = w.new_plot_view("plot:1")                          # a second plot next to the first
    assert wb.group_of(p2) is g and "plot:2" in w.extra_plots and wb.can_close(p2)
    menu = QtWidgets.QMenu()
    wb.fill_view_menu(menu, "plot:2")
    assert [a.text().split("\t")[0] for a in menu.actions() if a.text()] == [
        "Split right", "Split down", "Move to panel", "Maximize group", "New plot tab", "Close"]
    acts = {a.text(): a for a in wb.actions()}
    assert acts["Move tab down"].shortcut() == QtGui.QKeySequence("Ctrl+Alt+Down")
    wb.active = g
    acts["Maximize group"].trigger()
    settle()
    assert wb.is_shown(p2) and not wb.is_shown(vp) and vp.parked
    assert not wb.panel_host.isVisible()                   # the panel makes room too
    acts["Maximize group"].trigger()
    assert wb.panel_host.isVisible()
    acts["Move tab down"].trigger()                        # from the editor area into the panel
    settle()
    assert wb.layout.area_of(wb.group_of(p2)) == "panel" and not vp.parked

    save_layout(w, s)
    w.close()
    w2 = MainWindow(pipe, settings=s)                       # the layout comes back, plot:2 included
    assert wb.layout.to_json() == w2.workbench.layout.to_json() and "plot:2" in w2.extra_plots
    w2.workbench.close_view("plot:2")
    assert "plot:2" not in w2.extra_plots and "plot:2" not in w2.workbench.specs
    w2.workbench.reset()
    assert w2.workbench.titles("editor") == ["Structure"]
    assert w2.workbench.titles("panel") == ["Python console", "View", "Data inspector", "Plots", "Log"]
    w2.close()

def test_plot_export_is_a_print_figure_in_any_theme(app, vasp_dir, tmp_path):
    from PIL import Image

    from ewald import import_file, plotstyle
    from ewald.gui import theme
    from ewald.gui.plots import PlotsPanel

    pipe = import_file(vasp_dir / "neb")
    theme.use("graphite")
    try:
        panel = PlotsPanel()
        panel.resize(600, 400)
        panel.pipeline = pipe
        panel.set_data(pipe.compute(1))
        screen = panel.figure
        panel.export(tmp_path / "neb.png", "2-column", quality="Draft")
        panel.export(tmp_path / "neb.svg")
        assert panel.figure is screen and theme.TOKENS["bg"] == theme.PALETTES["graphite"]["bg"]
        assert panel.figure.axes[0].get_facecolor()[:3] != (1.0, 1.0, 1.0)   # the canvas keeps the theme
    finally:
        theme.use(theme.DEFAULT)
    img = Image.open(tmp_path / "neb.png").convert("RGB")
    assert img.getpixel((2, 2)) == (255, 255, 255)
    assert abs(img.width / plotstyle.DPI["draft"] - 7.2) < 0.5     # 2-column wide (tight box)
    svg = (tmp_path / "neb.svg").read_text()
    assert "Reaction coordinate" in svg and "#ffffff" in svg.lower()

def test_theme_switch_restyles_console_plots_and_code(app, vasp_dir):
    from PySide6 import QtGui

    from ewald import import_file, settings
    from ewald.gui import prefs_apply, theme
    from ewald.gui.app import MainWindow
    from ewald.gui.code_editor import PythonHighlighter
    from ewald.gui.console import pygments_style

    assert theme.DEFAULT == "graphite" and settings.Settings()["general.ui_theme"] == "graphite"
    s = settings.Settings()
    s["general.ui_theme"] = "paper"
    w = MainWindow(settings=s)
    pipe = import_file(vasp_dir / "neb")
    w.plots.pipeline = pipe
    w.plots.set_data(pipe.compute(1))
    doc = QtGui.QTextDocument()
    hl = PythonHighlighter(doc)
    doc.setPlainText("import numpy")
    try:
        for name in theme.PALETTES:
            s["general.ui_theme"] = name
            prefs_apply.apply_settings(w, s)
            t = theme.PALETTES[name]
            con = w.console.widget()
            if hasattr(con, "_highlighter"):
                assert t["bg"] in con.style_sheet and t["accent"] in con.style_sheet   # background, selection
                style = con._highlighter._style
                assert style.background_color == t["bg"] and t["data"] in str(style.styles.values())
            from matplotlib.colors import to_hex

            assert to_hex(w.plots.figure.get_facecolor()).upper() == t["bg"]
            hl.rehighlight()
            formats = doc.firstBlock().layout().formats()
            assert formats[0].format.foreground().color().name().upper() == t["accent"]   # "import" in the accent
            icon = w.activity_buttons["Notebook"].icon()
            assert not icon.isNull()
            assert w.style.background == t["viewport"]               # the 3D view follows the theme
            assert w.style.view_settings().get("background") is None   # ... without writing it into the view
    finally:
        theme.use(theme.DEFAULT)
        w.close()
    assert pygments_style(theme.PALETTES["paper"]).background_color == theme.PALETTES["paper"]["bg"]

PHONON_DATA = os.path.join(os.path.dirname(__file__), "..", "data", "phonon")

def test_phonon_band_plot_click_picks_mode(app):
    from matplotlib.backend_bases import MouseEvent

    from ewald import import_file
    from ewald.gui.plots import PlotsPanel

    pipe = import_file(os.path.join(PHONON_DATA, "band.yaml"), frames=4)
    pipe.modifiers.append(mods.PhononMode(qpoint=4, band=5))
    panel = PlotsPanel()
    panel.resize(600, 400)
    panel.set_data(pipe.compute(0))
    ax = panel.figure.axes[0]
    assert panel.table.currentText() == "Phonon Bands" and ax.get_ylabel() == "Frequency (THz)"
    assert [t.get_text() for t in ax.get_xticklabels()] == ["$\\Gamma$", "X", "M", "$\\Gamma$", "R"]
    modes = pipe.source_frame(0).attributes["Phonon Modes"]
    assert list(panel._marker.get_ydata()) == [modes.frequencies[4, 5]]
    panel.set_data(pipe.compute(1))
    assert panel.figure.axes[0] is ax  # next frame of the animation: no redraw
    picked = []
    panel.phononModePicked.connect(lambda q, b: picked.append((q, b)))
    panel.canvas.draw()
    x, y = ax.transData.transform((modes.distances[12], modes.frequencies[12, 9]))
    panel._clicked(MouseEvent("button_press_event", panel.canvas, x, y, button=1))
    assert picked == [(12, 9)]

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_main_window_plays_phonon_mode(app):
    from ewald.gui.app import MainWindow

    w = MainWindow()
    pipe = w.open_file(os.path.join(PHONON_DATA, "OUTCAR.phonon"))
    assert [type(m).__name__ for m in pipe.modifiers] == ["PhononMode"]  # added on open
    assert w.data.attributes["PhononMode.Band"] == 3 and "Phonon Displacement" in w.data.vectors
    w.play_phonon_mode(0, 9)
    assert pipe.modifiers[0].band == 9 and w.data.attributes["PhononMode.Band"] == 9
    assert w.timeline.play.isChecked()
    w.timeline.play.setChecked(False)
    menu = {a.text(): a for a in w.viewport_menu().actions()}
    assert "Phonon band structure" in menu and "Play" in menu
    w.close()

def test_plot_style_file_is_the_source_of_the_preferences_form(app, monkeypatch):
    """Preferences › Plots › Style file: the form reads user.mplstyle when it opens (and again
    when the file changed while it was open), Apply writes back only what changed, a bad value
    keeps the dialog open, and Open as text creates the file from the template first."""
    import os

    from ewald import plotstyle, settings
    from ewald.gui.preferences import PreferencesDialog

    path = plotstyle.user_style_path()
    path.parent.mkdir(parents=True)
    path.write_text("# my style\nfont.size: 9\naxes.grid: True\n", encoding="utf-8")
    dlg = PreferencesDialog(settings.Settings(), page="Plots")
    assert dlg._style_form()["Font size"] == 9.0 and dlg._style_form()["Line width"] is None
    dlg.style_widgets["Line width"].setValue(2.0)
    assert dlg.apply()
    assert plotstyle.read_style()[0] == {"font.size": "9", "axes.grid": "True", "lines.linewidth": "2"}
    dlg.style_preset.setCurrentIndex(dlg.style_preset.findData("boston"))   # the rows preview the preset
    assert dlg._style_form()["Font size"] == 14.0
    dlg.style_widgets["Line width"].setValue(1.5)                         # ... and a row set on top of it
    assert dlg.apply() and plotstyle.preset_of() == "boston"
    rc = plotstyle.read_style()[0]
    assert rc["font.size"] == "14" and rc["lines.linewidth"] == "1.5" and rc["axes.grid"] == "True"
    plotstyle.write_style({"font.size": "12"})                 # edited in a text editor meanwhile
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    dlg.event(QtCore.QEvent(QtCore.QEvent.WindowActivate))
    assert dlg._style_form()["Font size"] == 12.0
    cycle = plotstyle.read_style()[0]["axes.prop_cycle"]          # the Boston preset's
    dlg.style_widgets["Color cycle"].setText("nocolor")
    assert not dlg.apply() and "Color cycle" in dlg.style_problems.text()
    assert plotstyle.read_style()[0]["axes.prop_cycle"] == cycle
    dlg.style_widgets["Color cycle"].setText("")
    dlg.restore_page()                                          # Reset page: the preset and the rows go
    assert dlg.apply() and plotstyle.preset_of() == "seoul"
    assert plotstyle.read_style()[0] == plotstyle.preset_rc("seoul")   # Boston's grid went with it
    dlg.style_widgets["Font size"].setValue(16)                  # Save as preset: listed from then on
    assert dlg.save_style_preset("Talk 16") and plotstyle.preset_of() == "talk 16"
    assert dlg.style_preset.currentData() == "talk 16" and dlg.style_preset.findData("seoul") >= 0
    assert plotstyle.preset_rc("Talk 16")["font.size"] == "16"
    assert not dlg.save_style_preset("Seoul") and "built-in" in dlg.style_problems.text()
    opened = []
    monkeypatch.setattr("ewald.gui.file_dialogs.open_in_editor", lambda p: opened.append(p) or True)
    path.unlink()
    assert dlg.open_style_file() and opened == [path] and plotstyle.read_style() == (plotstyle.preset_rc("seoul"), [])
    assert "# EWALD plot style" in path.read_text(encoding="utf-8")
    dlg.close()

def test_plots_panel_shares_the_style_file(app, tmp_path):
    """The Plots panel draws with the style file too: on screen without the theme's colors and
    the canvas font size, in saved files with all of it; notebooks and the console get it too."""
    from PIL import Image

    from ewald import DataCollection, plotstyle, settings
    from ewald.gui import console, plots, prefs_apply

    host = QtWidgets.QWidget()
    host.console, host.settings = None, settings.Settings()
    panel = plots.PlotsPanel(host)
    d = DataCollection(np.zeros((1, 3)), np.array(["C"]))
    d.tables["rdf"] = {"r": np.linspace(0, 5, 20), "g(r)": np.linspace(0, 2, 20)}
    panel.set_data(d)
    path = plotstyle.user_style_path()
    path.parent.mkdir(parents=True)
    path.write_text("lines.linewidth: 3\naxes.facecolor: FFEEDD\nfont.size: 6\n", encoding="utf-8")
    try:
        assert prefs_apply.apply_plot_style(host) == []
        assert plots.USER_RC["lines.linewidth"] == "3" and console.PLOT_STYLE[2] == plots.USER_RC
        ax = panel.figure.axes[0]
        assert ax.lines[0].get_linewidth() == 3 and ax.get_facecolor()[:3] != (1.0, 0xEE / 255, 0xDD / 255)
        assert ax.xaxis.label.get_fontsize() == plots.SCREEN_FONT
        panel.export(tmp_path / "rdf.png", quality="Draft")
        img = Image.open(tmp_path / "rdf.png").convert("RGB")
        assert (255, 238, 221) in {img.getpixel((x, img.height // 2)) for x in range(img.width)}
        plotstyle.write_style({"lines.linewidth": None, "axes.facecolor": None, "font.size": None})
        prefs_apply.apply_plot_style(host)
        assert plots.USER_RC == {} and panel.figure.axes[0].lines[0].get_linewidth() == 1.25
    finally:
        plots.USER_RC.clear()
        console.PLOT_STYLE[:] = ["publication", None, None]
        host.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_clicking_the_color_bars_folds_them_and_writes_the_view(app, pipe):
    """A click on the viewport's color bar cards folds them to chips (and back), never picks an atom
    behind them, and writes colorbar_collapsed into pipe.view; code sets it the other way round."""
    from ewald.gui.app import MainWindow

    w = MainWindow(pipe)
    w.panel.add_modifier(mods.ColorCoding("Position.Z", cmap="plasma"))
    w.recompute()
    app.processEvents()
    vp = w.viewport
    box = vp._colorbar_box
    assert box is not None and box[2] <= 0 < box[3]                 # pinned to the top right corner
    width = vp.plotter.interactor.width()
    x, y = width + (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    assert vp.on_colorbar(x, y) and not vp.on_colorbar(width / 2, (box[1] + box[3]) / 2 + 400)
    vp.set_tool("pick")
    vp.on_colorbar(x, y) and vp.toggle_colorbars()                 # what a click on the cards does
    app.processEvents()
    assert w.pipeline.view.colorbar_collapsed is True and not vp.picks
    folded = vp._colorbar_box
    assert folded[3] - folded[1] < 3 * vp.COLORBAR_FONT + 6 < box[3] - box[1]   # a one-line chip
    w.pipeline.view.update(colorbar_collapsed=False)                 # a view cell unfolds them
    w.recompute()
    app.processEvents()
    assert w.style.colorbar_collapsed is False
    assert vp._colorbar_box[3] - vp._colorbar_box[1] == pytest.approx(box[3] - box[1], abs=2)
    w.close()

def test_timeline_shows_timestep_and_time_not_the_3d_view(app, pipe):
    """The frame's timestep and time sit beside its number in the timeline (D63), not as text in the
    3D view; a single frame or a frame without them shows nothing, and the preference hides it."""
    from ewald.gui.timeline import Timeline

    t = Timeline()
    t.set_num_frames(10)
    t.set_info({"Timestep": np.int64(500), "Time": 0.5})
    assert t.info.isVisibleTo(t) and "500" in t.info.text() and "0.5" in t.info.text()
    t.set_info({})
    assert not t.info.isVisibleTo(t)
    t.show_info = False
    t.set_info({"Timestep": 500})
    assert not t.info.isVisibleTo(t)
    t.show_info = True
    t.set_num_frames(1)
    t.set_info({"Timestep": 500})
    assert not t.info.isVisibleTo(t)
    _dispose(t)
