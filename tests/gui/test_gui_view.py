"""GUI tests: the View tab / Display side bar cards, parameter forms and the data inspector. Shared fixtures are in ``tests/gui/conftest.py``."""
import os

import pytest

pytest.importorskip("PySide6")
# the main-window test needs a real X server (OpenGL widgets); everything else runs offscreen
os.environ.setdefault("QT_QPA_PLATFORM", "xcb" if os.environ.get("DISPLAY") else "offscreen")
from gui_helpers import _dispose  # noqa: E402
from PySide6 import QtCore, QtWidgets  # noqa: E402

from ewald import Pipeline, StaticSource  # noqa: E402
from ewald import modifiers as mods  # noqa: E402


def test_view_tab_polyhedra_card_adds_and_shows_the_step(app, srtio3_pipe):
    """The owner missed polyhedra in the View tab: without a step its Polyhedra card offers the center
    types and Add polyhedra (a notebook step); with one, Edit step asks for that step's cell."""
    from ewald.gui.pipeline_panel import DisplayPanel

    panel = DisplayPanel()
    panel.set_pipeline(srtio3_pipe)
    panel.set_data(srtio3_pipe.compute(0))
    card = panel.sections["Polyhedra"]
    centers = card.findChild(QtWidgets.QLineEdit)
    assert centers.text() == "Ti"                       # the smallest non-anion type
    asked = []
    panel.modifierRequested.connect(asked.append)
    [b for b in card.findChildren(QtWidgets.QPushButton) if b.text() == "Add polyhedra"][0].click()
    assert isinstance(asked[0], mods.CoordinationPolyhedra) and asked[0].center_types == ["Ti"]
    srtio3_pipe.modifiers.append(asked[0])
    panel.set_data(srtio3_pipe.compute(0), refresh=True)
    card = panel.sections["Polyhedra"]
    assert any(lab.text() == "Ti" for lab in card.findChildren(QtWidgets.QLabel))
    assert any(lab.text() == "8 polyhedra" for lab in card.findChildren(QtWidgets.QLabel))
    steps = []
    panel.stepRequested.connect(steps.append)
    [b for b in card.findChildren(QtWidgets.QPushButton) if b.text() == "Edit step"][0].click()
    assert steps == [asked[0]]
    [c for c in card.findChildren(QtWidgets.QCheckBox) if c.text() == "Outline edges"][0].setChecked(False)
    assert panel.style.view_settings(["Sr", "Ti", "O"])["surfaces"] == {"coordination-polyhedra": {"edges": False}}
    _dispose(panel)

def test_view_tab_bond_rules_removed_one_by_one_and_step_bonds(app, srtio3_pipe):
    """The owner removed SrTiO3's rules one by one: the last one brought the automatic table back (an
    empty table means automatic), so removing it turns bonds off. Bonds a Create bonds step made are
    drawn instead of the rules: the table is disabled and Edit step points at that step."""
    from ewald.gui.pipeline_panel import DisplayPanel

    step = srtio3_pipe.modifiers.pop(0)        # CreateBonds: first without it
    panel = DisplayPanel()
    panel.set_pipeline(srtio3_pipe)
    panel.set_data(srtio3_pipe.compute(0))

    def card():
        c = panel.sections["Bonds"]
        return c, c.findChild(QtWidgets.QTableWidget)

    c, table = card()
    n = table.rowCount()
    assert n >= 2 and table.isEnabled()
    for k in range(n):
        c, table = card()
        table.setCurrentCell(0, 0)
        [b for b in c.findChildren(QtWidgets.QPushButton) if b.text() == "Remove"][0].click()
    c, table = card()
    assert table.rowCount() == 0 and panel.style.bond_pairs == [] and not panel.style.bonds_enabled
    assert panel.style.view_settings(["Sr", "Ti", "O"])["bonds"] is False
    [b for b in c.findChildren(QtWidgets.QPushButton) if b.text() == "Add rule"][0].click()
    assert panel.style.bonds_enabled and panel.style.bond_pairs == [["*", "*", 0.0, 2.5]]
    srtio3_pipe.modifiers.insert(0, step)
    panel.set_data(srtio3_pipe.compute(0), refresh=True)
    c, table = card()
    assert not table.isEnabled()
    asked = []
    panel.stepRequested.connect(asked.append)
    [b for b in c.findChildren(QtWidgets.QPushButton) if b.text() == "Edit step"][0].click()
    assert asked == [step]
    _dispose(panel)

def test_view_tab_opens_no_window_and_keeps_its_cards_over_neb_frames(app, vasp_dir):
    """A NEB band with trajectory lines played on Windows flashed a window at every frame: the View tab
    was rebuilt (the OverlayFrames copies change the atom count) and a checked group showed its rows
    before they had a parent. Neither happens now."""
    from ewald import import_file
    from ewald.gui.pipeline_panel import DisplayPanel

    pipe = import_file(vasp_dir / "neb")
    pipe.add(mods.GenerateTrajectoryLines())
    shown = []

    class Spy(QtCore.QObject):
        def eventFilter(self, obj, ev):
            if ev.type() == QtCore.QEvent.Show and isinstance(obj, QtWidgets.QWidget) and obj.isWindow():
                shown.append(obj.objectName())
            return False

    panel = DisplayPanel()
    panel.style.trajectory_color_by = "Time"
    panel.set_pipeline(pipe)
    spy = Spy()
    app.installEventFilter(spy)
    try:
        panel.set_data(pipe.compute(0))
        page = panel.scroll.widget()
        for k in (1, 2, 3, 4):
            panel.set_data(pipe.compute(k))
        assert panel.scroll.widget() is page                 # frames of one band keep the cards
        panel.refresh()                                      # a rebuild with checked groups
        app.processEvents()
    finally:
        app.removeEventFilter(spy)
    assert shown == [], shown
    _dispose(panel)

def test_view_tab_trajectory_color_map(app, pipe):
    """The Elements card colors trajectory lines with a color map over a Time window or a trail; the values
    go into the style (and so the view cell) and the viewport draws them with a color bar."""
    from ewald.gui.pipeline_panel import DisplayPanel
    from ewald.render import build_scene

    pipe.modifiers.append(mods.GenerateTrajectoryLines(only_selected=False))
    panel = DisplayPanel()
    panel.set_pipeline(pipe)
    data = pipe.compute(1)
    panel.set_data(data)
    tw = panel.trajectory_widgets
    assert not tw["group"].isChecked() and tw["color_by"].findText("Path Length") >= 0
    tw["group"].setChecked(True)
    tw["colormap"].setCurrentText("magma")
    tw["window"][0].setText("0")
    tw["window"][0].editingFinished.emit()
    tw["trail"].setText("all")
    tw["trail"].editingFinished.emit()
    st = panel.style
    assert (st.trajectory_color_by, st.trajectory_colormap, st.trajectory_time_range, st.trajectory_trail) == \
        ("Time", "magma", [0.0, None], True)
    settings = st.view_settings(["Cu"])
    assert settings["trajectory_color_by"] == "Time" and settings["trajectory_trail"] is True
    import pyvista as pv

    p = pv.Plotter(off_screen=True, window_size=(100, 80))
    scene = build_scene(p, data, **st.scene_kwargs())
    assert scene.legends[0]["cmap"] == "magma" and scene["trajectories"].primitive.point_rgb is not None
    p.close()
    tw["group"].setChecked(False)
    assert st.trajectory_color_by is None and "trajectory_color_by" not in st.scene_kwargs()
    tw["draw"].setCurrentText("Tube")
    tw["radius"].setValue(0.12)
    assert st.trajectory_style == "tube" and st.trajectory_radius == 0.12
    assert st.view_settings(["Cu"])["trajectory_style"] == "tube"
    tw["radius"].setValue(0)
    assert st.trajectory_radius is None
    _dispose(panel)

def test_bonds_card_rule_pbc_column(app):
    """The Bonds card shows the bond rules with a PBC choice per rule (on, off, + atoms); a change
    writes the rule's fifth item, rules left at 'on' stay four items."""
    from ase.spacegroup import crystal

    from ewald import DataCollection
    from ewald.gui.pipeline_panel import DisplayPanel

    atoms = crystal(["Sr", "Ti", "O"], basis=[(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)], spacegroup=221,
                    cellpar=[3.905] * 3 + [90] * 3)
    pipe = Pipeline(StaticSource(DataCollection.from_ase(atoms)))
    panel = DisplayPanel()
    panel.set_pipeline(pipe)
    panel.style.bond_pairs = [["Sr", "O", 0.0, 2.9], ["Ti", "O", 0.0, 2.2, "complete"]]
    panel.set_data(pipe.compute(0))
    table = panel.sections["Bonds"].findChild(QtWidgets.QTableWidget)
    assert table.columnCount() == 5 and table.horizontalHeaderItem(4).text() == "PBC"
    assert table.cellWidget(0, 4).currentText() == "on" and table.cellWidget(1, 4).currentText() == "+ atoms"
    table.cellWidget(0, 4).setCurrentIndex(1)
    assert panel.style.bond_pairs[0] == ["Sr", "O", 0.0, 2.9, False]
    assert panel.style.bond_pairs[1] == ["Ti", "O", 0.0, 2.2, "complete"]
    _dispose(panel)

def test_view_tab_columns_fold_and_aligned_labels(app, pipe):
    """The View tab lays its cards out in equal-width columns, every form label has one width (fields
    line up across cards), and a folded card stays folded across rebuilds."""
    from ewald.gui.pipeline_panel import DisplayPanel

    panel = DisplayPanel()
    panel.set_pipeline(pipe)
    panel.set_data(pipe.compute(0))
    page = panel.scroll.widget()
    lay = page.layout()
    width = 3 * lay._column + 2 * lay._gap + 20 + 40
    page.resize(width, page.height())
    lay.setGeometry(QtCore.QRect(0, 0, width, lay.heightForWidth(width)))
    cards = list(panel.sections.values())
    assert lay.columns(width) == 3 and len({c.x() for c in cards}) == 3 and len({c.width() for c in cards}) == 1
    labels = [lab for lab, _ in panel._marks if isinstance(lab, QtWidgets.QLabel) and lab.objectName() == "viewLabel"
              and not lab.text().startswith("Rules (")]
    assert len({lab.width() if lab.isVisible() else lab.maximumWidth() for lab in labels}) == 1
    panel.set_folded("Bonds", True)
    assert not panel.sections["Bonds"].content.isVisibleTo(panel.sections["Bonds"])
    panel.refresh()
    assert panel.sections["Bonds"].folded and not panel.sections["Bonds"].content.isVisibleTo(panel.sections["Bonds"])
    panel.set_folded("Bonds", False)
    assert panel.sections["Bonds"].content.isVisibleTo(panel.sections["Bonds"])
    _dispose(panel)

def test_inspector_source_tab(app, pipe):
    from ewald.gui.inspector import DataInspector

    ins = DataInspector()
    ins.set_pipeline(pipe)
    ins.set_data(pipe.compute(0))
    text = ins.source.toPlainText()
    assert "Source     StaticSource" in text and "Frames     2" in text and "Position" in text
    _dispose(ins)

def test_bonds_visual_element_and_pairs(app, cu_fcc):
    from ewald.gui.style import ViewStyle
    from ewald.render import bond_list

    style = ViewStyle()
    style.apply_preset("Ball & stick")
    style.ensure_bond_pairs(cu_fcc.types)
    assert style.bonds_enabled and style.bond_pairs[0][:2] == ["Cu", "Cu"]
    i, j, d = bond_list(cu_fcc, pairs=style.bond_pairs)
    assert len(i) == 12 * cu_fcc.count  # both directions, 12 neighbours in fcc
    none = bond_list(cu_fcc, pairs=[("Cu", "Zr", 0.0, 3.0)])
    assert len(none[0]) == 0

def test_style_presets_default_ase_and_bond_table():
    from ewald.gui.style import DEFAULT_PRESET, ViewStyle

    style = ViewStyle()
    assert style.preset == DEFAULT_PRESET == "Ball & stick" and style.bonds_enabled
    style.type_colors = {"Cu": (1.0, 0.0, 0.0)}
    style.apply_preset("Simple (ASE)", ["Cu"])
    assert style.atom_style == "flat" and style.background == "white" and style.theme == "ASE"
    assert style.type_colors["Cu"] != (1.0, 0.0, 0.0)  # Jmol colors from the theme
    style.apply_preset("Space-filling")  # leaving the ASE look restores what was there
    assert style.background == "#14161A" and style.type_colors == {"Cu": (1.0, 0.0, 0.0)} and style.theme == ""

    style.ensure_bond_pairs(["Sr", "Ti", "O", "O"])  # compound: no metal-metal rows
    assert {tuple(sorted(r[:2])) for r in style.bond_pairs} == {("O", "O"), ("O", "Sr"), ("O", "Ti")}
    metal = ViewStyle()
    metal.ensure_bond_pairs(["Cu", "Zr"])  # a pure metal keeps its bonds
    assert len(metal.bond_pairs) == 3

def test_vesta_elements_ini(tmp_path):
    from ewald.gui.pipeline_panel import read_vesta_elements

    p = tmp_path / "elements.ini"
    p.write_text("  29         Cu  1.28  1.40  0.77  0.13333  0.48235  0.80000\n")
    colors, radii = read_vesta_elements(p)
    assert radii["Cu"] == 1.28 and abs(colors["Cu"][1] - 0.48235) < 1e-9

def test_parameter_form_roundtrip(app):
    from ewald.gui.params import ParameterForm

    mod = mods.Slice(normal=(0, 0, 1), distance=1.0)
    form = ParameterForm(mod)
    form.editors["distance"][0].setValue(2.5)
    form.editors["normal"][0].setText("(1, 0, 0)")
    form.editors["inverse"][0].setChecked(True)
    form.apply()
    assert mod.distance == 2.5 and mod.normal == (1, 0, 0) and mod.inverse is True

def test_parameter_form_color_fields_take_any_color_form(app):
    from ewald.gui.params import ColorEdit, ParameterForm

    mod = mods.AssignColor(color=(0.3, 0.3, 1.0))
    form = ParameterForm(mod)
    edit = form.editors["color"][0]
    assert isinstance(edit, ColorEdit) and edit.line.text() == "(0.3, 0.3, 1.0)"
    for text, value in (("rgb(255, 128, 0)", "rgb(255, 128, 0)"), ("tab:blue", "tab:blue"),
                        ("(255, 128, 0)", (255, 128, 0)), ("#f80", "#f80")):
        edit.line.setText(text)
        form.apply()
        assert mod.color == value
    edit.line.setText("notacolor")                    # marked, and the step keeps its color
    assert edit.line.property("invalid") is True
    form.apply()
    assert mod.color == "#f80"
    assert not isinstance(ParameterForm(mods.VectorVis()).editors["color_mapping_property"][0], ColorEdit)

def test_inspector_filter(app, cu_fcc):
    from ewald.gui.inspector import DataInspector

    insp = DataInspector()
    insp.set_data(cu_fcc)
    insp.filter.setText("Position.Z < 1")
    insp._apply_filter()
    assert insp.model.rowCount() == int((cu_fcc.positions[:, 2] < 1).sum())

def test_inspector_filter_error_shows_the_corrected_expression(app, cu_fcc):
    """The message quotes expressions with '<' and '>': as rich text they lost what lay between."""
    from PySide6 import QtGui

    from ewald.gui.inspector import DataInspector

    insp = DataInspector()
    insp.set_data(cu_fcc)
    insp.filter.setText("Position.Z < 1 | Position.X > 2")
    insp._apply_filter()
    shown = QtGui.QTextDocument()
    shown.setHtml(insp.filter_status.text())
    assert "(Position.Z < 1) | (Position.X > 2)" in shown.toPlainText()

def test_element_defaults_fill_only_unset_types(app, cu_fcc):
    from ewald import settings
    from ewald.gui.preferences import apply_element_defaults
    from ewald.gui.style import ViewStyle

    style = ViewStyle()
    s = settings.Settings()
    apply_element_defaults(style, cu_fcc, s)
    assert style.type_colors == {}                            # defaults: nothing redundant
    s["elements.overrides"] = {"Cu": {"color": "#c8794a"}}
    apply_element_defaults(style, cu_fcc, s)
    assert style.type_colors["Cu"] == "#c8794a"
    s["elements.overrides"] = {}
    s["elements.color_scheme"] = "CPK"
    apply_element_defaults(style, cu_fcc, s)            # previous fill replaced
    assert style.type_colors["Cu"] != "#c8794a"
    style.type_colors["Cu"] = "#000000"                       # session edit wins
    apply_element_defaults(style, cu_fcc, s)
    assert style.type_colors["Cu"] == "#000000"

def test_ionic_radius_preset_fills_type_radii(app):
    from ase.spacegroup import crystal

    from ewald import settings
    from ewald.data import DataCollection
    from ewald.gui.preferences import apply_element_defaults
    from ewald.gui.style import ViewStyle

    sto = DataCollection.from_ase(crystal(["Sr", "Ti", "O"], [(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)],
                                          spacegroup=221, cellpar=[3.905] * 3 + [90] * 3))
    style, s = ViewStyle(), settings.Settings()
    style.radius_preset = "vdW"
    assert apply_element_defaults(style, sto, s) is None and style.type_radii == {}   # preset goes via kwargs
    assert style.scene_kwargs()["radius_preset"] == "vdW"
    style.radius_preset = "ionic"
    table = apply_element_defaults(style, sto, s)
    assert style.type_radii["Ti"] == pytest.approx(0.8 * 0.605) and table.coordination["Sr"] == 12
    style.oxidation_states = {"Ti": 3}
    apply_element_defaults(style, sto, s)                     # refilled for the new oxidation state
    assert style.type_radii["Ti"] == pytest.approx(0.8 * 0.67)
    assert style.scene_kwargs()["oxidation_states"] == {"Ti": 3}

def test_bond_tool_and_menu(app, srtio3_pipe):
    from ewald.gui.app import MainWindow
    from ewald.gui.pipeline_panel import MODIFIER_MENU

    assert "Coordination polyhedra" in MODIFIER_MENU["Bonds & polyhedra"]
    w = MainWindow(srtio3_pipe)
    w.recompute()
    n = w.data.bonds.count
    w.toggle_bond(1, 2)                                  # Ti-O bond exists: delete it
    assert isinstance(srtio3_pipe.modifiers[-1], mods.EditBonds) and w.data.bonds.count == n - 1
    w.toggle_bond(1, 2)                                  # and add it back
    assert w.data.bonds.count == n and len(srtio3_pipe.modifiers) == 3
    assert "coordination-polyhedra" not in w.data.surfaces
    srtio3_pipe.modifiers.append(mods.CoordinationPolyhedra(["Ti"]))
    w.recompute()
    assert any(name.startswith("surface:") for name in w.viewport.plotter.actors)
    w.close()

def test_display_panel_colors_card(app, pipe):
    """The View tab's Colors card: the rule drawn (one row per category) and color_by / map / range."""
    from ewald.gui.pipeline_panel import DisplayPanel
    from ewald.gui.style import ViewStyle

    pipe.add(mods.CommonNeighborAnalysis())
    style = ViewStyle()
    panel = DisplayPanel(style)
    panel.set_pipeline(pipe)
    panel.set_data(pipe.compute(0), refresh=True)
    w = panel.color_widgets
    assert "Structure Type" in w["rule"].text() and "CommonNeighborAnalysis" in w["rule"].text()
    rows = [w["legend"].item(i, 1).text() for i in range(w["legend"].rowCount())]
    assert rows == ["FCC"] and w["legend"].item(0, 2).text() == f"{pipe.compute(0).count:,}"
    assert not w["colormap"].isEnabled()
    seen = []
    panel.styleChanged.connect(lambda: seen.append(1))
    w["color_by"].setCurrentText("Particle type")
    assert style.color_by == "type" and seen and "Particle type colors" in w["rule"].text()
    w["color_by"].setCurrentText("Position.Z")
    assert style.color_by == "Position.Z" and w["colormap"].isEnabled()
    w["colormap"].setCurrentText("magma")
    w["range"][1].setText("4")
    w["range"][1].editingFinished.emit()
    assert style.scene_kwargs()["color_range"] == [None, 4.0] and "magma from" in w["rule"].text()
    w["color_by"].setCurrentText("Steps")
    assert style.color_by is None and "color_by" not in style.scene_kwargs()
    _dispose(panel)

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_open_turns_bonds_off_above_limit(app):
    from ewald import examples, settings
    from ewald.gui.app import MainWindow

    s = settings.Settings()
    s["bonds.auto_limit"] = 50
    w = MainWindow(settings=s)
    assert w.style.preset == "Ball & stick" and w.style.bonds_enabled
    w.open_file(str(examples.path("Pt_nanoparticle.xyz")))  # more than 50 atoms
    assert w.data.count > 50 and not w.style.bonds_enabled
    w.open_file(str(examples.path("POSCAR.SrTiO3")))  # small again: bonds come back, with a fresh table
    assert w.data.count <= 50 and w.style.bonds_enabled
    assert {tuple(sorted(r[:2])) for r in w.style.bond_pairs} == {("O", "O"), ("O", "Sr"), ("O", "Ti")}
    w.viewport.style_combo.setCurrentText("Simple (ASE)")
    assert w.style.atom_style == "flat" and w.style.bonds_enabled and "bonds" in w.viewport.plotter.actors
    w.open_file(str(examples.path("Pt_nanoparticle.xyz")))  # a style picked for a big system keeps bonds off
    w.viewport.style_combo.setCurrentText("Ball & stick")
    w.viewport.style_combo.setCurrentText("Simple (ASE)")
    assert w.style.atom_style == "flat" and not w.style.bonds_enabled
    w.close()
    w.deleteLater()

def test_cell_panel_boundary_range(app):
    from ewald.gui.pipeline_panel import DisplayPanel
    from ewald.gui.style import ViewStyle

    style = ViewStyle()
    panel = DisplayPanel(style)
    seen = []
    panel.styleChanged.connect(lambda: seen.append(1))
    box = panel._boundary_editor()
    assert not box.isChecked() and "boundary" not in style.scene_kwargs()
    box.setChecked(True)
    assert style.boundary == [0.0, 1.0] and seen
    lo, hi = box.findChildren(QtWidgets.QDoubleSpinBox)
    lo.setValue(-0.1)
    hi.setValue(1.1)
    box.findChild(QtWidgets.QComboBox).setCurrentText("complete")
    kw = style.scene_kwargs()
    assert kw["boundary"] == pytest.approx([-0.1, 1.1]) and kw["boundary_bonds"] == "complete"
    box.setChecked(False)
    assert "boundary" not in style.scene_kwargs()

def test_cell_panel_replicate(app):
    from ewald.gui.pipeline_panel import DisplayPanel
    from ewald.gui.style import ViewStyle

    style = ViewStyle()
    panel = DisplayPanel(style)
    box = panel._replicate_editor()
    assert not box.isChecked() and "replicate" not in style.scene_kwargs()
    box.setChecked(True)
    assert style.replicate == [2, 2, 2] and style.scene_kwargs()["replicate"] == [2, 2, 2]
    box.findChildren(QtWidgets.QSpinBox)[2].setValue(1)
    box.findChild(QtWidgets.QComboBox).setCurrentText("all")
    kw = style.scene_kwargs()
    assert kw["replicate"] == [2, 2, 1] and kw["replicate_cell"] == "all"
    assert style.view_settings()["replicate"] == [2, 2, 1]
    box.setChecked(False)
    assert "replicate" not in style.scene_kwargs() and style.view_settings()["replicate"] is None

def test_replicate_menu_writes_view_and_keeps_data(app, srtio3_pipe):
    from ewald.gui.app import MainWindow

    w = MainWindow(srtio3_pipe)
    n = w.data.count
    menu = w.fill_replicate_menu(QtWidgets.QMenu())
    labels = [a.text() for a in menu.actions()]
    assert "2 × 2 × 2" in labels and "Custom…" in labels
    next(a for a in menu.actions() if a.text() == "3 × 3 × 1").trigger()
    assert w.style.replicate == [3, 3, 1] and srtio3_pipe.view.replicate == [3, 3, 1]
    assert w.data.count == n                                  # display only
    assert w.viewport._boundary_atoms[0].shape[0] == 9 * n    # every copy hovers as its real atom
    assert w.viewport._boundary_atoms[1].max() == n - 1
    w.set_replicate(1)
    assert w.style.replicate == [] and srtio3_pipe.view.replicate is None
    assert any(a.text() == "Replicate cell" for a in w.viewport_menu().actions())
    w.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_view_tabs_are_more_structure_tabs(app, tmp_path):
    """view(pipe, tab="Top", ...) opens another 3D viewport tab with the main view's settings plus its own;
    running it again updates the same tab, Window › New structure tab writes such a cell, a style picked
    in a tab goes into its cell, and closing the tab removes it and its cell."""
    from ase.build import bulk
    from ase.io import write

    from ewald import settings
    from ewald.gui.app import MainWindow

    write(tmp_path / "POSCAR", bulk("NaCl", "rocksalt", 5.64), format="vasp")
    (tmp_path / "nb.py").write_text(
        f"# %%\nfrom ewald import load, view\npipe = load({str(tmp_path / 'POSCAR')!r})\n"
        '\n# %%\nview(pipe, colors={"Na": "#ff0000"})\n'
        '\n# %%\nview(pipe, tab="Top", direction="z", style="Space-filling")\n', encoding="utf-8")
    w = MainWindow(settings=settings.Settings())
    nbv = w.panel.open_notebook(str(tmp_path / "nb.py"), trusted=True)
    nbv.run_all()
    app.processEvents()
    assert list(w.view_tabs) == ["Top"]
    t = w.view_tabs["Top"]
    assert t.view_id in w.workbench.specs and w.workbench.group_of(t.view_id) is w.workbench.group_of("viewport")
    assert t.style.preset == "Space-filling" and t.style.type_colors["Na"] == "#ff0000"
    assert w.style.preset == "Ball & stick"            # the main view keeps its own style
    assert t.viewport.data is w.data
    nbv.run_all()                                       # the same cell again: still one tab
    app.processEvents()
    assert list(w.view_tabs) == ["Top"]
    nb = nbv.notebook
    assert nb.view_cell("Top") is not None and nb.view_cell() is not None
    # Window › New structure tab, made while the timeline plays: it plays too (no refines in between)
    w.timeline.play.blockSignals(True)
    w.timeline.play.setChecked(True)
    w.timeline.play.blockSignals(False)
    name = w.new_view_tab()
    app.processEvents()
    assert w.view_tabs[name].viewport.playing
    w.timeline.play.setChecked(False)
    assert not w.view_tabs[name].viewport.playing
    assert name == "View 2" and "View 2" in w.pipeline.views and "View 2" in w.view_tabs
    assert nb.view_cell("View 2").source.endswith("view(pipe, tab='View 2')")
    # a style picked in that tab's viewport goes into its cell, not into the main view's
    w.view_tabs["View 2"].style.apply_preset("Points", w.data.types)
    w.write_view_tab("View 2")
    assert w.pipeline.views["View 2"].style == "Points"
    assert "style='Points'" in nb.view_cell("View 2").source and "Points" not in nb.view_cell().source
    # closing the tab removes it from the pipeline and the notebook
    w.workbench.close_view(w.view_tabs["View 2"].view_id)
    app.processEvents()
    assert "View 2" not in w.pipeline.views and "View 2" not in w.view_tabs and nb.view_cell("View 2") is None
    w.close()
