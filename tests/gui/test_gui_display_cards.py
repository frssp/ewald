"""GUI tests: the View tab cards that had no test of their own (Surfaces, Atoms, Types, Labels).
Shared fixtures are in ``tests/gui/conftest.py``."""
import os

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "xcb" if os.environ.get("DISPLAY") else "offscreen")
from gui_helpers import _dispose  # noqa: E402
from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

from ewald import Pipeline, StaticSource  # noqa: E402
from ewald import modifiers as mods  # noqa: E402


def _tetrahedron(transparency=0.25, edges=True):
    from ewald.mesh import SurfaceMesh

    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    f = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    e = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]) if edges else None
    return SurfaceMesh(v, f, {"Color": np.tile([0.0, 0.0, 1.0], (4, 1))}, e, transparency=transparency)


def _panel(pipe, frame=0):
    from ewald.gui.pipeline_panel import DisplayPanel

    panel = DisplayPanel()
    panel.set_pipeline(pipe)
    panel.set_data(pipe.compute(frame))
    return panel


def _button(card, text):
    return next(b for b in card.findChildren(QtWidgets.QPushButton) if b.text() == text)


def test_surfaces_card_lists_step_surfaces_and_restyles_them(app, cu_fcc, monkeypatch):
    """Isosurfaces and slices a step makes get a row: shown, color (dialog, Shift+click back to the
    step's colors), transparency and edges go into the view's ``surfaces``; Reset clears them."""
    empty = _panel(Pipeline(StaticSource(cu_fcc)))
    assert any("appear here" in lab.text() for lab in empty.sections["Surfaces"].findChildren(QtWidgets.QLabel))
    _dispose(empty)

    def surfaces(frame, data):
        data.surfaces = {**data.surfaces, "iso": _tetrahedron(), "flat": _tetrahedron(0.0, edges=False)}

    panel = _panel(Pipeline(StaticSource(cu_fcc), [mods.PythonModifier(surfaces)]))
    emitted = []
    panel.styleChanged.connect(lambda: emitted.append(dict(panel.style.surfaces)))
    table = panel.sections["Surfaces"].findChild(QtWidgets.QTableWidget)
    assert table.rowCount() == 2
    assert [table.cellWidget(r, 0).text() for r in range(2)] == ["iso", "flat"]
    table.cellWidget(0, 0).setChecked(False)
    spin = table.cellWidget(0, 2)
    assert spin.value() == pytest.approx(0.25)                     # the mesh's own transparency
    spin.setValue(0.5)
    edges = [table.cellWidget(r, 3).findChild(QtWidgets.QCheckBox) for r in range(2)]
    assert edges[0].isChecked() and edges[0].isEnabled() and not edges[1].isEnabled()   # no edges to draw
    edges[0].setChecked(False)
    assert panel.style.surfaces == {"iso": {"visible": False, "transparency": 0.5, "edges": False}}

    monkeypatch.setattr(QtWidgets.QColorDialog, "getColor", staticmethod(lambda *a, **k: QtGui.QColor("#ff0000")))
    swatch = table.cellWidget(0, 1).findChild(QtWidgets.QPushButton)
    swatch.click()
    assert panel.style.surfaces["iso"]["color"] == "#ff0000"
    monkeypatch.setattr(QtWidgets.QApplication, "keyboardModifiers",
                        staticmethod(lambda: QtCore.Qt.ShiftModifier))
    panel._pick_surface_color("iso", swatch)                       # Shift+click: the step's colors again
    assert "color" not in panel.style.surfaces["iso"] and panel.style.surfaces["iso"]["edges"] is False
    panel.set_surface("flat", color="#00ff00")
    panel._pick_surface_color("flat", swatch)                      # nothing else set: the entry goes
    assert "flat" not in panel.style.surfaces
    monkeypatch.undo()
    _button(panel.sections["Surfaces"], "Reset").click()
    assert panel.style.surfaces == {} and emitted[-1] == {}
    _dispose(panel)


def test_atoms_card_presets_and_oxidation_states(app, srtio3_pipe):
    """Style and radius presets rebuild the cards after the combo's signal; oxidation states are read
    for the ionic radii, and text that cannot be read marks the field instead of changing the style."""
    panel = _panel(srtio3_pipe)
    card = panel.sections["Atoms"]
    combos = card.findChildren(QtWidgets.QComboBox)
    style = next(c for c in combos if c.findText("Space-filling") >= 0)
    old = panel.sections["Atoms"]
    style.setCurrentText("Space-filling")
    assert panel.style.preset == "Space-filling"
    app.processEvents()                                            # the deferred rebuild
    assert panel.sections["Atoms"] is not old

    radii = next(c for c in panel.sections["Atoms"].findChildren(QtWidgets.QComboBox) if c.findText("ionic") >= 0)
    radii.setCurrentText("ionic")
    app.processEvents()
    assert panel.style.radius_preset == "ionic"
    oxi = next(e for e in panel.sections["Atoms"].findChildren(QtWidgets.QLineEdit)
               if "Sr=2" in e.placeholderText())
    assert oxi.isEnabled()                                         # only for the ionic presets
    oxi.setText("Sr=2 Ti=4 O=2-")
    panel._set_oxidation_states(oxi)
    assert panel.style.oxidation_states == {"Sr": 2, "Ti": 4, "O": -2} and oxi.property("invalid") is False
    app.processEvents()
    oxi = next(e for e in panel.sections["Atoms"].findChildren(QtWidgets.QLineEdit)
               if "Sr=2" in e.placeholderText())
    oxi.setText("Ti=four")
    panel._set_oxidation_states(oxi)
    assert oxi.property("invalid") is True and "Ti=4" in oxi.toolTip()
    assert panel.style.oxidation_states == {"Sr": 2, "Ti": 4, "O": -2}
    _dispose(panel)


def test_types_card_color_dialog_and_vesta_elements_ini(app, srtio3_pipe, tmp_path, monkeypatch):
    """A type's swatch opens the color dialog; VESTA… reads an elements.ini (CRLF, as VESTA writes it
    on Windows) into the type colors and radii; Reset clears colors, radii and transparency."""
    panel = _panel(srtio3_pipe)
    table = panel.sections["Types"].findChild(QtWidgets.QTableWidget)
    types = [table.item(r, 0).text() for r in range(table.rowCount())]
    assert types == ["Sr", "Ti", "O"] and table.item(2, 4).text() == "24"
    monkeypatch.setattr(QtWidgets.QColorDialog, "getColor", staticmethod(lambda *a, **k: QtGui.QColor("#0000ff")))
    table.cellWidget(1, 1).findChild(QtWidgets.QPushButton).click()
    assert panel.style.type_colors["Ti"] == (0.0, 0.0, 1.0)
    table.cellWidget(0, 3).setValue(0.5)
    assert panel.style.type_transparency == {"Sr": 0.5}

    ini = tmp_path / "elements.ini"
    ini.write_bytes(b"  38  Sr  2.15  2.49  1.32  0.0  1.0  0.15\r\n"
                    b"  22  Ti  1.47  2.00  0.67  0.47  0.48  0.51\r\n  not a row\r\n")
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(ini), "")))
    _button(panel.sections["Types"], "VESTA…").click()
    assert panel.style.type_colors["Sr"] == (0.0, 1.0, 0.15) and panel.style.type_radii == {"Sr": 2.15, "Ti": 1.47}
    table = panel.sections["Types"].findChild(QtWidgets.QTableWidget)
    assert table.item(0, 0).font().bold() and not table.item(2, 0).font().bold()   # set in the notebook
    assert table.cellWidget(0, 2).value() == pytest.approx(2.15)
    _button(panel.sections["Types"], "Reset").click()
    assert not (panel.style.type_colors or panel.style.type_radii or panel.style.type_transparency)
    _dispose(panel)


def test_labels_card_keeps_what_code_set(app, srtio3_pipe):
    """Typing label text keeps the types, size and color a notebook cell gave ``labels``; "{type}"
    alone is the plain switch and an empty field turns labels off."""
    panel = _panel(srtio3_pipe)
    panel._set_labels("{type}")
    assert panel.style.labels is True
    panel.style.labels = {"text": "{index}", "types": ["Ti"], "size": 14}
    panel._set_labels("  {type}{index} ")
    assert panel.style.labels == {"text": "{type}{index}", "types": ["Ti"], "size": 14}
    panel._set_labels("")
    assert panel.style.labels is None
    _dispose(panel)


def test_cards_of_a_hidden_tab_are_built_when_asked_for_or_shown(app):
    """In a window that is being built the hidden View tab builds no cards (0.2 s of every
    start); they come when the tab is shown, or when code asks for them."""
    from ewald.gui.pipeline_panel import DisplayPanel

    host = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(host)
    panel = DisplayPanel()
    lay.addWidget(panel)
    panel.hide()
    panel.refresh()
    assert panel._unbuilt and not panel._sections and panel.scroll.widget() is None
    panel.update_status()
    panel.update_marks()
    panel.set_folded("Atoms", False)        # none of these builds them
    assert panel._unbuilt
    assert "Atoms" in panel.sections and not panel._unbuilt     # asked for: built
    other = DisplayPanel()
    lay.addWidget(other)
    other.hide()
    other.refresh()
    assert other._unbuilt
    assert other._forms is not None and not other._unbuilt and other._sections   # the cards' forms: built too
    third = DisplayPanel()
    lay.addWidget(third)
    third.hide()
    third.refresh()
    host.show()
    third.show()
    app.processEvents()
    assert not third._unbuilt and third._sections and third.scroll.widget() is not None
    host.close()
