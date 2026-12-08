"""Small consistency rules of the GUI (item P12 of the 2026-12-07 UI/UX review)."""
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyvistaqt")
from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402


def test_plugin_names_keep_acronyms_in_capitals():
    from ewald.plugin_catalog import _title

    assert _title("qe_code") == "QE code" and _title("ui_themes") == "UI themes"
    assert _title("bond_valence") == "Bond valence" and _title("npz-trajectory") == "Npz trajectory"
    assert _title("my_VASP_tool") == "My VASP tool"


def test_preferences_buttons_come_from_a_button_box(app):
    """OK, Cancel and Apply sit in the platform's order (QDialogButtonBox), not in a fixed one."""
    from ewald import settings
    from ewald.gui.preferences import PreferencesDialog

    d = PreferencesDialog(settings.Settings())
    Box = QtWidgets.QDialogButtonBox
    assert isinstance(d.buttons, Box)
    ok, cancel, apply = (d.buttons.button(b) for b in (Box.Ok, Box.Cancel, Box.Apply))
    assert (ok.text(), cancel.text(), apply.text()) == ("OK", "Cancel", "Apply")
    assert ok.isDefault() and ok.objectName() == "footerPrimary" and cancel.objectName() == "footerButton"
    assert d.buttons.buttonRole(ok) == Box.AcceptRole and d.buttons.buttonRole(apply) == Box.ApplyRole
    d.deleteLater()


def test_toolbar_save_has_its_name_like_open(app):
    from ewald.gui.app import MainWindow

    w = MainWindow()
    by_text = {b.text(): hybrid for b, hybrid in w.styled_buttons}
    assert by_text["Open"] is True and by_text["Save"] is True
    w.close()


def test_scrolled_output_takes_the_wheel_only_in_the_current_cell(app, monkeypatch):
    """Scrolling the notebook must not get caught in a long output's box; the box scrolls once
    its cell is the one you work in."""
    from ewald.gui import theme
    from ewald.gui.cell_widget import CellWidget
    from ewald.gui.code_editor import OutputText
    from ewald.notebook import Cell, Notebook

    monkeypatch.setattr(OutputText, "scroll_after", 50)
    monkeypatch.setattr(OutputText, "box_lines", 20)
    nb = Notebook([Cell("for i in range(100):\n    print('step', i)")])
    nb.run_all()
    theme.apply(app, "graphite", font_size=12)
    w = CellWidget(nb, nb.cells[0])
    w.resize(480, 600)
    w.show()
    for _ in range(5):
        app.processEvents()
    out = next(t for t in w.findChildren(OutputText) if t.is_scrolled())
    bar = out.verticalScrollBar()

    def wheel():
        pos = QtCore.QPointF(20, 20)
        e = QtGui.QWheelEvent(pos, out.viewport().mapToGlobal(pos), QtCore.QPoint(0, -120), QtCore.QPoint(0, -120),
                              QtCore.Qt.NoButton, QtCore.Qt.NoModifier, QtCore.Qt.NoScrollPhase, False)
        out.wheelEvent(e)
        return e.isAccepted()

    w.set_current(False)
    before = bar.value()
    assert wheel() is False and bar.value() == before      # passes on to the notebook
    w.set_current(True)
    assert wheel() is True and bar.value() > before
    w.deleteLater()
