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


def test_palette_rows_show_matches_paths_keys_and_groups(app):
    """Ctrl+K rows (D-entry "palette rows"): the typed letters are found where fuzzy_score found
    them, the menu path and the shortcut sit apart from the name, and steps and commands are
    listed under their own headers that the arrow keys skip."""
    from ewald.gui import palette
    from ewald.gui.palette import HEADER, KEYS, WHERE, CommandPalette, match_positions, split_where

    assert match_positions("rdf", "Coordination analysis / RDF") == [24, 25, 26]       # contiguous
    assert match_positions("msd", "Mean squared displacement") == [0, 5, 13]           # initials
    assert match_positions("rdf", "Redraw from scratch") == [0, 2, 7]                  # subsequence
    assert match_positions("zz", "Redraw") == [] and match_positions("", "x") == []
    assert split_where("View   F5") == ("View", "F5") and split_where("Insert › Step") == ("Insert › Step", "")

    ran = []
    entries = [("Coordination analysis / RDF", "Insert › Step › Analysis", lambda: ran.append("rdf")),
               ("Redraw from scratch", "View   F5", lambda: ran.append("redraw")),
               ("Render frame", "View › Show", lambda: ran.append("render"))]
    pal = CommandPalette(entries)
    pal.edit.setText("rdf")
    rows = [(pal.list.item(i).text(), bool(pal.list.item(i).data(HEADER))) for i in range(pal.list.count())]
    assert rows[0] == ("Steps", True) and rows[1][0] == "Coordination analysis / RDF"
    assert ("Commands", True) in rows
    assert pal.list.currentRow() == 1                                         # the first real row
    redraw = next(pal.list.item(i) for i in range(pal.list.count()) if pal.list.item(i).text() == "Redraw from scratch")
    assert redraw.data(WHERE) == "View" and redraw.data(KEYS) == "F5"
    from PySide6 import QtTest

    QtTest.QTest.keyClick(pal.edit, QtCore.Qt.Key_Down)                       # over the "Commands" header
    assert not pal.list.currentItem().data(HEADER)
    pal.edit.setText("redraw")                                                # one kind: no headers
    assert not any(pal.list.item(i).data(HEADER) for i in range(pal.list.count()))
    pal._run()
    assert ran == ["redraw"]
    palette.RECENT.remove("Redraw from scratch")
    pal.list.resize(500, 300)
    pal.list.grab()                                                           # the delegate paints without error
