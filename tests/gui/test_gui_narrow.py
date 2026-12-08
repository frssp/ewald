"""Narrow windows (D-entry "narrow screens" in decisions.md): rows fold their least needed
controls, side bars close without widening the notebook, and the window fits a 1280 px screen."""
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyvistaqt")
from PySide6 import QtCore, QtGui, QtTest, QtWidgets  # noqa: E402


def _row(app, widths=(60, 60, 60, 60), overflow=False):
    from ewald.gui.foldrow import FoldingRow

    host = QtWidgets.QWidget()   # a row in a window: a top-level row could not go below its layout
    host.resize(600, 40)
    row = FoldingRow(host)
    row._host = host
    lay = QtWidgets.QHBoxLayout(row)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)
    boxes = []
    for w in widths:
        box = QtWidgets.QFrame()
        box.setFixedSize(w, 20)
        lay.addWidget(box)
        boxes.append(box)
    more = None
    if overflow:
        more = QtWidgets.QToolButton()
        more.setFixedSize(20, 20)
        lay.addWidget(more)
    row.set_foldable(boxes[2:][::-1], overflow=more)   # the last box goes first
    row.resize(sum(widths) + 40, 20)
    host.show()
    app.processEvents()
    return row, boxes, more


def test_folding_row_hides_the_least_needed_controls_first_and_shows_them_again(app):
    row, boxes, _ = _row(app)
    assert row.folded() == [] and row.minimumSizeHint().width() == 120
    row.resize(200, 20)
    app.processEvents()
    assert row.folded() == [boxes[3]] and not boxes[2].isHidden()
    row.resize(130, 20)
    app.processEvents()
    assert row.folded() == [boxes[3], boxes[2]]
    assert row.minimumSizeHint().width() == 120          # the row never asks for the folded ones
    row.resize(190, 20)
    app.processEvents()
    assert row.folded() == [boxes[3]]                    # the last one hidden came back first
    row.resize(400, 20)
    app.processEvents()
    assert row.folded() == []


def test_folding_row_leaves_controls_its_owner_hid_alone(app):
    row, boxes, _ = _row(app)
    boxes[3].hide()                                      # the owner's own choice (no data for it)
    row.resize(130, 20)
    app.processEvents()
    row.resize(400, 20)
    app.processEvents()
    assert boxes[3].isHidden() and not boxes[2].isHidden()


def test_folding_row_overflow_button_opens_the_folded_controls(app):
    row, boxes, more = _row(app, overflow=True)
    assert more.isHidden()
    row.resize(150, 20)
    app.processEvents()
    assert row.folded() == [boxes[3], boxes[2]] and not more.isHidden()
    more.click()
    app.processEvents()
    popup = row._popup
    assert popup is not None and boxes[2].parent() is popup and boxes[2].isVisible()
    popup.hide()
    app.processEvents()
    assert row._popup is None and boxes[2].parent() is row and boxes[2].isHidden()
    assert [row.layout().indexOf(b) for b in boxes] == [0, 1, 2, 3]   # back in their places
    row.resize(400, 20)
    app.processEvents()
    assert row.folded() == [] and more.isHidden()


def test_timeline_folds_speed_stride_and_loop_behind_more(app):
    from ewald.gui.timeline import Timeline

    host = QtWidgets.QWidget()
    host.resize(1000, 40)
    t = Timeline(host)
    t.set_num_frames(10)
    t.resize(900, 30)
    host.show()
    app.processEvents()
    assert t.folded() == [] and t.more.isHidden()
    assert t.minimumSizeHint().width() < 400             # was 686: the widest part of the center
    t.resize(360, 30)
    app.processEvents()
    assert {t.loop, t.stride, t.fps} <= set(t.folded()) and not t.more.isHidden()
    assert not t.play.isHidden() and not t.slider.isHidden() and not t.spin.isHidden()


def test_window_with_ai_chat_fits_a_1280_px_screen(app, pipe):
    """Owner's screen: 2560 px at 200 % is 1280 logical px. With the AI chat, the notebook and the
    structure view open the window needed 1459 px."""
    from ewald.gui.app import MainWindow

    w = MainWindow(pipe)
    w.show()
    w.ask_claude()
    app.processEvents()
    assert w.minimumSizeHint().width() <= 1280
    w.set_workspace(1)                                   # Render: the settings column keeps its rows
    app.processEvents()
    assert w.minimumSizeHint().width() <= 1280
    scroll = w.render_page.findChild(QtWidgets.QScrollArea)
    assert scroll.minimumSizeHint().width() >= scroll.widget().minimumSizeHint().width()


def test_closing_a_side_bar_keeps_the_notebook_width_and_reopens_at_its_own(app, pipe):
    from ewald.gui.app import MainWindow

    w = MainWindow(pipe)
    w.resize(1500, 800)
    w.show()
    app.processEvents()
    w.ask_claude()
    app.processEvents()
    w.resizeDocks([w.ask_dock], [300], QtCore.Qt.Horizontal)
    app.processEvents()
    notebook, chat = w.notebook_dock.width(), w.ask_dock.width()
    w.activity_buttons["AI chat"].trigger()              # close
    app.processEvents()
    assert w.ask_dock.isHidden() and abs(w.notebook_dock.width() - notebook) <= 2
    w.activity_buttons["AI chat"].trigger()
    app.processEvents()
    assert abs(w.ask_dock.width() - chat) <= 2 and abs(w.notebook_dock.width() - notebook) <= 2


def test_side_bar_shortcuts(app, pipe):
    from ewald.gui.app import MainWindow

    w = MainWindow(pipe)
    w.show()
    app.processEvents()
    keys = {a.data(): [s.toString(QtGui.QKeySequence.PortableText) for s in a.shortcuts()]
            for a in w.side_bar_actions if a.data() is not None}
    assert keys[w.notebook_dock] == ["Ctrl+B"]
    assert keys[w.ask_dock] == ["Ctrl+J", "Ctrl+Alt+B"]
    nb = next(a for a in w.side_bar_actions if a.data() is w.notebook_dock)
    nb.trigger()
    app.processEvents()
    assert w.notebook_dock.isHidden()
    nb.trigger()
    app.processEvents()
    assert w.notebook_dock.isVisible()


def test_panel_tabs_tell_tools_from_plots_and_fold_into_a_menu(app, pipe):
    """D119: tools are underlined tabs, plots you opened are pills; a narrow group uses the tools'
    short names, never "Py…", and lists the tabs that do not fit under "+N"."""
    from ewald.gui.app import MainWindow

    w = MainWindow(pipe)
    w.resize(1700, 900)
    w.show()
    for _ in range(3):
        w.new_plot_view()
    app.processEvents()
    group = next(g for g in w.workbench._groups.values() if "console" in g.model.views)
    bar = group.bar
    kinds = {bar.tabData(i): bar.is_pill(i) for i in range(bar.count())}
    assert not kinds["console"] and not kinds["plot:1"] and sum(kinds.values()) == 3
    assert bar.elideMode() == QtCore.Qt.ElideNone
    assert bar.tabText(0) == "Python console" and group.overflow.isHidden() and bar.hidden_tabs() == []
    w.resize(1200, 900)
    app.processEvents()
    texts = [bar.tabText(i) for i in range(bar.count())]
    assert texts[0] == "Console" and "Data" in texts          # short names before anything is hidden
    hidden = bar.hidden_tabs()
    if hidden:                                                # what does not fit is counted and listed
        assert group.overflow.isVisible() and group.overflow.text() == f"+{len(hidden)}"
        group._fill_overflow()
        names = [a.text() for a in group.overflow_menu.actions()]
        assert len(names) == len(hidden) and all("…" not in n for n in names)
        group.overflow_menu.actions()[0].trigger()
        app.processEvents()
        assert bar.currentIndex() == hidden[0] and hidden[0] not in bar.hidden_tabs()
    w.resize(1700, 900)
    app.processEvents()
    assert bar.tabText(0) == "Python console" and group.overflow.isHidden()
    pix = group.head.grab()                                   # the custom painting runs
    assert not pix.isNull()


def test_welcome_page_lists_examples_and_the_empty_view_is_dimmed(app):
    """D120: something to open at once on a first start, and controls that do nothing yet look it."""
    from ewald import examples
    from ewald.gui.app import MainWindow
    from ewald.gui.welcome import SHOWN_EXAMPLES

    w = MainWindow()
    w.show()
    app.processEvents()
    page = w.panel.welcome
    links = [b for b in page.findChildren(QtWidgets.QToolButton, "welcomeExample")]
    names = [b.text() for b in links]
    assert names[-SHOWN_EXAMPLES:] == [ex.file for ex in examples.EXAMPLES[:SHOWN_EXAMPLES]]
    assert not w.viewport._viewbar.isEnabled() and not w.viewport._displaybar.isEnabled()
    assert "QFrame#hudChip QToolButton:checked:disabled" in app.styleSheet()
    opened = []
    page.exampleRequested.connect(opened.append)
    links[-1].click()                                         # opens it in this window
    assert opened == [examples.EXAMPLES[SHOWN_EXAMPLES - 1].file] and w.viewport._viewbar.isEnabled()


def test_folding_row_is_quiet_when_nothing_changes(app):
    """Refolding asks Qt for a layout pass; answering that request with another refold kept one
    CPU core busy for as long as a folded row was on screen."""
    from ewald.gui.foldrow import FoldingRow

    row, boxes, more = _row(app, overflow=True)
    row.resize(150, 20)
    app.processEvents()
    assert row.folded()
    calls = []
    refold = FoldingRow.refold
    try:
        FoldingRow.refold = lambda self: calls.append(1) or refold(self)
        for _ in range(50):
            app.processEvents()
        assert calls == []
        boxes[0].setFixedWidth(80)        # a real change (a label got longer) is still followed
        for _ in range(5):
            app.processEvents()
        assert 1 <= len(calls) <= 3
    finally:
        FoldingRow.refold = refold


def test_keyboard_focus_ring_only_for_focus_from_the_keyboard(app):
    """A button shows the ring after Tab, not after a click (WCAG 2.4.7 without a ring on every click)."""
    from ewald.gui import focus_ring, theme

    theme.apply(app, "graphite")
    assert focus_ring.install(app) is focus_ring.install(app)             # installed once
    host = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(host)
    a, b = QtWidgets.QPushButton("a"), QtWidgets.QToolButton(text="b")
    lay.addWidget(a)
    lay.addWidget(b)
    host.show()
    host.activateWindow()
    app.processEvents()
    a.clearFocus()                                  # showing the window may have focused it already
    a.setFocus(QtCore.Qt.TabFocusReason)
    app.processEvents()
    if not a.hasFocus():
        pytest.skip("this display gives the window no focus")
    assert a.property("keyfocus") is True
    b.setFocus(QtCore.Qt.MouseFocusReason)
    app.processEvents()
    assert a.property("keyfocus") is False and not b.property("keyfocus")
    b.clearFocus()
    b.setFocus(QtCore.Qt.BacktabFocusReason)
    app.processEvents()
    assert b.property("keyfocus") is True
    assert 'QToolButton[keyfocus="true"]' in app.styleSheet()


def test_activity_bar_is_in_the_tab_order_and_close_buttons_are_24_px(app, pipe):
    from ewald.gui import theme
    from ewald.gui.app import MainWindow

    w = MainWindow()
    w.show()
    app.processEvents()
    buttons = [b for b in w.activity_bar.findChildren(QtWidgets.QToolButton) if b.isVisible()]
    assert buttons and all(b.focusPolicy() & QtCore.Qt.TabFocus for b in buttons)
    bar = QtWidgets.QTabBar()
    bar.setTabsClosable(True)
    bar.addTab("a")
    bar.show()
    app.processEvents()
    size = bar.tabButton(0, QtWidgets.QTabBar.RightSide).size()
    assert min(size.width(), size.height()) >= theme.CLOSE_TARGET == 24


def test_links_use_the_theme_accent_and_paper_hover_is_visible(app):
    from ewald import ui_tokens
    from ewald.gui import theme

    for name in ("graphite", "paper"):
        theme.apply(app, name)
        assert app.palette().color(QtGui.QPalette.Link).name().lower() == ui_tokens.PALETTES[name]["accent"].lower()

    def luminance(color):
        v = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        v = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]

    p = ui_tokens.PALETTES["paper"]
    hi, lo = sorted((luminance(p["hover"]), luminance(p["panel"])), reverse=True)
    assert (hi + 0.05) / (lo + 0.05) >= 1.15
    theme.apply(app, "graphite")


def test_low_plots_panel_keeps_one_row_and_smaller_screen_fonts(app, lammps_dir, monkeypatch):
    """A low Plots panel (D-entry "short Plots panel") keeps the table and column choosers and the
    hint on one row, moves Save plot, Clear and the histogram chooser under ⋯, and draws the screen
    font smaller so the data keeps its room; a saved plot keeps the style's size."""
    from ewald import import_file
    from ewald.gui import plots
    from ewald.gui.plots import PlotsPanel

    pipe = import_file(lammps_dir / "thermo" / "dump.lammpstrj")
    host = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(host)
    panel = PlotsPanel()
    lay.addWidget(panel)
    host.resize(700, 600)
    host.show()
    panel.set_data(pipe.compute(0))
    for _ in range(5):
        app.processEvents()
    assert not panel.short and not panel.more_button.isVisible() and panel.save_button.isVisible()
    tall_font = panel._font_size
    host.resize(700, 220)
    for _ in range(10):
        app.processEvents()
    QtTest.QTest.qWait(120)        # the font change redraws after a short pause
    assert panel.short and panel.more_button.isVisible()
    assert not panel.save_button.isVisible() and not panel.clear.isVisible() and not panel.hist.isVisible()
    assert panel.link_label.parentWidget() is panel.top_bar and panel.sel_row.isHidden()
    assert panel._font_size < tall_font and panel._font_size >= plots.SCREEN_FONT * plots.MIN_FONT_SCALE
    panel._fill_more_menu()
    texts = [a.text() for a in panel.more_menu.actions()]
    assert texts[0] == "Save plot…"
    host.resize(700, 600)
    for _ in range(10):
        app.processEvents()
    assert not panel.short and panel.save_button.isVisible() and panel.link_label.parentWidget() is panel.sel_row
    host.close()


def test_view_cell_plots_never_go_short(app):
    from ewald.gui.plots import PlotsPanel

    panel = PlotsPanel()
    panel.compact()
    panel.resize(400, 150)
    panel.show()
    app.processEvents()
    assert not panel.short and not panel.more_button.isVisible()
    panel.close()


def test_type_legend_shows_in_the_3d_view(app, pipe):
    """view(type_legend=True) draws the legend in the 3D view too, not only in a saved picture."""
    from ewald.gui.app import MainWindow

    w = MainWindow(pipe)
    w.show()
    app.processEvents()
    assert "_type_legend" not in w.viewport.plotter.actors
    w.render_page.type_legend.setChecked(True)
    app.processEvents()
    assert w.viewport.show_type_legend and "_type_legend" in w.viewport.plotter.actors
    w.render_page.type_legend.setChecked(False)
    app.processEvents()
    assert "_type_legend" not in w.viewport.plotter.actors
    w.close()
