"""One notebook cell in the window: :class:`CellWidget` (gutter, actions menu, folding, run and
selection marks, command-mode keys, dragging) and :class:`PendingCell`, the stand-in of a cell
not built yet. What each kind of cell shows (code, text, step header, view plot) is its body in
:mod:`ewald.gui.cell_bodies`; the outputs, mini plots and live plots are in
:mod:`ewald.gui.cell_outputs`."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from ..notebook import Cell, Notebook
from . import header
from .cell_bodies import body_for
from .cell_outputs import OutputArea
from .code_editor import MAX_EDITOR_LINES, mono_font
from .icons import icon
from .palette import native_text
from .theme import TOKENS

# ---------------------------------------------------------------- cells
CELL_MIME = "application/x-ewald-cell"
GUTTER_WIDTH = 26   # run button and counter


def drag_pixmap(pix: QtGui.QPixmap, count: int = 1, width: int = 360, height: int = 160) -> QtGui.QPixmap:
    """What a dragged cell shows under the pointer: its top, at most ``width`` x ``height`` px,
    with a badge when ``count`` selected cells move together."""
    ratio = pix.devicePixelRatio() or 1.0
    w = min(pix.width(), round(width * ratio))
    pix = pix.scaledToWidth(w, QtCore.Qt.SmoothTransformation) if pix.width() > w else pix
    pix = pix.copy(0, 0, pix.width(), min(pix.height(), round(height * ratio)))
    pix.setDevicePixelRatio(ratio)
    out = QtGui.QPixmap(pix.size())
    out.setDevicePixelRatio(ratio)
    out.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(out)
    p.setOpacity(0.85)
    p.drawPixmap(0, 0, pix)
    if count > 1:
        p.setOpacity(1.0)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        text = f"{count} cells"
        font = p.font()
        font.setBold(True)
        p.setFont(font)
        box = QtCore.QRectF(p.fontMetrics().boundingRect(text)).adjusted(-8, -3, 8, 3)
        box.moveTopRight(QtCore.QPointF(pix.width() / ratio - 6, 6))
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(TOKENS["accent"]))
        p.drawRoundedRect(box, box.height() / 2, box.height() / 2)
        p.setPen(QtGui.QColor(TOKENS["on_accent"]))
        p.drawText(box, QtCore.Qt.AlignCenter, text)
    p.end()
    return out


def elapsed_text(seconds: float) -> str:
    """A running cell's time in at most four characters, for the counter under its run button
    (the toolbar chip has tenths)."""
    s = max(0.0, seconds)
    if s < 600:
        return f"{int(s)}s"
    if s < 3600:
        return f"{int(s // 60)}m"
    return f"{int(s // 3600)}h"


class _RunRing(QtWidgets.QWidget):
    """A turning accent arc around a running cell's stop button (painted, so no font glyph)."""

    PERIOD = 1.2   # seconds per turn

    def __init__(self, button):
        super().__init__(button)
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.setGeometry(button.rect())
        self.hide()

    def paintEvent(self, event):
        import time

        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = QtCore.QRectF(self.rect()).adjusted(2, 2, -2, -2)
        track = QtGui.QColor(TOKENS["accent"])
        track.setAlphaF(0.22)
        p.setPen(QtGui.QPen(track, 2))
        p.drawEllipse(rect)
        pen = QtGui.QPen(QtGui.QColor(TOKENS["accent"]), 2)
        pen.setCapStyle(QtCore.Qt.RoundCap)
        p.setPen(pen)
        turn = (time.monotonic() % self.PERIOD) / self.PERIOD
        p.drawArc(rect, int(-turn * 360 * 16), 100 * 16)   # Qt angles: 1/16 degree, counterclockwise
        p.end()


class CellWidget(QtWidgets.QFrame):
    """One cell: gutter (run button, counter) and the code, markdown or step body."""

    runRequested = QtCore.Signal(object, bool)   # cell, advance
    selected = QtCore.Signal(object)
    # cell, 'up' | 'down' | 'delete' | 'code' | 'below' | 'clear' | 'kind:code' | 'kind:markdown' |
    # 'above' | 'after' (insert a code cell) | 'ask' | 'frames:...'
    actionRequested = QtCore.Signal(object, str)
    plotCreated = QtCore.Signal(object)          # a live plot of a show(pipe, ...) output

    def __init__(self, notebook: Notebook, cell: Cell, parent=None):
        super().__init__(parent)
        self.notebook = notebook
        self.cell = cell
        self.editor = None
        self.outputs = None
        self.edit_hook = None    # (cell, fn) -> bool: the notebook view runs fn as one undo step
        self.built_for = _shape(cell)
        self._built = (cell.title, cell.id)
        self.setObjectName("cell")
        self.setProperty("kind", "step" if cell.is_step else "view" if cell.is_view else cell.kind)
        self.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.setFocusPolicy(QtCore.Qt.ClickFocus)   # Esc from the editor lands here (command keys)
        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(2, 3, 4, 3)   # tight, so the code nearly fills the card (D89)
        outer.setSpacing(4)
        self.gutter = QtWidgets.QWidget(objectName="cellGutter")   # no hover mark: the whole card drags (D90)
        self.gutter.setFixedWidth(GUTTER_WIDTH)
        gutter = QtWidgets.QVBoxLayout(self.gutter)
        gutter.setContentsMargins(0, 0, 0, 0)
        gutter.setSpacing(1)
        self.run_button = header.button("play", native_text("Run cell (Ctrl+Enter)"), name="cellRun")
        self.run_button.setProperty("ewald_icon_color", "accent")
        self.run_button.setIcon(icon("play", TOKENS["accent"]))
        self.run_button.clicked.connect(self._run_clicked)
        self.ring = _RunRing(self.run_button)
        self.started = None   # time.monotonic() when this cell started running, while it runs
        self.counter = QtWidgets.QLabel(objectName="cellCounter")
        self.counter.setFont(mono_font())
        self.counter.setAlignment(QtCore.Qt.AlignCenter)
        self.fold_button = header.button("chevron_down", "Collapse or expand the cell", name="cellFold")
        self.fold_button.clicked.connect(lambda: self.set_collapsed(not self.cell.collapsed))
        # the gutter holds only what is always there, so a one-line cell is one line tall; the
        # fold chevron sits with the actions menu at the top right
        gutter.addWidget(self.run_button, 0, QtCore.Qt.AlignHCenter)
        gutter.addWidget(self.counter, 0, QtCore.Qt.AlignHCenter)
        gutter.addStretch()
        policy = self.fold_button.sizePolicy()   # shown on hover and on the current cell only
        policy.setRetainSizeWhenHidden(True)
        self.fold_button.setSizePolicy(policy)
        outer.addWidget(self.gutter)
        right = QtWidgets.QVBoxLayout()
        self.content = QtWidgets.QWidget(objectName="cellContent")
        self.body = QtWidgets.QVBoxLayout(self.content)
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(4)
        self.folded_label = QtWidgets.QLabel(objectName="cellFolded")
        self.folded_label.setToolTip("Collapsed: click the chevron or double-click to expand")
        right.addWidget(self.content)
        right.addWidget(self.folded_label)
        # "Run stopped at cell 3. 3 cells below did not run." under the cell a run stopped at (D117)
        self.stop_strip = QtWidgets.QFrame(objectName="runStopped")
        strip = QtWidgets.QHBoxLayout(self.stop_strip)
        strip.setContentsMargins(8, 4, 4, 4)
        mark = QtWidgets.QLabel(objectName="runStoppedMark")
        mark.setPixmap(icon("stop", TOKENS["error"]).pixmap(12, 12))
        # no word wrap: a wrapping label makes the whole card's height follow its width, and the
        # card then ignored outputs that grew (an opened traceback)
        self.stop_label = QtWidgets.QLabel(objectName="runStoppedText")
        self.stop_label.setMinimumWidth(0)
        self.stop_label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.stop_button = QtWidgets.QPushButton("Run from here", toolTip="Run this cell and the cells below it")
        self.stop_button.clicked.connect(lambda: self.actionRequested.emit(self.cell, "below"))
        strip.addWidget(mark)
        strip.addWidget(self.stop_label, 1)
        strip.addWidget(self.stop_button)
        self.stop_strip.hide()
        right.addWidget(self.stop_strip)
        outer.addLayout(right, 1)
        self.tools = QtWidgets.QWidget(objectName="cellTools")
        tools = QtWidgets.QHBoxLayout(self.tools)
        tools.setContentsMargins(0, 0, 0, 0)
        tools.setSpacing(0)
        tools.addWidget(self.fold_button)
        tools.addWidget(self._menu_button())
        outer.addWidget(self.tools, 0, QtCore.Qt.AlignTop)
        # what this kind of cell shows (code, text, step or view): its widgets are reached through
        # this widget too (w.chips, w.plot_slot, ...), see __getattr__
        self.part = body_for(cell)(self)
        if not self.part.counter:
            self.run_button.setVisible(False)
            self.counter.setVisible(False)
        self.part.build()
        self.update_state()
        self.set_collapsed(cell.collapsed)
        self._hovered = False
        self._show_controls()

    def __getattr__(self, name):
        # the widgets and methods of the cell's body (CellBody), as if they were this widget's
        part = self.__dict__.get("part")
        if part is None:
            raise AttributeError(name)
        return getattr(part, name)

    def edit_cell(self, fn) -> bool:
        """Change the cell by calling ``fn`` (False when it changed nothing), as one undo step of
        the notebook view (``edit_hook``); without a view, ``fn`` just runs. True when it changed."""
        if self.edit_hook is not None:
            return self.edit_hook(self.cell, fn)
        return fn() is not False

    def _show_controls(self):
        """The fold chevron appears on hover and on the current cell, like VS Code's
        cell toolbar; the run button and the counter stay."""
        on = self._hovered or bool(self.property("current"))
        self.fold_button.setVisible(on or self.cell.collapsed)

    def enterEvent(self, event):
        self._hovered = True
        self._show_controls()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hovered = False
        self._show_controls()
        super().leaveEvent(event)

    def fits(self, cell: Cell) -> bool:
        """Whether this widget still shows ``cell`` as a new one would (the notebook keeps it
        when cells around it are added, removed or moved): the same cell, step and kind, its
        title, and its source as the editor has it. Results, state and folding are refreshed
        on a kept widget (``update_state``, ``set_collapsed``)."""
        if not _same_shape(self.built_for, _shape(cell)) or self._built != (cell.title, cell.id):
            return False
        return self.editor is not None and self.editor.toPlainText() == cell.source

    def set_collapsed(self, on: bool):
        """Fold the cell to one line (its title, step name or first line of code), or unfold it."""
        self.cell.collapsed = bool(on)
        self.content.setVisible(not on)
        self.folded_label.setVisible(on)
        if hasattr(self, "_hovered"):
            self._show_controls()
        header.set_icon(self.fold_button, "chevron_right" if on else "chevron_down")
        if on:
            first = next((ln for ln in self.cell.source.splitlines() if ln.strip()), "")
            if self.cell.kind == "markdown":
                first = first.lstrip("# ")
            text = self.cell.title or (self.cell.modifier.name if self.cell.modifier is not None else first)
            n = len(self.cell.source.splitlines())
            self.folded_label.setText(f"{text}   ·  {n} line{'s' if n != 1 else ''}" if n > 1 else text)

    # ----------------------------------------------------------- bodies
    def _menu_button(self):
        """The cell's actions button. Its menu is filled when it first opens: building two dozen
        actions for every cell was a sixth of the time a notebook took to open."""
        b = header.button("more", "Cell actions", name="cellMenu")
        b.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        m = QtWidgets.QMenu(b)
        m.setToolTipsVisible(True)
        self._plugin_actions = []

        def opening():
            if not m.actions():
                self._fill_menu(m)
            self._plugin_menu_items(m)

        m.aboutToShow.connect(opening)
        b.setMenu(m)
        return b

    def _fill_menu(self, m):
        act = lambda name: (lambda: self.actionRequested.emit(self.cell, name))  # noqa: E731
        code = self.cell.kind == "code"
        if code:
            m.addAction(native_text("Run\tCtrl+Enter"), lambda: self.runRequested.emit(self.cell, False))
            m.addAction("Run this and below", act("below"))
        else:
            m.addAction("Edit", self.part.edit)
        m.addSeparator()
        kind = m.addMenu("Cell type")
        group = QtGui.QActionGroup(kind)
        for key, label, keys in (("code", "Code", "Y"), ("markdown", "Text (Markdown)", "M")):
            a = kind.addAction(f"{label}\t{keys}", act("kind:" + key))
            a.setCheckable(True)
            a.setChecked(self.cell.kind == key)
            group.addAction(a)
        if self.cell.is_step or self.cell.is_view:
            m.addAction("Show as code cell", act("code"))
        if code and not (self.cell.is_step or self.cell.is_view):
            self._frames_menu(m.addMenu("Runs"))
        if self.cell.is_view:
            m.addAction("Save plot…", lambda: self.plot_panel.save_plot())
        if code:
            m.addAction("Clear output", act("clear"))
        m.addAction("Ask AI about this cell", act("ask")).setToolTip(
            "Open the AI chat with this cell's code in the question")
        m.addSeparator()
        m.addAction("Insert cell above\tA", act("above"))
        m.addAction("Insert cell below\tB", act("after"))
        m.addAction(native_text("Move up\tCtrl+Shift+Up"), act("up"))
        m.addAction(native_text("Move down\tCtrl+Shift+Down"), act("down"))
        m.addSeparator()
        m.addAction("Cut\tX", act("cut"))
        m.addAction("Copy\tC", act("copy"))
        m.addAction("Paste below\tV", act("paste:below"))
        m.addAction("Merge with the cell below\tShift+M", act("merge"))
        m.addSeparator()   # the destructive entry apart from the rest
        m.addAction("Delete\tD, D", act("delete"))

    def _plugin_menu_items(self, menu):
        """The "Notebook cell" entries of @menu_item plugins, fresh each time the menu opens."""
        for a in self._plugin_actions:
            menu.removeAction(a)
            a.deleteLater()
        from .window_plugins import plugin_host

        host = plugin_host(self)
        sep = menu.addSeparator()
        added = host.add_plugin_items(menu, "Notebook cell", target=self.cell) if host else []
        if added:
            menu.removeAction(added.pop())     # its closing separator: these end the menu
            self._plugin_actions = [sep, *added]
        else:
            menu.removeAction(sep)
            self._plugin_actions = []

    FRAMES = {"": ("Once", "Runs when you run the cell"),
              "each": ("Each frame", "The cell's code is a step: it runs at every frame with `frame` and `data`"),
              "all": ("All frames", "The cell's code is a step: it runs once with `frames` (every frame) and "
                                    "`data`, and its result is kept for every frame")}

    def _frames_menu(self, menu):
        """When the cell's code runs: once, or as a step at each frame or once over all frames."""
        group = QtGui.QActionGroup(menu)
        for key, (label, tip) in self.FRAMES.items():
            a = menu.addAction(label, lambda k=key: self.actionRequested.emit(self.cell, "frames:" + k))
            a.setCheckable(True)
            a.setChecked(self.cell.frames == key)
            a.setToolTip(tip)
            group.addAction(a)
        menu.setToolTipsVisible(True)
        return menu

    def frames_badge_button(self):
        """The cell's ``[each frame]`` / ``[all frames]`` tag; a click changes it."""
        label, tip = self.FRAMES[self.cell.frames]
        b = QtWidgets.QToolButton(text=label, objectName="cellFrames", toolTip=tip)
        b.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        b.setMenu(self._frames_menu(QtWidgets.QMenu(b)))
        return b

    def panels(self) -> list:
        """The live plots in this cell: a view cell's, and those of its ``show(pipe, ...)`` outputs."""
        live = [p for p, _ in self.outputs.panels] if isinstance(self.outputs, OutputArea) else []
        return ([self.part.plot_panel] if self.part.plot_panel is not None else []) + live

    def set_live_data(self, data, pipeline=None, force: bool = False):
        """The current frame for the live plots of ``show(pipe, ...)`` outputs (``force``: a new
        frame; else only plots that have none yet)."""
        self.part.set_live_data(data, pipeline, force)

    def source_edited(self):
        text = self.editor.toPlainText()
        if text != self.cell.source:  # not when the widget only shows the source
            self.cell.source = text
            self.notebook.dirty = True

    def mouseDoubleClickEvent(self, event):
        if self.cell.collapsed:
            self.set_collapsed(False)
        else:
            self.part.double_clicked()
        super().mouseDoubleClickEvent(event)

    def leave_editor(self):
        """Esc in the editor: the cell keeps the keyboard (command mode: Y, M, A, B, DD, X, C, V,
        Z, Shift+arrows, Enter), as in Jupyter."""
        self.part.left_editor()
        self.selected.emit(self.cell)
        self.setFocus()

    # Jupyter's command mode (the cell has the keyboard, not its editor): key -> NotebookView action
    COMMAND_KEYS = {QtCore.Qt.Key_Y: "kind:code", QtCore.Qt.Key_M: "kind:markdown",
                    QtCore.Qt.Key_A: "above", QtCore.Qt.Key_B: "after", QtCore.Qt.Key_D: "d",
                    QtCore.Qt.Key_X: "cut", QtCore.Qt.Key_C: "copy", QtCore.Qt.Key_V: "paste:below",
                    QtCore.Qt.Key_Z: "undelete", QtCore.Qt.Key_Up: "prev", QtCore.Qt.Key_K: "prev",
                    QtCore.Qt.Key_Down: "next", QtCore.Qt.Key_J: "next"}
    SHIFT_KEYS = {QtCore.Qt.Key_Up: "extend:up", QtCore.Qt.Key_K: "extend:up",
                  QtCore.Qt.Key_Down: "extend:down", QtCore.Qt.Key_J: "extend:down",
                  QtCore.Qt.Key_V: "paste:above", QtCore.Qt.Key_M: "merge",
                  QtCore.Qt.Key_Return: "run:advance", QtCore.Qt.Key_Enter: "run:advance"}

    def keyPressEvent(self, event):
        key, mods = event.key(), event.modifiers() & ~QtCore.Qt.KeypadModifier
        table = {QtCore.Qt.NoModifier: self.COMMAND_KEYS, QtCore.Qt.ShiftModifier: self.SHIFT_KEYS}.get(mods)
        if table is not None and key in table:
            self.actionRequested.emit(self.cell, table[key])
            return
        if key == QtCore.Qt.Key_O and mods in (QtCore.Qt.NoModifier, QtCore.Qt.ShiftModifier) \
                and isinstance(self.outputs, OutputArea):
            # Jupyter's O hides the outputs, Shift+O scrolls them or shows them whole
            self.outputs.toggle_scrolled() if mods else self.outputs.toggle_hidden()
            return
        if key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter) and mods == QtCore.Qt.ControlModifier:
            self.actionRequested.emit(self.cell, "run")   # runs the selected cells
            return
        if key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter) and not mods and self.editor is not None:
            self.part.enter()
            return
        super().keyPressEvent(event)

    # ----------------------------------------------------------- state
    def update_state(self, data=None):
        c = self.cell
        if self.started is not None or self.property("state") == "queued":
            self._set_run_button(False)
        self.counter.setText({"new": "", "stale": "·"}.get(c.state, str(c.count) if c.count else ""))
        self.counter.setToolTip({"new": "Not run yet", "stale": "Out of date: an earlier cell changed",
                                 "error": "Failed"}.get(c.state, f"Run {c.count}" if c.count else ""))
        self.setProperty("state", c.state)
        if self.outputs is None:   # a text cell
            return
        self.part.update_state(data)
        self._repolish()

    def show_live_outputs(self):
        """The outputs of this cell while it runs: everything for a code cell; for a step or a
        view cell what it printed, its errors and progress bars (its header or plot is the rest)."""
        self.outputs.set_outputs(self.part.live_outputs())

    def set_run_stopped(self, number: int | None, left: int = 0):
        """Say under this cell that a run stopped here with ``left`` cells not run (``number``:
        the cell's place in the notebook); None takes the note away."""
        if number is None:
            self.stop_strip.hide()
            return
        self.stop_label.setText(f"Run stopped at cell {number}. {left} cell{'s' if left != 1 else ''} below did not run.")
        self.stop_label.setToolTip(self.stop_label.text())
        self.stop_strip.show()

    def set_running(self, phase: str = "running", started: float | None = None):
        """Show that this cell runs now (``running``: a tinted card with a 2 px accent border, the
        run button turns into Interrupt with a turning ring, the counter counts the time) or waits
        for the cells before it (``queued``: a dashed border and ``*``, like Jupyter's queue)."""
        import time

        running = phase == "running"
        self._set_run_button(running, started if started is not None else time.monotonic())
        self.counter.setText(elapsed_text(time.monotonic() - self.started) if running else "*")
        self.counter.setToolTip("Running: the stop button above interrupts it" if running
                                else "Waiting for the cells before it")
        self.setProperty("state", phase)
        self._repolish()
        self.counter.repaint()

    def tick(self):
        """Advance the ring and the time of a running cell (the notebook's run timer)."""
        if self.started is None:
            return
        import time

        text = elapsed_text(time.monotonic() - self.started)
        if self.counter.text() != text:
            self.counter.setText(text)
        self.ring.update()

    def _set_run_button(self, running: bool, started: float | None = None):
        self.started = started if running else None
        name = "stop" if running else "play"
        self.run_button.setProperty("ewald_icon", name)
        self.run_button.setIcon(icon(name, TOKENS["accent"]))
        self.run_button.setToolTip("Interrupt: stop the running cell" if running else native_text("Run cell (Ctrl+Enter)"))
        self.ring.setGeometry(self.run_button.rect())
        self.ring.setVisible(running)

    def _run_clicked(self):
        if self.started is not None:
            self.actionRequested.emit(self.cell, "interrupt")
        else:
            self.runRequested.emit(self.cell, False)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.property("state") != "running":
            return
        # the style sheet tints the running cell; its border is drawn 2 px wide here, inside the
        # 1 px one, so the cell's contents do not shift when it starts (D72)
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setPen(QtGui.QPen(QtGui.QColor(TOKENS["accent"]), 2))
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawRoundedRect(QtCore.QRectF(self.rect()).adjusted(1, 1, -1, -1), 7.5, 7.5)
        p.end()

    def set_current(self, on: bool):
        self.setProperty("current", on)
        self._show_controls()
        self._repolish()

    def _repolish(self):
        chips = getattr(self.part, "chips", None)
        key = (self.property("state"), self.property("current"), self.property("selected"), self.property("flash"),
               chips.objectName() if chips is not None else None)
        if key == getattr(self, "_polished", None):
            return   # nothing the style sheet reads changed (e.g. a new frame during playback)
        self._polished = key
        for w in (self, chips):
            if w is not None:
                w.style().unpolish(w)
                w.style().polish(w)

    FLASH_MS = 1200

    def flash(self):
        """Light the cell up for a moment (a link in the AI chat led here)."""
        self.setProperty("flash", True)
        self._repolish()

        def off():
            self.setProperty("flash", False)
            self._repolish()
        QtCore.QTimer.singleShot(self.FLASH_MS, self, off)

    def set_selected(self, on: bool):
        """Part of a multi-cell selection (Shift+Up/Down, Shift+click)."""
        if bool(self.property("selected")) != on:
            self.setProperty("selected", on)
            self._repolish()

    # a press that no child takes (the gutter, the card's margins, titles and labels) selects the
    # cell, and pressing and moving drags it, or the selection it is part of (D87, D89, D90)
    _drag_start = None
    _select_on_release = False

    def mousePressEvent(self, event):
        if event.button() != QtCore.Qt.LeftButton:
            super().mousePressEvent(event)
            return
        self._drag_start = event.position().toPoint()
        self._select_on_release = False
        if event.modifiers() & QtCore.Qt.ShiftModifier:
            self.actionRequested.emit(self.cell, "extend:to")
            self.setFocus()
        elif self.property("selected"):
            self._select_on_release = True   # keep the selection: this press may drag all of it
        else:
            self.selected.emit(self.cell)
        event.accept()   # the moves come here, so a drag can start

    def mouseMoveEvent(self, event):
        if self._drag_start is None or \
                (event.position().toPoint() - self._drag_start).manhattanLength() < \
                QtWidgets.QApplication.startDragDistance():
            super().mouseMoveEvent(event)
            return
        self._drag_start = None
        self._select_on_release = False
        mime = QtCore.QMimeData()
        mime.setData(CELL_MIME, self.cell.id.encode())
        drag = QtGui.QDrag(self)
        drag.setMimeData(mime)
        view = self.parent()
        while view is not None and not hasattr(view, "drag_group"):
            view = view.parent()
        count = len(view.drag_group(self.cell)) if view is not None else 1
        drag.setPixmap(drag_pixmap(self.grab(), count))
        drag.setHotSpot(QtCore.QPoint(12, 12))
        drag.exec(QtCore.Qt.MoveAction)

    def mouseReleaseEvent(self, event):
        if self._select_on_release:
            self.selected.emit(self.cell)   # a click without a drag on a selected cell picks it alone
        self._drag_start = None
        self._select_on_release = False
        super().mouseReleaseEvent(event)


class PendingCell(QtWidgets.QWidget):
    """Stands in for the :class:`CellWidget` of a cell off screen in a long notebook, at about
    its height, until it scrolls into view (:meth:`ewald.gui.cell_list.CellList.build_visible`): opening a
    notebook of a few hundred cells built every widget at once, a second or two. It takes the
    calls a notebook makes on every widget and does nothing with them; the widget built later
    reads the cell's state itself."""

    pending = True
    editor = None
    plot_panel = None

    def __init__(self, cell: Cell, parent=None):
        super().__init__(parent)
        self.setObjectName("cellPending")
        self.cell = cell
        self.built_for = _shape(cell)
        self._built = (cell.title, cell.id)
        self._source = cell.source
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        self.setFixedHeight(estimated_height(cell))

    def fits(self, cell: Cell) -> bool:
        return (_same_shape(self.built_for, _shape(cell)) and self._built == (cell.title, cell.id)
                and self._source == cell.source)

    def set_collapsed(self, on: bool):
        self.cell.collapsed = bool(on)
        self.setFixedHeight(estimated_height(self.cell))

    def panels(self) -> list:
        return []

    def update_state(self, data=None):
        pass

    def set_live_data(self, data, pipeline=None, force: bool = False):
        pass

    def set_view_data(self, data, pipeline=None):
        pass

    def set_running(self, phase: str = "running", started: float | None = None):
        pass

    def set_run_stopped(self, number, left: int = 0):
        pass

    def set_current(self, on: bool):
        pass

    def set_selected(self, on: bool):
        pass

    def show_live_outputs(self):
        pass

    def tick(self):
        pass


def estimated_height(cell: Cell) -> int:
    """About how tall the :class:`CellWidget` of ``cell`` is, in pixels, without building it: its
    lines of code (the editor shows at most :data:`MAX_EDITOR_LINES`) and saved outputs. Only
    for the stand-in of a cell off screen, so a rough figure is fine."""
    line = 17
    if cell.collapsed:
        return line + 12
    lines = max(1, min(len(cell.source.splitlines()), MAX_EDITOR_LINES))
    h = lines * line + 20 + (24 if cell.title or cell.frames else 0)
    for out in cell.outputs:
        if out.kind == "image" or out.view is not None:
            h += 320
        elif isinstance(out.data, str):
            h += min(len(out.data.splitlines()), 20) * line + 8
        else:
            h += 3 * line
    if cell.is_view:
        h = max(h, 340)
    return h


def _shape(cell: Cell):
    """What a CellWidget was built for: a change means it has to be rebuilt."""
    return cell, cell.modifier, (cell.kind, cell.is_step, cell.is_view, cell.frames)


def _same_shape(a, b) -> bool:
    return a[0] is b[0] and a[1] is b[1] and a[2] == b[2]


def fill_view_menu(menu, data, add):
    """'+ Plot' entries: every data table and a histogram of every numeric particle property."""
    menu.clear()
    tables = list(data.tables) if data is not None else []
    for name in tables:
        menu.addAction(name, lambda n=name: add(table=n))
    if not tables:
        menu.addAction("No data tables yet: add an analysis step").setEnabled(False)
    hist = menu.addMenu("Histogram of")
    props = [k for k, v in data.particles.items() if v.ndim == 1 and v.dtype.kind in "biuf"] if data is not None else []
    for name in props:
        hist.addAction(name, lambda n=name: add(histogram=n))
    hist.setEnabled(bool(props))


# ---------------------------------------------------------------- one notebook
