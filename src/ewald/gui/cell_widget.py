"""One notebook cell in the window: :class:`CellWidget` (gutter, editor, step header, outputs)
with its result chips, and :class:`PendingCell`, the stand-in of a cell not built yet. What a
cell shows under its code (outputs, mini plots, live plots) is in :mod:`ewald.gui.cell_outputs`."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..notebook import Cell, Notebook, step_call
from . import header
from .cell_outputs import (  # noqa: F401  (the output widgets lived here before)
    _num_frames,
    _rich_label,
    _same_widget,
    _text_label,
    _update_widget,
    apply_view_args,
    FigureView,
    latex_png,
    live_plot,
    LIVE_PLOT_HEIGHT,
    MiniPlot,
    OutputArea,
    OutputRule,
    PlotCard,
    PlotSlot,
    progress_label,
    ProgressOutput,
    step_figures,
    svg_png,
)
from .code_editor import MAX_EDITOR_LINES, CodeEditor, mono_font
from .icons import icon
from .palette import native_text
from .theme import TOKENS


def _fmt(v) -> str:
    if isinstance(v, (float, np.floating)):
        return f"{v:.4g}"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    s = repr(v)
    return s if len(s) <= 24 else s[:22] + "…"


def result_chips(out: dict | None, data) -> list[str]:
    """Short texts for what a modifier did (from ``Modifier.last_output``)."""
    if not out:
        return []
    chips = []
    if out["count"] != out["count_before"]:
        d = out["count"] - out["count_before"]
        chips.append(f"{'+' if d > 0 else '−'}{abs(d):,} particles → {out['count']:,}")
    if out.get("selected") is not None:
        chips.append(f"{out['selected']:,} selected")
    chips += [f"+ {k}" for k in out["properties"] if k != "Selection"]
    for k in out["attributes"][:3]:
        v = None if data is None else data.attributes.get(k)
        chips.append(f"{k} = {_fmt(v)}" if np.isscalar(v) else k)
    chips += [f"table {k}" for k in out["tables"]]
    return chips


def result_plot(out: dict | None, data):
    """('bars', counts, label) for a new numeric property, ('line', x, y, label) for a new table, or None."""
    if not out or data is None:
        return None
    for k in out["properties"]:
        a = data.particles.get(k)
        if a is not None and a.ndim == 1 and a.dtype.kind in "iuf" and k != "Selection" and len(a):
            a = a[np.isfinite(a)] if a.dtype.kind == "f" else a
            if not len(a):
                continue
            if a.dtype.kind in "iu" and a.max() - min(a.min(), 0) <= 40:
                lo = min(int(a.min()), 0)  # counts from 0, so a single value is one bar among its peers
                counts = np.bincount((a - lo).astype(int))
                label = f"{k}: {a.min()} … {a.max()}"
            else:
                counts, edges = np.histogram(a, bins=24)
                label = f"{k}: {edges[0]:.3g} … {edges[-1]:.3g}"
            return ("bars", counts, label)
    for k in out["tables"]:
        t = data.tables.get(k)
        cols = [v for v in (t or {}).values() if isinstance(v, np.ndarray) and v.ndim == 1 and v.dtype.kind in "iuf"]
        if len(cols) >= 2:
            names = [n for n, v in t.items() if v is cols[0] or v is cols[1]]
            return ("line", cols[0], cols[1], f"{k}: {' vs '.join(names[::-1])}")
    return None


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
    edited = QtCore.Signal(object)               # a step's checkbox or a view's plot rewrote the cell
    # cell, 'up' | 'down' | 'delete' | 'code' | 'below' | 'clear' | 'kind:code' | 'kind:markdown' |
    # 'above' | 'after' (insert a code cell) | 'ask' | 'frames:...'
    actionRequested = QtCore.Signal(object, str)
    plotCreated = QtCore.Signal(object)          # a live plot of a show(pipe, ...) output

    def __init__(self, notebook: Notebook, cell: Cell, parent=None):
        super().__init__(parent)
        self.notebook = notebook
        self.cell = cell
        self.editor = None
        self.plot_panel = None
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
        outer.addLayout(right, 1)
        self.tools = QtWidgets.QWidget(objectName="cellTools")
        tools = QtWidgets.QHBoxLayout(self.tools)
        tools.setContentsMargins(0, 0, 0, 0)
        tools.setSpacing(0)
        tools.addWidget(self.fold_button)
        tools.addWidget(self._menu_button())
        outer.addWidget(self.tools, 0, QtCore.Qt.AlignTop)
        if cell.kind == "markdown":
            self.run_button.setVisible(False)
            self.counter.setVisible(False)
            self._build_markdown()
        elif cell.is_step:
            self._build_step()
        elif cell.is_view:
            self._build_view()
        else:
            self._build_code()
        self.update_state()
        self.set_collapsed(cell.collapsed)
        self._hovered = False
        self._show_controls()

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
            m.addAction("Edit", self.edit_markdown)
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

    def _frames_badge(self):
        """The cell's ``[each frame]`` / ``[all frames]`` tag; a click changes it."""
        label, tip = self.FRAMES[self.cell.frames]
        b = QtWidgets.QToolButton(text=label, objectName="cellFrames", toolTip=tip)
        b.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        b.setMenu(self._frames_menu(QtWidgets.QMenu(b)))
        return b

    def _build_code(self):
        tagged = self.cell.frames in ("each", "all")
        if self.cell.title or tagged:
            row = QtWidgets.QHBoxLayout()
            if self.cell.title:
                row.addWidget(QtWidgets.QLabel(self.cell.title, objectName="cellTitle"))
            if tagged:
                self.frames_badge = self._frames_badge()
                row.addWidget(self.frames_badge)
            row.addStretch()
            self.body.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        self.editor = CodeEditor(self.cell.source)
        self.editor.escaped.connect(self.leave_editor)
        self.editor.textChanged.connect(self._source_edited)
        self.editor.runRequested.connect(lambda adv: self.runRequested.emit(self.cell, adv))
        self.editor.focused.connect(lambda: self.selected.emit(self.cell))
        row.addWidget(self.editor, 1)
        self.body.addLayout(row)
        self.outputs = OutputArea()
        self.outputs.key = self.cell.id
        self.outputs.plotCreated.connect(self.plotCreated.emit)
        self.outputs.placeRequested.connect(self._place_output)
        self.body.addWidget(self.outputs)
        self.outputs.set_outputs(self.cell.outputs)

    def panels(self) -> list:
        """The live plots in this cell: a view cell's, and those of its ``show(pipe, ...)`` outputs."""
        live = [p for p, _ in self.outputs.panels] if isinstance(self.outputs, OutputArea) else []
        return ([self.plot_panel] if self.plot_panel is not None else []) + live

    def set_live_data(self, data, pipeline=None, force: bool = False):
        """The current frame for the live plots of ``show(pipe, ...)`` outputs (``force``: a new
        frame; else only plots that have none yet)."""
        self._update_figures(data)
        if not isinstance(self.outputs, OutputArea):
            return
        for slot in self.outputs.slots:
            slot.decide(data, pipeline)
        for p, args in self.outputs.panels:
            if force or p.data is None:
                p._applied = apply_view_args(p, args, data, pipeline, getattr(p, "_applied", None))

    def _update_figures(self, data):
        """The figures this cell's Python steps drew at this frame: an each-frame step's in the
        Plots panel (a thumbnail here), following the frame; an all-frames step's under the cell."""
        found = step_figures(self.cell, data) if self.cell.kind == "code" else {}
        slots = self.__dict__.setdefault("_figure_slots", {})
        if not found and not slots:
            return
        for key in [k for k in slots if k not in found]:
            slot = slots.pop(key)
            slot.release()
            slot.deleteLater()
        for key, (fig, each) in found.items():
            slot = slots.get(key)
            if slot is None:
                view_id = f"{self.cell.id}-" + "".join(c if c.isalnum() else "-" for c in key)
                slot = PlotSlot({}, fig.png, view_id, panel=FigureView(), title=key[len("Figure: "):])
                slot.placeRequested.connect(slot.place)   # the code says when it runs, not where: kept here
                self.body.addWidget(slot)
                slots[key] = slot
                slot.place(each)
            elif slot._pending:
                slot.place(each)
            slot.panel.set_png(fig.png)
            if slot.docked:
                slot.card.set_png(fig.png)

    def _source_edited(self):
        text = self.editor.toPlainText()
        if text != self.cell.source:  # not when the widget only shows the source
            self.cell.source = text
            self.notebook.dirty = True

    def _build_markdown(self):
        self.view = QtWidgets.QLabel(objectName="cellMarkdown")
        self.view.setTextFormat(QtCore.Qt.MarkdownText)
        self.view.setWordWrap(True)
        self.view.setText(self.cell.source or "*Empty text cell; double-click to edit*")
        self.view.setToolTip(native_text("Double-click to edit; Ctrl+Enter shows the text"))
        self.editor = CodeEditor(self.cell.source)
        self.editor.escaped.connect(self.leave_editor)
        self.editor.highlighter.setDocument(None)
        self.editor.setVisible(False)
        self.editor.textChanged.connect(self._source_edited)
        self.editor.runRequested.connect(lambda adv: self._render_markdown())
        row = QtWidgets.QHBoxLayout()
        col = QtWidgets.QVBoxLayout()
        col.addWidget(self.view)
        col.addWidget(self.editor)
        row.addLayout(col, 1)
        self.body.addLayout(row)
        self.outputs = None

    def mouseDoubleClickEvent(self, event):
        if self.cell.collapsed:
            self.set_collapsed(False)
        elif self.cell.kind == "markdown":
            self.edit_markdown()
        super().mouseDoubleClickEvent(event)

    def edit_markdown(self):
        self.view.setVisible(False)
        self.editor.setVisible(True)
        self.editor.setFocus()

    def leave_editor(self):
        """Esc in the editor: the cell keeps the keyboard (command mode: Y, M, A, B, DD, X, C, V,
        Z, Shift+arrows, Enter), as in Jupyter."""
        if self.cell.kind == "markdown":
            self._render_markdown()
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
            if self.cell.kind == "markdown":
                self.edit_markdown()
            elif self.editor.isVisible():
                self.editor.setFocus()
            return
        super().keyPressEvent(event)

    def _render_markdown(self):
        self.view.setText(self.cell.source or "*Empty text cell; double-click to edit*")
        self.editor.setVisible(False)
        self.view.setVisible(True)

    def _build_step(self):
        mod = self.cell.modifier
        head = QtWidgets.QHBoxLayout()
        head.setSpacing(6)
        self.enabled_box = QtWidgets.QCheckBox(toolTip="Enabled")
        self.enabled_box.setChecked(mod is None or mod.enabled)
        self.enabled_box.toggled.connect(self._toggle_enabled)
        self.enabled_box.setEnabled(mod is not None)
        head.addWidget(self.enabled_box)
        name = mod.name if mod is not None else _call_name(self.cell.source)
        self.title = QtWidgets.QLabel(name, objectName="stepTitle")
        head.addWidget(self.title)
        badge = _badge(mod)
        if badge:
            head.addWidget(QtWidgets.QLabel(badge, objectName="stepBadge"))
        head.addStretch()
        self.timing = QtWidgets.QLabel(objectName="muted")
        head.addWidget(self.timing)
        self.code_button = QtWidgets.QToolButton(text="Python", checkable=True, objectName="segment")
        self.code_button.toggled.connect(self.show_code)
        head.addWidget(self.code_button)
        self.body.addLayout(head)
        self.summary = QtWidgets.QLabel(objectName="stepSummary")
        self.summary.setFont(mono_font())
        self.summary.setWordWrap(True)
        self.body.addWidget(self.summary)
        self.editor = CodeEditor(self.cell.source)
        self.editor.escaped.connect(self.leave_editor)
        self.editor.setVisible(False)
        self.editor.textChanged.connect(self._source_edited)
        self.editor.runRequested.connect(lambda adv: self.runRequested.emit(self.cell, adv))
        self.editor.focused.connect(lambda: self.selected.emit(self.cell))
        self.body.addWidget(self.editor)
        res = QtWidgets.QHBoxLayout()
        self.chips = QtWidgets.QLabel(objectName="stepResult")
        self.chips.setWordWrap(True)
        res.addWidget(self.chips, 1)
        self.plot = MiniPlot()
        res.addWidget(self.plot, 0, QtCore.Qt.AlignRight)
        self.body.addLayout(res)
        self.outputs = OutputArea()  # errors of the step's own code
        self.body.addWidget(self.outputs)
        self.outputs.set_outputs([o for o in self.cell.outputs if o.kind == "error"])
        if mod is None and self.cell.state in ("new", "stale"):
            self.code_button.setChecked(True)

    def _build_view(self):
        head = QtWidgets.QHBoxLayout()
        head.addWidget(QtWidgets.QLabel("View", objectName="stepTitle"))
        head.addWidget(QtWidgets.QLabel("linked to the 3D view", objectName="muted"))
        head.addStretch()
        self.code_button = QtWidgets.QToolButton(text="Python", checkable=True, objectName="segment")
        self.code_button.toggled.connect(lambda on: self.editor.setVisible(on))
        head.addWidget(self.code_button)
        self.body.addLayout(head)
        self.editor = CodeEditor(self.cell.source)
        self.editor.escaped.connect(self.leave_editor)
        self.editor.setVisible(False)
        self.editor.textChanged.connect(self._source_edited)
        self.editor.runRequested.connect(lambda adv: self.runRequested.emit(self.cell, adv))
        self.editor.focused.connect(lambda: self.selected.emit(self.cell))
        self.body.addWidget(self.editor)
        png = next((o.data for o in self.cell.outputs if o.kind == "image" and o.view is not None), None)
        self.plot_slot = PlotSlot(self.cell.view or {}, png, self.cell.id)
        self.plot_slot.placeRequested.connect(self._place_view)
        self.plot_panel = self.plot_slot.panel
        for combo in (self.plot_panel.table, self.plot_panel.column, self.plot_panel.hist):
            combo.currentTextChanged.connect(self._view_changed)
        self.plot_panel.viewChanged.connect(self._view_changed)
        self.body.addWidget(self.plot_slot)
        self.outputs = OutputArea(live=False)  # errors (and a saved image until run): the plot replaces it
        self.body.addWidget(self.outputs)
        self._applying = False

    def set_view_data(self, data, pipeline=None):
        """Give a view cell's plot the current frame and select what its ``show(...)`` names."""
        args = dict(self.cell.view or {})
        if args.get("panel") != self.plot_slot.args.get("panel"):   # panel= edited in the code
            self.plot_slot.args = args
            self.plot_slot.decide(data, pipeline, force=True)
        else:
            self.plot_slot.decide(data, pipeline)
        self._applying = True
        try:
            self._applied_view = apply_view_args(self.plot_panel, self.cell.view or {}, data, pipeline,
                                                 getattr(self, "_applied_view", None))
        finally:
            self._applying = False

    def _view_changed(self, *_):
        if self._applying or self.plot_panel is None:
            return
        p = self.plot_panel
        hist = p.hist.currentText() or None
        y = p.column.currentText()
        kw = {"histogram": hist, "table": None if hist else (p.table.currentText() or None),
              "y": None if hist or y in ("", "(all)") or not p.column.isEnabled() else y}
        kw["xlim"], kw["ylim"] = (None if lim is None else tuple(float(f"{v:.4g}") for v in lim)
                                  for lim in p.view_limits())
        self._applied_view = (kw["xlim"], kw["ylim"])
        old = self.cell.source
        self.notebook.update_view(self.cell, **kw)  # other arguments (frame, bins) stay
        if self.cell.source != old:
            self.editor.blockSignals(True)
            self.editor.setPlainText(self.cell.source)
            self.editor.blockSignals(False)
            self.edited.emit(self.cell)

    def _place_view(self, docked: bool):
        """The view cell's plot moves (its menu): ``panel=`` goes into its ``show(...)`` call."""
        self.notebook.update_view(self.cell, panel=docked)
        self.plot_slot.args = dict(self.cell.view or {})
        self._source_rewritten()
        self.plot_slot.place(docked)

    def _place_output(self, k: int, docked: bool):
        """The k-th live plot under a code cell moves: ``panel=`` goes into the k-th ``show(...)``
        call when the cell's calls and plots match one to one (else only this run's plot moves)."""
        from ..views import set_keyword

        slot = self.outputs.slots[k]
        slot.args["panel"] = docked
        live = [o for o in self.cell.outputs if o.kind == "image" and o.view is not None]
        if k < len(live):
            live[k].view["panel"] = docked     # kept with the outputs (.ipynb, .ewd)
        calls = _show_calls(self.cell.source)
        new = set_keyword(self.cell.source, "panel", docked, index=k) if calls == len(live) else None
        if new is not None and new != self.cell.source:
            self.cell.source = new
            self.notebook.dirty = True
            self._source_rewritten()
        slot.place(docked)

    def _source_rewritten(self):
        if self.editor is not None and self.editor.toPlainText() != self.cell.source:
            self.editor.blockSignals(True)
            self.editor.setPlainText(self.cell.source)
            self.editor.blockSignals(False)
        self.edited.emit(self.cell)

    def show_code(self, on: bool = True):
        """Show or hide a step cell's Python (+ Step and View › Edit step open it)."""
        self.code_button.blockSignals(True)
        self.code_button.setChecked(on)
        self.code_button.blockSignals(False)
        if on and not self.editor.isVisible():
            self.editor.setPlainText(self.cell.source)
        self.editor.setVisible(on)
        self.summary.setVisible(not on)   # the one-line summary would repeat the code shown under it

    def _toggle_enabled(self, on):
        mod = self.cell.modifier
        if mod is not None and mod.enabled != on:
            mod.enabled = on
            self.notebook.update_step(self.cell)
            self.edited.emit(self.cell)

    # ----------------------------------------------------------- state
    def update_state(self, data=None):
        c = self.cell
        if self.started is not None or self.property("state") == "queued":
            self._set_run_button(False)
        self.counter.setText({"new": "", "stale": "·"}.get(c.state, str(c.count) if c.count else ""))
        self.counter.setToolTip({"new": "Not run yet", "stale": "Out of date: an earlier cell changed",
                                 "error": "Failed"}.get(c.state, f"Run {c.count}" if c.count else ""))
        self.setProperty("state", c.state)
        if c.kind == "markdown":
            return
        if c.is_view:  # the plot replaces show()'s image, except for results saved in the file
            self.plot_slot.card.set_png(next((o.data for o in c.outputs if o.kind == "image" and o.view is not None), None))
            self.outputs.set_outputs(c.outputs if c.state == "new" else [o for o in c.outputs if o.kind == "error"])
            self._repolish()
            return
        if not c.is_step:
            self.outputs.set_outputs(c.outputs + self._step_errors())
            self._repolish()
            return
        mod = c.modifier
        if mod is not None:
            params = ", ".join(f"{k}={_fmt(v)}" for k, v in mod.parameters().items() if k not in ("source", "params"))
            self.summary.setText(params or "no parameters")
            if mod.status:
                self.timing.setText("error")
                self.chips.setText(mod.status)
                self.chips.setObjectName("stepError")
            else:
                t = mod.last_time
                self.timing.setText("" if t is None or not mod.enabled else (f"{t * 1000:.0f} ms" if t >= 0.001 else "<1 ms"))
                self.chips.setObjectName("stepResult")
                self.chips.setText("   ".join(result_chips(mod.last_output, data)) if mod.enabled else "disabled")
            plot = result_plot(mod.last_output, data) if mod.enabled and not mod.status else None
            if plot and plot[0] == "bars":
                self.plot.set_bars(plot[1], plot[2])
            elif plot:
                self.plot.set_line(plot[1], plot[2], plot[3])
            self.plot.setVisible(plot is not None)
            if self.editor is not None and not self.editor.isVisible() and self.editor.toPlainText() != c.source:
                self.editor.blockSignals(True)
                self.editor.setPlainText(c.source)
                self.editor.blockSignals(False)
        else:
            self.summary.setText(c.source.splitlines()[-1] if c.source else "")
            self.chips.setText("")
            self.plot.setVisible(False)
        self.chips.setVisible(bool(self.chips.text()))   # an empty result line would leave a gap
        self.outputs.set_outputs([o for o in c.outputs if o.kind == "error"])
        self._repolish()

    def _step_errors(self) -> list:
        """The error of the step an ``[each frame]`` / ``[all frames]`` cell added, at this frame
        (the same Output object while the message stays, so the output is not rebuilt per frame)."""
        c = self.cell
        if not c.frames:
            return []
        status = next((m.status for m in c.added if getattr(m, "status", None)), None) or \
            next((s.get("status") for s in c.steps if s.get("status")), None)
        if not status:
            return []
        if getattr(self, "_status_output", None) is None or self._status_output.data != status:
            from ..notebook import Output

            self._status_output = Output("error", status)
        return [self._status_output]

    def show_live_outputs(self):
        """The outputs of this cell while it runs: everything for a code cell; for a step or a
        view cell what it printed, its errors and progress bars (its header or plot is the rest)."""
        c = self.cell
        outs = list(c.outputs)
        if c.is_step or c.is_view:
            outs = [o for o in outs if o.kind in ("text", "error") or (o.kind == "rich" and o.display_id)]
        self.outputs.set_outputs(outs)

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
        chips = self.chips if self.cell.is_step else None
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


def _show_calls(source: str) -> int:
    """How many ``show(<name>, ...)`` calls ``source`` has (0 when it does not parse)."""
    import ast

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return 0
    return sum(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "show"
               and bool(n.args) and isinstance(n.args[0], ast.Name) for n in ast.walk(tree))


def _same_shape(a, b) -> bool:
    return a[0] is b[0] and a[1] is b[1] and a[2] == b[2]


def _badge(mod) -> str:
    if mod is None:
        return ""
    from .. import modifiers as mods
    from ..pipeline import PythonModifier

    if isinstance(mod, (PythonModifier, mods.PythonScript)):
        return "Python"
    if type(mod).__name__ not in mods.__all__:
        return "plugin"
    return ""


def _call_name(source: str) -> str:
    arg = step_call(source)
    if arg is not None:
        import ast

        return ast.unparse(arg).split("(")[0]
    return "Step"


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
