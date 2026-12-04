"""The 3D view's floating controls: the view bar chips over the top, the tool rail at the side, their
fold-into-More menus and where they sit (D60). Mixed into :class:`ewald.gui.viewport.Viewport`."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from . import header
from .palette import native_text
from .style import STYLE_PRESETS


def _button(text, tip, checkable=False, parent=None):
    b = QtWidgets.QToolButton(parent)
    b.setText(text)
    b.setToolTip(tip)
    b.setCheckable(checkable)
    b.setAutoRaise(True)
    return b


class HudMixin:
    """The view bar, the tool rail and their More menus of a :class:`~ewald.gui.viewport.Viewport`."""

    def _chip(self, name, vertical=False):
        chip = QtWidgets.QFrame(self, objectName="hudChip")
        chip.setProperty("hudName", name)
        chip.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        chip.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        lay = (QtWidgets.QVBoxLayout if vertical else QtWidgets.QHBoxLayout)(chip)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.setSpacing(2)
        lay.setSizeConstraint(QtWidgets.QLayout.SetFixedSize)   # the chip is as large as what it shows
        return chip, lay

    @staticmethod
    def _divider(lay, vertical=False):
        d = QtWidgets.QFrame(objectName="hudDivider")
        if vertical:
            d.setFixedHeight(1)
        else:
            d.setFixedSize(1, 16)
        lay.addWidget(d, 0, QtCore.Qt.AlignCenter)
        return d

    def _build_viewbar(self):
        """The two top chips: view directions and rotations (left), projection, style and Fit (right)."""
        view, lay = self._chip("view")
        self.axis_buttons = {}
        for axis in self.AXES:
            b = _button(axis, f"Look along {axis}")
            b.setObjectName("hudAxis")
            b.clicked.connect(lambda _=False, ax=axis: self.view_along(ax))
            lay.addWidget(b)
            self.axis_buttons[axis] = b
        self.axis_more = self._menu_button("chevron_down", "Look along a reciprocal axis", "hudChevron")
        for axis in ("a*", "b*", "c*"):
            self.axis_more.menu().addAction(f"Look along {axis}", lambda ax=axis: self.view_along(ax))
        lay.addWidget(self.axis_more)
        self.axis_menu = self._menu_button("chevron_down", "Look along a cell axis", "hudAxisMenu")
        self.axis_menu.setText("a")
        self.axis_menu.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.axis_menu.setLayoutDirection(QtCore.Qt.RightToLeft)   # the chevron after the letter
        self.axis_menu.setIconSize(QtCore.QSize(12, 12))
        for axis in self.AXES:
            self.axis_menu.menu().addAction(f"Look along {axis}", lambda ax=axis: self.view_along(ax))
        lay.addWidget(self.axis_menu)
        self._rotate_divider = self._divider(lay)
        self.rotations = (
            ("arrow_left", "Rotate left", "Rotate one step (Preferences › 3D view) left", ("azimuth", -1)),
            ("arrow_right", "Rotate right", "Rotate one step right about the screen vertical", ("azimuth", 1)),
            ("arrow_up", "Tilt up", "Tilt up one step", ("elevation", 1)),
            ("arrow_down", "Tilt down", "Tilt down one step", ("elevation", -1)),
            ("roll", "Roll", "Roll one step in the screen plane", ("roll", 1)))
        self.rotate_buttons = []
        for name, _label, tip, (kind, sign) in self.rotations:
            b = header.button(name, tip)
            b.clicked.connect(lambda _=False, k=kind, s=sign: self.rotate(k, s * self.rotation_step))
            lay.addWidget(b)
            self.rotate_buttons.append(b)
        self.rotate_menu = self._menu_button("roll", "Rotate or tilt one step", "hudMenu")
        self._add_rotations(self.rotate_menu.menu())
        lay.addWidget(self.rotate_menu)

        display, lay = self._chip("display")
        self.ortho_button = _button("Ortho", "Orthographic / perspective projection", True)
        self.ortho_button.setChecked(True)
        self.ortho_button.toggled.connect(self.set_ortho)
        lay.addWidget(self.ortho_button)
        self.style_combo = QtWidgets.QComboBox(objectName="hudCombo", toolTip="Style")
        self.style_combo.addItems(list(STYLE_PRESETS))
        self.style_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        self.style_combo.setCurrentText(self.style.preset)
        self.style_combo.currentTextChanged.connect(self._preset)
        lay.addWidget(self.style_combo)
        self.more_button = self._menu_button("more", "More view controls", "hudMenu")
        self.more_button.menu().aboutToShow.connect(self._fill_more_menu)
        lay.addWidget(self.more_button)
        fit = _button("Fit", native_text("Zoom to fit (Ctrl+0)"))
        fit.setProperty("ewald_icon", "fit")
        fit.clicked.connect(self.zoom_fit)
        lay.addWidget(fit)
        self.fit_button = fit
        self.styled_buttons.append((fit, False))
        self.hud_level = None
        self._view_chip, self._display_chip = view, display
        self._set_hud_level(0, view, display)
        return view, display

    def _menu_button(self, icon_name, tip, name):
        """A chip button that opens a menu at once (folded axes, rotations, ⋯)."""
        b = QtWidgets.QToolButton(toolTip=tip, autoRaise=True, objectName=name)
        b.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        b.setMenu(QtWidgets.QMenu(b))
        if icon_name:
            from .icons import icon

            b.setProperty("ewald_icon", icon_name)
            b.setIcon(icon(icon_name))
            b.setIconSize(QtCore.QSize(header.ICON, header.ICON))
            b.setToolButtonStyle(QtCore.Qt.ToolButtonIconOnly)
        return b

    def _add_rotations(self, menu):
        for _name, label, tip, (kind, sign) in self.rotations:
            a = menu.addAction(label, lambda k=kind, s=sign: self.rotate(k, s * self.rotation_step))
            a.setToolTip(tip)

    def _hud_shown(self, level: int) -> dict:
        """Which top-chip widgets fold level ``level`` shows (the others are always shown)."""
        shown = {self.axis_buttons[b]: level < 2 for b in ("a", "b", "c")}
        shown.update({self.axis_buttons[b]: level < 1 for b in ("a*", "b*", "c*")})
        shown.update({b: level < 1 for b in self.rotate_buttons})
        shown.update({self.axis_more: level == 1, self.axis_menu: level >= 2,
                      self.rotate_menu: level in (1, 2), self._rotate_divider: level < 3,
                      self.style_combo: level < 2, self.ortho_button: level < 3,
                      self.more_button: level >= 2})
        return shown

    def _set_hud_level(self, level: int, view=None, display=None):
        """Show the top chips at fold ``level`` (an index into ``HUD_LEVELS``)."""
        if level == self.hud_level:
            return
        self.hud_level = level
        for w, on in self._hud_shown(level).items():
            w.setVisible(on)
        for chip in (view or self._viewbar, display or self._displaybar):
            chip.layout().activate()
            chip.adjustSize()

    @staticmethod
    def _chip_width(chip, shown: dict) -> int:
        """The width ``chip`` would have with the widgets in ``shown`` shown or hidden, worked
        out from size hints: showing and hiding the buttons to measure took 70 ms per fold
        level on Windows (setVisible), on every resize."""
        lay = chip.layout()
        widths = []
        for i in range(lay.count()):
            w = lay.itemAt(i).widget()
            if w is None or not shown.get(w, not w.isHidden()):
                continue
            hint = w.sizeHint()
            widths.append(min(max(hint.width() if hint.isValid() else 0, w.minimumWidth()), w.maximumWidth()))
        m, frame = lay.contentsMargins(), chip.contentsMargins()
        return (sum(widths) + lay.spacing() * max(0, len(widths) - 1) + m.left() + m.right()
                + frame.left() + frame.right())

    def hud_width(self, level: int) -> int:
        """The width the two top chips need at fold ``level``, with their margins."""
        shown = self._hud_shown(level)
        width = (self._chip_width(self._viewbar, shown) + self._chip_width(self._displaybar, shown)
                 + 3 * self.HUD_MARGIN)
        if not self.hud_overlay:
            width -= self.HUD_MARGIN   # the strip has no gap at its right edge
        return width

    def _fit_hud(self, width: int):
        """Fold the top chips just enough to fit ``width``."""
        level = next((i for i in range(len(self.HUD_LEVELS)) if self.hud_width(i) <= width),
                     len(self.HUD_LEVELS) - 1)
        self._set_hud_level(level)

    def _fill_more_menu(self):
        """The ⋯ menu of the folded chips: what they have no room for now."""
        menu = self.more_button.menu()
        menu.clear()
        if not self.rotate_menu.isVisible():
            self._add_rotations(menu.addMenu("Rotate"))
        if not self.ortho_button.isVisible():
            ortho = menu.addAction("Orthographic projection")
            ortho.setCheckable(True)
            ortho.setChecked(self.ortho_button.isChecked())
            ortho.toggled.connect(self.ortho_button.setChecked)
        style = menu.addMenu("Style")
        for name in STYLE_PRESETS:
            a = style.addAction(name, lambda n=name: self.style_combo.setCurrentText(n))
            a.setCheckable(True)
            a.setChecked(name == self.style_combo.currentText())

    def _build_rail(self):
        """The tool chip on the left: orbit, pick, measure, bond tools, and Clear."""
        rail, lay = self._chip("tools", vertical=True)
        self._rail = rail
        group = QtWidgets.QButtonGroup(self)
        group.setExclusive(True)
        self.tool_buttons = {}
        for key, label, tip in self.TOOLS:
            b = _button(label, tip, True)
            b.setProperty("ewald_icon", key)
            b.clicked.connect(lambda _=False, k=key: self.set_tool(k))
            group.addButton(b)
            lay.addWidget(b)
            self.tool_buttons[key] = b
            self.styled_buttons.append((b, False))
        self.tool_buttons["orbit"].setChecked(True)
        self.rail_more = _button("More", "More tools", True)
        self.rail_more.setProperty("ewald_icon", "more")
        self.rail_more.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.rail_more.setMenu(QtWidgets.QMenu(self.rail_more))
        self.rail_more.menu().aboutToShow.connect(self._fill_rail_menu)
        self.rail_more.menu().aboutToHide.connect(self._update_rail_more)
        lay.addWidget(self.rail_more)
        self.styled_buttons.append((self.rail_more, False))
        self._clear_divider = self._divider(lay, vertical=True)
        clear = _button("Clear", "Clear picks and measurements")
        clear.setProperty("ewald_icon", "clear")
        clear.clicked.connect(self.clear_picks)
        lay.addWidget(clear)
        self.clear_button = clear
        self.styled_buttons.append((clear, False))
        self.rail_tools = len(self.TOOLS)   # tools shown on the chip, the others are under ⋯
        self._set_rail_tools(len(self.TOOLS), True)
        return rail

    def _set_rail_tools(self, shown: int, clear: bool):
        """Show the first ``shown`` tools (and Clear if ``clear``) on the tool chip, the rest under ⋯."""
        self.rail_tools = shown
        for i, key in enumerate(self.tool_buttons):
            self.tool_buttons[key].setVisible(i < shown)
        self.clear_button.setVisible(clear)
        self._clear_divider.setVisible(clear)
        self.rail_more.setVisible(shown < len(self.TOOLS) or not clear)
        self._update_rail_more()
        self._rail.layout().activate()
        self._rail.adjustSize()

    def _update_rail_more(self):
        """⋯ looks checked while the current tool is one of those folded into it."""
        if hasattr(self, "rail_more"):
            self.rail_more.setChecked(self.tool in [k for k, *_ in self.TOOLS[self.rail_tools:]])

    def _fit_rail(self, height: int):
        """Fold the tool chip's last tools (Clear first) into ⋯ until the rest fit ``height``."""
        lay = self._rail.layout()
        m = lay.contentsMargins()
        step = max(max(b.sizeHint().height(), b.minimumHeight()) for b in self.tool_buttons.values()) + lay.spacing()
        room = height - m.top() - m.bottom() + lay.spacing()
        n = len(self.TOOLS)
        if n * step + step + lay.spacing() + 1 <= room:      # all tools, a divider and Clear
            self._set_rail_tools(n, True)
        else:
            self._set_rail_tools(max(1, min(n - 1, room // step - 1)), False)   # one slot for ⋯

    def _fill_rail_menu(self):
        menu = self.rail_more.menu()
        menu.clear()
        for key, label, tip in self.TOOLS[self.rail_tools:]:
            a = menu.addAction(label, lambda k=key: self.set_tool(k))
            a.setToolTip(tip)
            a.setCheckable(True)
            a.setChecked(key == self.tool)
        if not self.clear_button.isVisible():
            menu.addSeparator()
            menu.addAction("Clear picks and measurements", self.clear_picks)

    def hud_insets(self) -> tuple[int, int]:
        """(left, top) px of the 3D view the chips cover; 2D overlays drawn in the view start below and
        right of them. Zero when the chips sit around the view (``hud_overlay`` False)."""
        if not self.hud_overlay:
            return 0, 0
        top = max(self._viewbar.sizeHint().height(), self._displaybar.sizeHint().height())
        return self._rail.sizeHint().width() + self.HUD_MARGIN, top + self.HUD_MARGIN

    def _place_hud(self):
        """Fold the chips to the 3D view's size and put them over its corners."""
        if not self.hud_overlay:
            self._fit_hud(self.width())
            self._fit_rail(max(0, self.height() - self._viewbar.sizeHint().height() - 3 * self.HUD_MARGIN))
            return
        r = self.rect()
        m = self.HUD_MARGIN
        self._fit_hud(r.width())
        self._viewbar.move(r.left() + m, r.top() + m)
        self._displaybar.move(r.right() + 1 - m - self._displaybar.sizeHint().width(), r.top() + m)
        top = r.top() + 2 * m + self._viewbar.sizeHint().height()
        # the orientation axes take the bottom left fifth of the view (pyvista's add_axes)
        bottom = r.bottom() + 1 - (round(0.2 * r.height()) if self.show_axes else m)
        self._fit_rail(max(0, bottom - top))
        self._rail.move(r.left() + m, top)
        for chip in (self._viewbar, self._displaybar, self._rail):
            chip.raise_()
