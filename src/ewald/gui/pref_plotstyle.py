"""The Plots page of Preferences: the plot style form over user.mplstyle, presets, preview."""
from __future__ import annotations

import os

from PySide6 import QtCore, QtWidgets


class PlotStylePage:
    """Preferences › Plots style file form (mixin of PreferencesDialog)."""

    # ---------------------------------------------------------------- plot style file
    def _style_rows(self, rows):
        """Plots › Style file: the common keys of the user's ``.mplstyle`` as a form, read from
        the file when the dialog opens (and again when the file changed while it was open);
        Apply writes back only the rows that changed. Open as text edits the file itself."""
        from .. import plotstyle

        self.style_widgets = {}
        row = self._row_frame(rows)
        grid = QtWidgets.QGridLayout(row)
        grid.setContentsMargins(16, 12, 16, 12)
        grid.setHorizontalSpacing(16)
        text = QtWidgets.QVBoxLayout()
        text.setSpacing(2)
        text.addWidget(QtWidgets.QLabel("Preset", objectName="rowLabel"))
        text.addWidget(QtWidgets.QLabel("Column width, type and line weights to start from; the rows below "
                                        "and the file show what it sets.", objectName="rowHelp", wordWrap=True))
        grid.addLayout(text, 0, 0)
        self.style_preset = QtWidgets.QComboBox()
        self._fill_presets()
        self.style_preset.setFixedWidth(self.EDITOR_WIDTH)
        self.style_preset.currentIndexChanged.connect(self._preview_preset)
        grid.addWidget(self.style_preset, 0, 1, QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        grid.setColumnStretch(0, 1)
        for f in plotstyle.FORM:
            row = self._row_frame(rows)
            grid = QtWidgets.QGridLayout(row)
            grid.setContentsMargins(16, 12, 16, 12)
            grid.setHorizontalSpacing(16)
            text = QtWidgets.QVBoxLayout()
            text.setSpacing(2)
            text.addWidget(QtWidgets.QLabel(f.label, objectName="rowLabel", toolTip=", ".join(f.keys)))
            if f.help:
                text.addWidget(QtWidgets.QLabel(f.help, objectName="rowHelp", wordWrap=True))
            grid.addLayout(text, 0, 0)
            w = self._style_editor(f)
            grid.addWidget(w, 0, 1, QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            grid.setColumnStretch(0, 1)
            self.style_widgets[f.label] = w
        row = self._row_frame(rows)
        lay = QtWidgets.QHBoxLayout(row)
        lay.setContentsMargins(16, 10, 16, 10)
        text = QtWidgets.QVBoxLayout()
        text.setSpacing(2)
        text.addWidget(QtWidgets.QLabel("matplotlib style file", objectName="rowLabel"))
        text.addWidget(QtWidgets.QLabel(
            "The source of the rows above, drawn over the publication style in the Plots panel, notebook "
            "cells and the console; every other rcParam goes here. On screen the UI theme keeps the "
            "background and text colors.", objectName="rowHelp", wordWrap=True))
        self.style_path_label = QtWidgets.QLabel(str(plotstyle.user_style_path()), objectName="mono")
        self.style_path_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.style_path_label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        text.addWidget(self.style_path_label)
        self.style_problems = QtWidgets.QLabel(objectName="cellError", wordWrap=True)
        self.style_problems.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.style_problems.hide()
        text.addWidget(self.style_problems)
        lay.addLayout(text, 1)
        self.style_open = QtWidgets.QPushButton("Open as text", objectName="secondary",
                                                toolTip="Edit the style file in your text editor")
        self.style_open.clicked.connect(self.open_style_file)
        self.style_save = QtWidgets.QPushButton("Save as preset…", objectName="secondary",
                                                toolTip="Keep the style file as a preset of your own")
        self.style_save.clicked.connect(lambda: self.save_style_preset())
        buttons = QtWidgets.QVBoxLayout()
        buttons.addWidget(self.style_open)
        buttons.addWidget(self.style_save)
        buttons.addStretch()
        lay.addLayout(buttons)
        self._load_style_form()

    def _fill_presets(self):
        """The built-in presets, then the ones you saved (``<config dir>/plots/<name>.mplstyle``)."""
        from .. import plotstyle

        combo = self.style_preset
        combo.blockSignals(True)
        combo.clear()
        for key, preset in plotstyle.PRESETS.items():
            combo.addItem(preset["label"], key)
        mine = plotstyle.user_presets()
        if mine:
            combo.insertSeparator(combo.count())
            for key, path in mine.items():
                combo.addItem(path.stem, key)
                combo.setItemData(combo.count() - 1, str(path), QtCore.Qt.ToolTipRole)
        combo.blockSignals(False)

    def save_style_preset(self, name: str | None = None) -> bool:
        """Apply the form, then keep the style file as a preset named ``name`` (asked for)."""
        from .. import plotstyle

        if name is None:
            name, ok = QtWidgets.QInputDialog.getText(self, "Save as preset", "Preset name:")
            if not ok:
                return False
        if not self._save_style_form():
            return False
        try:
            plotstyle.save_preset(name)
        except (ValueError, OSError) as exc:
            self._style_say([str(exc)])
            return False
        self._fill_presets()
        self._load_style_form()
        return True

    def _style_editor(self, f):
        default = f.default()
        if f.kind == "float":
            w = QtWidgets.QDoubleSpinBox(minimum=0.0, maximum=72.0, decimals=2, singleStep=0.25, suffix=" pt")
            w.setSpecialValueText(f"Default ({default:g} pt)")
            w.setAlignment(QtCore.Qt.AlignRight)
            w.setFixedWidth(140)
            return w
        if f.kind in ("choice", "bool"):
            w = QtWidgets.QComboBox()
            items = [(c, c) for c in f.choices] if f.kind == "choice" else [("On", True), ("Off", False)]
            shown = dict((v, t) for t, v in items).get(default, default)
            w.addItem(f"Default ({shown})", None)
            for label, value in items:
                w.addItem(label, value)
            w.setFixedWidth(self.EDITOR_WIDTH)
            return w
        w = QtWidgets.QLineEdit(objectName="field", placeholderText=f"Default: {default}")
        w.setToolTip(f"Default: {default}")
        w.setFixedWidth(self.EDITOR_WIDTH)
        return w

    def _style_value(self, f):
        w = self.style_widgets[f.label]
        if isinstance(w, QtWidgets.QLineEdit):
            return w.text().strip() or None
        if isinstance(w, QtWidgets.QDoubleSpinBox):
            return w.value() or None
        return w.currentData()

    def _set_style_value(self, f, value):
        w = self.style_widgets[f.label]
        if isinstance(w, QtWidgets.QLineEdit):
            w.setText("" if value is None else str(value))
        elif isinstance(w, QtWidgets.QDoubleSpinBox):
            w.setValue(float(value or 0.0))
        else:
            w.setCurrentIndex(max(0, w.findData(value)) if value is not None else 0)

    def _style_form(self) -> dict:
        from ..plotstyle import FORM

        return {f.label: self._style_value(f) for f in FORM}

    def _style_say(self, problems):
        self.style_problems.setText("\n".join(problems))
        self.style_problems.setVisible(bool(problems))

    def _style_mtime(self):
        from ..plotstyle import user_style_path

        try:
            return os.stat(user_style_path()).st_mtime_ns
        except OSError:
            return None

    def _load_style_form(self):
        """Fill the form from the style file (rows the file does not set show the default)."""
        from .. import plotstyle

        user, problems = plotstyle.read_style()
        self.style_preset.blockSignals(True)
        marked = plotstyle.preset_of()   # None: a file without a "# preset:" line, shown as the default
        self.style_preset.setCurrentIndex(max(0, self.style_preset.findData(marked or plotstyle.DEFAULT_PRESET)))
        self.style_preset.blockSignals(False)
        for f in plotstyle.FORM:
            self._set_style_value(f, f.value(user))
        self.style_loaded, self.style_loaded_mtime = self._style_form(), self._style_mtime()
        self.style_loaded_preset, self.style_loaded_marked = self.style_preset.currentData(), marked is not None
        self._style_say(problems)

    def _preview_preset(self):
        """Show in the rows what the chosen preset will set (written on Apply)."""
        from .. import plotstyle

        user = plotstyle.read_style()[0]
        old = plotstyle.preset_rc(self.style_loaded_preset) if self.style_loaded_marked else {}
        new = plotstyle.preset_rc(self.style_preset.currentData())
        merged = {**{k: v for k, v in user.items() if k not in old}, **new}
        for f in plotstyle.FORM:
            self._set_style_value(f, f.value(merged))

    def _save_style_form(self) -> bool:
        """Write the rows that changed into the style file; False (and the page shown) when one
        holds a value matplotlib refuses."""
        from .. import plotstyle

        updates, preset = {}, self.style_preset.currentData()
        preview = {}
        if preset != self.style_loaded_preset:   # what the preset sets by itself is not a row change
            user = plotstyle.read_style()[0]
            old = plotstyle.preset_rc(self.style_loaded_preset) if self.style_loaded_marked else {}
            merged = {**{k: v for k, v in user.items() if k not in old}, **plotstyle.preset_rc(preset)}
            preview = {f.label: f.value(merged) for f in plotstyle.FORM}
        for f in plotstyle.FORM:
            value = self._style_value(f)
            if value == preview.get(f.label, self.style_loaded.get(f.label)):
                continue
            try:
                updates.update(f.updates(value))
            except ValueError as exc:
                self._style_say([str(exc)])
                self.show_page("Plots")
                return False
        if preset != self.style_loaded_preset or updates:
            try:
                if preset != self.style_loaded_preset:
                    plotstyle.apply_preset(preset)
                if updates:
                    plotstyle.write_style(updates)
            except OSError as exc:
                self._style_say([f"Could not save {plotstyle.user_style_path()}: {exc}"])
                return False
        self._load_style_form()
        return True

    def open_style_file(self):
        """Open the style file in the user's text editor (a commented template first if missing)."""
        from .. import plotstyle
        from .file_dialogs import open_in_editor

        path = plotstyle.user_style_path()
        if not path.exists():
            try:
                plotstyle.write_style({}, path)
            except OSError as exc:
                self._style_say([f"Could not create {path}: {exc}"])
                return False
        if not open_in_editor(path):
            self._style_say([f"No program opened {path}; open it in a text editor yourself."])
            return False
        return True
