"""The View tab's Atoms, Labels and Types cards: radii, styles, per-type colors and VESTA elements.ini."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .display_widgets import _label_text, _paint_swatch, read_vesta_elements


class AtomsCards:
    """The View tab's Atoms, Labels and Types cards: radii, styles, per-type colors and VESTA elements.ini."""

    def _particles_editor(self):
        from ..radii import IONIC, PRESETS, format_oxidation_states
        from ..view3d import STYLE_PRESETS

        w = QtWidgets.QWidget()
        f = self._form_layout(w)
        style = QtWidgets.QComboBox()
        style.addItems(list(STYLE_PRESETS))
        style.setCurrentText(self.style.preset)
        style.currentTextChanged.connect(self._set_style_preset)
        self._row(f, "Style", style, "style", "theme")
        scale = QtWidgets.QDoubleSpinBox(minimum=0.05, maximum=5, singleStep=0.05, value=self.style.radius_scale)
        scale.valueChanged.connect(lambda v: self._set("radius_scale", v))
        self._row(f, "Radius scale", scale, "radius_scale")
        preset = QtWidgets.QComboBox()
        preset.addItems(list(PRESETS))
        for k, cite in enumerate(PRESETS.values()):
            preset.setItemData(k, cite, QtCore.Qt.ToolTipRole)
        preset.setCurrentText(self.style.radius_preset)
        preset.currentTextChanged.connect(self._set_radius_preset)
        self._row(f, "Radii", preset, "radius_preset")
        oxi = QtWidgets.QLineEdit(placeholderText="auto, e.g. Sr=2, Ti=4, O=-2")
        oxi.setText(format_oxidation_states(self.style.oxidation_states))
        oxi.setToolTip("Oxidation state per type for the ionic presets; empty types are guessed "
                       "(type name, charges, bond valence, charge balance)")
        oxi.editingFinished.connect(lambda e=oxi: self._set_oxidation_states(e))
        oxi.setEnabled(self.style.radius_preset in IONIC)
        self._row(f, "Oxidation", oxi, "oxidation_states")
        shape = QtWidgets.QComboBox()
        shape.addItems(["auto", "mesh", "impostor", "flat"])
        shape.setCurrentText(self.style.atom_style)
        shape.setToolTip("mesh: best shading for figures; impostor: GPU sprites for millions of atoms; "
                         "flat: ASE-GUI look, unshaded discs with outlines")
        shape.currentTextChanged.connect(lambda v: self._set("atom_style", v))
        self._row(f, "Drawn as", shape, "atom_style")
        detail = QtWidgets.QSpinBox(minimum=0, maximum=64, singleStep=4, specialValueText="auto",
                                    value=int(self.style.sphere_resolution or 0))
        detail.setToolTip("Segments around a mesh sphere: 'mesh' atoms and the OpenGL 1.x viewport (ssh -X), whose "
                          "flat discs are meshes too. Auto: Preferences › 3D view on screen, the quality preset in "
                          "pictures. Impostors and ray-traced spheres are round at any value.")
        detail.valueChanged.connect(lambda v: self._set("sphere_resolution", max(v, 4) if v else None))
        self._row(f, "Sphere detail", detail, "sphere_resolution")
        show = QtWidgets.QCheckBox("Draw atoms", checked=bool(self.style.show_atoms),
                                   toolTip="Off: bonds, polyhedra and the rest stay (a stick model)")
        show.toggled.connect(lambda v: self._set("show_atoms", v))
        self._row(f, "", show, "atoms")
        return w

    def _labels_editor(self):
        """Text on each atom and the selection highlight."""
        w = QtWidgets.QWidget()
        f = self._form_layout(w)
        labels = QtWidgets.QLineEdit(placeholderText="off, e.g. {type}{index}", clearButtonEnabled=True)
        labels.setText(_label_text(self.style.labels))
        labels.setToolTip("A label on each atom: {type}, {index}, {id} or a per-atom property such as "
                          "{Charge:.2f}; empty: no labels")
        labels.editingFinished.connect(lambda e=labels: self._set_labels(e.text()))
        self._row(f, "Text", labels, "labels")
        sel = QtWidgets.QCheckBox("Highlight selection", checked=self.style.selection is not False,
                                  toolTip="Draw the atoms a selection step selected in red, as OVITO does")
        sel.toggled.connect(lambda v: self._set("selection", bool(v)))
        self._row(f, "Selection", sel, "selection")
        return w

    def _set_labels(self, text: str):
        text = text.strip()
        value = None if not text else (True if text == "{type}" else text)
        if value is not None and isinstance(self.style.labels, dict):
            value = {**self.style.labels, "text": text}   # keep types, size and color set in code
        if value == self.style.labels:
            return
        self._set("labels", value)

    def _types_editor(self):
        from ..render import type_color, type_radius

        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        types = [] if self.data is None else list(dict.fromkeys(self.data.types))
        table = QtWidgets.QTableWidget(len(types), 5, objectName="viewTable")
        table.setHorizontalHeaderLabels(["Type", "Color", "Radius", "Transp.", "Count"])
        table.verticalHeader().setVisible(False)
        head = table.horizontalHeader()
        head.setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        for c in (0, 1, 4):
            head.setSectionResizeMode(c, QtWidgets.QHeaderView.ResizeToContents)
        head.setMinimumSectionSize(44)
        head.setDefaultAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        for r, t in enumerate(types):
            item = QtWidgets.QTableWidgetItem(t)
            if t in self.style.type_colors or t in self.style.type_radii:
                item.setToolTip("Color or radius set in the notebook")
                f = item.font()
                f.setBold(True)
                item.setFont(f)
            table.setItem(r, 0, item)
            color = self.style.type_colors.get(t)
            rgb = type_color(t, r) if color is None else np.asarray(QtGui.QColor(color).getRgbF()[:3] if isinstance(color, str) else color)
            cell, btn = self._swatch(rgb, f"Color of {t}")
            btn.clicked.connect(lambda _=False, t=t, b=btn: self._pick_color(t, b))
            table.setCellWidget(r, 1, cell)
            rad = QtWidgets.QDoubleSpinBox(minimum=0.05, maximum=5, singleStep=0.05,
                                           value=self.style.type_radii.get(t, type_radius(t, preset=self.style.radius_preset)))
            rad.valueChanged.connect(lambda v, t=t: (self.style.type_radii.__setitem__(t, v), self._emit()))
            table.setCellWidget(r, 2, self._cell_spin(rad))
            tr = QtWidgets.QDoubleSpinBox(minimum=0, maximum=1, singleStep=0.1,
                                          value=float(self.style.type_transparency.get(t, 0.0)),
                                          toolTip=f"Transparency of {t}: 0 opaque, 1 hidden")
            tr.valueChanged.connect(lambda v, t=t: self.set_type_transparency(t, v))
            table.setCellWidget(r, 3, self._cell_spin(tr))
            count = QtWidgets.QTableWidgetItem(f"{int((self.data.types == t).sum()):,}")
            count.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            table.setItem(r, 4, count)
        self._numeric_headers(table, 2, 3, 4)
        self._fit_table(table)
        lay.addWidget(table)
        imp = QtWidgets.QPushButton("VESTA…", toolTip="Import colors and radii from a VESTA elements.ini file")
        imp.clicked.connect(self._import_elements_ini)
        reset = QtWidgets.QPushButton("Reset", toolTip="Back to the default colors and radii of every type")
        reset.clicked.connect(lambda: (self.style.type_colors.clear(), self.style.type_radii.clear(),
                                       self.style.type_transparency.clear(), self.styleChanged.emit(),
                                       self.refresh()))
        lay.addLayout(self._buttons(imp, reset))
        return w

    def set_type_transparency(self, t: str, value: float):
        table = {k: v for k, v in self.style.type_transparency.items() if k != t}
        if value > 0:
            table[t] = round(float(value), 3)
        self.style.type_transparency = table
        self._emit()

    def _set_style_preset(self, name):
        types = self.data.types if self.data is not None else ()
        self.style.apply_preset(name, types)
        if self.style.bonds_enabled and self.data is not None:
            self.style.ensure_bond_pairs(types)
        self.styleChanged.emit()
        QtCore.QTimer.singleShot(0, self.refresh)  # radius, bonds and drawing follow the preset

    def _set_radius_preset(self, name):
        self.style.radius_preset = name
        self.styleChanged.emit()
        QtCore.QTimer.singleShot(0, self.refresh)  # rebuilds this editor; not from inside the combo's signal

    def _set_oxidation_states(self, edit):
        from ..radii import parse_oxidation_states

        try:
            states = parse_oxidation_states(edit.text())
        except ValueError as exc:
            edit.setToolTip(str(exc))
            edit.setProperty("invalid", True)
            edit.style().polish(edit)
            return
        edit.setProperty("invalid", False)
        edit.style().polish(edit)
        if states != self.style.oxidation_states:
            self.style.oxidation_states = states
            self.styleChanged.emit()
            QtCore.QTimer.singleShot(0, self.refresh)

    def _pick_color(self, t, button):
        c = QtWidgets.QColorDialog.getColor(parent=self, title=f"Color of {t}")
        if c.isValid():
            self.style.type_colors[t] = (c.redF(), c.greenF(), c.blueF())
            _paint_swatch(button, c.name())
            self._emit()

    def _import_elements_ini(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "VESTA elements.ini", "", "elements.ini (*.ini);;All (*)")
        if path:
            colors, radii = read_vesta_elements(path)
            self.style.type_colors.update(colors)
            self.style.type_radii.update(radii)
            self.styleChanged.emit()
            self.refresh()
