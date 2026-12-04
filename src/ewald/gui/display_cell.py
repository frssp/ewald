"""The View tab's Cell, Replicate and Boundary cards."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets

from .display_widgets import _wrap


class CellCards:
    """The View tab's Cell, Replicate and Boundary cards."""

    def _cell_editor(self):
        w = QtWidgets.QWidget()
        f = self._form_layout(w)
        show = QtWidgets.QCheckBox("Draw the cell", checked=self.style.show_cell)
        show.toggled.connect(lambda v: self._set("show_cell", v))
        width = QtWidgets.QDoubleSpinBox(minimum=0.5, maximum=10, singleStep=0.5, value=self.style.cell_width)
        width.valueChanged.connect(lambda v: self._set("cell_width", v))
        self._row(f, "", show, "cell")
        self._row(f, "Line width", width, "cell_width")
        for box, keys in ((self._replicate_editor(), ("replicate", "replicate_cell")),
                          (self._boundary_editor(), ("boundary", "boundary_bonds"))):
            self._marks.append((box, keys))
            f.addRow(box)
        return w

    def _replicate_editor(self):
        """OVITO's Replicate as a display setting: na x nb x nc copies of the cell are drawn."""
        from ..replicate import CELL_MODES

        n = list(self.style.replicate or (1, 1, 1))
        box, g = self._group("Replicate cell", bool(self.style.replicate),
                             "Draw copies of the cell side by side, with bonds and polyhedra across them. "
                             "Display only: analysis and export keep the original cell.")
        spins = []
        for k, axis in enumerate("abc"):
            s = QtWidgets.QSpinBox(minimum=1, maximum=20, value=int(n[k]) if box.isChecked() else 2,
                                   toolTip=f"Copies along {axis}")
            s.setPrefix(f"{axis}  ")
            s.setMinimumWidth(44)
            spins.append(s)
        lines = QtWidgets.QComboBox()
        lines.addItems(list(CELL_MODES))
        lines.setCurrentText(self.style.replicate_cell)
        for k, tip in enumerate(CELL_MODES.values()):
            lines.setItemData(k, tip, QtCore.Qt.ToolTipRole)

        def apply(*_):
            reps = [s.value() for s in spins]
            self.style.replicate = reps if box.isChecked() and reps != [1, 1, 1] else []
            self.style.replicate_cell = lines.currentText()
            self._emit()

        box.toggled.connect(apply)
        for s in spins:
            s.valueChanged.connect(apply)
        lines.currentTextChanged.connect(apply)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        for s in spins:
            row.addWidget(s, 1)
        self._row(g, "Copies", _wrap(row))
        self._row(g, "Cell lines", lines)
        return box

    def _boundary_editor(self):
        """VESTA's boundary range: periodic images inside lo..hi (fractional) are drawn too."""
        from ..boundary import BOND_MODES

        box, g = self._group("Boundary (VESTA)", bool(self.style.boundary),
                             "Also draw the periodic images of atoms inside this fractional range, and complete "
                             "bonds and polyhedra cut by the cell. Display only: analysis keeps the real atoms.")
        lo_hi = (self.style.boundary if np.ndim(self.style.boundary) == 1 else self.style.boundary[0]) \
            if self.style.boundary else (0.0, 1.0)
        lo = QtWidgets.QDoubleSpinBox(minimum=-5, maximum=1, singleStep=0.05, decimals=3, value=float(lo_hi[0]))
        hi = QtWidgets.QDoubleSpinBox(minimum=0, maximum=6, singleStep=0.05, decimals=3, value=float(lo_hi[1]))
        mode = QtWidgets.QComboBox()
        mode.addItems(list(BOND_MODES))
        mode.setCurrentText(self.style.boundary_bonds)
        for k, tip in enumerate(BOND_MODES.values()):
            mode.setItemData(k, tip, QtCore.Qt.ToolTipRole)

        def apply(*_):
            self.style.boundary = [lo.value(), max(hi.value(), lo.value())] if box.isChecked() else []
            self.style.boundary_bonds = mode.currentText()
            self._emit()

        box.toggled.connect(apply)
        lo.valueChanged.connect(apply)
        hi.valueChanged.connect(apply)
        mode.currentTextChanged.connect(apply)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(lo, 1)
        row.addWidget(QtWidgets.QLabel("to", objectName="viewLabel"))
        row.addWidget(hi, 1)
        self._row(g, "Range", _wrap(row))
        self._row(g, "Bonds out", mode)
        return box
