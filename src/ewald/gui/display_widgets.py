"""Small widgets and helpers of the View tab (:class:`ewald.gui.pipeline_panel.DisplayPanel`) shared by
its card modules (``display_*.py``)."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets

from .theme import TOKENS

_ANIONS = {"O", "S", "Se", "Te", "F", "Cl", "Br", "I", "N", "P", "As", "H", "C"}


def _polyhedra_centers(data):
    """Default polyhedron centers: the smallest non-anion type of a compound with anions (Ti in SrTiO3)."""
    from ..radii import _table_radius, element_of

    types = [str(t) for t in dict.fromkeys(np.asarray(data.types).astype(str))]
    elements = {t: element_of(t) for t in types}
    cations = [t for t in types if elements[t] and elements[t] not in _ANIONS]
    if not cations or len(cations) == len(types):
        return None
    return [min(cations, key=lambda t: _table_radius(elements[t], "covalent") or 9.0)]

POLYHEDRA = "coordination-polyhedra"   # the data.surfaces mesh CoordinationPolyhedra writes

#: the PBC column of the bond rules (ewald.bonds.PBC_MODES)
PBC_CHOICES = (("on", True), ("off", False), ("+ atoms", "complete"))


class _ElidedCheckBox(QtWidgets.QCheckBox):
    """A check box whose label is shortened with … in the middle when the cell is too narrow."""

    def minimumSizeHint(self):
        return QtCore.QSize(40, super().minimumSizeHint().height())

    def paintEvent(self, event):
        opt = QtWidgets.QStyleOptionButton()
        self.initStyleOption(opt)
        label = self.style().subElementRect(QtWidgets.QStyle.SE_CheckBoxContents, opt, self)
        opt.text = self.fontMetrics().elidedText(self.text(), QtCore.Qt.ElideMiddle, max(0, label.width()))
        QtWidgets.QStylePainter(self).drawControl(QtWidgets.QStyle.CE_CheckBox, opt)


def _label_text(labels) -> str:
    """The Labels field for a ``labels`` setting."""
    if labels is None or labels is False:
        return ""
    if labels is True:
        return "{type}"
    return str(labels.get("text", "{type}")) if isinstance(labels, dict) else str(labels)


def _paint_swatch(button, color: str):
    """Fill a color chip (the color is data, so this one style is set inline)."""
    button.setStyleSheet(f"QPushButton {{ background: {color}; border: 1px solid {TOKENS['border']}; "
                         f"border-radius: 3px; padding: 0; min-height: 0; }}")


def _centered(widget):
    """``widget`` centered in a table cell."""
    cell = QtWidgets.QWidget(objectName="viewCell")
    lay = QtWidgets.QHBoxLayout(cell)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.addWidget(widget, 0, QtCore.Qt.AlignCenter)
    return cell


def _wrap(layout):
    """A layout as a form field."""
    w = QtWidgets.QWidget()
    layout.setContentsMargins(0, 0, 0, 0)
    w.setLayout(layout)
    return w


def _short(value) -> str:
    """A setting value for a tooltip or a camera row: floats rounded, long values cut."""
    if isinstance(value, str):
        text = value
    elif isinstance(value, float):
        text = f"{value:.4g}"
    elif isinstance(value, (list, tuple)) and all(isinstance(x, (int, float)) for x in value):
        text = "[" + ", ".join(f"{x:.4g}" for x in value) + "]"
    else:
        text = repr(value)
    return text if len(text) <= 60 else text[:57] + "…"


def read_vesta_elements(path):
    """VESTA elements.ini rows: index symbol radius vdw ionic R G B."""
    colors, radii = {}, {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 8 and parts[0].isdigit():
                sym = parts[1]
                radii[sym] = float(parts[2])
                colors[sym] = tuple(float(x) for x in parts[5:8])
    return colors, radii
