"""The View tab's Colors card: what colors the atoms, and its legend."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .display_widgets import _wrap


class ColorsCard:
    """The View tab's Colors card: what colors the atoms, and its legend."""

    _COLOR_BY = {"Steps": None, "Particle type": "type"}   # Colors › Color by: label -> view color_by

    def _colors_editor(self):
        """What colors the atoms (the view's color_by, :mod:`ewald.color_rule`): the steps' colors (structure
        types, ColorCoding, paint), the type colors, or a property through a color map; under it the rule
        that is drawn, one row per category or the color map and its range."""
        from ..colormaps import names as colormap_names

        st = self.style
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        f = self._form_layout()
        by = QtWidgets.QComboBox(editable=True, objectName="colorBy",
                                 toolTip="Steps: the colors the notebook's steps wrote (structure types, ColorCoding, "
                                         "paint), else the type colors. Particle type: the Types colors. A property "
                                         "or expression: a color map over it (display only)")
        by.addItems(list(self._COLOR_BY))
        if self.data is not None:
            for n, v in self.data.particles.items():
                a = np.asarray(v)
                if n in ("Color", "Position") or not np.issubdtype(a.dtype, np.number):
                    continue
                if a.ndim == 1:
                    by.addItem(n)
                elif a.ndim == 2 and a.shape[1] == 3 and n in ("Velocity", "Force", "Displacement"):
                    by.addItem(n)
            by.addItems(["Position.X", "Position.Y", "Position.Z"])
        current = next((k for k, v in self._COLOR_BY.items() if v == st.color_by), st.color_by)
        if by.findText(current) < 0:
            by.addItem(current)
        by.setCurrentText(current)
        cmap = QtWidgets.QComboBox(objectName="colorMap")
        cmap.addItems(colormap_names())
        if st.colormap not in colormap_names():
            cmap.addItem(st.colormap)
        cmap.setCurrentText(st.colormap)
        rng_row, rng = QtWidgets.QHBoxLayout(), []
        rng_row.setSpacing(6)
        for k, tip in enumerate(("Value at the low end of the map; empty: the frame's minimum",
                                 "Value at the high end of the map; empty: the frame's maximum")):
            e = QtWidgets.QLineEdit(placeholderText="auto", toolTip=tip)
            if st.color_range is not None and st.color_range[k] is not None:
                e.setText(f"{st.color_range[k]:g}")
            rng_row.addWidget(e, 1)
            rng.append(e)

        def number(edit):
            try:
                return float(edit.text()) if edit.text().strip() else None
            except ValueError:
                return None

        def mapped():
            text = by.currentText().strip()
            return self._COLOR_BY.get(text, text or None)

        def enable():
            on = mapped() not in (None, "type")
            cmap.setEnabled(on)
            for e in rng:
                e.setEnabled(on)

        def apply(*_):
            lo, hi = (number(e) for e in rng)
            if lo is not None and hi is not None and lo > hi:
                lo, hi = hi, lo
            values = {"color_by": mapped(), "colormap": cmap.currentText(),
                      "color_range": None if lo is None and hi is None else [lo, hi]}
            enable()
            if all(getattr(st, k) == v for k, v in values.items()):
                return
            for k, v in values.items():
                setattr(st, k, v)
            self._emit()
            self._fill_color_legend()

        by.currentTextChanged.connect(apply)
        cmap.currentTextChanged.connect(apply)
        for e in rng:
            e.editingFinished.connect(apply)
        enable()
        self._row(f, "Color by", by, "color_by")
        self._row(f, "Color map", cmap, "colormap")
        self._row(f, "Range", _wrap(rng_row), "color_range")
        lay.addLayout(f)
        rule = QtWidgets.QLabel("", objectName="viewStatus", wordWrap=True)
        table = QtWidgets.QTableWidget(0, 3, objectName="viewTable")
        table.setHorizontalHeaderLabels(["Color", "Category", "Count"])
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        head = table.horizontalHeader()
        head.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        head.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        head.setDefaultAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        self._numeric_headers(table, 2)
        lay.addWidget(rule)
        lay.addWidget(table)
        self.color_widgets = {"color_by": by, "colormap": cmap, "range": rng, "rule": rule, "legend": table}
        return w

    def color_rule(self) -> dict | None:
        """The color rule the view draws for the current frame (see :mod:`ewald.color_rule`)."""
        if self.data is None:
            return None
        from ..color_rule import rule, take

        kw = {k: getattr(self.style, k) for k in ("color_by", "colormap", "color_range")}
        return rule(take(self.data, kw), self.style.type_colors)

    def _fill_color_legend(self):
        """The Colors card's rule line and rows (one per category, painted condition or type)."""
        widgets = getattr(self, "color_widgets", None)
        if not widgets:
            return
        from ..color_rule import describe, label

        try:
            r = self.color_rule()
            label_w, table = widgets["rule"], widgets["legend"]
            label_w.objectName()
        except RuntimeError:   # a card deleted by a rebuild
            return
        if r is None:
            label_w.setText("")
            table.setRowCount(0)
            table.hide()
            return
        kind = r.get("kind")
        if kind == "categorical":
            text = f"By {r['property']}, from {r['source']}."
        elif kind == "continuous":
            lo, hi = r["range"]
            text = f"{r['property']}: {r['cmap']} from {lo:.4g} to {hi:.4g}, from {r['source']}."
        elif kind == "type":
            text = "Particle type colors (Types below)."
        else:
            text = f"Custom: {r['source']}."
        label_w.setText(text)
        label_w.setToolTip(describe(r))
        rows = []
        if kind in ("categorical", "type"):
            rows = [(e["color"], label(e["name"]), e.get("count")) for e in r.get("entries") or []
                    if kind == "type" or e.get("count", 1)]
        elif kind == "custom":
            rows = [(c["color"], "", c["count"]) for c in r.get("colors", [])]
        rows += [(p["color"], p.get("label") or p["where"], p["count"]) for p in r.get("painted", ())]
        table.setRowCount(len(rows))
        for i, (color, name, count) in enumerate(rows):
            cell, btn = self._swatch(np.asarray(QtGui.QColor(color).getRgbF()[:3]), f"{name} {color}")
            btn.setEnabled(False)
            table.setCellWidget(i, 0, cell)
            table.setItem(i, 1, QtWidgets.QTableWidgetItem(name))
            item = QtWidgets.QTableWidgetItem("" if count is None else f"{int(count):,}")
            item.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            table.setItem(i, 2, item)
        table.setVisible(bool(rows))
        self._fit_table(table)
