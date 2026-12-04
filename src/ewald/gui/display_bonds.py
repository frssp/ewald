"""The View tab's Bonds card: the bond rules table."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from .. import modifiers as mods
from .display_widgets import PBC_CHOICES


class BondsCard:
    """The View tab's Bonds card: the bond rules table."""

    def _bonds_editor(self):
        w = QtWidgets.QWidget()
        f = self._form_layout(w)
        on = QtWidgets.QCheckBox("Show bonds", checked=self.style.bonds_enabled)
        rad = QtWidgets.QDoubleSpinBox(minimum=0.01, maximum=2, singleStep=0.02, value=self.style.bond_radius, suffix=" Å")
        rad.valueChanged.connect(lambda v: self._set("bond_radius", v))
        self._row(f, "", on, "bonds")
        self._row(f, "Radius", rad, "bond_radius")
        pairs = self.style.bond_pairs
        # bonds a step made are drawn instead of the table: the rules can't change them, their step can
        from_step = self.data is not None and self.data.bonds is not None
        if not pairs and self.data is not None and self.style.bonds_enabled:   # the automatic table; stored once edited
            from .style import ViewStyle

            auto = ViewStyle(bond_factor=self.style.bond_factor)
            auto.ensure_bond_pairs(self.data.types)
            pairs = auto.bond_pairs
        from ..bonds import normalize_pairs, rule_rows

        rules = normalize_pairs(pairs)
        table = QtWidgets.QTableWidget(len(rules), 5, objectName="viewTable")
        table.setHorizontalHeaderLabels(["A", "B", "min Å", "max Å", "PBC"])
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        table.horizontalHeader().setSectionResizeMode(4, QtWidgets.QHeaderView.Fixed)
        table.horizontalHeader().setDefaultAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        for r, (a, b, lo, hi, pbc) in enumerate(rules):
            for c, v in enumerate((a, b, f"{lo:.2f}", f"{hi:.2f}")):
                item = QtWidgets.QTableWidgetItem(str(v))
                if c >= 2:
                    item.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                table.setItem(r, c, item)
            mode = QtWidgets.QComboBox()
            for label, value in PBC_CHOICES:
                mode.addItem(label, value)
            mode.setCurrentIndex([v for _, v in PBC_CHOICES].index(pbc))
            mode.setToolTip("At periodic boundaries: on bonds through them (half bonds at the cell edge), "
                            "off keeps this rule's bonds inside the cell, + atoms also draws the B atoms "
                            "of every A beyond the cell edge (VESTA's 'search additional atoms')")
            mode.currentIndexChanged.connect(lambda *_: commit())
            table.setCellWidget(r, 4, mode)
        probe = QtWidgets.QComboBox()   # the PBC column fits its longest choice
        probe.addItems([label for label, _ in PBC_CHOICES])
        table.setColumnWidth(4, probe.sizeHint().width() + 8)
        probe.deleteLater()
        self._numeric_headers(table, 2, 3)
        self._fit_table(table, rows=6)
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectItems)   # cells are edited in place
        table.setToolTip("Bond rules, * = any type. The most specific rules for a pair decide it: "
                         "A-B before A-* before *-*; max 0 turns a pair off.")

        def commit():
            rows = []
            for r in range(table.rowCount()):
                try:
                    rows.append([table.item(r, 0).text().strip(), table.item(r, 1).text().strip(),
                                 float(table.item(r, 2).text()), float(table.item(r, 3).text()),
                                 table.cellWidget(r, 4).currentData()])
                except (AttributeError, ValueError):
                    continue
            self.style.bond_pairs = rule_rows(rows)
            self._emit()

        table.itemChanged.connect(lambda *_: commit())
        on.toggled.connect(lambda v: (setattr(self.style, "bonds_enabled", v), self.styleChanged.emit(),
                                      QtCore.QTimer.singleShot(0, self.refresh)))
        pairs_label = QtWidgets.QLabel("Rules (* = any type; A-B before A-* before *-*)", objectName="viewLabel")
        self._marks.append((pairs_label, ("bond_pairs",)))
        f.addRow(pairs_label)
        f.addRow(table)
        add = QtWidgets.QPushButton("Add rule")
        def edit(change):
            if not self.style.bond_pairs:
                self.style.bond_pairs = [list(p) for p in pairs]
            change(self.style.bond_pairs)
            # an empty table means the automatic one: removing the last rule turns bonds off instead,
            # and adding a rule turns them on again
            self.style.bonds_enabled = bool(self.style.bond_pairs)
            self.styleChanged.emit()
            self.refresh()

        add.clicked.connect(lambda: edit(lambda rows: rows.append(["*", "*", 0.0, 2.5])))
        rm = QtWidgets.QPushButton("Remove")
        rm.clicked.connect(lambda: edit(lambda rows: table.currentRow() >= 0 and rows.pop(table.currentRow())))
        to_mod = QtWidgets.QPushButton("As step")
        to_mod.setToolTip("Add a Create bonds step with this table to the notebook, so bonds can be edited and "
                          "used by Coordination polyhedra")
        to_mod.clicked.connect(lambda: self.add_modifier(
            mods.CreateBonds(mode="pairwise", pairs=[tuple(p) for p in pairs])))
        f.addRow(self._buttons(add, rm, to_mod))
        if from_step:
            for widget in (table, add, rm, to_mod):
                widget.setEnabled(False)
                widget.setToolTip("Bonds come from a step in the notebook: edit that step to change them")
            row = QtWidgets.QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(QtWidgets.QLabel(f"{self.data.bonds.count:,} bonds from a step; the rules apply "
                                           "without it", objectName="viewStatus", wordWrap=True), 1)
            step = next((m for m in reversed(getattr(self.pipeline, "modifiers", []))
                         if isinstance(m, mods.CreateBonds)), None)
            if step is not None:
                edit_step = QtWidgets.QPushButton("Edit step", toolTip="Show the Create bonds cell and its Python")
                edit_step.clicked.connect(lambda: self.stepRequested.emit(step))
                row.addWidget(edit_step)
            f.addRow(row)
        elif self.data is not None and self.style.bonds_enabled:
            from ..render import bond_list

            try:
                n = len(bond_list(self.data, pairs=pairs)[0]) // 2
                f.addRow(QtWidgets.QLabel(f"{n:,} bonds", objectName="viewStatus"))
            except ValueError as exc:
                f.addRow(QtWidgets.QLabel(str(exc), wordWrap=True, objectName="viewError"))
        return w
