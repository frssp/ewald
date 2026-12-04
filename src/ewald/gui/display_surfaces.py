"""The View tab's Surfaces and Polyhedra cards."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets

from .. import modifiers as mods
from .display_widgets import (
    POLYHEDRA,
    _centered,
    _ElidedCheckBox,
    _paint_swatch,
    _polyhedra_centers,
)


class SurfacesCards:
    """The View tab's Surfaces and Polyhedra cards."""

    def _surfaces_editor(self):
        """Polyhedra, isosurfaces and slices (``data.surfaces``) by name: shown, color, transparency,
        edges; the view's ``surfaces`` setting, so the step that made them stays as it is."""
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        names = [] if self.data is None else [n for n, m in getattr(self.data, "surfaces", {}).items()
                                               if m.face_count and n != POLYHEDRA]
        if not names:
            lay.addWidget(QtWidgets.QLabel("Isosurfaces and slices that steps make appear here.",
                                           objectName="muted", wordWrap=True))
            return w
        table = QtWidgets.QTableWidget(len(names), 4, objectName="viewTable")
        table.setHorizontalHeaderLabels(["Surface", "Color", "Transp.", "Edges"])
        table.verticalHeader().setVisible(False)
        head = table.horizontalHeader()
        head.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        head.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        head.setDefaultAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        for r, name in enumerate(names):
            mesh = self.data.surfaces[name]
            st = self.style.surfaces.get(name, {})
            shown = _ElidedCheckBox(name, checked=st.get("visible", True), toolTip=f"Draw {name}")
            shown.toggled.connect(lambda v, n=name: self.set_surface(n, visible=v))
            table.setCellWidget(r, 0, shown)
            color = st.get("color")
            if color is None:
                fc = mesh.face_colors() if mesh.face_count else np.array([[0.6, 0.6, 0.6]])
                rgb = np.clip(np.asarray(fc, float).reshape(-1, 3).mean(0), 0, 1)
            else:
                from ..render import _rgb

                rgb = np.clip(_rgb(color), 0, 1)
            cell, btn = self._swatch(rgb, f"Color of {name} (Shift+click: the step's colors)")
            btn.clicked.connect(lambda _=False, n=name, b=btn: self._pick_surface_color(n, b))
            table.setCellWidget(r, 1, cell)
            tr = QtWidgets.QDoubleSpinBox(minimum=0, maximum=1, singleStep=0.05,
                                          value=float(st.get("transparency", mesh.transparency)))
            tr.valueChanged.connect(lambda v, n=name: self.set_surface(n, transparency=round(v, 3)))
            table.setCellWidget(r, 2, self._cell_spin(tr))
            edges = QtWidgets.QCheckBox(checked=st.get("edges", mesh.edges is not None and len(mesh.edges) > 0))
            edges.setEnabled(mesh.edges is not None and len(mesh.edges) > 0)
            edges.toggled.connect(lambda v, n=name: self.set_surface(n, edges=v))
            table.setCellWidget(r, 3, _centered(edges))
        self._numeric_headers(table, 2)
        self._fit_table(table)
        lay.addWidget(table)
        reset = QtWidgets.QPushButton("Reset", toolTip="Back to the look the steps gave the surfaces")
        reset.clicked.connect(lambda: (self.style.surfaces.clear(), self.styleChanged.emit(), self.refresh()))
        lay.addLayout(self._buttons(reset))
        return w

    def _polyhedra_step(self):
        """The pipeline's Coordination polyhedra step (the last one), or None."""
        steps = [m for m in getattr(self.pipeline, "modifiers", []) if isinstance(m, mods.CoordinationPolyhedra)]
        return steps[-1] if steps else None

    def _polyhedra_editor(self):
        """Coordination polyhedra: without a step, the center types and Add polyhedra (a notebook step);
        with one, its centers (Edit step shows its cell) and the look (shown, color, transparency, edges)
        as the view's ``surfaces['coordination-polyhedra']``, so the step stays as it is."""
        w = QtWidgets.QWidget()
        f = self._form_layout(w)
        step = self._polyhedra_step()
        mesh = None if self.data is None else getattr(self.data, "surfaces", {}).get(POLYHEDRA)
        if step is None:
            centers = QtWidgets.QLineEdit(placeholderText="types, e.g. Ti, Zr")
            guess = _polyhedra_centers(self.data) if self.data is not None else None
            centers.setText(", ".join(guess or []))
            centers.setToolTip("Center types of the polyhedra; their bonded neighbors are the corners")
            self._row(f, "Centers", centers)
            add = QtWidgets.QPushButton("Add polyhedra", objectName="primary",
                                        toolTip="Add a Coordination polyhedra step to the notebook")
            add.setEnabled(self.data is not None)

            def make():
                types = [t.strip() for t in centers.text().replace(";", ",").split(",") if t.strip()]
                self.add_modifier(mods.CoordinationPolyhedra(center_types=types or None))

            add.clicked.connect(make)
            f.addRow(self._buttons(add))
            f.addRow(QtWidgets.QLabel("Polyhedra are a step: the bonds decide their corners.",
                                      objectName="muted", wordWrap=True))
            return w
        ct = step.center_types
        text = "selected atoms" if ct is None else (ct if isinstance(ct, str) else ", ".join(map(str, ct)))
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QtWidgets.QLabel(text, objectName="viewValue"), 1)
        edit = QtWidgets.QPushButton("Edit step", toolTip="Show the Coordination polyhedra cell and its Python")
        edit.clicked.connect(lambda: self.stepRequested.emit(step))
        row.addWidget(edit)
        self._row(f, "Centers", row)
        st = self.style.surfaces.get(POLYHEDRA, {})
        shown = QtWidgets.QCheckBox("Draw polyhedra", checked=st.get("visible", True))
        shown.toggled.connect(lambda v: self.set_surface(POLYHEDRA, visible=v))
        self._row(f, "", shown, "surfaces")
        color = st.get("color")
        if color is None:
            fc = mesh.face_colors() if mesh is not None and mesh.face_count else np.array([[0.6, 0.6, 0.6]])
            rgb = np.clip(np.asarray(fc, float).reshape(-1, 3).mean(0), 0, 1)
        else:
            from ..render import _rgb

            rgb = np.clip(_rgb(color), 0, 1)
        cell, btn = self._swatch(rgb, "Color of every polyhedron (Shift+click: the center atoms' colors)")
        btn.clicked.connect(lambda _=False, b=btn: self._pick_surface_color(POLYHEDRA, b))
        cell.setFixedWidth(64)
        cell.layout().setContentsMargins(0, 4, 0, 4)
        self._row(f, "Color", cell, "surfaces")
        tr = QtWidgets.QDoubleSpinBox(minimum=0, maximum=1, singleStep=0.05,
                                      value=float(st.get("transparency", mesh.transparency if mesh is not None
                                                         else step.transparency)))
        tr.valueChanged.connect(lambda v: self.set_surface(POLYHEDRA, transparency=round(v, 3)))
        self._row(f, "Transparency", tr, "surfaces")
        has_edges = mesh is not None and mesh.edges is not None and len(mesh.edges) > 0
        edges = QtWidgets.QCheckBox("Outline edges", checked=st.get("edges", has_edges))
        edges.setEnabled(has_edges or bool(step.edges))
        edges.toggled.connect(lambda v: self.set_surface(POLYHEDRA, edges=v))
        self._row(f, "", edges, "surfaces")
        n = None if self.data is None else self.data.attributes.get("CoordinationPolyhedra.count")
        if n is not None:
            f.addRow(QtWidgets.QLabel(f"{int(n):,} polyhedra", objectName="viewStatus"))
        if st:
            reset = QtWidgets.QPushButton("Reset", toolTip="Back to the look the step gave the polyhedra")
            reset.clicked.connect(lambda: (self.style.surfaces.pop(POLYHEDRA, None), self.styleChanged.emit(),
                                           self.refresh()))
            f.addRow(self._buttons(reset))
        return w

    def set_surface(self, name: str, **style):
        """Restyle the surface ``name`` (visible, color, transparency, edges) and redraw."""
        self.style.surfaces = {**self.style.surfaces, name: {**self.style.surfaces.get(name, {}), **style}}
        self._emit()

    def _pick_surface_color(self, name, button):
        if QtWidgets.QApplication.keyboardModifiers() & QtCore.Qt.ShiftModifier:
            st = {k: v for k, v in self.style.surfaces.get(name, {}).items() if k != "color"}
            self.style.surfaces = {**{k: v for k, v in self.style.surfaces.items() if k != name},
                                   **({name: st} if st else {})}
            self._emit()
            self.refresh()
            return
        c = QtWidgets.QColorDialog.getColor(parent=self)
        if c.isValid():
            _paint_swatch(button, c.name())
            self.set_surface(name, color=c.name())
