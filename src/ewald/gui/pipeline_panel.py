"""Step menus (Insert › Step, the step context checks) and the View tab (:class:`DisplayPanel`): how
the structure is drawn (atoms, types, bonds, cell and boundary, plugin elements, camera) as cards."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .. import modifiers as mods
from . import header
from .display_atoms import AtomsCards
from .display_bonds import BondsCard
from .display_camera import CameraLightCards
from .display_cell import CellCards
from .display_colors import ColorsCard
from .display_surfaces import SurfacesCards
from .display_trajectory import TrajectoryCard
from .display_widgets import (  # noqa: F401  (read_vesta_elements, POLYHEDRA: imported from here)
    POLYHEDRA,
    _paint_swatch,
    _polyhedra_centers,
    _short,
    read_vesta_elements,
)
from .palette import native_text
from .params import ParameterForm

# Add-modification menu: category -> label -> factory. Grouped like OVITO's list.
MODIFIER_MENU = {
    "Analysis": {
        "Coordination analysis / RDF": lambda: mods.CoordinationAnalysis(cutoff=3.2),
        "Displacement vectors": lambda: mods.CalculateDisplacements(0),
        "Histogram": lambda: mods.Histogram("Position.Z"),
        "Spatial binning (profiles, density maps)": lambda: mods.SpatialBinning("", "sumvol", "Z", 50),
        "Reduce property (mean, sum, ...)": lambda: mods.ReduceProperty("Position.Z"),
        "Steinhardt order parameters (q4, q6)": mods.SteinhardtOrderParameters,
        "Cavities and channels (porous frameworks)": mods.Cavities,
    },
    "Structure identification": {
        "Common neighbor analysis": mods.CommonNeighborAnalysis,
        "Polyhedral template matching": mods.PolyhedralTemplateMatching,
        "Ackland-Jones bond angles": mods.AcklandJones,
        "Identify diamond structure": mods.IdentifyDiamond,
        "Chill+ (ice, hydrate)": mods.ChillPlus,
        "Centrosymmetry": mods.CentroSymmetry,
        "Atomic strain": mods.AtomicStrain,
        "Elastic strain (crystal)": lambda: mods.ElasticStrain(lattice_constant=3.615),
        "Grain segmentation (after PTM)": mods.GrainSegmentation,
        "fcc planar faults (after PTM)": mods.IdentifyFCCPlanarFaults,
    },
    "Symmetry & diffraction": {
        "Space group / Wyckoff positions (spglib)": mods.SymmetryAnalysis,
        "Powder XRD pattern": mods.PowderDiffraction,
        "Powder neutron diffraction": lambda: mods.PowderDiffraction(radiation="neutron", wavelength="1.54"),
        "Structure factor S(q)": mods.StructureFactor,
    },
    "Trajectory": {
        "Mean squared displacement / diffusion": mods.MeanSquaredDisplacement,
        "Velocity autocorrelation / vibrational DOS": mods.VelocityAutocorrelation,
        "Lindemann index (melting)": mods.LindemannIndex,
        "Time averaging (g(r), attributes)": mods.TimeAveraging,
        "Time series of attributes": mods.TimeSeries,
        "Trajectory lines / paths": mods.GenerateTrajectoryLines,
        "NEB energy profile / barrier": mods.NebEnergyProfile,
        "Overlay frames (see-through images)": mods.OverlayFrames,
        "Unwrap trajectories": mods.UnwrapTrajectories,
        "Freeze property (values of frame 0)": mods.FreezeProperty,
        "Load trajectory (topology + dump)": mods.LoadTrajectory,
    },
    "Ion transport": {
        "Ionic conductivity / Haven ratio": mods.IonicConductivity,
        "Van Hove correlation G(r, t)": mods.VanHoveCorrelation,
        "Self intermediate scattering Fs(q, t)": mods.SelfIntermediateScattering,
        "Non-Gaussian parameter": mods.NonGaussianParameter,
        "Site hopping / residence time": mods.SiteHopping,
    },
    "Bonds & polyhedra": {
        "Create bonds": lambda: mods.CreateBonds(mode="covalent"),
        "Edit bonds (add / delete)": mods.EditBonds,
        "Coordination polyhedra": mods.CoordinationPolyhedra,
        "Bond angle distribution": mods.BondAngleDistribution,
        "Bond length distribution": mods.BondLengthDistribution,
        "Ring statistics": mods.FindRings,
    },
    "Volume (CHGCAR, LOCPOT, cube)": {
        "Isosurface": mods.CreateIsosurface,
        "Isosurface, signed (density difference / spin)": lambda: mods.CreateIsosurface(signed=True),
        "Slice plane (2D map)": mods.GridSlice,
        "Charge density difference": lambda: mods.GridDifference(["CHGCAR_A", "CHGCAR_B"]),
    },
    "Phonons": {
        "Phonon mode animation": mods.PhononMode,
    },
    "Vectors (arrows)": {
        "Force / displacement / velocity arrows": mods.VectorVis,
        "Magnetic moment arrows": lambda: mods.VectorVis("Magnetic Moment", scaling=0.5, alignment="center",
                                                         color=(0.85, 0.15, 0.15)),
        "Arrows colored by length": lambda: mods.VectorVis(color_mapping_property="Magnitude"),
    },
    "Coloring": {
        "Color coding": lambda: mods.ColorCoding("Position.Z"),
        "Assign color": lambda: mods.AssignColor((1.0, 0.2, 0.2)),
    },
    "Modification": {
        "Slice": lambda: mods.Slice((0, 0, 1), 0.0),
        "Replicate": lambda: mods.Replicate((2, 2, 2)),
        "Wrap at periodic boundaries": mods.WrapAtoms,
        "Affine transformation": lambda: mods.AffineTransformation([[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        "Compute property": lambda: mods.ComputeProperty("MyProperty", "Position.Z"),
        "Delete selected": mods.DeleteSelected,
        "Combine datasets (add particles from a file)": mods.CombineDatasets,
    },
    "Selection": {
        "Expression selection": lambda: mods.ExpressionSelection("Position.Z > 0"),
        "Select type": lambda: mods.SelectType("Cu"),
        "Expand selection (neighbors)": mods.ExpandSelection,
        "Invert selection": mods.InvertSelection,
        "Clear selection": mods.ClearSelection,
    },
    "Python": {
        "Python script": mods.PythonScript,
    },
}


def register_modifier(category: str, label: str, factory):
    """Add an entry to the Add-modification menu (used by plugins and new modifiers)."""
    MODIFIER_MENU.setdefault(category, {})[label] = factory


_VECTORS = ("Force", "Displacement", "Velocity", "Magnetic Moment", "Dipole Orientation")
_BOND_STEPS = ("BondAngleDistribution", "BondLengthDistribution", "FindRings")
_TRAJECTORY_STEPS = ("MeanSquaredDisplacement", "VelocityAutocorrelation", "TimeSeries", "TimeAveraging",
                     "GenerateTrajectoryLines", "NebEnergyProfile", "OverlayFrames", "IonicConductivity",
                     "VanHoveCorrelation", "SelfIntermediateScattering", "NonGaussianParameter", "SiteHopping",
                     "LindemannIndex")


def step_unavailable(mod, data, pipeline=None) -> str | None:
    """Why step ``mod`` (as Insert › Step creates it) cannot work on ``data`` (the current frame,
    after the pipeline), or None. The menus grey such steps out with this reason as tooltip."""
    if data is None:
        return None
    name = type(mod).__name__
    frames = pipeline.num_frames if pipeline is not None else 1
    if name in _TRAJECTORY_STEPS and frames < 2:
        return "Needs a trajectory: the data has a single frame"
    if name in ("CreateIsosurface", "GridSlice", "GridDifference") and not data.grids:
        return "Needs a volumetric grid (CHGCAR, LOCPOT, cube)"
    if name == "VectorVis":
        prop = getattr(mod, "property", None)
        wanted = [prop] if prop else list(_VECTORS)
        if not any(p in data.particles for p in wanted):
            return f"Needs a vector property ({', '.join(wanted)})"
    if name == "PhononMode" and "Phonon Modes" not in data.attributes:
        return "Needs phonon modes (phonopy band.yaml, VASP OUTCAR of IBRION=5-8)"
    if name in ("GrainSegmentation", "IdentifyFCCPlanarFaults") and "Orientation" not in data.particles:
        return "Needs Polyhedral template matching with orientations first"
    if name == "TimeAveraging" and str(getattr(mod, "operate_on", "")).startswith("table:"):
        table = mod.operate_on.split(":", 1)[1]
        if table not in data.tables:
            return f"Needs the {table!r} table first (Coordination analysis / RDF)"
    if name == "FreezeProperty" and getattr(mod, "source_property", "Selection") not in data.particles:
        return f"Needs the {getattr(mod, 'source_property', 'Selection')!r} property (select atoms first)"
    if name == "Cavities" and (data.cell is None or not all(data.cell.pbc)):
        return "Needs a cell periodic in all three directions"
    if name == "CoordinationPolyhedra" and _polyhedra_centers(data) is None and "Selection" not in data.particles:
        return "Needs center atoms: select them first (no anion to build polyhedra around)"
    return None


def prepare_step(mod, data) -> list:
    """The steps to add for ``mod``: bond analyses get ``CreateBonds`` (covalent, like the view)
    first when the data has no bonds; Coordination polyhedra get default center types."""
    if data is None:
        return [mod]
    name = type(mod).__name__
    if name in _BOND_STEPS and data.bonds is None:
        return [mods.CreateBonds(mode="covalent"), mod]
    if name == "CoordinationPolyhedra" and mod.center_types is None and "Selection" not in data.particles:
        mod.center_types = _polyhedra_centers(data)
    return [mod]


def fill_modifier_menu(menu, add, context=None):
    """(Re)populate ``menu`` with MODIFIER_MENU; ``add`` receives the new modifier. ``context``
    returns ``(data, pipeline)``: steps that cannot work on that data are greyed out with the
    reason, and the added steps get what they need first (:func:`prepare_step`)."""
    menu.clear()
    for sub in menu.findChildren(QtWidgets.QMenu, options=QtCore.Qt.FindDirectChildrenOnly):
        sub.deleteLater()
    data, pipeline = context() if context is not None else (None, None)

    def run(factory):
        for m in prepare_step(factory(), data):
            add(m)

    for group, items in MODIFIER_MENU.items():
        sub = menu.addMenu(group.replace("&", "&&"))  # a single "&" would be a mnemonic
        sub.setToolTipsVisible(True)
        for label, factory in items.items():
            act = sub.addAction(label, lambda f=factory: run(f))
            try:
                reason = step_unavailable(factory(), data, pipeline)
            except Exception:
                reason = None
            if reason:
                act.setEnabled(False)
                act.setToolTip(reason)


def _discover():
    """Pick up modifiers other threads add to ewald.modifiers without touching this file."""
    known = {type(f()).__name__ for items in MODIFIER_MENU.values() for f in items.values()}
    for name in getattr(mods, "__all__", []):
        cls = getattr(mods, name, None)
        if (isinstance(cls, type) and issubclass(cls, mods.Modifier) and cls not in (mods.Modifier, mods.PythonModifier)
                and name not in known):
            try:
                cls()
            except Exception:
                continue  # needs arguments we cannot guess
            register_modifier("Analysis" if "Analysis" in name or "Structure" in name else "Other", name, cls)
    from .. import plugins

    for name, plugin in plugins.modifiers().items():
        if name in known:
            continue
        try:
            plugin.cls()
        except Exception:
            continue  # needs arguments we cannot guess
        register_modifier(plugin.category, name, plugin.cls)



class FitWidthScrollArea(QtWidgets.QScrollArea):
    """Scrolls vertically only: the page is always as wide as the area, like a document."""

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.widget() is not None:
            self.widget().setFixedWidth(self.viewport().width())

    def setWidget(self, widget):
        super().setWidget(widget)
        if widget is not None:
            widget.setFixedWidth(self.viewport().width())


class _ItemLayout(QtWidgets.QLayout):
    """A QLayout over a plain list of items whose height follows its width: subclasses only say
    where the items go (``_place(rect, move)``, returning the height used) and their minimum size."""

    def __init__(self, parent=None, spacing=6):
        super().__init__(parent)
        self._items = []
        self._gap = spacing

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, i):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):
        return QtCore.Qt.Orientations()

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._place(QtCore.QRect(0, 0, width, 0), move=False)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._place(rect, move=True)

    def sizeHint(self):
        return self.minimumSize()

    def _place(self, rect, move) -> int:
        raise NotImplementedError


class FlowLayout(_ItemLayout):
    """Lays its items out in rows that wrap at the available width (the add-cell bar, the View
    tab's cards). An item wider than the row is narrowed to it."""

    def minimumSize(self):
        size = QtCore.QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        return size + QtCore.QSize(m.left() + m.right(), m.top() + m.bottom())

    def _place(self, rect, move):
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, row_h = r.x(), r.y(), 0
        for item in self._items:
            if item.isEmpty():
                continue
            hint = item.sizeHint()
            w = max(1, min(hint.width(), r.width()))
            h = item.heightForWidth(w) if item.hasHeightForWidth() else hint.height()
            if x + w > r.right() + 1 and row_h:
                x, y, row_h = r.x(), y + row_h + self._gap, 0
            if move:
                item.setGeometry(QtCore.QRect(x, y, w, h))
            x += w + self._gap
            row_h = max(row_h, h)
        return y + row_h - rect.y() + m.bottom()


class MasonryLayout(_ItemLayout):
    """The View tab's cards in equal-width columns: as many columns of at least ``column`` px as fit,
    stretched to the full width, each card going into the shortest column so the columns end
    close together. Cards keep their order within a column."""

    def __init__(self, parent=None, spacing=10, column=300):
        super().__init__(parent, spacing)
        self._column = column

    def minimumSize(self):
        m = self.contentsMargins()
        w = min(self._column, max((i.minimumSize().width() for i in self._items), default=0))
        return QtCore.QSize(w + m.left() + m.right(), m.top() + m.bottom())

    def columns(self, width: int) -> int:
        m = self.contentsMargins()
        inner = width - m.left() - m.right()
        shown = sum(not i.isEmpty() for i in self._items)
        return max(1, min(shown, (inner + self._gap) // (self._column + self._gap)))

    def _place(self, rect, move):
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        n = self.columns(rect.width())
        w = max(1, (r.width() - (n - 1) * self._gap) // n)
        tops = [r.y()] * n
        for item in self._items:
            if item.isEmpty():
                continue
            h = item.heightForWidth(w) if item.hasHeightForWidth() else item.sizeHint().height()
            k = tops.index(min(tops))
            if move:
                item.setGeometry(QtCore.QRect(r.x() + k * (w + self._gap), tops[k], w, h))
            tops[k] += h + self._gap
        return max(tops) - self._gap - rect.y() + m.bottom()


class _FlowPage(QtWidgets.QWidget):
    """The page of a :class:`FitWidthScrollArea` whose layout wraps: as tall as its rows."""

    def _fit(self):
        h = self.layout().heightForWidth(self.width())
        if h != self.minimumHeight():
            self.setMinimumHeight(h)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def event(self, event):
        done = super().event(event)
        if event.type() == QtCore.QEvent.LayoutRequest and self.layout() is not None:
            self._fit()        # a card folded or grew
        return done


class _CardHead(QtWidgets.QWidget):
    """A card's title row; a click anywhere on it folds the card."""

    clicked = QtCore.Signal()

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class _Group(QtWidgets.QWidget):
    """A switchable sub-section of a View tab card (Replicate cell, Boundary, Light): a rule, a check box
    title, and rows that show only while it is checked. Answers like a checkable QGroupBox."""

    toggled = QtCore.Signal(bool)

    def __init__(self, title, checked, tip):
        super().__init__(objectName="viewGroup", toolTip=tip)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(8)
        rule = QtWidgets.QFrame(objectName="viewRule")
        rule.setFixedHeight(1)
        lay.addWidget(rule)
        self.check = QtWidgets.QCheckBox(title, checked=checked, objectName="viewGroupTitle")
        lay.addWidget(self.check)
        self.rows = QtWidgets.QWidget(objectName="viewBody")
        lay.addWidget(self.rows)   # parent first: shown without one, it would flash up as a window of its own
        self.rows.setVisible(checked)
        self.check.toggled.connect(self.rows.setVisible)
        self.check.toggled.connect(self.toggled)

    def title(self):
        return self.check.text()

    def isChecked(self):
        return self.check.isChecked()

    def setChecked(self, on):
        self.check.setChecked(on)

    def event(self, event):
        if event.type() == QtCore.QEvent.DynamicPropertyChange:   # marked "set": restyle the title
            self.check.setProperty("set", self.property("set"))
            self.check.style().unpolish(self.check)
            self.check.style().polish(self.check)
        return super().event(event)


class _Card(QtWidgets.QFrame):
    """A View tab card: a foldable title row over its settings, as wide as its column."""

    def __init__(self):
        super().__init__(objectName="viewSection")
        self.setMinimumWidth(200)
        self.folded = False


# View tab cards, in order -> the pipe.view settings they show (marked when the notebook sets one)
_SECTION_KEYS = {
    "Atoms": ("style", "theme", "atom_style", "sphere_resolution", "radius_scale", "radius_preset", "oxidation_states",
              "atoms"),
    "Colors": ("color_by", "colormap", "color_range"),
    "Types": ("colors", "radii", "transparency"),
    "Bonds": ("bonds", "bond_radius", "bond_pairs", "bond_factor"),
    "Polyhedra": ("surfaces",),
    "Surfaces": ("surfaces",),
    "Cell": ("cell", "cell_width", "cell_color", "replicate", "replicate_cell", "boundary", "boundary_bonds"),
    "Labels": ("labels", "selection"),
    "Camera": ("frame", "direction", "zoom", "orthographic", "camera", "light"),
    "Elements": ("visuals", "vectors", "trajectory_width", "trajectory_color_by", "trajectory_colormap",
                 "trajectory_color_range", "trajectory_time_range", "trajectory_trail", "trajectory_style",
                 "trajectory_radius"),
}
# widest form label of the View tab: every card's label column is this wide, so fields line up
_LABEL_WIDEST = "Sphere detail"


class DisplayPanel(AtomsCards, ColorsCard, BondsCard, SurfacesCards, TrajectoryCard, CellCards, CameraLightCards,
                   QtWidgets.QWidget):
    """The View tab: how the structure is drawn, as foldable cards (Atoms, Types, Bonds, Polyhedra, Surfaces, Cell,
    Labels, Camera, Elements) in equal-width columns below the 3D view, one column when the tab is
    narrow. Every form shares one label column width so fields line up across cards. Every value is a
    ``pipe.view`` setting; the ones the notebook's view cell sets are marked, and a change made
    here goes back into that cell. Steps live in notebook cells; this tab only changes the look."""

    styleChanged = QtCore.Signal()               # visual elements changed -> redraw only
    modifierRequested = QtCore.Signal(object)    # e.g. "Use as Create bonds modifier": a notebook step
    stepRequested = QtCore.Signal(object)        # Polyhedra › Edit step: show that modifier's cell and its Python
    cameraRequested = QtCore.Signal()            # Camera › Save camera: write it into the view cell

    def __init__(self, style=None, parent=None):
        super().__init__(parent)
        from .style import ViewStyle

        _discover()
        self.pipeline = None
        self.style = style or ViewStyle()
        self.data = None
        self._emitting = False
        self._marks = []          # (label, keys): marked when the notebook's view sets one of keys
        self._forms = {}          # plugin visual index -> its ParameterForm
        self._form = None         # the last plugin visual form built (tests)
        self.folded = set()       # titles of folded cards; kept across rebuilds
        self._label_w = self.fontMetrics().horizontalAdvance(_LABEL_WIDEST) + 8
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        self.visual_menu = QtWidgets.QMenu(self)
        self.visual_menu.aboutToShow.connect(self._fill_visual_menu)
        self.setContextMenuPolicy(QtCore.Qt.ActionsContextMenu)   # right-click on a card title or between cards
        self.addAction(QtGui.QAction("Fold all cards", self, triggered=lambda: self.fold_all(True)))
        self.addAction(QtGui.QAction("Unfold all cards", self, triggered=lambda: self.fold_all(False)))
        self.scroll = FitWidthScrollArea(objectName="viewScroll")
        self.scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        lay.addWidget(self.scroll, 1)
        self._sections = {}

    _stale = False   # the style changed while the tab was hidden: rebuild the cards when shown
    _unbuilt = False   # ... before any card was built (a window that starts): built when shown or asked for

    @property
    def sections(self) -> dict:
        """The cards by title; built now if they still waited for the tab to be shown."""
        self._build_pending()
        return self._sections

    @sections.setter
    def sections(self, value):
        self._sections = value

    def _build_pending(self):
        if self._unbuilt:
            self._unbuilt = False
            self.refresh(now=True)

    @property
    def _forms(self) -> dict:
        """Plugin visual index -> its ParameterForm; like :attr:`sections`, built when asked for."""
        self._build_pending()
        return self._forms_

    @_forms.setter
    def _forms(self, value):
        self._forms_ = value

    def showEvent(self, event):
        if self._stale:
            self.refresh()
        super().showEvent(event)

    # ------------------------------------------------------------------ model
    def set_pipeline(self, pipeline):
        self.pipeline = pipeline
        self.refresh()

    def set_data(self, data, refresh: bool = False):
        old = _types(self.data)
        self.data = data
        if refresh or _types(data) != old:  # another file, or code changed pipe.view: rebuild
            self.refresh()
        else:
            self.update_status()

    def _emit(self):
        """A change made here: redraw and write it into the view cell, without rebuilding the
        cards (the widget being edited stays), then mark what the notebook now sets."""
        self._emitting = True
        try:
            self.styleChanged.emit()
        finally:
            self._emitting = False
        self.update_marks()

    def refresh(self, select=None, now=False):
        """Rebuild the cards from the style (``select`` is accepted for older callers). While
        the tab is hidden (its usual state) the cards are rebuilt when it is shown: opening a
        notebook rebuilt them for its saved style, a third of the time the open took. (Only in a
        window on screen: a panel of its own is filled at once.)"""
        if self._emitting:
            self.update_marks()
            return
        hidden = not now and not self.isVisible() and self.window() is not self
        if self._sections and hidden and self.window().isVisible():
            self._stale = True
            return
        if not self._sections and hidden:   # the window is being built: 0.2 s of its start for a hidden tab
            self._stale = self._unbuilt = True
            return
        self._stale = self._unbuilt = False
        self._marks, self._forms = [], {}
        fm = self.fontMetrics()
        self._label_w = fm.horizontalAdvance(_LABEL_WIDEST) + 8
        page = _FlowPage(objectName="viewPage")
        flow = MasonryLayout(page, spacing=10, column=max(280, fm.averageCharWidth() * 40))
        flow.setContentsMargins(10, 10, 10, 10)
        self._sections = {}
        builders = {"Atoms": self._particles_editor, "Colors": self._colors_editor, "Types": self._types_editor, "Bonds": self._bonds_editor,
                    "Polyhedra": self._polyhedra_editor, "Surfaces": self._surfaces_editor, "Cell": self._cell_editor, "Labels": self._labels_editor,
                    "Camera": self._camera_editor, "Elements": self._elements_editor}
        for title in _SECTION_KEYS:
            card = self._section(title, builders[title]())
            self._sections[title] = card
            flow.addWidget(card)
        old = self.scroll.takeWidget()
        if old is not None:
            old.deleteLater()
        self.scroll.setWidget(page)
        self.update_status()
        self.update_marks()

    def _section(self, title, body):
        card = _Card()
        lay = QtWidgets.QVBoxLayout(card)
        lay.setContentsMargins(12, 6, 12, 12)
        lay.setSpacing(8)
        head = _CardHead(objectName="viewSectionHead", toolTip=f"Fold or unfold {title}")
        head.setCursor(QtCore.Qt.PointingHandCursor)
        row = QtWidgets.QHBoxLayout(head)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        fold = header.button("chevron_down", f"Fold {title}", name="viewFold")
        fold.setFixedSize(20, 20)
        fold.setIconSize(QtCore.QSize(14, 14))
        name = QtWidgets.QLabel(title.upper(), objectName="viewSectionTitle")
        mark = QtWidgets.QLabel("", objectName="viewSectionMark")
        row.addWidget(fold)
        row.addWidget(name)
        row.addStretch(1)
        row.addWidget(mark)
        lay.addWidget(head)
        content = QtWidgets.QWidget(objectName="viewBody")
        inner = QtWidgets.QVBoxLayout(content)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(8)
        body.setObjectName("viewBody")
        inner.addWidget(body)
        card.status = QtWidgets.QLabel("", objectName="viewStatus", wordWrap=True)
        card.status.hide()
        inner.addWidget(card.status)
        lay.addWidget(content)
        card.content, card.fold = content, fold
        head.clicked.connect(lambda t=title: self.set_folded(t, t not in self.folded))
        fold.clicked.connect(lambda _=False, t=title: self.set_folded(t, t not in self.folded))
        self._show_folded(card, title in self.folded)
        self._marks.append((mark, _SECTION_KEYS[title]))
        return card

    def set_folded(self, title: str, folded: bool):
        """Fold (only the title row shows) or unfold the card ``title``; stays so across rebuilds."""
        (self.folded.add if folded else self.folded.discard)(title)
        if title in self._sections:
            self._show_folded(self._sections[title], folded)

    def fold_all(self, folded: bool = True):
        """Fold (or unfold) every card; the window keeps the folded cards for the next start."""
        for title in list(self._sections) or list(_SECTION_KEYS):
            self.set_folded(title, folded)

    @staticmethod
    def _show_folded(card, folded):
        card.folded = folded
        card.content.setVisible(not folded)
        header.set_icon(card.fold, "chevron_right" if folded else "chevron_down")
        card.fold.setToolTip(("Unfold " if folded else "Fold ") + card.fold.toolTip().split(" ", 1)[1])

    def _form_layout(self, parent=None, top=0):
        """A form whose label column is as wide as every other card's."""
        f = QtWidgets.QFormLayout(parent)
        f.setContentsMargins(0, top, 0, 0)
        f.setHorizontalSpacing(10)
        f.setVerticalSpacing(6)
        f.setLabelAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        f.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        f.setRowWrapPolicy(QtWidgets.QFormLayout.DontWrapRows)
        return f

    def _group(self, title, checked, tip):
        """A switchable sub-section of a card (Replicate cell, Boundary, Light): a title with a check box
        over a rule, its rows in the card's own label and field columns."""
        box = _Group(title, checked, tip)
        return box, self._form_layout(box.rows)

    def _buttons(self, *buttons):
        """A row of card actions, left-aligned."""
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        for b in buttons:
            row.addWidget(b)
        row.addStretch(1)
        return row

    @staticmethod
    def _fit_table(table, rows=8):
        """A table exactly as tall as its header and up to ``rows`` rows: no empty band below the rows."""
        table.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        table.setShowGrid(False)
        table.setAlternatingRowColors(False)
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        table.setFocusPolicy(QtCore.Qt.ClickFocus)
        vh = table.verticalHeader()
        vh.setDefaultSectionSize(max(26, table.fontMetrics().height() + 12))
        n = min(rows, table.rowCount())
        h = table.horizontalHeader().sizeHint().height() + n * vh.defaultSectionSize() + 2 * table.frameWidth()
        table.setFixedHeight(h)

    @staticmethod
    def _cell_spin(spin):
        """A number edited inside a table cell, right-aligned; theme.py hides its arrows (wheel and keys
        still step). Not ``NoButtons``: with a style sheet that leaves the editor 1 px wide."""
        spin.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        return spin

    @staticmethod
    def _numeric_headers(table, *columns):
        for c in columns:
            table.horizontalHeaderItem(c).setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)

    @staticmethod
    def _swatch(rgb, tip):
        """A color chip for a table cell; returns (cell widget, button)."""
        cell = QtWidgets.QWidget(objectName="viewCell")
        lay = QtWidgets.QHBoxLayout(cell)
        lay.setContentsMargins(6, 4, 6, 4)
        btn = QtWidgets.QPushButton(toolTip=tip, objectName="viewSwatch")
        btn.setFixedHeight(16)
        btn.setMinimumWidth(24)
        _paint_swatch(btn, QtGui.QColor.fromRgbF(*np.clip(rgb, 0, 1)).name())
        lay.addWidget(btn)
        return cell, btn

    def _row(self, form, label, widget, *keys):
        """A form row whose label is marked when the notebook's view sets one of ``keys``."""
        lab = QtWidgets.QLabel(label, objectName="viewLabel")
        lab.setFixedWidth(self._label_w)
        form.addRow(lab, widget)
        if keys:
            self._marks.append((lab, keys))
        return lab

    def _set_keys(self) -> dict:
        view = getattr(self.pipeline, "view", None) if self.pipeline is not None else None
        try:
            return view.changed() if view is not None else {}
        except Exception:  # noqa: BLE001 - a view a plugin replaced
            return {}

    def update_marks(self):
        """Mark rows and cards whose settings the notebook's view cell sets (tooltip: the values)."""
        if self._unbuilt:   # no cards yet: they are marked when they are built
            return
        values = self._set_keys()
        for lab, keys in self._marks:
            try:
                set_here = [k for k in keys if k in values]
            except RuntimeError:  # a card deleted by a rebuild
                continue
            if lab.objectName() == "viewSectionMark":
                lab.setText("in notebook" if set_here else "")
            lab.setProperty("set", bool(set_here))
            lab.setToolTip("Set in the notebook's view cell:\n" + "\n".join(
                f"{k}={_short(values[k])}" for k in set_here) if set_here else "Default (not in the notebook)")
            lab.style().unpolish(lab)
            lab.style().polish(lab)

    def update_status(self):
        """Counts and periodicity of the current frame under the cards (no rebuild)."""
        self._fill_color_legend()
        if self.data is None or not self._sections:
            return
        types = self._sections["Types"].status
        types.setText(f"{self.data.count:,} atoms")
        types.show()
        cell = self._sections["Cell"].status
        if self.data.cell.is_valid:
            cell.setText(cell_summary(self.data.cell))
            cell.show()

    # ------------------------------------------------------------------ editing
    def add_modifier(self, mod):
        """Buttons here that make a step (Use as Create bonds modifier) ask the notebook for it."""
        self.modifierRequested.emit(mod)

    def _fill_visual_menu(self):
        from .. import plugins

        self.visual_menu.clear()
        extra = [p for p in plugins.visuals().values() if not p.builtin]
        if not extra:
            act = self.visual_menu.addAction("No visual element plugins installed")
            act.setEnabled(False)
            return
        for p in sorted(extra, key=lambda p: (p.category, p.name)):
            act = self.visual_menu.addAction(p.name)
            act.setToolTip(p.description)
            act.triggered.connect(lambda _=False, p=p: self.add_visual(p.name))

    def add_visual(self, name: str):
        """Add a registered visual element (constructed with its defaults) to the style."""
        from ..scene import coerce_visuals, visual_to_dict

        (el,) = coerce_visuals([name])
        self.style.visuals.append(visual_to_dict(el))
        self.styleChanged.emit()
        self.refresh()
        self._form = self._forms.get(len(self.style.visuals) - 1)

    def remove_visual(self, k: int):
        del self.style.visuals[k]
        self.styleChanged.emit()
        self.refresh()

    def set_visual_enabled(self, k: int, on: bool):
        self.style.visuals[k]["enabled"] = on
        self._emit()

    def _set(self, name, value):
        setattr(self.style, name, value)
        self._emit()

    # ------------------------------------------------------------------ cards
    def _elements_editor(self):
        """Plugin visual elements (cell axes, halos, ...): a switch, their parameters and Remove."""
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self._trajectory_editor())
        for k, entry in enumerate(self.style.visuals):
            lay.addWidget(self._plugin_visual_editor(k, entry))
        if not self.style.visuals:
            lay.addWidget(QtWidgets.QLabel("Cell axes, halos and other drawn extras from plugins.",
                                           objectName="muted", wordWrap=True))
        add = QtWidgets.QPushButton("Add element", objectName="viewAdd",
                                    toolTip="Add a visual element (cell axes, halos, … from plugins)")
        add.setMenu(self.visual_menu)
        self.visual_button = add
        lay.addLayout(self._buttons(add))
        return w

    def _plugin_visual_editor(self, k, entry):
        """Parameter form of a plugin visual element, built from its constructor like a modifier's."""
        from ..scene import coerce_visuals, visual_to_dict

        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 4)
        head = QtWidgets.QHBoxLayout()
        on = QtWidgets.QCheckBox(entry["name"], checked=entry.get("enabled", True))
        on.toggled.connect(lambda v, k=k: self.set_visual_enabled(k, v))
        head.addWidget(on, 1)
        rm = header.button("delete", f"Remove {entry['name']}", name="headerButton")
        rm.clicked.connect(lambda _=False, k=k: self.remove_visual(k))
        head.addWidget(rm)
        lay.addLayout(head)
        try:
            (el,) = coerce_visuals([entry])
        except Exception as exc:  # plugin no longer installed, or its parameters changed
            lay.addWidget(QtWidgets.QLabel(f"{type(exc).__name__}: {exc}", wordWrap=True, objectName="viewError"))
            return w
        form = self._forms[k] = self._form = ParameterForm(el)
        lay.addWidget(form)

        def apply():
            form.apply()
            self.style.visuals[k] = {**visual_to_dict(el), "enabled": self.style.visuals[k].get("enabled", True)}
            self._emit()

        button = QtWidgets.QPushButton(native_text("Apply  (Ctrl+Enter)"))
        button.setObjectName("primary")
        button.clicked.connect(apply)
        QtGui.QShortcut(QtGui.QKeySequence("Ctrl+Return"), w, activated=apply)
        lay.addWidget(button, 0, QtCore.Qt.AlignLeft)
        return w


def _types(data):
    from ..render import type_groups

    if data is None:
        return None
    real = data.count - int(data.attributes.get("OverlayFrames.count", 0))   # NEB ghosts vary per frame
    return real, tuple(sorted(map(str, type_groups(data.types)[0])))


def cell_summary(cell) -> str:
    m = cell.matrix
    a, b, c = np.linalg.norm(m, axis=1)
    ang = lambda u, v: np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))
    return (f"a={a:.4f}  b={b:.4f}  c={c:.4f} Å\n"
            f"α={ang(m[1], m[2]):.2f}°  β={ang(m[0], m[2]):.2f}°  γ={ang(m[0], m[1]):.2f}°\n"
            f"V={cell.volume:.2f} Å³   PBC {' '.join('T' if p else 'F' for p in cell.pbc)}")

