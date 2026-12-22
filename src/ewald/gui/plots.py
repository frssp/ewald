"""Plots tab: draw any data table (g(r), histograms, user tables) with matplotlib.

Tables whose first column is ``Step``/``Timestep`` (the ``Steps`` table from log.lammps,
OSZICAR, OUTCAR, vasprun.xml) are time series: a column is picked under "y" and a marker
follows the current frame. Changing frames only moves that marker. Tables named ``*-peaks``
(``PowderDiffraction``) draw as sticks, and an ``Experimental`` column as points under the rest.

Plots are linked to the 3D view (:mod:`ewald.linking`): dragging an x range on a histogram,
g(r), bond length or bond angle plot selects those particles (``atomsSelected``), dragging on a
per-frame plot selects frames (``framesSelected``; Shift+drag a box to select by value too) and
a click there jumps to a frame (``frameRequested``). The other way, :meth:`set_highlight` draws
the viewport's selected particles on the plot and :meth:`set_frame_selection` the selected frames.

The "Phonon Bands" table of a phonon file (band.yaml, OUTCAR of IBRION=5-8) is drawn as a band
structure with its high-symmetry labels; clicking a band picks that mode (``phononModePicked``,
which the main window plays through the PhononMode modifier) and a circle marks the mode shown.

The "DOS" and "Bands" tables of a VASP run with electronic output (vasprun.xml, vaspout.h5;
:mod:`ewald.electronic`) are drawn as a density of states and a band structure, relative to the
Fermi energy. The particles selected in the viewport show up as their projected DOS (restricted
to the orbital of the chosen column, e.g. "Ga d") or, with band projections (LORBIT >= 10), as
fat bands whose markers grow with the selected atoms' weight in each state.

The ``NEB`` table (``NebEnergyProfile``) is drawn as an energy profile: the spline, the
images as points, the current image highlighted, the barriers in the corner; clicking an
image goes to its frame (its ``Frame`` column links it like a per-frame plot).

Every plot can be navigated the same way: the wheel zooms x around the cursor (Ctrl+wheel: y;
the energy axis on a band structure), a right or middle drag pans, a left drag on a plot that
selects nothing (DOS, bands, phonons, maps) zooms to the dragged range and a double-click goes
back to the full range (:meth:`set_view`, :meth:`reset_view`; ``viewChanged`` reports it). The
range stays while frames change and *Save plot…* writes what is shown. DOS and band structure
share one energy window, also typed in the E boxes. Hovering shows the values under the cursor
and, on a per-frame plot, the frame (the NEB image) a click goes to; a click on a two-CV plot
goes to the nearest frame.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .. import linking, plotstyle, units, views
from ..linking import grid_map
from .foldrow import FoldingRow
from .theme import TOKENS


ENERGY_WINDOW = (-6.0, 6.0)  # eV around the Fermi energy shown for DOS and bands
ZOOM_STEP = 1.25             # range factor per wheel step
CLICK_RADIUS = 12.0          # px: a click on a two-CV plot goes to a frame this close
NAV_HINT = "Wheel: zoom (Ctrl: other axis) · right or middle drag: pan · double-click: full range"
SCREEN_FONT = 9.0            # pt on the canvas (12 px at 100 dpi, the UI font)
SHORT_HEIGHT = 300           # px: a lower Plots panel keeps one row of controls (the rest under ⋯)
FONT_FULL_HEIGHT = 320       # px of canvas from which the screen font is SCREEN_FONT; below it shrinks
MIN_FONT_SCALE = 0.78        # ... to at most this fraction (a saved plot keeps its own size)
USER_RC: dict = {}           # rcParams of the user's style file (ewald.plotstyle.read_style), set by Preferences


def _user_rc(exporting: bool) -> dict:
    """The style file's rcParams for a plot: all of them in a saved file; on screen the UI theme
    keeps its colors and the canvas its readable font size."""
    if exporting:
        return dict(USER_RC)
    return {k: v for k, v in plotstyle.screen_rc(USER_RC, TOKENS).items() if k != "font.size"}


def _styled(method):
    """Run a drawing method in the plot style, in the colors of the active UI theme."""
    def wrapper(self, *args, **kwargs):
        with plotstyle.context(TOKENS, self._font_size, _user_rc(self._exporting)):
            return method(self, *args, **kwargs)
    wrapper.__name__, wrapper.__doc__ = method.__name__, method.__doc__
    return wrapper


class PlotsPanel(QtWidgets.QWidget):
    atomsSelected = QtCore.Signal(object)       # particle indices picked by a dragged range
    framesSelected = QtCore.Signal(object)      # frame numbers picked on a per-frame plot
    frameRequested = QtCore.Signal(int)         # click on a time series: go to this frame
    expressionRequested = QtCore.Signal(str)    # keep the range as an ExpressionSelection
    phononModePicked = QtCore.Signal(int, int)  # click on a phonon band: (q-point, band), 0-based
    viewChanged = QtCore.Signal(object, object)  # zoomed / panned range (xlim, ylim), None = full
    axisViewRequested = QtCore.Signal(object)   # (axis, lo, hi): the 3D view follows a profile; None: stop
    axisHovered = QtCore.Signal(object)         # (axis, x) under the cursor on a profile; None: left
    axisRangeSelected = QtCore.Signal(object)   # (axis, lo, hi) dragged on a profile; None: dropped

    def __init__(self, parent=None):
        super().__init__(parent)
        self.data = None
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        self.top_bar = FoldingRow()   # its labels go first in a narrow panel
        bar = QtWidgets.QHBoxLayout(self.top_bar)
        bar.setContentsMargins(0, 0, 0, 0)
        self.table = QtWidgets.QComboBox()
        self.table.currentTextChanged.connect(self.redraw)
        self.column = QtWidgets.QComboBox(toolTip="Column to plot (all columns share one axis)")
        self.column.currentTextChanged.connect(self.redraw)
        self.hist = QtWidgets.QComboBox()
        self.hist.currentTextChanged.connect(self.redraw)
        for box in (self.table, self.column, self.hist):   # long table names must not set the panel's width
            box.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(6)
        self.save_button = QtWidgets.QPushButton("Save plot…")
        self.save_button.clicked.connect(self._save)
        self.table_label = QtWidgets.QLabel("Table", objectName="muted")
        self.hist_label = QtWidgets.QLabel("or histogram of", objectName="muted")
        bar.addWidget(self.table_label)
        bar.addWidget(self.table, 1)
        bar.addWidget(QtWidgets.QLabel("y", objectName="muted"))
        bar.addWidget(self.column, 1)
        bar.addWidget(self.hist_label)
        bar.addWidget(self.hist, 1)
        bar.addWidget(self.save_button)
        from .icons import icon

        self.more_button = QtWidgets.QToolButton(objectName="plotMore", toolTip="Save, clear, histogram, ...",
                                                 icon=icon("more"), autoRaise=True)
        self.more_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.more_menu = QtWidgets.QMenu(self.more_button)
        self.more_menu.aboutToShow.connect(self._fill_more_menu)
        self.more_button.setMenu(self.more_menu)
        self.more_button.hide()
        bar.addWidget(self.more_button)
        self.top_bar.set_foldable([self.hist_label, self.table_label])
        lay.addWidget(self.top_bar)
        self.sel_row = QtWidgets.QWidget()
        sel = QtWidgets.QHBoxLayout(self.sel_row)
        sel.setContentsMargins(0, 0, 0, 0)
        self._sel_layout = sel
        self.energy_label = QtWidgets.QLabel("E", objectName="muted")
        self.e_min, self.e_max = (QtWidgets.QDoubleSpinBox(minimum=-1000, maximum=1000, singleStep=0.5, decimals=2,
                                                           suffix=" eV", value=v, keyboardTracking=False)
                                  for v in ENERGY_WINDOW)
        self.e_min.setToolTip("Lowest energy shown, relative to the Fermi energy")
        self.e_max.setToolTip("Highest energy shown, relative to the Fermi energy")
        sel.addWidget(self.energy_label)
        for box in (self.e_min, self.e_max):
            box.valueChanged.connect(self._energy_typed)
            sel.addWidget(box)
        self.link_label = QtWidgets.QLabel(objectName="muted")
        self.link_label.setMinimumWidth(0)   # the hint gives way to the buttons in a narrow panel
        self.link_label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.keep = QtWidgets.QPushButton("Keep as selection", toolTip="Add an Expression selection "
                                          "modifier for this range, re-evaluated on every frame")
        self.keep.clicked.connect(self._keep)
        self.clear = QtWidgets.QPushButton("Clear", toolTip="Clear the plot selection")
        self.clear.clicked.connect(self.clear_selection)
        self.sync = QtWidgets.QPushButton("Align 3D view", checkable=True,
                                          toolTip="Turn the 3D view side-on to this profile and keep its "
                                          "range with the plot's: zooming or panning either moves both")
        self.sync.toggled.connect(self._sync_toggled)
        self.viewChanged.connect(self._request_axis_view)   # wheel, pan, double-click: the 3D view follows
        sel.addWidget(self.link_label, 1)
        self.readout = QtWidgets.QLabel(objectName="muted", toolTip=NAV_HINT)
        sel.addWidget(self.readout)
        sel.addWidget(self.sync)
        sel.addWidget(self.keep)
        sel.addWidget(self.clear)
        lay.addWidget(self.sel_row)
        self.short = False           # a low panel: one row of controls, the rest under ⋯ (D-entry P8)
        self._compact = False
        self._screen_font = SCREEN_FONT
        # matplotlib (0.3 s to import) and the canvas are made on first use of ``figure``/``canvas``
        self._figure = self._canvas = None
        self._canvas_slot = QtWidgets.QWidget()
        lay.addWidget(self._canvas_slot, 1)
        self._drawn = None   # (table x column, y choice) currently on the canvas
        self._live = None    # artists a new frame can update in place (see _update_in_place)
        self._marker = None  # current-frame line on a time-series plot, current mode on a band plot
        self._phonon = None  # (modes, x) while a phonon band structure is on the canvas
        self._elec = None    # (ElectronicStructure, "DOS" | "Bands", column) while one is on the canvas
        self.pipeline = None         # for mapping table rows to frames
        self.structure = None        # () -> the 3D view's frame: the atoms of a profile shown on its own
        self._hovered = False        # the cursor's position was sent (axisHovered)
        self.link = None             # linking.Link of the plot on the canvas
        self.highlight = []          # particles selected in the viewport, drawn on the plot
        self.frame_selection = []    # frames selected (here or in the timeline)
        self._range = None           # (lo, hi) of the dragged particle range
        self._box = None             # (x1, x2, y1, y2) of the dragged frame box
        self._ax = self._ax2 = None
        self._bars = False
        self._edges = None           # histogram bin edges, for the highlight overlay
        self._press = None
        self._rubber = None
        self._overlays = []
        self._font_size = SCREEN_FONT   # the screen font follows the panel's height (_fit_font)
        self._exporting = False      # drawing a file: no UI hints, no current-frame marker
        self._xname = ""             # x column of the plot, for the selection text
        self._view = {}              # ranges the user zoomed to: {"x": (lo, hi), "y": (lo, hi)}
        self._view_key = None        # (table, column, histogram) the zoom belongs to
        self._energy_window = tuple(ENERGY_WINDOW)  # shared by the DOS and the band structure
        self._pan = None
        self.extra_menu = None       # () -> [(label, callable)]: a cell's entries (where the plot is shown)
        self.drawing = None          # views.Drawing drawn instead of a table (a comparison, a cell's numbers)
        self._update_controls()

    def set_drawing(self, drawing):
        """Draw ``drawing`` (:class:`ewald.views.Drawing`: a comparison of frames or columns, or
        numbers a cell computed) instead of a table of the frame: its numbers stay while frames
        change, zoom and pan work as on any plot, and a range dragged on a comparison of a linked
        table or histogram selects the atoms of the 3D view's frame (:meth:`set_data` gives it)."""
        if drawing is self.drawing:
            return
        self.drawing = drawing
        self.top_bar.setVisible(drawing is None)   # nothing to pick: the cell's code says what is drawn
        self._drawn = None
        self.redraw()

    @property
    def figure(self):
        if self._figure is None:
            self._build_canvas()
        return self._figure

    @figure.setter
    def figure(self, figure):  # export() draws into a print figure for a moment
        self._figure = figure

    @property
    def canvas(self):
        if self._canvas is None:
            self._build_canvas()
        return self._canvas

    @property
    def canvas_built(self) -> bool:
        return self._canvas is not None

    def _build_canvas(self):
        import matplotlib as mpl
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        # outside the plot style a redraw may be running in: the screen figure keeps the rc
        # settings matplotlib started with (its DPI above all)
        with mpl.rc_context(mpl.rcParamsOrig):
            self._figure = Figure(figsize=(5, 3), facecolor=TOKENS["bg"])
            self._canvas = canvas = FigureCanvasQTAgg(self._figure)
        # the canvas paints from the event loop, outside _styled: draw in the style there too
        plotstyle.bind(self._figure, lambda: (TOKENS, self._font_size, _user_rc(self._exporting)))
        self.layout().replaceWidget(self._canvas_slot, canvas)
        self._canvas_slot.deleteLater()
        self._canvas_slot = None
        canvas.mpl_connect("button_press_event", self._on_press)
        canvas.mpl_connect("motion_notify_event", self._on_motion)
        canvas.mpl_connect("button_release_event", self._on_release)
        canvas.mpl_connect("scroll_event", self._on_scroll)
        canvas.mpl_connect("figure_leave_event", lambda *_: self._hover_axis(None))
        canvas.mpl_connect("draw_event", self._on_drawn)

    def compact(self):
        """Narrow layout for a notebook view cell: shorter labels, Save in the cell's menu."""
        self._compact = True
        self.table_label.hide()
        self.hist_label.setText("or")
        self.save_button.hide()
        for combo in (self.table, self.column, self.hist):
            combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(4)
        self.link_label.setWordWrap(True)
        self.link_label.setMinimumWidth(40)

    def save_plot(self):
        self._save()

    def set_data(self, data):
        self.data = data
        cur_t, cur_h = self.table.currentText(), self.hist.currentText()
        have = data is not None   # (a collection of tables alone has no particles: len() 0, falsy)
        for combo, items, cur in ((self.table, [""] + list(data.tables) if have else [""], cur_t),
                                  (self.hist, [""] + [k for k, v in data.particles.items()
                                                      if v.ndim == 1 and v.dtype.kind in "biuf"] if have else [""], cur_h)):
            if [combo.itemText(i) for i in range(combo.count())] == items:
                continue   # the same tables and properties as the last frame
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(items)
            combo.setCurrentText(cur if cur in items else "")
            combo.blockSignals(False)
        if not self.table.currentText() and not self.hist.currentText() and data is not None and data.tables:
            self.table.setCurrentText(next(iter(data.tables)))
        self._fill_columns()
        self.redraw()
        if self._range is not None and self.link is not None and self.link.selects_atoms:
            self._emit_atoms()  # the range stays, its particles follow the frame

    def _table(self):
        d = self.data
        return d.tables.get(self.table.currentText()) if d is not None and not self.hist.currentText() else None

    def _fill_columns(self):
        table = self._table()
        keys = list(table)[1:] if table else []
        cur = self.column.currentText()
        items = (["Energy"] if _is_neb(table) else keys if _is_series(table)
                 else ["(all)"] + keys if len(keys) > 1 else keys)
        if [self.column.itemText(i) for i in range(self.column.count())] == items and \
                (cur in items or not items):
            self.column.setEnabled(len(items) > 1)
            return
        self.column.blockSignals(True)
        self.column.clear()
        self.column.addItems(items)
        self.column.setCurrentText(cur if cur in items else items[0] if items else "")
        self.column.setEnabled(len(items) > 1)
        self.column.blockSignals(False)

    def restyle(self):
        """Redraw in the colors of the UI theme now active (after a theme switch)."""
        self.figure.set_facecolor(TOKENS["bg"])
        self._drawn = None   # a full redraw, not just a moved marker
        self.redraw()

    def _hidden_tab(self) -> bool:
        """Whether nobody can see the plot although its window is on screen: a tab behind
        another one, a folded panel. A plot no window shows yet (a script, a test) is drawn."""
        return not self.isVisible() and self.window() is not self and self.window().isVisible()

    @_styled
    def redraw(self, *_):
        self._fill_columns()
        if self._range is None and not self._exporting and self._hidden_tab():
            # playback redrew every plot of the notebook on every frame, also the tabs behind
            # the one in front; a hidden plot is drawn when it is shown (showEvent). One with a
            # dragged range keeps following the frame: its particles are selected in the 3D view.
            self._redraw_stale = True
            return
        self._redraw_stale = False
        if self.drawing is not None:
            self._redraw_drawing()
            return
        key = self._content_key()
        link = None if self._phonon_modes() is not None or self._electronic() is not None else self._make_link()
        if link != self.link:
            self._range = self._box = None
            self.link = link
            if self.sync.isChecked() and (link is None or link.kind != "space"):
                self.sync.setChecked(False)   # another table: the 3D view is free again
        vkey = (self.table.currentText(), self.column.currentText(), self.hist.currentText())
        if vkey != self._view_key:
            self._view_key, self._view = vkey, {}
        if key is not None and _same_content(key, self._drawn):
            # same data as on the canvas (a frame-independent or trajectory-wide result during
            # playback): move the current-frame marker only, no fig.clear()
            moved = False
            if self._marker is not None:
                before = self._marker_state()
                self._place_marker()
                moved = self._marker_state() != before
            if moved and self._overlay_state() == getattr(self, "_overlay_drawn", None) and self._blit_marker():
                self._update_controls()   # only the marker moved: drawn over the saved figure
                return
            self._draw_overlays(changed=moved)
            self._update_controls()
            return
        if key is not None and self._update_in_place(key):
            # the same plot with new numbers (a per-frame histogram or g(r) during playback):
            # new bar heights or line data on the axes already there, no fig.clear()
            self._drawn = key
            self._draw_overlays()
            self._update_controls()
            return
        self._drawn, self._marker, self._phonon, self._elec = key, None, None, None
        self._live = None
        fig = self.figure
        fig.clear()
        import matplotlib as mpl

        # the theme's background (in the style's rcParams), or the style file's in a saved plot
        fig.set_facecolor(mpl.rcParams["figure.facecolor"])
        ax = self._ax = fig.add_subplot(111, facecolor=mpl.rcParams["axes.facecolor"])
        self._ax2, self._edges, self._overlays, self._rubber = None, None, [], None
        self._bars = False  # integer histogram drawn as bars
        self._xname = ""
        d = self.data
        if d is not None and self.hist.currentText():
            name = self.hist.currentText()
            v = np.asarray(d[name])
            if v.dtype.kind in "iu" and np.ptp(v) < 60:
                vals, counts = np.unique(v, return_counts=True)
                bars = ax.bar(vals, counts, color=TOKENS["accent"], lw=0)
                self._live = ("bars", list(bars), vals)
                self._edges = np.arange(v.min(), v.max() + 2) - 0.5
                self._bars = True
                ax.xaxis.set_major_locator(_integer_locator())
                ax.set_xlim(vals.min() - 1, vals.max() + 1)
                plotstyle.no_minor_x(ax)
            else:
                _, self._edges, patches = ax.hist(v, bins=50, color=TOKENS["accent"], lw=0)
                self._live = ("hist", list(patches))
            ax.set_ylim(bottom=0)
            self._xname = name
            ax.set_xlabel(plotstyle.axis_label(name)); ax.set_ylabel("Count")
        elif d is not None and self._phonon_modes() is not None:
            self._draw_phonon(ax, self._phonon_modes())
        elif d is not None and self._electronic() is not None:
            self._draw_electronic(ax, self._electronic())
        elif d is not None and self.table.currentText() in d.tables and grid_map(d.tables[self.table.currentText()]):
            keys, (x, y, z) = grid_map(d.tables[self.table.currentText()])
            cs = ax.contourf(x, y, z, levels=20, cmap="viridis")
            fig.colorbar(cs, ax=ax, label=plotstyle.axis_label(keys[2]))
            ax.set_xlabel(plotstyle.axis_label(keys[0])); ax.set_ylabel(plotstyle.axis_label(keys[1]))
        elif d is not None and _is_neb(d.tables.get(self.table.currentText())):
            self._draw_neb(ax, d.tables[self.table.currentText()], d.tables.get("NEB spline"))
        elif d is not None and _named_rows(d.tables.get(self.table.currentText())):
            # one value per surface, per run, ...: a bar each, as under a cell
            table = d.tables[self.table.currentText()]
            keys = list(table)
            col = self.column.currentText()
            col = col if col in table else keys[1]
            views._draw_named_rows(ax, {keys[0]: table[keys[0]], col: table[col]}, table.labels, TOKENS["accent"])
            self._xname = keys[0]
        elif d is not None and self.table.currentText() in d.tables:
            table = d.tables[self.table.currentText()]
            keys = list(table)
            x = np.asarray(table[keys[0]])
            col = self.column.currentText()
            if col in table:
                keys = [keys[0], col]
            levels = views.decorations(table)
            sticks = self.table.currentText().endswith("-peaks") and "Intensity" in table
            if sticks:   # reflections (PowderDiffraction)
                keys = [keys[0], "Intensity"]
                ax.vlines(x, 0, np.asarray(table["Intensity"], float), color=TOKENS["accent"], lw=1.0)
                ax.set_ylim(bottom=0)
            lines = []
            for k, label in [] if sticks else zip(keys[1:], plotstyle.legend_labels(keys[1:])):
                y = np.asarray(table[k], dtype=float)
                ok = ~np.isnan(y)  # thermo columns a run did not print
                if k == "Experimental":   # measured pattern under the calculated one
                    line, = ax.plot(x[ok], y[ok], lw=0, marker=".", ms=2.5, color=TOKENS["muted"], label=label,
                                    zorder=1)
                elif k.endswith(" fit"):
                    line, = ax.plot(x[ok], y[ok], ls="--", lw=0.9, label=label, zorder=3)
                else:
                    line, = ax.plot(x[ok], y[ok], label=label, zorder=2)
                lines.append((k, line))
            tu = units.table_units(d, self.table.currentText())
            if lines:
                self._live = ("lines", lines, tuple(table), tu)
            self._xname = keys[0]
            ax.set_xlabel(plotstyle.axis_label(keys[0], tu.get(keys[0])))
            if not _is_series(table):
                plotstyle.start_at_zero(ax, x)
            if sticks or all(k.startswith("Count") for k in keys[1:]) or \
                    self.table.currentText() in ("diffraction", "structure-factor"):
                ax.set_ylim(bottom=0)
            if _is_series(table):
                self._marker = ax.axvline(x[0], color=TOKENS["secondary"], lw=0.8, ls="--")
                self._place_marker()
            ylabels = {plotstyle.axis_label(k, tu.get(k)) for k in keys[1:]}
            if len(ylabels) == 1:
                ax.set_ylabel(ylabels.pop())
            if levels:   # band edges, E_F, plateaus, barriers of an analysis (views._draw_levels)
                import matplotlib as mpl

                views._draw_levels(ax, levels, x, mpl.rcParams["axes.prop_cycle"].by_key()["color"],
                                   ink=TOKENS["text"], muted=TOKENS["muted"])
            if len(keys) > 2 and levels.get("levels"):   # over the level lines where it must
                ax.legend(frameon=True, framealpha=0.85, edgecolor="none")
            elif len(keys) > 2:
                ax.legend()
            if len(x) > 1:
                mid = 0.5 * (x[1:] + x[:-1])
                self._edges = np.concatenate([[x[0] - (mid[0] - x[0])], mid, [x[-1] + (x[-1] - mid[-1])]])
        if self._exporting and self._marker is not None:   # current frame / image / mode: UI state
            self._marker.set_visible(False)
        elif self._marker is not None:
            # left out of the figure's drawing and drawn over it (_on_drawn), so a frame that
            # only moves it repaints the marker alone (_blit_marker)
            self._marker.set_animated(True)
        energy = self._energy_axis()
        for axis, lim in self._view.items():
            if axis != energy:
                (ax.set_xlim if axis == "x" else ax.set_ylim)(lim)
        fig.tight_layout(pad=0.4)
        self._draw_overlays()
        self._update_controls()

    def _redraw_drawing(self):
        """:meth:`redraw` of a :attr:`drawing`: drawn once; a new frame changes only the link
        (the atoms a dragged range selects) and the marks over it."""
        link = self._make_link() if self.drawing.kind == "compare" else None
        if link != self.link:
            self._range = self._box = None
            self.link = link
        key = ("drawing", id(self.drawing), self._exporting)
        if key == self._drawn:
            self._draw_overlays(changed=False)
            self._update_controls()
            return
        self._drawn, self._marker, self._phonon, self._elec, self._live = key, None, None, None, None
        fig = self.figure
        fig.clear()
        import matplotlib as mpl

        fig.set_facecolor(mpl.rcParams["figure.facecolor"])
        self._ax2, self._edges, self._overlays, self._rubber, self._bars = None, None, [], None, False
        axes = self.drawing.draw(fig)
        self._ax = axes[0] if axes else None
        self._xname = self.drawing.data[0] if self.drawing.kind == "compare" else self.drawing.name
        for ax in axes:
            for axis, lim in self._view.items():
                if axis == "x" or ax is self._ax:   # stacked panels share x; y is the top panel's
                    (ax.set_xlim if axis == "x" else ax.set_ylim)(lim)
        fig.tight_layout(pad=0.4)
        self._draw_overlays()
        self._update_controls()

    def _update_in_place(self, key) -> bool:
        """Put new numbers into the artists of the plot on the canvas when only the data
        changed (same table, column and histogram choice, same columns, same number of bins
        or lines). Rebuilding the figure costs about twice as much, so this keeps per-frame
        plots responsive during playback. False when a full redraw is needed."""
        live, ax, d = getattr(self, "_live", None), self._ax, self.data
        if live is None or self._drawn is None or key[0] != self._drawn[0] or ax is None \
                or ax.figure is not self.figure or d is None:
            return False
        kind = live[0]
        if kind in ("hist", "bars"):
            name = self.hist.currentText()
            if not name or name not in d:
                return False
            v = np.asarray(d[name])
            if kind == "hist":
                if v.dtype.kind in "iu" and np.ptp(v) < 60:
                    return False  # now drawn as integer bars
                counts, edges = np.histogram(v, bins=len(live[1]))
                for rect, c, lo, hi in zip(live[1], counts, edges[:-1], edges[1:]):
                    rect.set_x(lo)
                    rect.set_width(hi - lo)
                    rect.set_height(c)
                self._edges = edges
            else:
                if v.dtype.kind not in "iu":
                    return False
                vals, counts = np.unique(v, return_counts=True)
                if not np.array_equal(vals, live[2]):
                    return False  # other values: other bars
                for rect, c in zip(live[1], counts):
                    rect.set_height(c)
            ax.set_autoscale_on(True)  # set_xlim/set_ylim of the last draw turned it off
            _bars_limits(ax, live[1])
            ax.autoscale_view()
            if kind == "bars":
                ax.set_xlim(vals.min() - 1, vals.max() + 1)
            ax.set_ylim(bottom=0)
        elif kind == "lines":
            table = self._table()
            if not table or tuple(table) != live[2] or views.decorations(table) or \
                    units.table_units(d, self.table.currentText()) != live[3]:   # a label changed: draw anew
                return False   # levels are placed for the old numbers: a full redraw
            keys = list(table)
            x = np.asarray(table[keys[0]])
            for k, line in live[1]:
                y = np.asarray(table[k], dtype=float)
                ok = ~np.isnan(y)
                line.set_data(x[ok], y[ok])
            ax.set_autoscale_on(True)  # set_xlim/set_ylim of the last draw turned it off
            ax.relim()
            ax.autoscale_view()
            names = [k for k, _ in live[1]]
            if not _is_series(table):
                plotstyle.start_at_zero(ax, x)
            if all(k.startswith("Count") for k in names) or \
                    self.table.currentText() in ("diffraction", "structure-factor"):
                ax.set_ylim(bottom=0)
            if self._marker is not None:
                self._place_marker()
            if len(x) > 1:
                mid = 0.5 * (x[1:] + x[:-1])
                self._edges = np.concatenate([[x[0] - (mid[0] - x[0])], mid, [x[-1] + (x[-1] - mid[-1])]])
        else:
            return False
        energy = self._energy_axis()
        for axis, lim in self._view.items():
            if axis != energy:
                (ax.set_xlim if axis == "x" else ax.set_ylim)(lim)
        return True

    def _content_key(self):
        """What the canvas would show: the choices and the arrays behind them (compared by
        identity, or by value for a recomputed copy), None when it cannot be told."""
        d = self.data
        if d is None:
            return None
        labels = (self.table.currentText(), self.column.currentText(), self.hist.currentText(),
                  tuple(self._energy_window), self._exporting)
        name = self.hist.currentText()
        if name:
            return labels, (d.particles.get(name),)
        modes = self._phonon_modes()
        if modes is not None:
            return labels, (modes,)
        elec = self._electronic()
        if elec is not None:
            return labels, (elec[0],)
        table = self._table()
        if not table:
            return None
        # the levels and row names drawn with it (an analysis table), compared by value
        labels += (repr(views.decorations(table)), repr(getattr(table, "labels", None)))
        objs = tuple(table.values())
        if _is_neb(table):
            objs += tuple((d.tables.get("NEB spline") or {}).values())
        return labels, objs

    # ------------------------------------------------------------ linked selection
    def _make_link(self):
        d = self.data
        if d is None:
            return None
        nf = self.pipeline.num_frames if self.pipeline is not None else None
        col = self.column.currentText()
        return linking.link_for(d, self.table.currentText() or None, None if col == "(all)" else col,
                                hist=self.hist.currentText() or None, num_frames=nf)

    def _plotted_columns(self):
        table = self._table()
        if not table:
            return None
        col = self.column.currentText()
        return [col] if col in table and col != next(iter(table)) else list(table)[1:]

    def select(self, x1, x2, y1=None, y2=None):
        """Select what the plot's range ``x1``..``x2`` (and ``y1``..``y2`` on a per-frame plot or a
        free energy surface; None for the whole y range) stands for and emit it."""
        link, d = self.link, self.data
        if link is None or d is None:
            return
        if link.selects_atoms:
            self._range = tuple(sorted((float(x1), float(x2))))
            self._emit_atoms()
            self._emit_axis_range()
        else:
            lo, hi = (-np.inf, np.inf) if y1 is None or y2 is None else (y1, y2)
            self._box = (x1, x2, lo, hi)
            frames = linking.frames_in_box(self.pipeline, d, link, x1, x2, lo, hi,
                                           columns=None if link.kind == "frames2d" else self._plotted_columns())
            self.frame_selection = list(frames)
            self.framesSelected.emit(list(frames))
        self._draw_overlays()
        self._update_controls()

    def space_data(self):
        """The frame whose atoms a profile along the cell selects: its own data, or for a table shown
        on its own (an analysis result) the 3D view's frame when its cell fits the profile; None
        otherwise (another structure in the 3D view)."""
        link, d = self.link, self.data
        if link is None or link.kind != "space":
            return d
        if d is not None and d.count:
            return d
        d = self.structure() if self.structure is not None else None
        table = self._table()
        if d is None or not d.count or not table:
            return None
        if link.axis in "abc" and d.cell.is_valid:   # the profile spans this cell's vector (5 % slack)
            length = float(np.linalg.norm(d.cell.matrix["abc".index(link.axis)]))
            if np.nanmax(np.asarray(next(iter(table.values())), float)) > 1.05 * length:
                return None
        return d

    def _emit_axis_range(self):
        """Tell the 3D view which slab a profile's dragged range covers (None: no range)."""
        link = self.link
        if self._range is not None and link is not None and link.kind == "space":
            self.axisRangeSelected.emit((link.axis, *self._range))
        else:
            self.axisRangeSelected.emit(None)

    def _emit_atoms(self):
        try:
            d = self.space_data()
            if d is None:
                raise ValueError("the 3D view shows another structure")
            idx = linking.atoms_in_range(d, self.link, *self._range)
        except Exception as exc:  # e.g. bonds missing on this frame
            self.link_label.setText(f"Selection failed: {exc}")
            return
        self._selected_count = len(idx)
        self.atomsSelected.emit(idx)
        self._update_controls()

    def clear_selection(self):
        """Drop the dragged range/box; emits an empty selection of the same kind."""
        atoms = self._range is not None
        frames = self._box is not None or bool(self.frame_selection)
        self._range = self._box = None
        if atoms:
            self.atomsSelected.emit(np.zeros(0, dtype=int))
            self._emit_axis_range()
        if frames:
            self.frame_selection = []
            self.framesSelected.emit([])
        self._draw_overlays()
        self._update_controls()

    def forget_selection(self, frames: bool = True):
        """Drop the dragged particle range (and the frame selection) without emitting it as a
        selection (the slab it drew in the 3D view goes)."""
        had, self._range = self._range is not None, None
        if had:
            self._emit_axis_range()
        if frames:
            self._box, self.frame_selection = None, []
        self._draw_overlays()
        self._update_controls()

    def set_highlight(self, indices):
        """Draw the particles selected in the viewport on the plot (no signal)."""
        new = list(np.asarray(indices, dtype=int)) if indices is not None else []
        if not new and not self.highlight:
            return   # nothing picked before or now (every frame of playback): the canvas stays
        self.highlight = new
        self._draw_overlays()
        if self._elec is not None:
            self._update_controls()

    def set_frame_selection(self, frames):
        """Mark the selected frames on a per-frame plot (no signal)."""
        self.frame_selection = list(frames or [])
        if not self.frame_selection:
            self._box = None
        self._draw_overlays()
        self._update_controls()

    def _update_controls(self):
        link = self.link
        text = ""
        if self._elec is not None:
            text = self._electronic_status()
        elif link is None:
            text = ""
        elif self._range is not None:
            lo, hi = self._range
            text = f"{getattr(self, '_selected_count', 0)} particles with {self._xlabel()} in {lo:.4g} – {hi:.4g}"
        elif self.frame_selection and link.kind in ("frames", "frames2d"):
            f = self.frame_selection
            text = f"{len(f)} frame{'s' if len(f) != 1 else ''} selected" + (
                f" ({f[0]}–{f[-1]})" if len(f) > 1 else f" ({f[0]})")
        elif link.kind == "space" and self.space_data() is None:
            text = "The 3D view shows another structure"
        elif link.selects_atoms:
            text = "Drag a range to select particles"
        else:
            text = "Drag to select frames (Shift+drag: by value too), click to go to a frame" \
                if link.kind == "frames" else "Drag a box to select the frames in it"
        self.link_label.setText(text)
        energy = self._elec is not None
        for w in (self.energy_label, self.e_min, self.e_max):
            w.setVisible(energy)
        if energy:
            lo, hi = (self._ax.get_xlim() if self._elec[1] == "DOS" else self._ax.get_ylim()) \
                if self._ax is not None else self._energy_window
            for box, v in ((self.e_min, lo), (self.e_max, hi)):
                box.blockSignals(True)
                box.setValue(v)
                box.blockSignals(False)
        space = link is not None and link.kind == "space"
        self.keep.setVisible(link is not None and link.kind in ("property", "space"))
        self.keep.setEnabled(self._range is not None and (not space or self._keep_expression() is not None))
        self.sync.setVisible(space)
        self.sync.setEnabled(space and self.space_data() is not None)
        self.clear.setEnabled(self._range is not None or self._box is not None or bool(self.frame_selection))
        if self.drawing is not None and not self.short:   # a cell's own numbers select nothing
            self.clear.setVisible(link is not None)
        if self.short:
            self._apply_short()

    # ---------------------------------------------------------------- a low panel (P8)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # in the window's panel tabs only (a view cell has its own compact layout)
        short = not self._compact and self.window() is not self and self.height() < SHORT_HEIGHT
        if short != self.short:
            self.set_short(short)
        self._fit_font()

    def set_short(self, on: bool):
        """One row of controls: the table and column choosers with the hint beside them, and a ⋯
        menu with Save plot…, Clear, Keep as selection, Align 3D view and Histogram of."""
        self.short = on
        top = self.top_bar.layout()
        for box in (self.table, self.column):   # the choosers take their text's width, the hint the rest
            top.setStretchFactor(box, 0 if on else 1)
        if on:
            top.insertWidget(top.indexOf(self.save_button), self.link_label, 1)
        else:
            self._sel_layout.insertWidget(self._sel_layout.indexOf(self.readout), self.link_label, 1)
            self.save_button.setVisible(not self._compact)
            self.hist_label.show()
            self.hist.show()
            self.readout.show()
            self.clear.show()
            self.sel_row.show()
            self._update_controls()
        if on:
            self._apply_short()
        self.more_button.setVisible(on)

    def _apply_short(self):
        for w in (self.save_button, self.keep, self.sync, self.clear, self.readout):
            w.hide()
        chosen = bool(self.hist.currentText())     # a chosen histogram keeps its chooser in view
        self.hist.setVisible(chosen)
        self.hist_label.setVisible(chosen)
        self.link_label.show()
        self.sel_row.setVisible(not self.energy_label.isHidden())   # a DOS keeps its energy range

    def _fill_more_menu(self):
        m = self.more_menu
        m.clear()
        m.addAction("Save plot…", self._save)
        if self.clear.isEnabled():
            m.addAction("Clear selection", self.clear_selection)
        link = self.link
        if link is not None and link.kind in ("property", "space"):
            act = m.addAction("Keep as selection", self._keep)
            act.setEnabled(self.keep.isEnabled())
        if link is not None and link.kind == "space":
            act = m.addAction("Align 3D view")
            act.setCheckable(True)
            act.setChecked(self.sync.isChecked())
            act.setEnabled(self.sync.isEnabled())
            act.toggled.connect(self.sync.setChecked)
        names = [self.hist.itemText(i) for i in range(self.hist.count()) if self.hist.itemText(i)]
        if names:
            sub = m.addMenu("Histogram of")
            for name in [""] + names:
                act = sub.addAction(name or "None (plot the table)")
                act.setCheckable(True)
                act.setChecked(self.hist.currentText() == name)
                act.triggered.connect(lambda _=False, n=name: self.hist.setCurrentText(n))
        if self.readout.text():
            m.addSeparator()
            m.addAction(self.readout.text()).setEnabled(False)

    def _fit_font(self):
        """The screen font shrinks with a low canvas (to MIN_FONT_SCALE), so tick labels and axis
        titles leave the data its room; a saved plot keeps the style's size."""
        canvas = self._canvas if self._canvas is not None else self._canvas_slot
        h = canvas.height() if canvas is not None else FONT_FULL_HEIGHT
        scale = max(MIN_FONT_SCALE, min(1.0, h / FONT_FULL_HEIGHT))
        size = math.ceil(SCREEN_FONT * scale * 4) / 4   # quarter points, never below the floor
        if size != self._screen_font:
            self._screen_font = size
            if not self._exporting:
                self._font_size = size
                if self._canvas is not None:
                    if not getattr(self, "_refont", None):
                        self._refont = QtCore.QTimer(self, singleShot=True, interval=60)
                        self._refont.timeout.connect(self._redraw_fonts)
                    self._refont.start()

    def _redraw_fonts(self):
        self._drawn = None    # the cached artists carry the old size
        self.redraw()

    def _highlight_values(self):
        """values_of() for the highlight, cached per frame and plot (a g(r) highlight runs a
        neighbor search); skipped while the tab is hidden and redone when it is shown."""
        if not self.isVisible():
            self._overlays_stale = True
            return np.zeros(0)
        xmax = float(self._edges[-1]) if self._edges is not None else None
        h = np.asarray(self.highlight, dtype=np.int64)
        d = self.space_data()
        key = (id(d), self.link, xmax, len(h), hash(h.tobytes()))
        if getattr(self, "_hl_cache", (None,))[0] != key:
            try:
                vals = linking.values_of(d, self.link, h, xmax=xmax)
            except Exception:  # e.g. no bonds on this frame
                vals = np.zeros(0)
            self._hl_cache = (key, vals)
        return self._hl_cache[1]

    def showEvent(self, event):
        super().showEvent(event)
        if getattr(self, "_redraw_stale", False):
            self._overlays_stale = False
            self.redraw()   # frames went by while the tab was hidden
        elif getattr(self, "_overlays_stale", False):
            self._overlays_stale = False
            self._draw_overlays()

    def _counts_axis(self) -> bool:
        """Whether the plot shows plain counts, so a selection's counts share its y axis."""
        if self.hist.currentText():
            return True
        cols = self._plotted_columns() or []
        return bool(cols) and all(c.startswith("Count") for c in cols)

    def _xlabel(self):
        return self._xname

    def _keep_expression(self):
        d = self.space_data()
        return linking.selection_expression(self.link, *self._range, cell=None if d is None else d.cell) \
            if self._range and self.link is not None else None

    def _keep(self):
        expr = self._keep_expression()
        if expr:
            self.expressionRequested.emit(expr)

    def _overlay_state(self) -> tuple:
        """What the overlays show; with the same state and plot they need no new drawing."""
        d = self.space_data() if self.link is not None and self.link.kind == "space" else self.data
        marks = bool(self.highlight or self.frame_selection)
        return (id(self._ax), self.link, self._range, self._box, tuple(self.frame_selection),
                hash(np.asarray(self.highlight, dtype=np.int64).tobytes()), id(d) if marks else None,
                self._elec is None, self.isVisible())

    def _draw_overlays(self, changed: bool = True):
        """Draw the selection marks again and repaint the canvas. ``changed=False`` (the plot on
        the canvas is the one drawn before): only when the marks differ, since repainting
        draws the whole figure."""
        state = self._overlay_state()
        if not changed and state == getattr(self, "_overlay_drawn", None):
            return
        self._overlay_drawn = state
        self._draw_overlays_now()

    @_styled
    def _draw_overlays_now(self):
        for a in self._overlays:
            try:
                a.remove()
            except (ValueError, AttributeError, NotImplementedError):
                pass
        self._overlays = []
        ax, link, d = self._ax, self.link, self.data
        if link is not None and link.kind == "space":
            d = self.space_data()
        if self._elec is not None and ax is not None and ax.figure is self.figure:
            self._draw_electronic_selection(ax)
            self.canvas.draw_idle()
            return
        if ax is None or link is None or d is None or ax.figure is not self.figure:
            self.canvas.draw_idle()
            return
        pick = TOKENS["pick"]
        if self._range is not None:
            self._overlays.append(ax.axvspan(*self._range, color=pick, alpha=0.15, lw=0))
        if link.kind == "space" and self.highlight:
            # the picked atoms' positions along the profile: ticks on the x axis
            for v in self._highlight_values()[:2000]:
                self._overlays.append(ax.axvline(v, ymin=0, ymax=0.07, color=pick, lw=1.4, zorder=5))
        elif link.selects_atoms and self.highlight:
            vals = self._highlight_values()
            if len(vals) and self._edges is not None and self._counts_axis():
                # counts of a subset: drawn over the full histogram, same axis
                if self._bars:
                    u, c = np.unique(vals, return_counts=True)
                    patches = ax.bar(u, c, color=pick, alpha=0.85)
                else:
                    _, _, patches = ax.hist(vals, bins=self._edges, histtype="stepfilled", color=pick, alpha=0.75)
                self._overlays.extend(patches)
                if self._ax2 is not None:
                    self._ax2.set_visible(False)
            elif len(vals) and self._edges is not None:
                # g(r), frequencies, densities: the selection's counts on their own axis
                if self._ax2 is None:
                    ax.tick_params(which="both", right=False)
                    self._ax2 = ax.twinx()
                    self._ax2.tick_params(which="both", colors=pick, labelcolor=pick)
                    self._ax2.set_ylabel("Selected", color=pick)
                    self.figure.tight_layout(pad=0.4)
                self._ax2.set_visible(True)
                _, _, patches = self._ax2.hist(vals, bins=self._edges, histtype="step", color=pick, lw=1.4)
                self._overlays.extend(patches)
                self._ax2.relim()
                self._ax2.autoscale_view()
            elif self._ax2 is not None:
                self._ax2.set_visible(False)
        elif self._ax2 is not None:
            self._ax2.set_visible(False)
        if link.kind in ("frames", "frames2d"):
            if self._box is not None:
                x1, x2, y1, y2 = self._box
                if np.isfinite(y1):
                    from matplotlib.patches import Rectangle

                    r = Rectangle((min(x1, x2), min(y1, y2)), abs(x2 - x1), abs(y2 - y1), fill=False,
                                  ec=pick, lw=1, ls="--")
                    ax.add_patch(r)
                    self._overlays.append(r)
                else:
                    self._overlays.append(ax.axvspan(x1, x2, color=pick, alpha=0.12, lw=0))
            if self.frame_selection:
                cols = [None] if link.kind == "frames2d" else (self._plotted_columns() or [None])
                for c in cols:
                    try:
                        px, py = linking.frame_points(self.pipeline, d, link, self.frame_selection, column=c)
                    except Exception:
                        continue
                    if len(px):
                        self._overlays.extend(ax.plot(px, py, "o", ms=3.5, color=pick, mec="none", zorder=5))
        self.canvas.draw_idle()

    def _draw_neb(self, ax, table, spline):
        s, e = np.asarray(table["Reaction Coordinate"], float), np.asarray(table["Energy"], float)
        if spline is not None:
            ax.plot(spline["Reaction Coordinate"], spline["Energy"], color=TOKENS["accent"])
        ok = ~np.isnan(e)
        ax.plot(s[ok], e[ok], "o", ms=5, mew=1.0, color=TOKENS["accent"], mfc=TOKENS["bg"], zorder=3)
        ax.margins(x=0.04, y=0.08)
        ax.set_xlabel("Reaction coordinate (Å)")
        ax.set_ylabel("Energy (eV)")
        a = self.data.attributes
        lines = [f"{label} {a[k]:.3f} eV" for label, k in (("Ea →", "NebEnergyProfile.Barrier"), ("Ea ←", "NebEnergyProfile.Reverse Barrier"),
                                                         ("ΔE", "NebEnergyProfile.Reaction Energy")) if k in a]
        if lines:
            ax.text(0.03, 0.95, "\n".join(lines), transform=ax.transAxes, va="top", fontsize="small",
                    color=TOKENS["secondary"])
        self._marker = ax.plot([], [], "o", ms=9, color=TOKENS["accent"])[0]
        self._place_marker()

    # navigation: zoom, pan and reset, the same on every plot
    # ------------------------------------------------------------ the 3D view along a profile
    def _hover_axis(self, x):
        """Tell the window where the cursor is on a profile along the cell (a plane in the 3D view)."""
        link = self.link
        if x is not None and link is not None and link.kind == "space" and self.space_data() is not None:
            self._hovered = True
            self.axisHovered.emit((link.axis, float(x)))
        elif self._hovered:
            self._hovered = False
            self.axisHovered.emit(None)

    def _sync_toggled(self, on):
        if on:
            self._request_axis_view()
        else:
            self.axisViewRequested.emit(None)

    def _request_axis_view(self, *_):
        if self.sync.isChecked() and self._ax is not None and self.link is not None and self.link.kind == "space":
            lo, hi = self._ax.get_xlim()
            self.axisViewRequested.emit((self.link.axis, float(lo), float(hi)))

    def follow_view(self, lo: float, hi: float):
        """The 3D view moved while aligned: show the same range (no viewChanged back)."""
        if self._ax is None:
            return
        old = self._ax.get_xlim()
        if abs(old[0] - lo) + abs(old[1] - hi) < 1e-6 * max(abs(hi - lo), 1e-12):
            return
        self.set_view(xlim=(lo, hi), emit=False)

    def _energy_axis(self):
        """"x" on a DOS, "y" on a band structure (the axis of the shared energy window), else None."""
        if self._elec is not None:
            return "x" if self._elec[1] == "DOS" else "y"
        which = self._electronic()
        return None if which is None else "x" if which[1] == "DOS" else "y"

    def set_view(self, xlim=None, ylim=None, emit: bool = True):
        """Show the range ``xlim`` / ``ylim`` (None keeps that axis as it is). The range stays
        while frames change, until :meth:`reset_view` or another table; on a DOS or band plot
        the energy axis sets the energy window that both share."""
        energy = self._energy_axis()
        redraw = False
        for axis, lim in (("x", xlim), ("y", ylim)):
            if lim is None:
                continue
            lo, hi = sorted(float(v) for v in lim)
            if not hi > lo:
                continue
            if axis == energy:
                redraw |= (lo, hi) != self._energy_window
                self._energy_window = (lo, hi)
            else:
                self._view[axis] = (lo, hi)
        if redraw or self._ax is None:
            self._drawn = None
            self.redraw()
        else:
            for axis, lim in self._view.items():
                (self._ax.set_xlim if axis == "x" else self._ax.set_ylim)(lim)
            self.canvas.draw_idle()
            self._update_controls()
        if emit:
            self.viewChanged.emit(*self.view_limits())

    def reset_view(self, emit: bool = True):
        """The full range again (and the default energy window on DOS and bands)."""
        self._view = {}
        self._energy_window = tuple(ENERGY_WINDOW)
        self._drawn = None
        self.redraw()
        if emit:
            self.viewChanged.emit(None, None)

    def view_limits(self):
        """``(xlim, ylim)`` the user chose (the energy window counts when it is not the
        default), None for an axis left at its full range."""
        lims = dict(self._view)
        energy = self._energy_axis()
        if energy is not None and self._energy_window != tuple(ENERGY_WINDOW):
            lims[energy] = self._energy_window
        return lims.get("x"), lims.get("y")

    def _energy_typed(self, *_):
        lo, hi = self.e_min.value(), self.e_max.value()
        if hi > lo and self._energy_axis() is not None:
            energy = self._energy_axis()
            self.set_view(**{f"{energy}lim": (lo, hi)})

    def _on_scroll(self, event):
        ax = self._ax
        if ax is None or event.inaxes is None or event.x is None:
            return
        key = event.key or ""
        axis = "y" if "control" in key or "ctrl" in key else "x"
        if self._energy_axis() == "y":   # band structure: the wheel zooms the energy
            axis = "x" if axis == "y" else "y"
        x, y = ax.transData.inverted().transform((event.x, event.y))
        c = x if axis == "x" else y
        lo, hi = ax.get_xlim() if axis == "x" else ax.get_ylim()
        f = ZOOM_STEP ** -float(event.step)   # wheel up zooms in
        self.set_view(**{f"{axis}lim": (c - (c - lo) * f, c + (hi - c) * f)})

    def _pan_to(self, event):
        ax = self._ax
        px, py, (x0, x1), (y0, y1) = self._pan
        bb = ax.bbox
        dx = (event.x - px) * (x1 - x0) / max(bb.width, 1.0)
        dy = (event.y - py) * (y1 - y0) / max(bb.height, 1.0)
        if ax.get_xscale() == "linear":
            ax.set_xlim(x0 - dx, x1 - dx)
        if ax.get_yscale() == "linear":
            ax.set_ylim(y0 - dy, y1 - dy)
        self.canvas.draw_idle()
        self._request_axis_view()   # an aligned 3D view pans along

    # hover: the values under the cursor and the frame a click goes to
    def _readout(self, event):
        ax = self._ax
        if self.drawing is not None and event.inaxes is not None and event.inaxes in self.figure.axes:
            ax = event.inaxes   # a stacked comparison: the y of the panel under the cursor
        if ax is None or event.inaxes is None or event.x is None or (self.data is None and self.drawing is None):
            self.readout.setText("")
            self._hover_axis(None)
            return
        x, y = ax.transData.inverted().transform((event.x, event.y))
        self._hover_axis(x)
        text = f"{_num(x)}, {_num(y)}"
        energy = self._energy_axis()
        if energy is not None:
            text = f"E − E_F = {_num(x if energy == 'x' else y)} eV"
        link = self.link
        try:
            if link is not None and link.kind == "frames":
                f = linking.frame_at(self.pipeline, self.data, link, x)
                if f is not None:
                    text += f"   {'image' if _is_neb(self._table()) else 'frame'} {f}" + self._frame_value(f)
            elif link is not None and link.kind == "frames2d":
                f = self._frame_near(event)
                if f is not None:
                    text += f"   frame {f}"
        except Exception:   # a table that does not map to frames on this pipeline
            pass
        self.readout.setText(text)

    def _frame_value(self, frame):
        """``": <column> <value>"`` of the one plotted column at ``frame``, or ""."""
        cols = self._plotted_columns() or []
        if len(cols) != 1:
            return ""
        rows = linking.frame_rows(self.pipeline, self.data, self.link.name)
        if not 0 <= frame < len(rows) or rows[frame] < 0:
            return ""
        v = float(np.asarray(self._table()[cols[0]], float)[rows[frame]])
        return "" if np.isnan(v) else f": {_num(v)}"

    def _frame_near(self, event, pixels: float = CLICK_RADIUS):
        """The frame whose point on a two-CV plot is within ``pixels`` of the cursor, or None."""
        ax = self._ax
        frames, xs, ys = linking.frame_xy(self.pipeline, self.data, self.link)
        if not len(frames):
            return None
        pts = ax.transData.transform(np.column_stack([xs, ys]))
        d = np.hypot(pts[:, 0] - event.x, pts[:, 1] - event.y)
        k = int(np.argmin(d))
        return int(frames[k]) if d[k] <= pixels else None

    # mouse: left drag selects (or zooms on a plot that selects nothing), click goes to a frame
    def _on_press(self, event):
        self._press = self._pan = None
        if self._ax is None or event.inaxes is None or event.inaxes not in (self._ax, self._ax2) and \
                not (self.drawing is not None and event.inaxes in self.figure.axes):
            return
        if event.button in (2, 3):
            self._pan = (event.x, event.y, self._ax.get_xlim(), self._ax.get_ylim())
            return
        if event.button != 1:
            return
        if event.dblclick:
            self.reset_view()
            return
        x, y = self._ax.transData.inverted().transform((event.x, event.y))
        shift = "shift" in (event.key or "")
        self._press = (x, y, event.x, event.y, shift)

    def _zoom_axis(self):
        """The axis a left drag zooms on a plot that selects nothing."""
        return "y" if self._energy_axis() == "y" else "x"

    def _on_motion(self, event):
        if self._pan is not None and event.x is not None:
            self._pan_to(event)
            return
        if self._press is None or event.x is None:
            self._readout(event)
            return
        x0, y0, *_, shift = self._press
        x, y = self._ax.transData.inverted().transform((event.x, event.y))
        if self._rubber is not None:
            try:
                self._rubber.remove()
            except (ValueError, NotImplementedError):
                pass
        link = self.link
        box = link is not None and (link.kind == "frames2d" or (shift and link.kind == "frames"))
        if box:
            from matplotlib.patches import Rectangle

            self._rubber = self._ax.add_patch(Rectangle((min(x0, x), min(y0, y)), abs(x - x0), abs(y - y0),
                                                        fill=False, ec=TOKENS["pick"], lw=1))
        elif link is None and self._zoom_axis() == "y":
            self._rubber = self._ax.axhspan(min(y0, y), max(y0, y), color=TOKENS["muted"], alpha=0.2, lw=0)
        else:
            color = TOKENS["pick"] if link is not None else TOKENS["muted"]
            self._rubber = self._ax.axvspan(min(x0, x), max(x0, x), color=color, alpha=0.25, lw=0)
        self.canvas.draw_idle()

    def context_menu(self) -> QtWidgets.QMenu:
        """Right click on the plot: Save plot…, Reset view and the "Plot" entries of
        ``@menu_item`` plugins (``context.target`` is :meth:`target`)."""
        menu = QtWidgets.QMenu(self)
        menu.addAction("Save plot…", self.save_plot)
        menu.addAction("Reset view", self.reset_view)
        for label, fn in (self.extra_menu() if self.extra_menu else []):
            menu.addAction(label, fn)
        menu.addSeparator()
        from .window_plugins import plugin_host

        host = plugin_host(self)
        if host is not None and host.add_plugin_items(menu, "Plot", target=self.target()):
            menu.removeAction(menu.actions()[-1])    # no separator at the end
        return menu

    def target(self):
        """This plot for plugins (:class:`ewald.plugins.PlotTarget`)."""
        from ..plugins import PlotTarget

        table = self._table()
        ax = self._ax
        return PlotTarget(table=self.hist.currentText() or self.table.currentText(), values=table,
                          columns=list(self._plotted_columns() or []),
                          xlim=tuple(ax.get_xlim()) if ax is not None else None,
                          ylim=tuple(ax.get_ylim()) if ax is not None else None, data=self.data)

    def _on_release(self, event):
        press, self._press = self._press, None
        pan = self._pan
        if event.button == 3 and (pan is None or event.x is None or abs(event.x - pan[0]) + abs(event.y - pan[1]) < 4):
            self._pan = None      # a right click, not a pan
            menu = self.context_menu()
            menu.exec(QtGui.QCursor.pos())
            menu.deleteLater()
            return
        if self._pan is not None:
            pan, self._pan = self._pan, None
            if event.x is not None and abs(event.x - pan[0]) + abs(event.y - pan[1]) >= 4:
                self.set_view(self._ax.get_xlim(), self._ax.get_ylim())
            return
        if self._rubber is not None:
            try:
                self._rubber.remove()
            except (ValueError, NotImplementedError):
                pass
            self._rubber = None
        if press is None or event.x is None:
            return
        x0, y0, px, py, shift = press
        x, y = self._ax.transData.inverted().transform((event.x, event.y))
        link = self.link
        if abs(event.x - px) + abs(event.y - py) < 4:  # a click
            self._clicked(event)   # a phonon band: play that mode
            f = None
            if link is not None and link.kind == "frames":
                f = linking.frame_at(self.pipeline, self.data, link, x)
            elif link is not None and link.kind == "frames2d":
                f = self._frame_near(event)
            if f is not None:
                self.frameRequested.emit(f)
            self.canvas.draw_idle()
            return
        if link is None:   # nothing to select: zoom to the dragged range
            if self._zoom_axis() == "y":
                self.set_view(ylim=(y0, y))
            else:
                self.set_view(xlim=(x0, x))
            return
        box = link.kind == "frames2d" or (shift and link.kind == "frames")
        self.select(x0, x, *((y0, y) if box else (None, None)))

    # phonon band structure: click a band to play that mode
    def _phonon_modes(self):
        """The PhononModes behind the selected table when it is a phonon band table shown whole."""
        d = self.data
        if d is None or self.hist.currentText() or self.table.currentText() != "Phonon Bands":
            return None
        modes = d.attributes.get("Phonon Modes")
        if modes is None or not hasattr(modes, "frequencies"):
            return None
        return modes if self.column.currentText() in ("(all)", "Frequency") else None

    def _draw_phonon(self, ax, modes):
        f = modes.frequencies
        if modes.num_qpoints == 1:  # Gamma only (VASP): one tick per mode
            x = np.arange(1, modes.num_bands + 1, dtype=float)
            ax.scatter(x, f[0], marker="_", s=120, color=TOKENS["accent"], linewidths=1.5)
            ax.set_xlabel("Mode")
            ax.margins(x=0.03)
            ax.xaxis.set_major_locator(_integer_locator())
            plotstyle.no_minor_x(ax)
        else:
            x = modes.distances if modes.is_path else np.arange(modes.num_qpoints, dtype=float)
            for b in range(modes.num_bands):
                ax.plot(x, f[:, b], lw=1.0, color=TOKENS["accent"])
            ax.set_xlim(x[0], x[-1])
            if modes.ticks:
                for d, _ in modes.ticks:
                    ax.axvline(d, color=TOKENS["border"], lw=0.6)
                ax.set_xticks([d for d, _ in modes.ticks])
                ax.set_xticklabels([_kpoint_label(lab) for _, lab in modes.ticks])
                plotstyle.no_minor_x(ax)
            else:
                ax.set_xlabel("Q-point" if not modes.is_path else "Distance")
        ax.axhline(0, color=TOKENS["border"], lw=0.6)
        ax.set_ylabel("Frequency (THz)")
        if not self._exporting:
            ax.set_title("Click a band to play the mode", color=TOKENS["muted"], fontsize="small")
        self._phonon = (modes, x)
        self._marker, = ax.plot([], [], "o", ms=8, mfc="none", mew=2, color=TOKENS["pick"])
        self._place_marker()

    def _clicked(self, event):
        if self._phonon is None or event.inaxes is None or event.button != 1:
            return
        modes, x = self._phonon
        f = modes.frequencies
        if modes.num_qpoints == 1:
            q, xs, ys = np.zeros(modes.num_bands, int), x, f[0]
            bands = np.arange(modes.num_bands)
        else:
            q = np.repeat(np.arange(modes.num_qpoints), modes.num_bands)
            bands = np.tile(np.arange(modes.num_bands), modes.num_qpoints)
            xs, ys = x[q], f.ravel()
        pts = event.inaxes.transData.transform(np.column_stack([xs, ys]))
        k = int(np.argmin(np.hypot(pts[:, 0] - event.x, pts[:, 1] - event.y)))
        self.phononModePicked.emit(int(q[k]), int(bands[k]))

    # electronic structure: DOS and bands, the viewport selection as PDOS / fat bands
    def _electronic(self):
        """``(ElectronicStructure, table name)`` when the selected table is its DOS or band table."""
        d = self.data
        name = self.table.currentText()
        if d is None or self.hist.currentText() or name not in ("DOS", "Bands") or name not in d.tables:
            return None
        es = d.attributes.get("Electronic Structure")
        return (es, name) if es is not None and hasattr(es, "dos_table") else None

    def _draw_electronic(self, ax, which):
        es, name = which
        col = self.column.currentText()
        table = self.data.tables[name]
        lo, hi = self._energy_window
        clamp = self._energy_window == tuple(ENERGY_WINDOW)  # the default window stops at the data
        if name == "DOS":
            e = np.asarray(table["Energy"], float)
            totals = [k for k in table if k.startswith("Total")]
            for k in totals:
                ax.fill_between(e, np.asarray(table[k], float), color=TOKENS["secondary"], alpha=0.18, lw=0,
                                label="Total" if k == totals[0] else None)
            if col == "(all)":
                shown = [k for k in table if k not in totals and k != "Energy" and " " not in _spinless(k)]
            else:
                shown = [k for k in table if _spinless(k) == _spinless(col) and k not in totals]
            colors = {}
            for k in shown:
                base = _spinless(k)
                cycle = plotstyle.colors(TOKENS)   # hex now: "C0" would resolve outside the style
                c = colors.setdefault(base, cycle[len(colors) % len(cycle)])
                ax.plot(e, np.asarray(table[k], float), lw=1.1, color=c, label=base if base not in
                        [t.get_label() for t in ax.lines] else None)
            ax.axvline(0, color=TOKENS["secondary"], lw=0.6, ls="--")
            if es.num_spins == 2:
                ax.axhline(0, color=TOKENS["border"], lw=0.6)
            ax.set_xlim((max(lo, e.min()), min(hi, e.max())) if clamp else (lo, hi))
            ax.set_xlabel(E_FERMI)
            ax.set_ylabel("DOS (states/eV)")
            inside = (e >= lo) & (e <= hi)
            vals = np.concatenate([np.abs(np.asarray(table[k], float)[inside]) for k in totals + shown] or [[1.0]])
            top = 1.08 * (vals.max() if vals.size and vals.max() > 0 else 1.0)
            ax.set_ylim(-top if es.num_spins == 2 else 0, top)
        else:
            x = np.asarray(table[next(iter(table))], float)
            cut = np.asarray(es.breaks, int)
            for k in list(table)[1:]:
                y = np.insert(np.asarray(table[k], float), cut, np.nan)
                xs = np.insert(x, cut, np.nan)
                pick = col not in ("(all)", k)
                ax.plot(xs, y, lw=0.7 if pick else 1.0, ls="--" if k.endswith("(down)") else "-",
                        color=TOKENS["border"] if pick else TOKENS["accent"], zorder=2 if pick else 3)
            ax.set_xlim(x[0], x[-1])
            for d, _ in es.ticks:
                ax.axvline(d, color=TOKENS["border"], lw=0.6)
            if es.ticks:
                ax.set_xticks([d for d, _ in es.ticks])
                ax.set_xticklabels([_kpoint_label(lab) for _, lab in es.ticks])
                plotstyle.no_minor_x(ax)
            else:
                ax.set_xlabel(next(iter(table)))
            ax.axhline(0, color=TOKENS["secondary"], lw=0.6, ls="--")
            e = es.eigenvalues - es.efermi
            ax.set_ylim((max(lo, e.min() - 0.2), min(hi, e.max() + 0.2)) if clamp else (lo, hi))
            ax.set_ylabel(E_FERMI)
        gap = self.data.attributes.get("Band Gap")
        if gap is not None:
            ax.text(0.97, 0.95, f"$E_\\mathrm{{g}}$ = {gap:.3f} eV", transform=ax.transAxes, ha="right", va="top",
                    fontsize="small", color=TOKENS["secondary"])
        if name == "DOS":
            ax.legend(loc="upper left")
        self._elec = (es, name, col)

    def _selected_atoms(self):
        es = self._elec[0]
        h = np.asarray(self.highlight, dtype=int)
        return h[(h >= 0) & (h < len(es.types))]

    def _column_orbital(self):
        """The l of a column like "Ga d (up)", or None."""
        parts = _spinless(self._elec[2]).split()
        return parts[1] if len(parts) == 2 and parts[1] in "spdf" else None

    def _draw_electronic_selection(self, ax):
        es, name, _ = self._elec
        atoms = self._selected_atoms()
        if not len(atoms):
            return
        pick, orb = TOKENS["pick"], self._column_orbital()
        try:
            if name == "DOS" and es.pdos is not None:
                e = es.dos_energies - es.efermi
                p = es.pdos_of(atoms, orb)
                for s in range(es.num_spins):
                    y = -p[s] if s == 1 else p[s]
                    self._overlays.append(ax.fill_between(e, y, color=pick, alpha=0.35, lw=0))
                    self._overlays.extend(ax.plot(e, y, color=pick, lw=1.1))
            elif name == "Bands" and es.has_projections:
                w = es.band_weights(atoms, orb)
                x = es.distances if es.distances is not None else np.arange(w.shape[1], dtype=float)
                e = es.eigenvalues - es.efermi
                lo, hi = ax.get_ylim()
                for s in range(es.num_spins):
                    xs = np.repeat(x, w.shape[2])
                    ys, ws = e[s].ravel(), w[s].ravel()
                    ok = (ys >= lo) & (ys <= hi) & (ws > 1e-3)
                    self._overlays.append(ax.scatter(xs[ok], ys[ok], s=60 * ws[ok], color=pick, alpha=0.6,
                                                     lw=0, zorder=4, marker="o" if s == 0 else "s"))
        except (ValueError, KeyError, IndexError) as exc:
            self.link_label.setText(f"Projection failed: {exc}")

    def _electronic_status(self):
        es, name, _ = self._elec
        n = len(self._selected_atoms())
        orb = self._column_orbital()
        what = f"{orb} " if orb else ""
        if name == "DOS":
            if es.pdos is None:
                return "No projected DOS in this run (LORBIT >= 10 writes it)"
            return f"{what}PDOS of {n} selected atom{'s' if n != 1 else ''}" if n else \
                "Select atoms in the view to see their projected DOS"
        if not es.has_projections:
            return "No band projections in this run (LORBIT >= 10 writes them)"
        return f"Fat bands: {what}weight of {n} selected atom{'s' if n != 1 else ''}" if n else \
            "Select atoms in the view to see their weight in each band"

    def _on_drawn(self, event):
        """After every drawing of the figure: keep the picture without the marker and draw the
        marker over it, so :meth:`_blit_marker` can move it without drawing the figure again."""
        m = self._marker
        if m is None or not m.get_animated() or m.figure is not self.figure or self._exporting:
            self._background = None
            return
        self._background = (self.canvas.copy_from_bbox(self.figure.bbox), tuple(self.figure.bbox.bounds))
        m.axes.draw_artist(m)

    def _blit_marker(self) -> bool:
        """Draw the moved marker over the figure saved by :meth:`_on_drawn` and repaint the
        canvas: a few milliseconds instead of drawing the whole figure (a time series of a few
        thousand points took 15 ms, more with several lines). False when no saved picture fits."""
        saved, m = getattr(self, "_background", None), self._marker
        if saved is None or m is None or not m.get_animated() or m.figure is not self.figure \
                or saved[1] != tuple(self.figure.bbox.bounds) or getattr(self.canvas, "_draw_pending", False):
            return False
        self.canvas.restore_region(saved[0])
        m.axes.draw_artist(m)
        self.canvas.blit(self.figure.bbox)
        return True

    def _marker_state(self) -> tuple:
        m = self._marker
        return (m.get_visible(), *(tuple(np.ravel(np.asarray(v, dtype=float))) for v in m.get_data()))

    def _place_marker(self):
        if _is_neb(self._table()):
            a = self.data.attributes
            here = "NebEnergyProfile.Relative Energy" in a
            self._marker.set_visible(here)
            if here:
                self._marker.set_data([a["NebEnergyProfile.Reaction Coordinate"]], [a["NebEnergyProfile.Relative Energy"]])
            return
        if self._phonon is not None:
            modes, x = self._phonon
            a = self.data.attributes if self.data is not None else {}
            if "PhononMode.QPoint" in a and "PhononMode.Band" in a:
                q, b = int(a["PhononMode.QPoint"]), int(a["PhononMode.Band"])
                xm = x[b] if modes.num_qpoints == 1 else x[q]
                self._marker.set_data([xm], [modes.frequencies[q, b]])
            else:
                self._marker.set_data([], [])
            return
        ts = self.data.attributes.get("Timestep") if self.data is not None else None
        visible = isinstance(ts, (int, float, np.integer, np.floating))
        self._marker.set_visible(visible)
        if visible:
            self._marker.set_xdata([ts, ts])

    def _save(self):
        path, chosen = QtWidgets.QFileDialog.getSaveFileName(self, "Save plot", "plot.pdf",
                                                             "PDF (*.pdf);;PNG (*.png);;SVG (*.svg)")
        if path:
            from .file_dialogs import suffixed

            path = suffixed(path, chosen)
            from .. import settings as settings_mod

            s = settings_mod.load()
            self.export(path, s["plots.size"], None, s["render.quality"])   # the style file's font.size wins

    def export(self, path, size: str | tuple | None = None, font_size: float | None = None,
               quality: str = "Publication"):
        """Write the plot on the canvas to ``path`` (PDF/SVG/EPS/PNG) as a publication figure:
        redrawn at a journal column width (:data:`ewald.plotstyle.SIZES`) in print colors
        (white background, whatever the UI theme), without the UI hints, with editable text in
        vector files and the DPI of ``quality`` ('Draft', 'Standard', 'Publication') for PNG."""
        from matplotlib.figure import Figure

        w, h = plotstyle.figsize(size)
        fs = font_size or plotstyle.FONT_SIZE * max(1.0, (w / 3.5) ** 0.5)
        screen, theme = self.figure, dict(TOKENS)
        TOKENS.update(plotstyle.PRINT)
        self.figure, self._font_size, self._exporting = Figure(figsize=(w, h)), fs, True
        self._drawn = None
        try:
            self.redraw()
            fig = self.figure
            plotstyle.bind(fig, (plotstyle.PRINT, fs, _user_rc(True)))
            q = quality.lower() if quality.lower() in plotstyle.DPI else "publication"
            plotstyle.save(fig, path, quality=q)
        finally:
            TOKENS.clear()
            TOKENS.update(theme)
            self.figure, self._font_size, self._exporting = screen, self._screen_font, False
            self._drawn = self._ax2 = None
            self.redraw()


E_FERMI = "$E - E_\\mathrm{F}$ (eV)"


def _num(v: float) -> str:
    """A value for the hover readout: 4 significant digits, no exponent for ordinary sizes."""
    return f"{v:.4g}" if v == 0 or 1e-3 <= abs(v) < 1e5 else f"{v:.3e}"


def _kpoint_label(label: str) -> str:
    """High-symmetry point names for tick labels: G/Gamma/\\Gamma as Γ."""
    return "Γ" if label.strip().lstrip("\\").upper() in ("G", "GAMMA", "Γ") else label


def _integer_locator():
    from matplotlib.ticker import MaxNLocator

    return MaxNLocator(integer=True)


def _spinless(column: str) -> str:
    return column.replace(" (up)", "").replace(" (down)", "")


def _is_neb(table) -> bool:
    return bool(table) and next(iter(table)) == "Reaction Coordinate" and "Frame" in table and "Energy" in table


def _named_rows(table) -> bool:
    """A table of one value per named row (per surface, per run): drawn as bars, as under a cell."""
    return bool(table) and len(table) > 1 and \
        views._named_rows(np.asarray(next(iter(table.values()))), getattr(table, "labels", None))


def _same_content(a, b) -> bool:
    """Whether two :meth:`PlotsPanel._content_key` values show the same plot."""
    if a is None or b is None or a[0] != b[0] or len(a[1]) != len(b[1]):
        return False
    for x, y in zip(a[1], b[1]):
        if x is y:
            continue
        if not (isinstance(x, np.ndarray) and isinstance(y, np.ndarray)) or x.shape != y.shape \
                or x.dtype != y.dtype or x.size > 200_000:
            return False
        if not np.array_equal(x, y, equal_nan=x.dtype.kind in "fc"):
            return False
    return True


def _is_series(table) -> bool:
    return bool(table) and next(iter(table)) in ("Step", "Timestep") and len(table) > 1


def _grid(table):
    return grid_map(table)


def _bars_limits(ax, rects):
    """``ax.relim()`` for axes that hold nothing but the bars ``rects``: their box straight from
    the bars' corners. relim measures every patch through its transforms, about 1 ms per bar
    and as much as the whole drawing of the plot for a 50-bin histogram on every frame."""
    if len(ax.patches) != len(rects) or ax.lines or ax.collections or ax.images or not rects:
        ax.relim()
        return
    x = np.array([(r.get_x(), r.get_x() + r.get_width()) for r in rects])
    y = np.array([(r.get_y(), r.get_y() + r.get_height()) for r in rects])
    ax.dataLim.set_points(np.array([[x.min(), y.min()], [x.max(), y.max()]]))
    ax.ignore_existing_data_limits = False
