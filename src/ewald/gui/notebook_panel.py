"""Notebook view: Python cells (like Jupyter) that build the pipeline the viewport shows.

Each tab is one :class:`ewald.notebook.Notebook` (a percent-format ``.py`` file). Code
cells run in the notebook's namespace and show printed text, values, errors and
matplotlib figures underneath. Step cells (one ``pipe.modifiers.append(...)``) show the
modifier as a parameter form with what it did to the data; their Python source follows
the form, and editing the source re-creates the modifier.

One cell's widget is :class:`ewald.gui.cell_widget.CellWidget` and the code editor
:mod:`ewald.gui.code_editor`; this module runs cells, keeps undo history and holds the tabs.
"""
from __future__ import annotations

import contextlib
import os

from PySide6 import QtCore, QtGui, QtWidgets

from ..data import DataCollection
from ..notebook import Cell, History, Notebook, cell_from_source, new_notebook
from ..pipeline import Pipeline
from ..verbs import Table
from . import header, workers
from .ai_follow import AiFollow

# re-exported: the cell widgets and the editor moved to their own modules
from .cell_widget import (  # noqa: F401
    CELL_MIME,
    GUTTER_WIDTH,
    CellWidget,
    MiniPlot,
    OutputArea,
    PendingCell,
    _badge,
    _call_name,
    _same_shape,
    _shape,
    estimated_height,
    fill_view_menu,
    result_chips,
    result_plot,
)
from .code_editor import (  # noqa: F401
    MAX_EDITOR_LINES,
    CodeEditor,
    PythonHighlighter,
    mono_font,
)
from .icons import icon
from .notebook_tabs import NotebookTabs
from .palette import CommandPalette, menu_entries, native_text
from .pipeline_panel import FitWidthScrollArea as _FitWidthScrollArea
from .pipeline_panel import FlowLayout, _discover, fill_modifier_menu
from .theme import TOKENS

# Seconds the window waits for cells to finish before it goes on and lets them run in the
# background (Interrupt stops them); None waits for every run (tests that read results right away).
CELL_BUDGET: float | None = 0.1


class _ElidedLabel(QtWidgets.QLabel):
    """A one-line label that shrinks instead of pushing its neighbours: a "a · b · c" text drops
    whole parts from the end ("a · b", then "a") before anything is elided, so a narrow column
    never shows a clipped "n…d" (the tooltip keeps the details)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.setMinimumWidth(0)

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        text = self.shown_text()
        p.setPen(self.palette().color(QtGui.QPalette.WindowText))
        p.drawText(self.contentsRect(), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignRight, text)

    def shown_text(self) -> str:
        """The text as it fits the current width."""
        fm, width = self.fontMetrics(), self.contentsRect().width()
        parts = self.text().split(" · ")
        for k in range(len(parts), 0, -1):
            text = " · ".join(parts[:k])
            if fm.horizontalAdvance(text) <= width:
                return text
        return ""


class _CellWorker(QtCore.QThread):
    """Runs cells off the GUI thread: in-process cells execute here (Interrupt raises into this
    thread), kernel cells only wait here for the kernel's answers."""

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn

    def run(self):
        try:
            self.fn()
        except Exception:  # noqa: BLE001 - kernel errors land in the cell's outputs
            import traceback

            traceback.print_exc()


def run_time(seconds: float) -> str:
    """How long a cell has run, for the toolbar chip: ``3.2 s``, ``42 s``, ``2:05``, ``1:02:05``."""
    s = max(0.0, seconds)
    if s < 10:
        return f"{s:.1f} s"
    if s < 60:
        return f"{int(s)} s"
    m, sec = divmod(int(s), 60)
    return f"{m}:{sec:02d}" if m < 60 else f"{m // 60}:{m % 60:02d}:{sec:02d}"


def _cells_draw_off_screen():
    """pyplot in cells draws with Agg: the cells run on a worker thread, where a Qt figure window
    must not be created (plt.show() only marks figures for the cell's output anyway). The app's own
    plots use matplotlib's Qt canvas directly, not pyplot, so they are unaffected."""
    import matplotlib

    matplotlib.use("Agg", force=True)


class NotebookView(QtWidgets.QWidget):
    """The cells of one notebook, a toolbar and the add-cell bar."""

    changed = QtCore.Signal()                 # pipeline modified: recompute
    pipelineReplaced = QtCore.Signal(object)  # the notebook bound 'pipe' to a new pipeline
    askRequested = QtCore.Signal()
    askAboutRequested = QtCore.Signal(str)   # Ask AI about this cell: the text for the chat box
    titleChanged = QtCore.Signal()
    pipRequested = QtCore.Signal(list)        # pip requirements of plugins the notebook needs
    plotCreated = QtCore.Signal(object)       # a new live PlotsPanel (view cell or show() output)
    _liveOutput = QtCore.Signal(object)       # a running cell's outputs changed (sent from the cell's thread)
    _cellRun = QtCore.Signal(object, bool)    # a cell started (True) or ended (False) (from the cell's thread)
    follow_running = "follow"                 # python.follow_running: scroll to the running cell, or "never"

    def __init__(self, notebook: Notebook, parent=None):
        super().__init__(parent)
        self.notebook = notebook
        # what a running cell prints or shows appears while it runs (progress bars, downloads)
        self._liveOutput.connect(self._show_live_output, QtCore.Qt.QueuedConnection)
        notebook.on_output = self._liveOutput.emit
        self._cellRun.connect(self._cell_run, QtCore.Qt.QueuedConnection)
        notebook.on_cell = self._cellRun.emit
        self._queued: list = []       # cells of this run still waiting
        self._now = None              # the cell running now, and since when (time.monotonic())
        self._started = None
        self._run_following = True    # False once you scroll during the run
        self._run_timer = QtCore.QTimer(self, interval=80)
        self._run_timer.timeout.connect(self._tick)
        self.history = History(notebook)  # Edit › Undo/Redo, one entry per action below
        self.widgets: list[CellWidget] = []
        self.current = None      # also sets the anchor: with Shift+Up/Down or Shift+click, the cells
                                 # from the anchor to the current cell are selected
        self._deleted = []       # (index, snapshot entries) of deleted cells, for Z
        self._last_d = 0.0       # time of the first D of DD
        self.data = None
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(8, 6, 8, 6)
        self._worker = None
        run_all = self.run_all_button = QtWidgets.QPushButton("Run all", objectName="primary",
                                                              toolTip=native_text("Restart and run every cell (Ctrl+Shift+Enter)"))
        run_all.setProperty("ewald_icon", "play")
        run_all.setProperty("ewald_icon_color", "on_accent")
        run_all.setIcon(icon("play", TOKENS["on_accent"]))
        run_all.setIconSize(QtCore.QSize(header.ICON, header.ICON))
        run_all.clicked.connect(self.run_all)
        restart = self.restart_button = QtWidgets.QToolButton(text="Restart",
                                                              toolTip="Clear the namespace (cells keep their code and outputs)")
        restart.clicked.connect(self.restart)
        restart.setPopupMode(QtWidgets.QToolButton.MenuButtonPopup)
        restart_menu = QtWidgets.QMenu(restart)
        restart_menu.addAction("Restart && clear outputs", lambda: self.restart(clear_outputs=True))
        restart.setMenu(restart_menu)
        self.interrupt_button = QtWidgets.QToolButton(text="Interrupt", objectName="interrupt",
                                                      toolTip="Stop the running cell")
        self.interrupt_button.setProperty("ewald_icon", "stop")
        self.interrupt_button.setIcon(icon("stop"))
        self.interrupt_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.interrupt_button.clicked.connect(self.interrupt)
        self.interrupt_button.setVisible(False)
        # which cell runs, how long it has run and how many wait; click: go to it
        self.running_chip = QtWidgets.QToolButton(objectName="runningChip")
        self.running_chip.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.running_chip.setCursor(QtCore.Qt.PointingHandCursor)
        self.running_chip.setToolTip("Show the running cell")
        self.running_chip.clicked.connect(lambda: self._now is not None and self.reveal(self._now))
        self.running_chip.setVisible(False)
        self.py_button = QtWidgets.QToolButton(text="Python file", checkable=True,
                                            toolTip="Show the notebook as its Python file (percent format)")
        self.py_button.toggled.connect(self._show_file)
        self.kernel_button = QtWidgets.QToolButton(objectName="kernelButton", autoRaise=True,
                                                   popupMode=QtWidgets.QToolButton.InstantPopup,
                                                   toolTip="Where the cells run: this app's Python or another one")
        self.kernel_button.setProperty("ewald_icon", "settings")
        self.kernel_button.setIcon(icon("settings"))
        self.kernel_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.kernel_menu = QtWidgets.QMenu(self.kernel_button)
        self.kernel_menu.aboutToShow.connect(lambda: self.fill_kernel_menu(self.kernel_menu))
        self.kernel_button.setMenu(self.kernel_menu)
        # + Step next to Run all (the step goes after the current cell): a step list to search, D-entry in decisions.md
        self.step_button = QtWidgets.QToolButton(text="+ Step", objectName="stepButton",
                                                 toolTip="Add an analysis or modification step after the current cell")
        self.step_button.clicked.connect(self.pick_step)
        bar.addWidget(run_all)
        bar.addWidget(self.step_button)
        bar.addWidget(restart)
        bar.addWidget(self.interrupt_button)
        bar.addWidget(self.running_chip)
        bar.addWidget(self.kernel_button)
        self.status = _ElidedLabel(objectName="muted")
        bar.addWidget(self.status, 1)
        bar.addWidget(self.py_button)
        lay.addLayout(bar)
        self.awaiting_run = False     # opened without running: the bar offers Run all
        self.banner = self._make_banner()
        lay.addWidget(self.banner)
        self.packages_bar = self._make_packages_bar()
        lay.addWidget(self.packages_bar)
        self.run_bar = self._make_run_bar()
        lay.addWidget(self.run_bar)
        self.stack = QtWidgets.QStackedWidget()
        self.scroll = _FitWidthScrollArea(objectName="notebookScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)  # cells follow the width
        self.container = QtWidgets.QWidget(objectName="notebookPage")
        self.cells_layout = QtWidgets.QVBoxLayout(self.container)
        self.cells_layout.setContentsMargins(6, 6, 10, 16)
        self.cells_layout.setSpacing(6)
        self.scroll.setWidget(self.container)
        self.container.setAcceptDrops(True)       # cells dragged by their ⠿ grip
        self.container.installEventFilter(self)
        self.drop_line = QtWidgets.QFrame(self.container, objectName="cellDropLine")
        self.drop_line.setFixedHeight(3)
        self.drop_line.hide()
        self._drag_vy = None   # where a dragged cell is held, in viewport px
        self._drag_timer = QtCore.QTimer(self, interval=30, timeout=self._drag_scroll_tick)
        self.stack.addWidget(self.scroll)
        self.ai_follow = AiFollow(self)   # how the scroll follows the cells the AI chat writes
        bar = self.scroll.verticalScrollBar()
        bar.actionTriggered.connect(self._scrolled_while_running)   # wheel, drag, keys
        bar.valueChanged.connect(lambda *_: self.running and self._update_chip())
        # cells of a long notebook are built as they scroll into view (PendingCell)
        self._pending_timer = QtCore.QTimer(self, singleShot=True, interval=0, timeout=self._build_pending)
        bar.valueChanged.connect(lambda *_: self._pending_timer.start())
        bar.rangeChanged.connect(lambda *_: self._pending_timer.start())
        self.file_view = CodeEditor()
        self.file_view.setReadOnly(True)
        self.file_view.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.file_view.grows = False   # fills the panel instead of growing with its text
        self.file_view.setMaximumHeight(16777215)
        self.file_view.setMinimumHeight(0)
        self.file_view.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self.stack.addWidget(self.file_view)
        lay.addWidget(self.stack, 1)
        self.add_bar = self._make_add_bar()
        self._update_kernel_button()
        self.rebuild()

    def _make_banner(self):
        """The bar over a notebook that has not run: restricted (saved results only, until you
        trust it) or opened without running (``python.run_notebooks``), with a Run all button."""
        w = QtWidgets.QFrame(self, objectName="restrictedBanner")  # parented: shown before it is laid out
        row = QtWidgets.QHBoxLayout(w)
        row.setContentsMargins(10, 6, 8, 6)
        self.banner_text = QtWidgets.QLabel(wordWrap=True)
        row.addWidget(self.banner_text, 1)
        trust = self.banner_trust = QtWidgets.QPushButton("Trust", toolTip="Allow this notebook's code and plugins to run")
        trust.clicked.connect(lambda: self.trust(ask=False))
        trust_run = self.banner_run = QtWidgets.QPushButton("Trust and run all", objectName="primary")
        trust_run.clicked.connect(lambda: self.trust(ask=False) and self.run_all())
        row.addWidget(trust)
        row.addWidget(trust_run)
        self._update_banner(w)
        return w

    def _banner_wanted(self) -> bool:
        return self.notebook.restricted or self.awaiting_run

    def _update_banner(self, banner=None):
        banner = banner or self.banner
        nb = self.notebook
        if nb.restricted:
            plugins = [p.get("name") or p.get("id") for p in nb.manifest.get("plugins", []) if p.get("file")]
            self.banner_text.setText(
                "<b>Restricted:</b> saved results only. Cells run once you trust this notebook" +
                (f" and its plugins ({', '.join(plugins)})" if plugins else "") + ".")
            banner.setToolTip("You have not saved or trusted this file before. Its cells are Python code, "
                              "so they run only after you agree.")
            self.banner_run.setText("Trust and run all")
        else:
            self.banner_text.setText("<b>Not run yet:</b> showing the results saved in the file.")
            banner.setToolTip("Opened without running its cells (Preferences › Notebooks › "
                              "Run notebooks when opened).")
            self.banner_run.setText("Run all")
        self.banner_trust.setVisible(nb.restricted)
        banner.setVisible(self._banner_wanted())

    def _make_packages_bar(self):
        """The bar over a notebook whose steps come from pip packages this Python lacks."""
        w = QtWidgets.QFrame(self, objectName="restrictedBanner")  # parented: shown before it is laid out
        row = QtWidgets.QHBoxLayout(w)
        row.setContentsMargins(10, 6, 8, 6)
        self.packages_text = QtWidgets.QLabel(wordWrap=True)
        row.addWidget(self.packages_text, 1)
        self.packages_button = QtWidgets.QPushButton("Install…", toolTip="Install them with pip (you confirm the command)")
        self.packages_button.clicked.connect(
            lambda: self.pipRequested.emit([e["requirement"] for e in self.missing_packages()]))
        row.addWidget(self.packages_button)
        self.refresh_packages(w)
        return w

    def _make_run_bar(self):
        """The run picker over a notebook that loaded several runs (``runs = load_runs(...)``):
        which run's pipeline ``pipe`` is, so the 3D view and step cells follow it."""
        w = QtWidgets.QFrame(self, objectName="runBar")
        row = QtWidgets.QHBoxLayout(w)
        row.setContentsMargins(10, 4, 8, 4)
        self.run_label = QtWidgets.QLabel("Run")
        self.run_combo = QtWidgets.QComboBox(toolTip="The run the 3D view shows; analyses on runs cover all of them")
        self.run_combo.activated.connect(self._pick_run)
        row.addWidget(self.run_label)
        row.addWidget(self.run_combo, 1)
        w.setVisible(False)
        self._runs = None
        return w

    def _find_runs(self):
        """The (first) :class:`ewald.runs.Runs` in the namespace, and its variable name."""
        from ..runs import Runs

        for name, value in list(self.notebook.namespace.items()):
            if isinstance(value, Runs) and len(value):
                return name, value
        return None, None

    def update_run_bar(self):
        name, runs = self._find_runs()
        self._runs = runs
        self.run_bar.setVisible(runs is not None)
        if runs is None:
            return
        self.run_label.setText(f"Run ({name})")
        self.run_combo.blockSignals(True)
        self.run_combo.clear()
        self.run_combo.addItems(runs.labels)
        pipe = self.notebook.pipeline
        current = next((k for k, r in enumerate(runs) if r.pipe is pipe), runs.current)
        self.run_combo.setCurrentIndex(current)
        self.run_combo.blockSignals(False)

    def _pick_run(self, index: int):
        """Bind ``pipe`` to run ``index`` and show it."""
        runs = self._runs
        if runs is None or not 0 <= index < len(runs) or self.running:
            return
        pipe = runs.select(index)
        if self.notebook.pipeline is pipe:
            return
        self.notebook.namespace[self.notebook.pipeline_name] = pipe
        self.pipelineReplaced.emit(pipe)
        self.update_results()

    def missing_packages(self) -> list[dict]:
        from ..notebook_io import missing_packages

        return missing_packages(getattr(self.notebook, "manifest", None) or {})

    def refresh_packages(self, bar=None):
        bar = bar or self.packages_bar
        missing = self.missing_packages()
        names = ", ".join(f"{e['requirement']} ({', '.join(e.get('modifiers', [])) or e['id']})" for e in missing)
        self.packages_text.setText(f"<b>Needs plugins from pip:</b> {names}. Their steps fail until they are installed.")
        bar.setVisible(bool(missing))

    def _make_add_bar(self):
        w = QtWidgets.QWidget(self, objectName="addBar")
        row = FlowLayout(w, spacing=4)
        row.setContentsMargins(GUTTER_WIDTH + 2, 2, 0, 0)  # lined up with the cell bodies
        code = QtWidgets.QPushButton("+ Code", objectName="addCell", toolTip=native_text("Python cell (Ctrl+Shift+N)"))
        code.clicked.connect(lambda: self.add_cell("code"))
        text = QtWidgets.QPushButton("+ Text", objectName="addCell", toolTip="Markdown text cell")
        text.clicked.connect(lambda: self.add_cell("markdown"))
        step = QtWidgets.QPushButton("+ Step", objectName="addCell",
                                     toolTip="Add an analysis or modification step (plugin steps under Plugins)")
        self.step_menu = QtWidgets.QMenu(step)
        self.step_menu.aboutToShow.connect(self._fill_step_menu)
        # + Step › Plugins, rebuilt each time + Step opens; Insert › Step and the command
        # palette fill it too, also before + Step was ever opened
        self.plugin_menu = QtWidgets.QMenu("Plugins", self)
        step.setMenu(self.step_menu)
        view = QtWidgets.QPushButton("+ Plot", objectName="addCell",
                                     toolTip="A plot of a data table (g(r), XRD, DOS, bands, thermo) or a histogram")
        self.view_menu = QtWidgets.QMenu(view)
        self.view_menu.aboutToShow.connect(lambda: fill_view_menu(self.view_menu, self.data, self.add_view))
        view.setMenu(self.view_menu)
        for b in (code, text, step, view):   # Jupyter's order; Ask AI is the side bar (Ctrl+J) and the cell menu
            row.addWidget(b)
        return w

    def pick_step(self):
        """The + Step of the notebook bar: every step of the + Step menu (plugin steps too) in a
        list to search, opened below the button; the picked one goes after the current cell."""
        if self.notebook.pipeline is None:
            self.add_step(None)   # says to open a file first
            return
        self._fill_step_menu()
        pal = CommandPalette(menu_entries(self.step_menu), self, placeholder="Search steps…")
        pal.place_under(self.step_button, width=460, centered=False)
        pal.edit.setFocus()
        pal.exec()

    def _fill_step_menu(self):
        fill_modifier_menu(self.step_menu, self.add_step, self._step_context)
        self.fill_plugin_steps(self.step_menu)

    def fill_plugin_steps(self, menu):
        """Plugins at the end of a step menu (+ Step, Insert › Step): every plugin step, Load plugin
        file and Open plugin folder; merged into a "Plugins" category the step menu already has."""
        self._fill_plugin_menu()
        sub = next((a.menu() for a in menu.actions() if a.menu() is not None and a.text() == "Plugins"), None)
        if sub is None:
            menu.addSeparator()
            sub = menu.addMenu("Plugins")
        else:
            sub.addSeparator()
        listed = {a.text() for a in sub.actions()}
        for act in self.plugin_menu.actions():
            if act.isSeparator() or act.text() not in listed:
                sub.addAction(act)

    def add_view(self, **kwargs) -> Cell:
        """Add a view cell (``show(pipe, **kwargs)``; ``source=`` another pipeline variable) after
        the current cell."""
        cell = self.notebook.add_view(self._index_after_current(), **kwargs)
        self.current = cell
        self.run(cell)  # rebuilds: the new cell gets its plot
        w = self.widget_for(cell)
        if w is not None:
            QtCore.QTimer.singleShot(0, w, lambda: self.scroll.ensureWidgetVisible(w))
        return cell

    def _fill_plugin_menu(self):
        from .. import plugins

        m = self.plugin_menu
        m.clear()
        found = sorted(plugins.modifiers().items())
        for name, p in found:
            act = m.addAction(name, lambda p=p: self._add_plugin(p.cls))
            act.setToolTip(p.description)
        if not found:
            m.addAction("No plugin steps installed").setEnabled(False)
        m.addSeparator()
        m.addAction("Load plugin file…", self._load_plugin_file)
        m.addAction("Open plugin folder", lambda: QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(str(plugins.plugin_dir()))))

    def _add_plugin(self, cls):
        try:
            mod = cls()
        except Exception as exc:  # needs arguments: give the user the code to fill in
            cell = Cell(f"from ewald.modifiers import {cls.__name__}\n"
                        f"{self.notebook.pipeline_name}.modifiers.append({cls.__name__}())  # {exc}")
            self._insert(cell)
            return
        self.add_step(mod)

    def _load_plugin_file(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load plugin file", "", "Python (*.py);;All files (*)")
        if path:
            cell = Cell(f"from ewald.plugins import load_plugin_file\nload_plugin_file({path!r})")
            self._insert(cell)
            self.run(cell)

    # ----------------------------------------------------------- building
    @property
    def current(self):
        return self._current

    @current.setter
    def current(self, cell):
        self._current = self.anchor = cell   # a new current cell drops a multi-cell selection

    def rebuild(self, fresh: bool = False):
        """Make the cell widgets match the notebook's cells (after cells were added, removed,
        moved or replaced). A widget that still shows its cell (:meth:`CellWidget.fits`) is
        kept, with its plots: building every widget again took most of a second for a notebook
        with a few plots, on every new cell, undo and cell the AI wrote. ``fresh`` builds all
        of them anew."""
        keep, anchor = self.current, self.anchor
        focused = self._park_focus()
        old = {} if fresh else {id(w.cell): w for w in self.widgets}
        kept = set()
        widgets = []
        for cell in self.notebook.cells:
            w = old.get(id(cell))
            if w is not None and id(w) not in kept and w.fits(cell):
                kept.add(id(w))
                if getattr(w, "pending", False) or w.content.isHidden() != bool(cell.collapsed):
                    w.set_collapsed(cell.collapsed)
            else:
                w = None
            widgets.append(w)
        for w in self.widgets:
            if id(w) not in kept:
                w.setParent(None)
                w.deleteLater()
        while self.cells_layout.count():   # the stretch and every widget, kept ones to go back in order
            self.cells_layout.takeAt(0)
        self.widgets = []
        # many new widgets (a notebook opened): those below the first screens wait as stand-ins
        lazy = sum(w is None for w in widgets) > self.LAZY_CELLS
        y = 0
        for cell, w in zip(self.notebook.cells, widgets):
            new = w is None
            if new:
                w = PendingCell(cell) if lazy and y > self.EAGER_PIXELS and cell is not keep \
                    else self._make_widget(cell)
            y += estimated_height(cell)
            self.widgets.append(w)
            self.cells_layout.addWidget(w)
            if new:
                for p in w.panels():
                    self.plotCreated.emit(p)
        self.cells_layout.addWidget(self.add_bar)
        # the spare height goes below the cells, not into them: a cell's gutter stretch makes it
        # count as vertically expanding, so a plain addStretch() would share the space with it
        self.cells_layout.addStretch(1)
        self.current = keep if keep in self.notebook.cells else (self.notebook.cells[-1] if self.notebook.cells else None)
        if anchor in self.notebook.cells and keep is self.current:
            self.anchor = anchor
        self._mark_current()
        self.update_results()
        if self.running:   # cells rebuilt while they run (the AI inserted one): keep the marks
            self._mark_running()
        if focused is not None:
            self._restore_focus(*focused)
        if any(getattr(w, "pending", False) for w in self.widgets):
            self._pending_timer.start()

    #: a rebuild that makes more widgets than this builds those past :attr:`EAGER_PIXELS` (of
    #: estimated height) only when they scroll into view; :class:`PendingCell` stands in for them
    LAZY_CELLS = 30
    EAGER_PIXELS = 1600

    def _make_widget(self, cell) -> CellWidget:
        w = CellWidget(self.notebook, cell)
        w.runRequested.connect(self.run)
        w.selected.connect(self.select)
        w.edited.connect(self._step_edited)
        w.actionRequested.connect(self._cell_action)
        w.plotCreated.connect(self.plotCreated.emit)
        return w

    def _build_pending(self):
        """Build the widgets of the cells that stand in (:class:`PendingCell`) within a screen of
        the part of the notebook on screen. A cell above it that grows or shrinks moves the
        page by as much, so what you look at stays put."""
        if not self.scroll.viewport().isVisible() or not any(getattr(w, "pending", False) for w in self.widgets):
            return
        self.cells_layout.activate()
        bar = self.scroll.verticalScrollBar()
        top, h = bar.value(), self.scroll.viewport().height()
        lo, hi = top - h // 2, top + 2 * h
        built = []
        for i, w in enumerate(self.widgets):
            if not getattr(w, "pending", False):
                continue
            g = w.geometry()
            if g.bottom() >= lo and g.top() <= hi:
                built.append((self._build_at(i), g.height(), g.bottom() < top))
        if not built:
            return
        self.cells_layout.activate()
        shift = sum(w.height() - old for w, old, above in built if above)
        if shift:
            bar.setValue(top + shift)

    def _build_at(self, i: int) -> CellWidget:
        """Replace the stand-in at ``self.widgets[i]`` by the cell's widget, in the state the
        notebook shows (current, results, running marks)."""
        stand_in = self.widgets[i]
        cell = stand_in.cell
        w = self._make_widget(cell)
        self.cells_layout.replaceWidget(stand_in, w)
        stand_in.setParent(None)
        stand_in.deleteLater()
        self.widgets[i] = w
        sel = self.selected_cells
        w.set_current(cell is self.current)
        w.set_selected(len(sel) > 1 and cell in sel)
        w.update_state(self.data)
        if w.plot_panel is not None:
            w.set_view_data(*self.view_source(cell))
        w.set_live_data(self.data, self.notebook.pipeline)
        if self.running:
            if cell is self._now:
                w.set_running("running", self._started)
            elif cell in self._queued:
                w.set_running("queued")
        for p in w.panels():
            self.plotCreated.emit(p)
        return w

    def _park_focus(self):
        """Before the cell widgets go: move the keyboard focus out of them. A focused cell that is
        deleted hands its focus to the next cell, and the scroll area scrolls to each one, so the
        notebook jumped cell by cell whenever the AI chat wrote a cell. Returns ``(cell, editor
        cursor position or None)`` of the focused cell for :meth:`_restore_focus`, else None."""
        fw = QtWidgets.QApplication.focusWidget()
        if fw is None or not self.container.isAncestorOf(fw):
            return None
        w = next((w for w in self.widgets if w is fw or w.isAncestorOf(fw)), None)
        editing = w is not None and w.editor is not None and (fw is w.editor or w.editor.isAncestorOf(fw))
        self.scroll.setFocus(QtCore.Qt.OtherFocusReason)
        return (w.cell if w is not None else None), (w.editor.textCursor().position() if editing else None)

    def _restore_focus(self, cell, cursor):
        """Give the focus back to the cell that had it (its editor at the same place), or the
        current cell; setFocus does not scroll, so the notebook stays where it was."""
        w = self.widget_for(cell) or self.widget_for(self.current)
        if w is None:
            return
        if cursor is not None and w.cell is cell and w.editor is not None and w.editor.isVisibleTo(w):
            c = w.editor.textCursor()
            c.setPosition(min(cursor, len(w.editor.toPlainText())))
            w.editor.setTextCursor(c)
            w.editor.setFocus(QtCore.Qt.OtherFocusReason)
        else:
            w.setFocus(QtCore.Qt.OtherFocusReason)

    def widget_for(self, cell, build: bool = True):
        """The widget of ``cell`` (None when it is not in this notebook). A cell off screen in a
        long notebook may have only a stand-in (:class:`PendingCell`): it is built now, unless
        ``build`` is False (a question about where the cell is)."""
        for i, w in enumerate(self.widgets):
            if w.cell is cell:
                return self._build_at(i) if build and getattr(w, "pending", False) else w
        return None

    def _show_live_output(self, cell):
        w = self.widget_for(cell)
        if w is not None and self._worker is not None:   # after the run, update_state shows the final outputs
            w.show_live_outputs()

    def select(self, cell, extend: bool = False):
        """Make ``cell`` the current cell; with ``extend`` the selection grows from the anchor to it."""
        anchor = self.anchor
        self.current = cell
        if extend and anchor in self.notebook.cells:
            self.anchor = anchor
        self._mark_current()

    @property
    def selected_cells(self) -> list:
        """The selected cells in notebook order: the current cell, or the range from the anchor
        to it (command-mode keys, run, delete and move act on all of them)."""
        cells = self.notebook.cells
        if self.current not in cells:
            return []
        if self.anchor not in cells:
            return [self.current]
        i, j = sorted((cells.index(self.anchor), cells.index(self.current)))
        return cells[i:j + 1]

    def _mark_current(self):
        sel = self.selected_cells
        for w in self.widgets:
            w.set_current(w.cell is self.current)
            w.set_selected(len(sel) > 1 and w.cell in sel)

    def reveal(self, cell) -> bool:
        """Make ``cell`` current, scroll to it and light it up (a cell link in the AI chat);
        False when it is not in this notebook."""
        w = self.widget_for(cell)
        if w is None:
            return False
        if cell.collapsed:
            w.set_collapsed(False)
        self.select(cell)
        self._focus_cell(cell)
        w.flash()
        return True

    def _focus_cell(self, cell):
        """Give ``cell`` the keyboard in command mode and scroll to it."""
        w = self.widget_for(cell)
        if w is not None:
            w.setFocus()
            QtCore.QTimer.singleShot(0, w, lambda: self.scroll.ensureWidgetVisible(w))

    def update_results(self, data=None):
        if data is not None:
            self.data = data
        self.notebook.refresh_kernel_steps()  # what the kernel's steps did at this frame
        if self.banner.isVisibleTo(self) != self._banner_wanted():   # trusted elsewhere (console, open)
            self._update_banner()
        for w in self.widgets:
            w.update_state(self.data)
            if w.plot_panel is not None and (data is not None or w.plot_panel.data is None):
                w.set_view_data(*self.view_source(w.cell))
            w.set_live_data(self.data, self.notebook.pipeline, force=data is not None)
        nb = self.notebook
        pipe = nb.pipeline
        steps = None if pipe is None else len(pipe.modifiers) + sum(len(c.steps) for c in nb.cells)
        # the tab already shows the notebook's name and ●; here only what it does not: steps, unsaved
        parts = [] if pipe is None else [f"{steps} step{'s' if steps != 1 else ''}"]
        if not nb.path:
            parts.append("not saved")
        self.status.setText(" · ".join(parts))
        self.status.setToolTip(nb.path or native_text("Not saved yet (Ctrl+S)"))
        if self.py_button.isChecked():
            text = nb.to_py()
            if text != self.file_view.toPlainText():   # keeps the scroll position while frames play
                self.file_view.setPlainText(text)

    def view_source(self, cell) -> tuple:
        """``(data, pipeline)`` a view cell plots: the frame shown of ``pipe``, or for
        ``show(<other>, ...)`` that pipeline of the namespace at the same frame (its last one
        when it has fewer, e.g. a band structure next to a relaxation), or a data collection of
        just that table when ``<other>`` is a :class:`~ewald.verbs.Table` (an analysis result,
        drawn with its levels)."""
        nb = self.notebook
        name = (cell.view or {}).get("source", nb.pipeline_name)
        other = nb.namespace.get(name)
        if isinstance(other, Table):   # an analysis result: the plot shows that table alone
            data = DataCollection()
            data.tables[other.name] = other
            return data, None
        if name == nb.pipeline_name or not isinstance(other, Pipeline) or other is nb.pipeline:
            return self.data, nb.pipeline
        frame = getattr(self.window(), "frame", 0) or 0
        from .compute import pipeline_free

        with pipeline_free(other, timeout=0.2) as free:
            if not free:   # a running cell computes it: drawn when the run ends, not after a freeze
                return None, other
            try:
                return other.compute(max(0, min(frame, other.num_frames - 1))), other
            except Exception:  # noqa: BLE001 - a pipeline that cannot compute shows an empty plot
                return None, other

    def _show_file(self, on):
        if on:
            self.file_view.setPlainText(self.notebook.to_py())
        self.stack.setCurrentIndex(1 if on else 0)

    # ----------------------------------------------------------- editing
    def _index_after_current(self):
        cells = self.notebook.cells
        return cells.index(self.current) + 1 if self.current in cells else len(cells)

    def _insert(self, cell, index=None):
        self.notebook.insert(self._index_after_current() if index is None else index, cell)
        self.current = cell
        self.rebuild()
        w = self.widget_for(cell)
        if w is not None and w.editor is not None:
            w.editor.setFocus()
            QtCore.QTimer.singleShot(0, w, lambda: self.scroll.ensureWidgetVisible(w))
        self.history.commit("Insert cell")
        self.titleChanged.emit()
        return cell

    def add_cell(self, kind="code", source=""):
        """A new cell after the current one; a leading ``# %%`` line of ``source`` (pasted or the AI's
        code) sets its kind, title and frame tag."""
        return self._insert(cell_from_source(source, kind=kind))

    def _step_context(self):
        """(current frame, pipeline) for the + Step menu, when the window shows this notebook."""
        win, pipe = self.window(), self.notebook.pipeline
        data = getattr(win, "data", None) if getattr(win, "pipeline", None) is pipe else None
        return data, pipe

    def add_step(self, modifier):
        """A step cell for ``modifier`` after the current cell; the pipeline gets it right away."""
        if self.notebook.pipeline is None:
            QtWidgets.QMessageBox.information(self, "No pipeline yet",
                                              "Open a file first, or run a cell that sets pipe = import_file(...).")
            return None
        cell = self.notebook.add_step(modifier, self._index_after_current())
        self.current = cell
        self.rebuild()
        w = self.widget_for(cell)
        if w is not None:
            w.show_code()
            QtCore.QTimer.singleShot(0, w, lambda: self.scroll.ensureWidgetVisible(w))
        self.history.commit(f"Add {modifier.name}")
        self.changed.emit()
        self.titleChanged.emit()
        return cell

    def _step_edited(self, cell):
        mod = cell.modifier
        self.history.commit(f"Edit {mod.name if mod is not None else 'step'}", merge=("form", id(cell)))
        if self.notebook.kernel is not None:  # the step lives in the kernel: run its new code there
            self.run(cell)
            return
        self.changed.emit()
        self.titleChanged.emit()

    def _group(self, cell) -> list:
        """The selected cells when ``cell`` is one of them, else ``cell`` alone."""
        sel = self.selected_cells
        return sel if cell in sel else [cell]

    def _cell_action(self, cell, action):
        nb = self.notebook
        i = nb.cells.index(cell)
        if action in COMMAND_ACTIONS:
            COMMAND_ACTIONS[action](self, cell)
            return
        if action == "delete":
            self.delete_cells(self._group(cell))
            return
        if action in ("up", "down"):
            self.move_cells(self._group(cell), -1 if action == "up" else 1)
            return
        if action == "code":
            w = self.widget_for(cell)
            w.code_button.setChecked(True)
        elif action == "below":
            self.run(cell, below=True)
        elif action.startswith("kind:"):   # Jupyter's Y / M: code <-> text, the source stays
            self.set_kind(cell, action[5:])
            return
        elif action in ("above", "after"):
            new = Cell("")
            nb.insert(i if action == "above" else i + 1, new)
            self.current = new
            self.rebuild()
            w = self.widget_for(new)
            if w is not None and w.editor is not None:
                w.editor.setFocus()
            self.history.commit("Insert cell")
            self.titleChanged.emit()
            return
        elif action == "ask":
            lang = "python" if cell.kind == "code" else "markdown"
            self.askAboutRequested.emit(f"About cell {i + 1}:\n```{lang}\n{cell.source.rstrip()}\n```\n")
            return
        elif action == "clear":
            self.clear_outputs(cell)
            return
        elif action.startswith("frames:"):   # once / each frame / all frames: the cell runs as such
            if cell.frames == action[7:]:
                return
            run = nb.set_frames(cell, action[7:])
            self.rebuild()
            if run:
                self.run(cell)
            else:
                self.changed.emit()   # its step is gone: the view recomputes
            self.history.commit("Change when the cell runs")
            self.titleChanged.emit()
            return
        self.history.commit("Edit cell")
        self.titleChanged.emit()

    # ------------------------------------------------- command mode (Jupyter keys)
    def _key_d(self, cell):
        """DD: the second D within the double-click interval deletes the selected cells."""
        import time

        now = time.monotonic()
        if now - self._last_d <= QtWidgets.QApplication.doubleClickInterval() / 1000:
            self._last_d = 0.0
            self.delete_cells(self._group(cell))
        else:
            self._last_d = now

    def _step(self, cell, delta: int, extend: bool = False):
        cells = self.notebook.cells
        k = cells.index(cell) + delta
        if 0 <= k < len(cells):
            self.select(cells[k], extend=extend)
            self._focus_cell(cells[k])

    def delete_cells(self, cells):
        """Delete ``cells`` (DD, Edit › Delete cells); Z brings them back."""
        nb = self.notebook
        cells = [c for c in nb.cells if c in cells]
        if not cells:
            return
        i = nb.cells.index(cells[0])
        snap = nb.snapshot()
        self._deleted.append((i, tuple(snap[nb.cells.index(c)] for c in cells)))
        del self._deleted[:-50]
        for c in cells:
            nb.delete(c)
        self.current = nb.cells[min(i, len(nb.cells) - 1)] if nb.cells else None
        self.rebuild()
        self.changed.emit()
        self.history.commit("Delete cells" if len(cells) > 1 else "Delete cell")
        self.titleChanged.emit()
        if self.current is not None:
            self._focus_cell(self.current)

    def move_cells(self, cells, delta: int):
        """Move a run of neighboring cells one place up (-1) or down (+1)."""
        nb = self.notebook
        idx = sorted(nb.cells.index(c) for c in cells if c in nb.cells)
        if not idx or idx[-1] - idx[0] + 1 != len(idx):
            return   # only a contiguous block moves (the selection always is one)
        first, last = idx[0], idx[-1]
        if delta < 0 and first > 0:
            nb.move(first - 1, last)        # the cell above the block goes below it
        elif delta > 0 and last + 1 < len(nb.cells):
            nb.move(last + 1, first)        # the cell below goes above it
        else:
            return
        self.rebuild()
        self.changed.emit()
        self.history.commit("Move cells" if len(idx) > 1 else "Move cell")
        self.titleChanged.emit()

    def copy_cells(self, cells=None, cut: bool = False):
        """C / X: the cells go to the cell clipboard (shared by every notebook tab); their
        Python also goes to the system clipboard."""
        nb = self.notebook
        cells = self.selected_cells if cells is None else [c for c in nb.cells if c in cells]
        if not cells:
            return
        snap = nb.snapshot()
        CELL_CLIPBOARD[:] = [snap[nb.cells.index(c)] for c in cells]
        QtWidgets.QApplication.clipboard().setText(
            "\n\n".join(c.source.rstrip("\n") for c in cells) + "\n")
        if cut:
            self.delete_cells(cells)

    def _splice(self, snap: tuple, label: str, first: int, count: int):
        """Make the notebook ``snap`` (step and view cells that are new run, like undo), then
        select its cells ``first .. first + count - 1``."""
        if self.running:
            return
        nb = self.notebook
        before = nb.pipeline
        self._busy(lambda: nb.restore(snap))
        cells = nb.cells[first:first + count]
        if cells:
            self.current, self.anchor = cells[-1], cells[0]
        self.rebuild()
        if nb.pipeline is not before and nb.pipeline is not None:
            self.pipelineReplaced.emit(nb.pipeline)
        else:
            self.changed.emit()
        self.history.commit(label)
        self.titleChanged.emit()
        if cells:
            self._focus_cell(cells[-1])

    def paste_cells(self, above: bool = False):
        """V / Shift+V: paste the copied cells below (above) the selection."""
        if not CELL_CLIPBOARD or not self._trusted():
            return
        nb = self.notebook
        sel = self.selected_cells
        k = len(nb.cells) if not sel else nb.cells.index(sel[0] if above else sel[-1]) + (0 if above else 1)
        snap = nb.snapshot()
        self._splice(snap[:k] + tuple(CELL_CLIPBOARD) + snap[k:], "Paste cells", k, len(CELL_CLIPBOARD))

    def undelete(self):
        """Z: bring back the cells deleted last."""
        if not self._deleted or not self._trusted():
            return
        i, entries = self._deleted.pop()
        snap = self.notebook.snapshot()
        i = min(i, len(snap))
        self._splice(snap[:i] + entries + snap[i:], "Undo delete", i, len(entries))

    def merge_cells(self, cells=None):
        """Shift+M: join the selected cells into the first one (one cell selected: with the cell
        below), like Jupyter."""
        nb = self.notebook
        cells = self.selected_cells if cells is None else [c for c in nb.cells if c in cells]
        if len(cells) == 1:
            k = nb.cells.index(cells[0])
            if k + 1 >= len(nb.cells):
                return
            cells = nb.cells[k:k + 2]
        if len(cells) < 2 or not self._trusted():
            return
        i, j = nb.cells.index(cells[0]), nb.cells.index(cells[-1])
        snap = nb.snapshot()
        kind, title, _, frames = snap[i]
        source = "\n\n".join(e[2].rstrip("\n") for e in snap[i:j + 1])
        self._splice(snap[:i] + ((kind, title, source, frames),) + snap[j + 1:], "Merge cells", i, 1)

    def run_cells(self, cells, advance: bool = False):
        """Run ``cells`` in order (Ctrl+Enter / Shift+Enter on a selection), stopping at an error."""
        nb = self.notebook
        cells = [c for c in nb.cells if c in cells]
        if len(cells) <= 1:
            return self.run(cells[0], advance=advance) if cells else False
        if not self._trusted():
            return False
        before = nb.pipeline
        code = [c for c in cells if c.kind != "markdown"]

        def go():
            for c in code:
                if c in nb.cells and not nb.run_cell(c):
                    break
        last = cells[-1]
        return self._execute(go, before, (lambda: self._advance(last)) if advance else None, marked=code)

    def set_kind(self, cell, kind: str):
        """Turn ``cell`` into a code or text cell (Notebook › Change cell to code/text, Esc then Y / M)."""
        had_steps = bool(cell.added)
        if not self.notebook.set_kind(cell, kind):
            return
        self.current = cell
        self.rebuild()
        if had_steps:
            self.changed.emit()   # its steps left the pipeline: the view recomputes
        self.history.commit("Change cell type")
        self.titleChanged.emit()
        w = self.widget_for(cell)
        if w is not None:
            w.setFocus()   # stays in command mode, like Jupyter

    def clear_outputs(self, cell=None):
        """Clear outputs of ``cell`` or, with None, of the whole notebook (Notebook › Clear all outputs)."""
        self.notebook.clear_outputs(cell)
        for w in self.widgets if cell is None else [self.widget_for(cell)]:
            if w is not None:
                w.update_state(self.data)
        self.changed.emit()
        self.titleChanged.emit()

    def move_cell(self, cell, before: int):
        """Move ``cell`` in front of the cell at ``before`` (``len(cells)``: to the end)."""
        self.move_cells_to([cell], before)

    def move_cells_to(self, cells, before: int):
        """Move ``cells`` together in front of the cell at ``before`` (a dragged selection)."""
        if not self.notebook.move_cells(cells, before):
            return
        if self.current not in cells:
            self.current = cells[0]
        self.rebuild()
        self.changed.emit()
        self.history.commit("Move cells" if len(cells) > 1 else "Move cell")
        self.titleChanged.emit()

    def drag_group(self, cell) -> list:
        """The cells a drag by ``cell``'s grip moves: the selection when ``cell`` is in it."""
        return self._group(cell)

    def _drop_index(self, y: float) -> int:
        """Where a cell dropped at height ``y`` of the page goes: before the first cell whose middle is lower."""
        for k, w in enumerate(self.widgets):
            if y < w.geometry().center().y():
                return k
        return len(self.widgets)

    def _show_drop_line(self, y: float):
        k = self._drop_index(y)
        ref = self.widgets[k].geometry().top() - 5 if k < len(self.widgets) else \
            (self.widgets[-1].geometry().bottom() + 3 if self.widgets else 0)
        self.drop_line.setGeometry(8, max(0, ref), self.container.width() - 16, 3)
        self.drop_line.show()
        self.drop_line.raise_()

    DRAG_EDGE = 48   # px at the top and bottom of the cells where a dragged cell scrolls them

    def _drag_scroll_step(self, y: float) -> int:
        """How far a drag held at height ``y`` of the page scrolls per tick: faster nearer the edge."""
        vy = self.container.mapTo(self.scroll.viewport(), QtCore.QPoint(0, round(y))).y()
        h = self.scroll.viewport().height()
        edge = min(self.DRAG_EDGE, h // 4)
        if vy < edge:
            return -max(2, round(24 * (edge - vy) / edge))
        if vy > h - edge:
            return max(2, round(24 * (vy - (h - edge)) / edge))
        return 0

    def _drag_scroll_tick(self):
        """While a dragged cell is held near an edge the cells scroll under it and the drop line follows."""
        bar = self.scroll.verticalScrollBar()
        if self._drag_vy is None:
            self._drag_timer.stop()
            return
        y = self.container.mapFrom(self.scroll.viewport(), QtCore.QPoint(0, self._drag_vy)).y()
        step = self._drag_scroll_step(y)
        if not step or bar.value() == (bar.minimum() if step < 0 else bar.maximum()):
            self._drag_timer.stop()
            return
        bar.setValue(bar.value() + step)
        y = self.container.mapFrom(self.scroll.viewport(), QtCore.QPoint(0, self._drag_vy)).y()
        self._show_drop_line(y)

    def _end_drag(self):
        self.drop_line.hide()
        self._drag_vy = None
        self._drag_timer.stop()

    def eventFilter(self, obj, event):
        if obj is self.container and event.type() in (QtCore.QEvent.DragEnter, QtCore.QEvent.DragMove,
                                                      QtCore.QEvent.DragLeave, QtCore.QEvent.Drop):
            if event.type() == QtCore.QEvent.DragLeave:
                self._end_drag()
                return True
            if not event.mimeData().hasFormat(CELL_MIME):
                return False
            y = event.position().y()
            k = self._drop_index(y)
            if event.type() == QtCore.QEvent.Drop:
                self._end_drag()
                cid = bytes(event.mimeData().data(CELL_MIME)).decode()
                cell = next((c for c in self.notebook.cells if c.id == cid), None)
                if cell is not None:
                    event.acceptProposedAction()
                    cells = self.drag_group(cell)   # the selection moves as one block
                    QtCore.QTimer.singleShot(0, self, lambda: self.move_cells_to(cells, k))  # not inside the drag
                return True
            event.acceptProposedAction()
            self._show_drop_line(y)
            self._drag_vy = self.container.mapTo(self.scroll.viewport(), QtCore.QPoint(0, round(y))).y()
            if self._drag_scroll_step(y) and not self._drag_timer.isActive():
                self._drag_timer.start()
            return True
        return super().eventFilter(obj, event)

    # ----------------------------------------------------------- running
    def _busy(self, fn):
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            return fn()
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    @property
    def running(self) -> bool:
        """Cells are running (on a worker thread or in the kernel; the GUI stays usable meanwhile)."""
        return self._worker is not None

    def _execute(self, fn, before, then=None, marked=()) -> bool:
        """Run ``fn`` (cells; ``marked`` are the ones it runs) on a worker thread, so the window
        keeps responding and Interrupt can stop them; a run that ends within :data:`CELL_BUDGET`
        finishes before this returns. False when cells are running already: one run at a time,
        and the caller says so (the AI's run_cell gets an error instead of the cell's old result)."""
        if self.running:
            self.status.setText("Cells are running: wait for them, or Interrupt")
            return False
        if self.awaiting_run:
            self.awaiting_run = False
            self._update_banner()
        if self.notebook.kernel is None:
            # pyvista imports IPython's completer while IPython is being imported: the cells'
            # shell must not import IPython while the 3D view's modules are still coming in
            from .viewport import wait_view_modules

            wait_view_modules()
            _cells_draw_off_screen()
        worker = self._worker = workers.detach(_CellWorker(fn))  # survives closing the tab
        self._queued = [c for c in marked if c.kind != "markdown"]
        self._now, self._started, self._run_following = None, None, True
        self._mark_running()
        done = []

        def finished():
            if done:   # already handled synchronously, or the queued signal after that
                return
            done.append(True)
            self._worker = None
            if not workers.alive(self):   # the tab was closed while its cells ran
                return
            self._set_running(False)
            self._after_run(before)
            if then:
                then()

        worker.finished.connect(finished)
        worker.start()
        if CELL_BUDGET is None:
            worker.wait()
        else:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            try:
                worker.wait(int(CELL_BUDGET * 1000))
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
        if worker.isFinished():
            finished()
        else:
            self._set_running(True)
        return True

    def _mark_running(self):
        """Mark the cells of this run: waiting (``*``, like Jupyter) or running now."""
        for c in self._queued:
            w = self.widget_for(c, build=False)   # a stand-in is marked when it is built
            if w is not None:
                w.set_running("queued")
        w = self.widget_for(self._now, build=False) if self._now is not None else None
        if w is not None:
            w.set_running("running", self._started)

    def _cell_run(self, cell, running: bool):
        """A cell of this run started or ended (:attr:`ewald.notebook.Notebook.on_cell`)."""
        import time

        if not self.running:   # a run that ended within CELL_BUDGET: its results are drawn already
            return
        w = self.widget_for(cell, build=False)
        if running:
            self._queued = [c for c in self._queued if c is not cell]
            self._now, self._started = cell, time.monotonic()
            if w is not None:
                w.set_running("running", self._started)
                self._follow_running(cell)
        else:
            if self._now is cell:
                self._now, self._started = None, None
            if w is not None:
                w.update_state(self.data)
        self._update_chip()

    def _follow_running(self, cell):
        """Python › Follow the running cell: scroll to a cell that starts off screen, until you scroll."""
        if self.follow_running != "follow" or not self._run_following or self.ai_follow.active:
            return   # an AI answer scrolls as Preferences › AI › Follow the AI's cells says
        if not self.ai_follow.visible(cell):
            w = self.widget_for(cell)
            QtCore.QTimer.singleShot(0, self, lambda: w is not None and workers.alive(w)
                                     and self.scroll.ensureWidgetVisible(w, 0, 24))

    def _scrolled_while_running(self, *_):
        if self.running:
            self._run_following = False

    def _tick(self):
        w = self.widget_for(self._now, build=False) if self._now is not None else None
        if w is not None:
            w.tick()
        self._update_chip()

    def _update_chip(self):
        """The toolbar chip: "Cell 4 · 3.2 s · 5 waiting", with an arrow when the cell is off screen."""
        import time

        chip, cell = self.running_chip, self._now
        if not self.running or cell is None or cell not in self.notebook.cells:
            chip.setVisible(self.running and bool(self._queued))
            chip.setText(f"{len(self._queued)} waiting")
            chip.setIcon(QtGui.QIcon())
            return
        n = self.notebook.cells.index(cell) + 1
        parts = [f"Cell {n}", run_time(time.monotonic() - self._started)]
        if self._queued:
            parts.append(f"{len(self._queued)} waiting")
        text = " · ".join(parts)
        if chip.text() != text:
            chip.setText(text)
        arrow = None
        w = self.widget_for(cell, build=False)
        if w is not None and not self.ai_follow.visible(cell):
            vp = self.scroll.viewport()
            arrow = "arrow_down" if w.mapTo(vp, QtCore.QPoint(0, 0)).y() > 0 else "arrow_up"
        if chip.property("ewald_icon") != arrow:
            chip.setProperty("ewald_icon", arrow)
            chip.setIcon(icon(arrow, TOKENS["accent"]) if arrow else QtGui.QIcon())
        chip.setVisible(True)

    def _set_running(self, on: bool):
        for w in (self.run_all_button, self.restart_button, self.kernel_button):
            w.setEnabled(not on)
        self.interrupt_button.setVisible(on)
        if on:
            kernel = self.notebook.kernel
            self.status.setText(f"Running in {kernel.display_name}…" if kernel is not None else "Running…")
            self._mark_running()   # the marks stay until each cell's result arrives
            self._update_chip()
            self._run_timer.start()
        else:
            self._run_timer.stop()
            self._queued, self._now, self._started = [], None, None
            self.running_chip.setVisible(False)
            for w in self.widgets:
                w.update_state(self.data)
        self.titleChanged.emit()   # the tab shows that this notebook runs

    def interrupt(self):
        """Stop the running cell, like Jupyter's ■ (:meth:`ewald.notebook.Notebook.interrupt`)."""
        if self.running:
            self.notebook.interrupt()

    def wait(self, timeout: float = 120.0) -> bool:
        """Process events until kernel cells finish (scripts and tests); False on timeout."""
        import time

        end = time.monotonic() + timeout
        while self.running and time.monotonic() < end:
            QtWidgets.QApplication.processEvents(QtCore.QEventLoop.AllEvents, 50)
            if self._worker is not None:
                self._worker.wait(20)
        QtWidgets.QApplication.processEvents()
        return not self.running

    def _after_run(self, before):
        nb = self.notebook
        if len(nb.cells) != len(self.widgets) or any(not _same_shape(w.built_for, _shape(c))
                                                     for w, c in zip(self.widgets, nb.cells)):
            self.rebuild()
        self.history.commit("Run cell")  # what was typed into the cells that ran
        self.update_run_bar()
        if nb.pipeline is not before and nb.pipeline is not None:
            self.pipelineReplaced.emit(nb.pipeline)
        else:
            self.changed.emit()
        self.update_results()
        self.titleChanged.emit()

    def undo(self) -> str | None:
        return self._step_history(self.history.undo)

    def redo(self) -> str | None:
        return self._step_history(self.history.redo)

    def _step_history(self, step):
        if self.running:   # the cells are changing the notebook right now
            return None
        before = self.notebook.pipeline
        label = self._busy(step)
        if label is None:
            return None
        self.rebuild()
        if self.notebook.pipeline is not before and self.notebook.pipeline is not None:
            self.pipelineReplaced.emit(self.notebook.pipeline)
        else:
            self.changed.emit()
        self.titleChanged.emit()
        return label

    def run(self, cell, advance=False, below=False) -> bool:
        """Run ``cell`` (Shift+Enter); False when it did not start (cells of this notebook are
        running already, or a restricted notebook was not trusted)."""
        if not self._trusted():
            return False
        nb = self.notebook
        before = nb.pipeline
        go, marked = None, []
        if cell in nb.cells and not nb.cells[nb.cells.index(cell)].kind == "markdown":
            start = nb.cells.index(cell)
            marked = nb.cells[start:] if below else [cell]
            if below:
                def go():
                    for k in range(start, len(nb.cells)):
                        if not nb.run_cell(k, run_below=False):
                            break
            else:
                def go():
                    nb.run_cell(cell)
        return self._execute(go or (lambda: None), before, (lambda: self._advance(cell)) if advance else None,
                             marked=marked)

    def _advance(self, cell):
        nb = self.notebook
        if cell in nb.cells:
            i = nb.cells.index(cell)
            if i + 1 < len(nb.cells):
                self.select(nb.cells[i + 1])
                w = self.widget_for(nb.cells[i + 1])
                if w.editor is not None and w.editor.isVisible():
                    w.editor.setFocus()
            else:
                self.add_cell("code")

    def run_all(self) -> bool:
        if not self._trusted():
            return False
        before = self.notebook.pipeline
        return self._execute(self.notebook.run_all, before, marked=list(self.notebook.cells))

    def _trusted(self) -> bool:
        """A restricted notebook (a file someone sent) runs only after you agree."""
        return not self.notebook.restricted or self.trust(ask=True)

    def trust(self, ask: bool = True) -> bool:
        """Let a restricted notebook run (File › Trust notebook, the banner); ``ask`` confirms first."""
        nb = self.notebook
        if not nb.restricted:
            return True
        if ask:
            plugins = [p.get("name") or p.get("id") for p in nb.manifest.get("plugins", []) if p.get("file")]
            text = (f"You have not saved or trusted {nb.name} before. Its cells are Python code" +
                    (f" and it carries plugins ({', '.join(plugins)})" if plugins else "") +
                    ". Trust it and run?")
            if QtWidgets.QMessageBox.question(self, "Trust notebook", text) != QtWidgets.QMessageBox.Yes:
                return False
        nb.trust()
        self._update_banner()
        self.titleChanged.emit()
        return True

    def restart(self, clear_outputs: bool = False):
        """Clear the namespace; the outputs stay (as in Jupyter) unless ``clear_outputs``."""
        if self.running:
            return
        self.notebook.reset()
        if clear_outputs:
            self.clear_outputs()
        self.update_run_bar()
        self.update_results()

    # ------------------------------------------------------------ kernel
    def _update_kernel_button(self):
        k = self.notebook.kernel
        self.kernel_button.setText(k.display_name if k else "This app")

    def fill_kernel_menu(self, menu):
        """Kernel choices: this app's Python, the installed Jupyter kernels, another Python."""
        from .. import kernel as kmod

        menu.clear()
        current = self.notebook.kernel
        here = menu.addAction("This app's Python", lambda: self.set_kernel(None))
        here.setCheckable(True)
        here.setChecked(current is None)
        menu.addSeparator()
        try:
            specs = kmod.available()
        except Exception:  # noqa: BLE001 - no jupyter_client: only this app and "Other Python…"
            specs = []
        for spec in specs:
            a = menu.addAction(spec["display_name"], lambda sp=spec: self.set_kernel(
                kmod.Kernel(name=sp["name"], display_name=sp["display_name"])))
            a.setCheckable(True)
            a.setChecked(current is not None and current.name == spec["name"])
            a.setToolTip(spec["python"])
        if current is not None and not current.name:
            a = menu.addAction(current.display_name)
            a.setCheckable(True)
            a.setChecked(True)
            a.setToolTip(current.python or "")
        menu.addAction("Other Python…", self._choose_python)

    def _choose_python(self):
        from ..kernel import Kernel

        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Python to run the cells", "",
                                                        "Python (python* python*.exe);;All files (*)")
        if path:
            self.set_kernel(Kernel(python=path))

    def set_kernel(self, kernel):
        """Run this notebook's cells in ``kernel`` (None: in this app). The namespace starts over."""
        before = self.notebook.pipeline
        self.notebook.set_kernel(kernel)
        self._update_kernel_button()
        self.update_results()
        self._after_run(before)
        self.titleChanged.emit()


# ---------------------------------------------------------------- tabs
START_NOTEBOOK = False  # a new window shows the welcome page, not an empty "Notebook 1"
CONFIRM_UNSAVED = True  # ask before closing notebooks with unsaved changes (tests turn it off)


def ask_unsaved(parent, title: str, names: list[str]) -> str:
    """Ask what to do with unsaved notebooks before closing: "save", "discard" or "cancel".
    Standard buttons, so Qt puts Save, Don't Save and Cancel where each platform expects them."""
    box = QtWidgets.QMessageBox(parent)
    box.setIcon(QtWidgets.QMessageBox.Warning)
    box.setWindowTitle(title)
    if len(names) == 1:
        box.setText(f'Do you want to save the changes to "{names[0]}"?')
        save = QtWidgets.QMessageBox.Save
    else:
        box.setText(f"{len(names)} notebooks have unsaved changes:\n" + "\n".join(names))
        save = QtWidgets.QMessageBox.SaveAll
    box.setInformativeText("Your changes will be lost if you don't save them.")
    box.setStandardButtons(save | QtWidgets.QMessageBox.Discard | QtWidgets.QMessageBox.Cancel)
    box.button(QtWidgets.QMessageBox.Discard).setText("Don't Save")
    box.setDefaultButton(save)
    box.setEscapeButton(QtWidgets.QMessageBox.Cancel)
    box.exec()
    clicked = box.standardButton(box.clickedButton()) if box.clickedButton() is not None else None
    return {save: "save", QtWidgets.QMessageBox.Discard: "discard"}.get(clicked, "cancel")


CELL_CLIPBOARD: list = []   # copied cells as snapshot entries (kind, title, source, frames), for V in any tab

# command-mode actions a CellWidget asks for (CellWidget.COMMAND_KEYS / SHIFT_KEYS)
COMMAND_ACTIONS = {
    "d": NotebookView._key_d,
    "prev": lambda v, c: v._step(c, -1),
    "next": lambda v, c: v._step(c, 1),
    "extend:up": lambda v, c: v._step(c, -1, extend=True),
    "extend:down": lambda v, c: v._step(c, 1, extend=True),
    "extend:to": lambda v, c: v.select(c, extend=True),
    "cut": lambda v, c: v.copy_cells(v._group(c), cut=True),
    "copy": lambda v, c: v.copy_cells(v._group(c)),
    "paste:below": lambda v, c: v.paste_cells(),
    "paste:above": lambda v, c: v.paste_cells(above=True),
    "undelete": lambda v, c: v.undelete(),
    "merge": lambda v, c: v.merge_cells(v._group(c)),
    "run": lambda v, c: v.run_cells(v._group(c)),
    "run:advance": lambda v, c: v.run_cells(v._group(c), advance=True),
    "interrupt": lambda v, c: v.interrupt(),   # a running cell's stop button
}


class NotebookPanel(QtWidgets.QWidget):
    """Notebook tabs. Speaks the panel interface the main window uses
    (``set_pipeline``, ``set_data``, ``add_modifier``, ``refresh``, ``changed``)."""

    changed = QtCore.Signal()
    styleChanged = QtCore.Signal()            # unused: display settings live in the View tab
    pipelineReplaced = QtCore.Signal(object)
    askRequested = QtCore.Signal()
    askAboutRequested = QtCore.Signal(str)   # Ask AI about this cell: the text for the chat box
    plotCreated = QtCore.Signal(object)       # a view cell's live plot: the main window links it
    pipRequested = QtCore.Signal(list)        # a notebook's bar asks to pip install its plugins
    switched = QtCore.Signal(object, object)  # notebooks of the tab left and the tab shown (either may be None)
    openRequested = QtCore.Signal()           # the welcome page's Open…
    exampleRequested = QtCore.Signal(str)     # ... Open example (a file name of ewald.examples)
    recentRequested = QtCore.Signal(str)      # ... a recent file
    save_view = None  # the window's "Save" for the current tab (path or None); set by MainWindow

    def __init__(self, parent=None, start_notebook: bool = START_NOTEBOOK):
        super().__init__(parent)
        _discover()
        self.data = None
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.ai_answering: set[int] = set()   # ids of notebooks whose AI chat is answering (their tab marks it)
        self.tabs = NotebookTabs()
        self.tabs.newRequested.connect(lambda: self.new_notebook())
        self.tabs.tabCloseRequested.connect(self.close_tab)
        self.tabs.renameRequested.connect(self.rename)
        self.tabs.currentChanged.connect(self._tab_changed)
        lay.addWidget(self.tabs)
        from .welcome import WelcomePage

        self.welcome = WelcomePage()
        self.welcome.newRequested.connect(lambda: self.new_notebook())
        self.welcome.openRequested.connect(self.openRequested.emit)
        self.welcome.exampleRequested.connect(self.exampleRequested.emit)
        self.welcome.recentRequested.connect(self.recentRequested.emit)
        self.tabs.setEmptyWidget(self.welcome)
        self.add_menu = QtWidgets.QMenu(self)  # Pipeline menu / palette: same entries as + Step
        self.add_menu.aboutToShow.connect(lambda: fill_modifier_menu(
            self.add_menu, self.add_modifier, self.view._step_context if self.view is not None else None))
        fill_modifier_menu(self.add_menu, self.add_modifier)
        self._switching = False
        self.plot_style = ("publication", None, None)   # (style, tokens, user rc) of the cells' own plots
        if start_notebook:
            self.new_notebook()

    # ----------------------------------------------------------- tabs
    @property
    def view(self) -> NotebookView | None:
        return self.tabs.currentWidget()

    @property
    def notebook(self) -> Notebook | None:
        return self.view.notebook if self.view is not None else None

    @property
    def pipeline(self):
        return self.notebook.pipeline if self.notebook is not None else None

    def views(self) -> list[NotebookView]:
        return [self.tabs.widget(i) for i in range(self.tabs.count())]

    def refresh_packages(self):
        """Plugins changed (a pip install): update every notebook's missing-packages bar."""
        for v in self.views():
            v.refresh_packages()

    def _next_name(self):
        names = {v.notebook.name for v in self.views()}
        k = 1
        while f"Notebook {k}" in names:
            k += 1
        return f"Notebook {k}"

    def set_plot_style(self, style: str = "publication", tokens: dict | None = None, user: dict | None = None):
        """Style of the plots cells draw themselves, in every open notebook and new ones
        (``python.plot_style`` and the style file; see :meth:`ewald.notebook.Notebook.set_plot_style`)."""
        self.plot_style = (style, tokens, user)
        for v in self.views():
            v.notebook.set_plot_style(style, tokens, user)

    def add_notebook(self, nb: Notebook) -> NotebookView:
        nb.set_plot_style(*self.plot_style)
        spec = (nb.metadata.get("ewald") or {}).get("kernel")
        if spec and nb.kernel is None:  # saved with a kernel: it starts when a cell runs
            from ..kernel import Kernel

            nb.kernel = Kernel.from_spec(spec)
        view = NotebookView(nb)
        view.changed.connect(self.changed.emit)
        view.pipelineReplaced.connect(self._replaced)
        view.askRequested.connect(self.askRequested.emit)
        view.askAboutRequested.connect(self.askAboutRequested.emit)
        view.plotCreated.connect(self.plotCreated.emit)
        for w in view.widgets:  # built before the connection
            for p in w.panels():
                self.plotCreated.emit(p)
        view.titleChanged.connect(lambda v=view: self._retitle(v))
        view.pipRequested.connect(self.pipRequested.emit)
        with self._quiet_switch():
            i = self.tabs.addTab(view, nb.name)
            self.tabs.setCurrentIndex(i)
        self._retitle(view)
        return view

    def new_notebook(self, name=None) -> NotebookView:
        from .viewport import wait_view_modules

        nb = new_notebook(name or self._next_name())
        # the cells' shell imports IPython: not while the 3D view's modules still come in on the
        # preload thread, or IPython stays half-imported and every later cell fails ("module
        # 'IPython' has no attribute 'core'"), as NotebookView._execute already waits for
        wait_view_modules()
        nb.run_all()  # just imports: gives the namespace the modifier names
        nb.dirty = False
        view = self.add_notebook(nb)
        view.update_results()
        return view

    def _retitle(self, view):
        i = self.tabs.indexOf(view)
        if i >= 0:
            self.tabs.setTabText(i, view.notebook.name + (" ●" if view.notebook.dirty else ""))
            self.tabs.setTabToolTip(i, (view.notebook.path or "not saved") + ("\nRunning" if view.running else ""))
            # a play icon while its cells run, else the AI icon while an AI chat answer is on its way
            mark = "run" if view.running else "ai" if id(view.notebook) in self.ai_answering else None
            if self.tabs.tabBar().tabData(i) != mark:
                self.tabs.tabBar().setTabData(i, mark)
                self.tabs.tabBar().setTabIcon(i, icon("play", TOKENS["accent"]) if mark == "run"
                                              else icon("ai", TOKENS["pick"]) if mark == "ai" else QtGui.QIcon())

    def set_ai_answering(self, notebook, on: bool):
        """Mark ``notebook``'s tab while an answer of its AI chat is on its way."""
        (self.ai_answering.add if on else self.ai_answering.discard)(id(notebook))
        view = next((v for v in self.views() if v.notebook is notebook), None)
        if view is not None:
            self._retitle(view)

    def _is_blank(self, view) -> bool:
        nb = view.notebook
        return nb.pipeline is None and not nb.dirty and nb.path is None

    def rename(self, index=None, name: str | None = None):
        """Rename a notebook (the tab; its file keeps its name until "Save as")."""
        view = self.tabs.widget(self.tabs.currentIndex() if index is None else index)
        if view is None:
            return
        if name is None:
            name, ok = QtWidgets.QInputDialog.getText(self, "Rename notebook", "Name:", text=view.notebook.name)
            if not ok or not name.strip():
                return
        view.notebook.name = name.strip()
        self._retitle(view)

    def confirm_discard(self, views=None, title="Close notebook") -> bool:
        """True if ``views`` (default: all) may close: nothing is unsaved, or the user saved them
        (Save / Save All) or let them go (Don't Save). Cancel, a cancelled "Save as" dialog or a
        failed save keeps them open."""
        dirty = [v for v in (self.views() if views is None else views) if v.notebook.dirty]
        if not dirty or not CONFIRM_UNSAVED:
            return True
        answer = ask_unsaved(self, title, [v.notebook.name for v in dirty])
        if answer == "discard":
            return True
        return answer == "save" and all(self._save_view(v) for v in dirty)  # stops at the first failure

    def _save_view(self, view) -> bool:
        """Save one notebook, showing its tab first (the window saves the current tab's view
        state with it); a notebook never saved asks for a name. False if cancelled or failed."""
        self.tabs.setCurrentWidget(view)
        if self.save_view is not None:
            return self.save_view() is not None
        if view.notebook.path is None:
            return False
        try:
            return self.save() is not None
        except OSError:
            return False

    def close_tab(self, index):
        view = self.tabs.widget(index)
        if view is None or not self.confirm_discard([view]):
            return
        if view.notebook.kernel is not None:
            view.notebook.kernel.shutdown()
        elif view.running:   # its cells would go on running with no Interrupt button left
            view.notebook.interrupt()
        self.tabs.removeTab(index)
        view.deleteLater()      # the last one closed: the welcome page (no notebook is made up)

    @contextlib.contextmanager
    def _quiet_switch(self):
        """Tabs change here without the 3D view following each step (``_switching``); the flag
        is cleared even when Qt raises, or no later tab switch would reach the 3D view."""
        self._switching = True
        try:
            yield
        finally:
            self._switching = False

    def _tab_changed(self, index):
        old, self._shown = getattr(self, "_shown", None), self.view
        if old is not self._shown:   # also for tabs added or closed (_switching)
            self.switched.emit(None if old is None else old.notebook,
                               None if self._shown is None else self._shown.notebook)
        if self._switching or index < 0:
            return
        pipe = self.pipeline
        if pipe is not None:
            self.pipelineReplaced.emit(pipe)

    def _replaced(self, pipeline):
        if self.sender() is self.view:
            self.pipelineReplaced.emit(pipeline)

    # ----------------------------------------------------------- files
    def open_notebook(self, path, run: bool = False, trusted: bool | None = None) -> NotebookView:
        """Open ``path`` in a tab (or show its tab); ``trusted`` None: whether this user saved or
        trusted that file (:func:`ewald.trust.is_trusted_file`), otherwise it opens restricted."""
        if trusted is None:
            from ..trust import is_trusted_file

            trusted = is_trusted_file(path)
        nb = Notebook.load(path, trusted=trusted)
        for view in self.views():
            if view.notebook.path == nb.path:
                self.tabs.setCurrentWidget(view)
                return view
        blank = self.view if self.view is not None and self._is_blank(self.view) else None
        view = self.add_notebook(nb)
        if blank is not None:
            self.tabs.removeTab(self.tabs.indexOf(blank))
            blank.deleteLater()
        if run:
            view.trust(ask=False)   # the open already asked; also hides the restricted bar
            view.run_all()
        else:
            view.awaiting_run = any(c.kind == "code" and c.source.strip() for c in nb.cells)
            view._update_banner()
            view.update_results()
        return view

    def save(self, path=None, **options) -> str | None:
        nb = self.notebook
        if nb is None:
            return None
        nb.save(path, **options)
        nb.name = os.path.splitext(os.path.basename(nb.path))[0]
        self._retitle(self.view)
        self.view.update_results()
        return nb.path

    # ----------------------------------------------------------- main window interface
    def set_pipeline(self, pipeline, source_code: str | None = None, name: str | None = None):
        """Show ``pipeline``: its tab if a notebook owns it, else a new notebook for it
        (replacing an untouched empty tab)."""
        for view in self.views():
            if view.notebook.pipeline is pipeline:
                if view is not self.view:
                    with self._quiet_switch():
                        self.tabs.setCurrentWidget(view)
                view.update_results()
                return
        if name is None:
            src = getattr(pipeline.source, "paths", None) or [getattr(pipeline.source, "path", "")]
            name = os.path.splitext(os.path.basename(str(src[0])))[0] or self._next_name()
        from .viewport import wait_view_modules

        wait_view_modules()   # from_pipeline may run the cells here: see new_notebook
        nb = Notebook.from_pipeline(pipeline, source_code, name=name, check=_may_check_here(pipeline))
        blank = self.view if self.view is not None and self._is_blank(self.view) else None
        view = self.add_notebook(nb)
        if blank is not None:
            with self._quiet_switch():
                self.tabs.removeTab(self.tabs.indexOf(blank))
                blank.deleteLater()
        view.update_results()

    def set_data(self, data):
        self.data = data
        if self.view is not None:
            self.view.update_results(data)

    def add_modifier(self, mod):
        if self.view is None:       # a step picked on the welcome page: it goes into a new notebook
            self.new_notebook()
        if self.view.add_step(mod) is not None:
            pass

    def show_step(self, mod):
        """Select the step cell of ``mod``, scroll to it and show its Python (View › Polyhedra › Edit step)."""
        view = self.view
        cell = None if view is None else next((c for c in view.notebook.cells if c.modifier is mod), None)
        if cell is None:
            return
        view.select(cell)
        w = view.widget_for(cell)
        if w is not None and w.cell.is_step:
            w.show_code()
            QtCore.QTimer.singleShot(0, w, lambda: view.scroll.ensureWidgetVisible(w))

    def refresh(self, select=None):
        """After the pipeline changed outside the cells (console, Ask AI, viewport tools)."""
        view = self.view
        if view is None:
            return
        if view.notebook.sync():
            view.rebuild()
            self._retitle(view)
        view.history.commit("Change pipeline")  # console, Ask AI, viewport tools
        if select is not None:
            mod = select[1] if isinstance(select, tuple) and len(select) == 2 else select
            cell = next((c for c in view.notebook.cells if c.modifier is mod), None)
            if cell is not None:
                view.select(cell)
                w = view.widget_for(cell)
                QtCore.QTimer.singleShot(0, w, lambda: view.scroll.ensureWidgetVisible(w))
        view.update_results()

    def update_status(self):
        if self.view is not None:
            self.view.update_results()

    def undo(self) -> str | None:
        """Undo the last edit of the current notebook; returns what was undone."""
        return self.view.undo() if self.view is not None else None

    def redo(self) -> str | None:
        return self.view.redo() if self.view is not None else None

    def _current(self):
        return None


def _may_check_here(pipeline) -> bool:
    """Whether a new notebook gets its check_run cell, which runs at once on the GUI thread: only
    for local files. For a file on an SSH host (a sim-agent job) the check reads the run's input
    files and logs over SSH, and a host out of reach froze the window for over a minute
    (2026-11-05); ``check_run(pipe)`` in a cell still does it, on the kernel's worker."""
    from ..io.remote import is_remote
    from ..runinfo import _source_paths

    try:
        return not any(is_remote(p) for p in _source_paths(pipeline))
    except Exception:  # noqa: BLE001
        return False
