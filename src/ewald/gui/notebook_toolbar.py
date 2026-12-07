"""The bar over a notebook tab's cells (:class:`NotebookToolbar`): Run all, + Step, Restart,
Interrupt, the running chip, where the cells run (the kernel menu), the status text and the
Python file toggle. It shows what it is told and says what was clicked; running cells and
changing the kernel are the notebook view's part.
"""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from . import header
from .foldrow import FoldingRow
from .icons import icon
from .notebook_runner import run_time
from .palette import native_text
from .theme import TOKENS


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


def fill_kernel_menu(menu, current, choose, parent=None):
    """Kernel choices for ``menu``: this app's Python, the installed Jupyter kernels, another
    Python. ``current`` is the notebook's kernel (None: this app); ``choose(kernel)`` is called
    with the one picked."""
    from .. import kernel as kmod

    menu.clear()
    here = menu.addAction("This app's Python", lambda: choose(None))
    here.setCheckable(True)
    here.setChecked(current is None)
    menu.addSeparator()
    try:
        specs = kmod.available()
    except Exception:  # noqa: BLE001 - no jupyter_client: only this app and "Other Python…"
        specs = []
    for spec in specs:
        a = menu.addAction(spec["display_name"], lambda sp=spec: choose(
            kmod.Kernel(name=sp["name"], display_name=sp["display_name"])))
        a.setCheckable(True)
        a.setChecked(current is not None and current.name == spec["name"])
        a.setToolTip(spec["python"])
    if current is not None and not current.name:
        a = menu.addAction(current.display_name)
        a.setCheckable(True)
        a.setChecked(True)
        a.setToolTip(current.python or "")

    def other():
        path, _ = QtWidgets.QFileDialog.getOpenFileName(parent, "Python to run the cells", "",
                                                        "Python (python* python*.exe);;All files (*)")
        if path:
            choose(kmod.Kernel(python=path))

    menu.addAction("Other Python…", other)


class NotebookToolbar(FoldingRow):
    """The buttons over the cells; ``kernel()`` gives the notebook's kernel for the menu."""

    runAllRequested = QtCore.Signal()
    stepRequested = QtCore.Signal()
    restartRequested = QtCore.Signal(bool)    # clear the outputs too
    interruptRequested = QtCore.Signal()
    chipClicked = QtCore.Signal()             # show the running cell
    fileToggled = QtCore.Signal(bool)         # show the notebook as its Python file
    kernelChosen = QtCore.Signal(object)      # a Kernel, or None for this app's Python

    def __init__(self, kernel, parent=None):
        super().__init__(parent)
        self.kernel = kernel
        bar = QtWidgets.QHBoxLayout(self)
        bar.setContentsMargins(8, 6, 8, 6)
        bar.setSpacing(0)   # as when this row was a layout inside the view's (spacing 0)
        run_all = self.run_all_button = QtWidgets.QPushButton("Run all", objectName="primary",
                                                              toolTip=native_text("Restart and run every cell (Ctrl+Shift+Enter)"))
        run_all.setProperty("ewald_icon", "play")
        run_all.setProperty("ewald_icon_color", "on_accent")
        run_all.setIcon(icon("play", TOKENS["on_accent"]))
        run_all.setIconSize(QtCore.QSize(header.ICON, header.ICON))
        run_all.clicked.connect(self.runAllRequested.emit)
        restart = self.restart_button = QtWidgets.QToolButton(text="Restart",
                                                              toolTip="Clear the namespace (cells keep their code and outputs)")
        restart.clicked.connect(lambda: self.restartRequested.emit(False))
        restart.setPopupMode(QtWidgets.QToolButton.MenuButtonPopup)
        restart_menu = QtWidgets.QMenu(restart)
        restart_menu.addAction("Restart && clear outputs", lambda: self.restartRequested.emit(True))
        restart.setMenu(restart_menu)
        self.interrupt_button = QtWidgets.QToolButton(text="Interrupt", objectName="interrupt",
                                                      toolTip="Stop the running cell")
        self.interrupt_button.setProperty("ewald_icon", "stop")
        self.interrupt_button.setIcon(icon("stop"))
        self.interrupt_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.interrupt_button.clicked.connect(self.interruptRequested.emit)
        self.interrupt_button.setVisible(False)
        # which cell runs, how long it has run and how many wait; click: go to it
        self.running_chip = QtWidgets.QToolButton(objectName="runningChip")
        self.running_chip.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.running_chip.setCursor(QtCore.Qt.PointingHandCursor)
        self.running_chip.setToolTip("Show the running cell")
        self.running_chip.clicked.connect(self.chipClicked.emit)
        self.running_chip.setVisible(False)
        self.py_button = QtWidgets.QToolButton(text="Python file", checkable=True,
                                               toolTip="Show the notebook as its Python file (percent format)")
        self.py_button.toggled.connect(self.fileToggled.emit)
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
        self.step_button.clicked.connect(self.stepRequested.emit)
        bar.addWidget(run_all)
        bar.addWidget(self.step_button)
        bar.addWidget(restart)
        bar.addWidget(self.interrupt_button)
        bar.addWidget(self.running_chip)
        bar.addWidget(self.kernel_button)
        self.status = _ElidedLabel(objectName="muted")
        bar.addWidget(self.status, 1)
        bar.addWidget(self.py_button)
        # narrow side bar: both are also in the Notebook menu
        self.set_foldable([self.py_button, self.kernel_button])
        self.show_kernel()

    def fill_kernel_menu(self, menu):
        fill_kernel_menu(menu, self.kernel(), self.kernelChosen.emit, self.window())

    def show_kernel(self):
        k = self.kernel()
        self.kernel_button.setText(k.display_name if k else "This app")

    def set_running(self, on: bool):
        """While cells run in the background: only Interrupt (and + Step) stay usable."""
        for w in (self.run_all_button, self.restart_button, self.kernel_button):
            w.setEnabled(not on)
        self.interrupt_button.setVisible(on)
        if on:
            kernel = self.kernel()
            self.status.setText(f"Running in {kernel.display_name}…" if kernel is not None else "Running…")
        else:
            self.running_chip.setVisible(False)

    def show_chip(self, number, elapsed: float, waiting: int, arrow=None):
        """The chip: "Cell 4 · 3.2 s · 5 waiting" for cell ``number`` (None: none of this
        notebook's cells runs now: only how many wait, hidden when none do), with ``arrow``
        (``"arrow_up"``/``"arrow_down"``) when the cell is off screen."""
        chip = self.running_chip
        if number is None:
            chip.setVisible(bool(waiting))
            chip.setText(f"{waiting} waiting")
            chip.setIcon(QtGui.QIcon())
            return
        parts = [f"Cell {number}", run_time(elapsed)]
        if waiting:
            parts.append(f"{waiting} waiting")
        text = " · ".join(parts)
        if chip.text() != text:
            chip.setText(text)
        if chip.property("ewald_icon") != arrow:
            chip.setProperty("ewald_icon", arrow)
            chip.setIcon(icon(arrow, TOKENS["accent"]) if arrow else QtGui.QIcon())
        chip.setVisible(True)
