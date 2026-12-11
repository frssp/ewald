"""Notebook tabs along the top of the notebook panel, like browser tabs: one per open
notebook, ``+`` for a new one, right-click to rename, show in folder or close.

The tab row (:attr:`NotebookTabs.row`) is a separate widget so that it can be the Notebook dock's
title bar (``DockTitleBar.embed``): dragging the empty part of the row moves the panel like any
other panel header, while tabs keep their own clicks and reordering. Double-clicking the empty part
opens a new notebook, as in VS Code. A cell dragged over a tab opens that tab after a moment, so
it can be dropped among the cells there; dropped on the tab itself it goes to the end
(:attr:`NotebookTabs.cellDropped`).
"""
from __future__ import annotations

import os

from PySide6 import QtCore, QtGui, QtWidgets

from . import header
from .cell_widget import CELL_MIME
from .palette import native_text


class _TabBar(QtWidgets.QTabBar):
    newRequested = QtCore.Signal()
    cellDropped = QtCore.Signal(int, str)   # tab index, id of the dragged cell
    HOVER_MS = 400   # a cell held this long over a tab opens it

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setAcceptDrops(True)
        self._hover = -1
        self._hover_timer = QtCore.QTimer(self, singleShot=True, interval=self.HOVER_MS)
        self._hover_timer.timeout.connect(self._open_hovered)

    # --- a cell dragged over the tabs
    @staticmethod
    def _cell_drag(event) -> bool:
        return event.mimeData().hasFormat(CELL_MIME)

    def dragEnterEvent(self, event):
        if not self._cell_drag(event):
            return super().dragEnterEvent(event)
        event.acceptProposedAction()
        self._hovered(event.position().toPoint())

    def dragMoveEvent(self, event):
        if not self._cell_drag(event):
            return super().dragMoveEvent(event)
        event.acceptProposedAction()
        self._hovered(event.position().toPoint())

    def dragLeaveEvent(self, event):
        self._hover = -1
        self._hover_timer.stop()
        super().dragLeaveEvent(event)

    def dropEvent(self, event):
        if not self._cell_drag(event):
            return super().dropEvent(event)
        self._hover, _ = -1, self._hover_timer.stop()
        index = self.tabAt(event.position().toPoint())
        if index < 0:
            event.ignore()
            return
        event.acceptProposedAction()
        cid = bytes(event.mimeData().data(CELL_MIME)).decode()
        QtCore.QTimer.singleShot(0, self, lambda: self.cellDropped.emit(index, cid))  # not inside the drag

    def _hovered(self, pos):
        index = self.tabAt(pos)
        if index == self._hover:
            return
        self._hover = index
        self._hover_timer.stop()
        if index >= 0 and index != self.currentIndex():
            self._hover_timer.start()

    def _open_hovered(self):
        if 0 <= self._hover < self.count():
            self.setCurrentIndex(self._hover)

    def tabSizeHint(self, index):
        size = super().tabSizeHint(index)
        size.setHeight(header.height())  # one row height with the panel headers above and beside it
        return size

    _drag = None   # (press x, left and right of the pressed tab) while a tab may be dragged

    def mousePressEvent(self, event):
        pos = event.position()
        index = self.tabAt(pos.toPoint())
        if index < 0:
            event.ignore()  # empty part of the row: the dock title bar starts a panel drag
            return
        if event.button() == QtCore.Qt.LeftButton:
            rect = self.tabRect(index)
            self._drag = (pos.x(), rect.left(), rect.right())
        super().mousePressEvent(event)

    def _visible_right(self) -> int:
        """The last x a tab may cover: the bar's width, less the scroll arrows when they show."""
        right = self.width() - 1
        for button in self.findChildren(QtWidgets.QToolButton):
            if button.isVisible() and button.parent() is self:
                right = min(right, button.x() - 1)
        return right

    def mouseMoveEvent(self, event):
        # QTabBar moves the dragged tab with the mouse without any bound, so it could be dragged
        # out of the row into the hidden area. Keep the dragged tab inside the visible row.
        if self._drag is not None and event.buttons() & QtCore.Qt.LeftButton:
            press_x, left, right = self._drag
            pos = event.position()
            lo = press_x - left                          # the tab's left edge at x = 0
            hi = press_x + self._visible_right() - right  # its right edge at the visible end
            x = min(max(pos.x(), lo), max(lo, hi))
            y = min(max(pos.y(), 0.0), float(self.height() - 1))
            if (x, y) != (pos.x(), pos.y()):
                point = QtCore.QPointF(x, y)
                event = QtGui.QMouseEvent(event.type(), point, self.mapToGlobal(point),
                                          event.button(), event.buttons(), event.modifiers())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self.tabAt(event.position().toPoint()) < 0:
            self.newRequested.emit()
            return
        super().mouseDoubleClickEvent(event)


class NotebookTabs(QtWidgets.QWidget):
    """A tab row and a page stack with the part of the ``QTabWidget`` API the notebook panel uses."""

    currentChanged = QtCore.Signal(int)
    tabCloseRequested = QtCore.Signal(int)
    newRequested = QtCore.Signal()
    renameRequested = QtCore.Signal(int)
    tabsChanged = QtCore.Signal()   # a tab was added, closed, renamed, moved or made current
    cellDropped = QtCore.Signal(int, str)   # a cell (by id) dropped on the tab at index

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("notebookTabs")
        bar = self.bar = _TabBar(objectName="notebookTabBar")
        bar.setDocumentMode(True)
        bar.setTabsClosable(True)
        bar.setMovable(True)
        bar.setDrawBase(False)
        bar.setExpanding(False)
        bar.setElideMode(QtCore.Qt.ElideRight)
        bar.setUsesScrollButtons(True)
        bar.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.stack = QtWidgets.QStackedWidget(objectName="notebookPages")
        self.new_button = new = header.button("plus", native_text("New notebook (Ctrl+T)"))
        new.clicked.connect(self.newRequested.emit)
        self.row = QtWidgets.QWidget(objectName="notebookTabRow")
        row = self.row_layout = QtWidgets.QHBoxLayout(self.row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        row.addWidget(bar, 1)
        row.addWidget(new, 0, QtCore.Qt.AlignVCenter)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.row)  # until the dock takes the row as its title bar
        self.body = QtWidgets.QStackedWidget(objectName="notebookBody")   # the pages, or the empty state
        self.body.addWidget(self.stack)
        self.empty = None
        lay.addWidget(self.body, 1)
        bar.currentChanged.connect(self._current_changed)
        bar.tabCloseRequested.connect(self.tabCloseRequested.emit)
        bar.tabMoved.connect(self._moved)
        bar.newRequested.connect(self.newRequested.emit)
        bar.cellDropped.connect(self.cellDropped.emit)
        bar.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        bar.customContextMenuRequested.connect(self._menu)
        bar.tabBarDoubleClicked.connect(lambda i: i >= 0 and self.renameRequested.emit(i))

    # --- QTabWidget-like API
    def tabBar(self) -> QtWidgets.QTabBar:
        return self.bar

    def setEmptyWidget(self, widget):
        """What shows while there are no tabs (the welcome page)."""
        self.empty = widget
        self.body.addWidget(widget)
        self._sync_empty()

    def _sync_empty(self):
        if self.empty is not None:
            self.body.setCurrentWidget(self.stack if self.count() else self.empty)

    def addTab(self, widget, text: str) -> int:
        self.stack.addWidget(widget)  # first, so the bar's currentChanged finds the page
        i = self.bar.addTab(text)
        self._sync_empty()
        self.tabsChanged.emit()
        return i

    def removeTab(self, index: int):
        widget = self.stack.widget(index)
        if widget is None:
            return
        self.stack.removeWidget(widget)
        self.bar.removeTab(index)
        self.stack.setCurrentIndex(self.bar.currentIndex())
        self._sync_empty()
        self.tabsChanged.emit()

    def count(self) -> int:
        return self.bar.count()

    def widget(self, index: int):
        return self.stack.widget(index)

    def indexOf(self, widget) -> int:
        return self.stack.indexOf(widget)

    def currentIndex(self) -> int:
        return self.bar.currentIndex()

    def currentWidget(self):
        return self.stack.widget(self.bar.currentIndex())

    def setCurrentIndex(self, index: int):
        self.bar.setCurrentIndex(index)

    def setCurrentWidget(self, widget):
        i = self.stack.indexOf(widget)
        if i >= 0:
            self.bar.setCurrentIndex(i)

    def tabText(self, index: int) -> str:
        return self.bar.tabText(index)

    def setTabText(self, index: int, text: str):
        if self.bar.tabText(index) != text:
            self.bar.setTabText(index, text)
            self.tabsChanged.emit()

    def setTabToolTip(self, index: int, tip: str):
        self.bar.setTabToolTip(index, tip)

    # ---
    def _current_changed(self, index: int):
        self.stack.setCurrentIndex(index)
        self.currentChanged.emit(index)
        self.tabsChanged.emit()

    def _moved(self, frm: int, to: int):
        widget = self.stack.widget(frm)
        self.stack.removeWidget(widget)
        self.stack.insertWidget(to, widget)
        self.stack.setCurrentIndex(self.bar.currentIndex())
        self.tabsChanged.emit()

    def _menu(self, pos):
        i = self.bar.tabAt(pos)
        if i < 0:
            return
        m = QtWidgets.QMenu(self)
        m.addAction("Rename…", lambda: self.renameRequested.emit(i))
        path = getattr(getattr(self.stack.widget(i), "notebook", None), "path", None)
        if path:   # the file manager of the platform (Explorer, Finder, ...)
            m.addAction("Show in folder", lambda: QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(os.path.dirname(os.path.abspath(path)))))
        m.addSeparator()
        m.addAction(native_text("Close\tCtrl+W"), lambda: self.tabCloseRequested.emit(i))
        others = m.addAction("Close others", lambda: self.close_others(i))
        others.setEnabled(self.count() > 1)
        m.exec(self.bar.mapToGlobal(pos))

    def close_others(self, keep: int):
        """Close every tab but ``keep`` (each asks about unsaved changes as Close does)."""
        widget = self.stack.widget(keep)
        for j in reversed(range(self.count())):
            if self.stack.widget(j) is not widget:
                self.tabCloseRequested.emit(j)
