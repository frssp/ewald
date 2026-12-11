"""Dragging cells by their ⠿ grip within a notebook tab (:class:`CellDrag`).

Watches the page that holds the cell widgets: a line shows where the dragged cells would go,
the page scrolls while a cell is held near its top or bottom edge, and a drop moves the cell,
or the selection it belongs to, as one block. The move itself is the view's (one undo entry).
A cell of another notebook tab (held over that tab's name until it opens) goes to ``adopt``,
which moves it between the notebooks.
"""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from .cell_widget import CELL_MIME


class CellDrag(QtCore.QObject):
    """Drops of cells onto ``container`` (the page inside ``scroll``). ``widgets()`` gives the
    cell widgets in order, ``cell_by_id(id)`` the dragged cell, ``group(cell)`` the cells that
    move with it and ``move(cells, before)`` moves them; ``adopt(cell_id, before)`` takes a cell
    dragged from another notebook tab."""

    EDGE = 48   # px at the top and bottom of the cells where a dragged cell scrolls them

    def __init__(self, container, scroll, widgets, cell_by_id, group, move, parent=None, adopt=None):
        super().__init__(parent)
        self.adopt = adopt
        self.container = container
        self.scroll = scroll
        self.widgets = widgets
        self.cell_by_id = cell_by_id
        self.group = group
        self.move = move
        container.setAcceptDrops(True)
        container.installEventFilter(self)
        self.line = QtWidgets.QFrame(container, objectName="cellDropLine")
        self.line.setFixedHeight(3)
        self.line.hide()
        self._vy = None   # where a dragged cell is held, in viewport px
        self.timer = QtCore.QTimer(self, interval=30, timeout=self.scroll_tick)

    def drop_index(self, y: float) -> int:
        """Where a cell dropped at height ``y`` of the page goes: before the first cell whose middle is lower."""
        widgets = self.widgets()
        for k, w in enumerate(widgets):
            if y < w.geometry().center().y():
                return k
        return len(widgets)

    def show_line(self, y: float):
        widgets = self.widgets()
        k = self.drop_index(y)
        ref = widgets[k].geometry().top() - 5 if k < len(widgets) else \
            (widgets[-1].geometry().bottom() + 3 if widgets else 0)
        self.line.setGeometry(8, max(0, ref), self.container.width() - 16, 3)
        self.line.show()
        self.line.raise_()

    def scroll_step(self, y: float) -> int:
        """How far a drag held at height ``y`` of the page scrolls per tick: faster nearer the edge."""
        vy = self.container.mapTo(self.scroll.viewport(), QtCore.QPoint(0, round(y))).y()
        h = self.scroll.viewport().height()
        edge = min(self.EDGE, h // 4)
        if vy < edge:
            return -max(2, round(24 * (edge - vy) / edge))
        if vy > h - edge:
            return max(2, round(24 * (vy - (h - edge)) / edge))
        return 0

    def scroll_tick(self):
        """While a dragged cell is held near an edge the cells scroll under it and the line follows."""
        bar = self.scroll.verticalScrollBar()
        if self._vy is None:
            self.timer.stop()
            return
        y = self.container.mapFrom(self.scroll.viewport(), QtCore.QPoint(0, self._vy)).y()
        step = self.scroll_step(y)
        if not step or bar.value() == (bar.minimum() if step < 0 else bar.maximum()):
            self.timer.stop()
            return
        bar.setValue(bar.value() + step)
        y = self.container.mapFrom(self.scroll.viewport(), QtCore.QPoint(0, self._vy)).y()
        self.show_line(y)

    def end(self):
        self.line.hide()
        self._vy = None
        self.timer.stop()

    def eventFilter(self, obj, event):
        if obj is self.container and event.type() in (QtCore.QEvent.DragEnter, QtCore.QEvent.DragMove,
                                                      QtCore.QEvent.DragLeave, QtCore.QEvent.Drop):
            if event.type() == QtCore.QEvent.DragLeave:
                self.end()
                return True
            if not event.mimeData().hasFormat(CELL_MIME):
                return False
            y = event.position().y()
            k = self.drop_index(y)
            if event.type() == QtCore.QEvent.Drop:
                self.end()
                cid = bytes(event.mimeData().data(CELL_MIME)).decode()
                cell = self.cell_by_id(cid)
                if cell is not None:
                    event.acceptProposedAction()
                    cells = self.group(cell)   # the selection moves as one block
                    QtCore.QTimer.singleShot(0, self, lambda: self.move(cells, k))  # not inside the drag
                elif self.adopt is not None:   # from another notebook tab
                    event.acceptProposedAction()
                    QtCore.QTimer.singleShot(0, self, lambda: self.adopt(cid, k))
                return True
            event.acceptProposedAction()
            self.show_line(y)
            self._vy = self.container.mapTo(self.scroll.viewport(), QtCore.QPoint(0, round(y))).y()
            if self.scroll_step(y) and not self.timer.isActive():
                self.timer.start()
            return True
        return super().eventFilter(obj, event)
