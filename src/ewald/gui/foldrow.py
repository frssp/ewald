"""Rows of controls that give up their least needed ones when the row gets narrow.

A tool row (the timeline, the bar over the notebook cells) used to ask for the width of all its
controls, and the sum of those rows was the smallest window EWALD could have: 1459 px with the AI
chat open, wider than a 2560x1600 screen at 200 % scaling. A ``FoldingRow`` names the controls
that may go (``set_foldable``, the first one goes first); it hides them while the rest does not
fit and shows them again when there is room, and reports the width without them as its minimum.
Every folded control stays reachable another way (a menu entry, a shortcut, Preferences).
"""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets


class FoldingRow(QtWidgets.QWidget):
    """A widget with one horizontal layout whose ``set_foldable`` controls hide when it is narrow."""

    popup_below = False   # the folded controls open under the overflow button (a row at the top)

    def set_foldable(self, widgets, overflow=None):
        """``widgets``: the controls that may be hidden, the least needed first. ``overflow``: a
        button of the row, shown only while something is folded, that opens the folded controls
        in a popup (for controls with no other way to reach them)."""
        self._foldable = list(widgets)
        self._fold_cost = {}       # control -> the width it took when it was last hidden
        self._folding = False
        self._folded = set()       # hidden by this row (not by its owner)
        self._overflow = overflow
        self._popup = None
        if overflow is not None:
            overflow.hide()
            overflow.clicked.connect(self.show_folded)

    def folded(self) -> list:
        """The controls hidden for lack of room, in ``set_foldable`` order."""
        return [w for w in getattr(self, "_foldable", ()) if w in self._folded]

    def _cost(self, w) -> int:
        if w in self._fold_cost:
            return self._fold_cost[w]
        lay = self.layout()
        item = lay.itemAt(lay.indexOf(w))   # the layout's view: fixed and minimum sizes count
        width = item.minimumSize().width() if item is not None and not w.isHidden() else w.sizeHint().width()
        return width + max(lay.spacing(), 0)

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        foldable = getattr(self, "_foldable", ())
        width = hint.width() - sum(self._cost(w) for w in foldable if not w.isHidden())
        overflow = getattr(self, "_overflow", None)
        if overflow is not None and overflow.isHidden() and any(w not in self._folded and not w.isHidden()
                                                                for w in foldable):
            width += self._cost(overflow)   # folding anything brings the overflow button
        return QtCore.QSize(max(0, width), hint.height())

    def _needed(self) -> int:
        lay = self.layout()
        lay.invalidate()
        return lay.minimumSize().width()

    def _show_overflow(self):
        if self._overflow is not None:
            self._overflow.setVisible(bool(self._folded))

    def refold(self):
        """Hide foldable controls until the row fits its width, show them again while they fit."""
        if getattr(self, "_folding", True) or self.layout() is None or self._popup is not None:
            return
        self._folding = True
        try:
            width = self.width()
            for w in self._foldable:
                need = self._needed()
                if need <= width:
                    break
                if not w.isHidden():
                    w.hide()
                    self._fold_cost[w] = max(0, need - self._needed())
                    self._folded.add(w)
                    self._show_overflow()
            for w in reversed(self._foldable):   # the last one hidden comes back first
                if w in self._folded:
                    last = len(self._folded) == 1 and self._overflow is not None
                    spare = self._cost(self._overflow) if last else 0   # the overflow button goes with it
                    if self._needed() + self._cost(w) - spare > width:
                        break
                    w.show()
                    self._folded.discard(w)
                    self._show_overflow()
        finally:
            self._folding = False
            self._seen = self._signature()

    def _signature(self):
        """What the row's needed width depends on: its controls, which are shown and how wide
        they want to be."""
        lay = self.layout()
        items = (lay.itemAt(i).widget() for i in range(lay.count()))
        return tuple((id(w), w.isHidden(), w.sizeHint().width(), w.minimumWidth(), w.maximumWidth())
                     for w in items if w is not None)

    def show_folded(self):
        """Open the folded controls in a popup under the overflow button; they return to the row
        (hidden again) when it closes."""
        widgets = self.folded()
        if not widgets or self._popup is not None:
            return
        lay = self.layout()
        places = sorted(((lay.indexOf(w), w) for w in widgets), key=lambda p: p[0])
        popup = self._popup = _Popup(self)
        box = QtWidgets.QHBoxLayout(popup)
        box.setContentsMargins(8, 6, 8, 6)
        box.setSpacing(6)
        for _, w in places:
            box.addWidget(w)
            w.show()

        def back():
            for index, w in places:
                lay.insertWidget(index, w)
                w.hide()
            self._popup = None
            popup.deleteLater()
            self.refold()

        popup.closed.connect(back)
        popup.adjustSize()
        anchor = self._overflow if self._overflow is not None else self
        corner = anchor.mapToGlobal(QtCore.QPoint(anchor.width(), 0))
        y = corner.y() + anchor.height() + 2 if self.popup_below else corner.y() - popup.height() - 2
        popup.move(max(0, corner.x() - popup.width()), y)
        popup.show()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refold()

    def event(self, event):
        # a control of the row appeared or changed its text (the running chip, a kernel name)
        # (only then: refolding asks for a layout itself, and answering that would never end)
        if event.type() == QtCore.QEvent.LayoutRequest and not getattr(self, "_folding", True) \
                and self.layout() is not None and self._signature() != getattr(self, "_seen", None):
            QtCore.QTimer.singleShot(0, self, self.refold)
        return super().event(event)


class _Popup(QtWidgets.QFrame):
    closed = QtCore.Signal()

    def __init__(self, parent):
        super().__init__(parent, QtCore.Qt.Popup)
        self.setObjectName("foldPopup")

    def hideEvent(self, event):
        super().hideEvent(event)
        self.closed.emit()
