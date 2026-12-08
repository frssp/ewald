"""The keyboard focus ring of buttons.

Qt style sheets know ``:focus`` but not how the focus got there, so a ring drawn for it would
also stay on every button clicked with the mouse. This filter marks a button with the dynamic
property ``keyfocus`` while it holds focus that came from the keyboard (Tab, Shift+Tab, a
shortcut); the theme draws the ring for ``[keyfocus="true"]`` only.
"""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

KEY_REASONS = (QtCore.Qt.TabFocusReason, QtCore.Qt.BacktabFocusReason, QtCore.Qt.ShortcutFocusReason)


class FocusRing(QtCore.QObject):
    def eventFilter(self, obj, event):
        kind = event.type()
        if kind in (QtCore.QEvent.FocusIn, QtCore.QEvent.FocusOut) and isinstance(obj, QtWidgets.QAbstractButton):
            on = kind == QtCore.QEvent.FocusIn and event.reason() in KEY_REASONS
            if bool(obj.property("keyfocus")) != on:
                obj.setProperty("keyfocus", on)
                style = obj.style()
                style.unpolish(obj)
                style.polish(obj)
                obj.update()
        return False


def install(app) -> FocusRing:
    """Install the filter on ``app`` once and return it."""
    ring = app.findChild(FocusRing, "focusRing", QtCore.Qt.FindDirectChildrenOnly)
    if ring is None:
        ring = FocusRing(app, objectName="focusRing")
        app.installEventFilter(ring)
    return ring
