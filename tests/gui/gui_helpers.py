"""Helpers shared by the GUI test modules."""
from PySide6 import QtCore


def _dispose(widget):
    """Delete a parentless test widget now, in the GUI thread. Left to the garbage collector, its
    signal-lambda cycles may be collected in a compute thread, and PySide crashes deleting it there."""
    import gc

    widget.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    gc.collect()
