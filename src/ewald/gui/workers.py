"""Background threads that may outlive the widget that started them.

A ``QThread`` that is the child of a widget dies with it: closing a window or a dialog while the
thread still runs destroys a running thread (Qt aborts the process), and a thread that emits on
a deleted ``QObject`` writes into freed memory. :func:`detach` keeps a thread alive, unparented,
until it has finished; connect its signals to the widget's methods, which Qt disconnects when the
widget goes. :data:`relay` is the same for threads that are not ``QThread``s (``QRunnable``,
``threading``): an object that lives as long as the application, to emit through.
"""
from __future__ import annotations

import weakref

from PySide6 import QtCore

_RUNNING: set = set()


def detach(thread: QtCore.QThread) -> QtCore.QThread:
    """Unparent ``thread`` and hold it until it has finished (call before ``start``)."""
    thread.setParent(None)
    _RUNNING.add(thread)
    ref = weakref.ref(thread)
    thread.finished.connect(lambda: _reap(ref))   # runs on the GUI thread (queued)
    return thread


def error_text(exc: BaseException) -> str:
    """What a side bar shows for a failed :class:`Job`: the message, or the exception's name."""
    return str(exc) or type(exc).__name__


class Job(QtCore.QThread):
    """``fn()`` on another thread; ``done(result, error)`` back on the GUI thread, with
    ``error`` "" on success and ``describe(exc)`` (default :func:`error_text`) on failure, when
    ``result`` is None. A failure never crashes the application: it is shown where the result
    would be."""

    done = QtCore.Signal(object, str)

    def __init__(self, fn, describe=None, parent=None):
        super().__init__(parent)
        self.fn = fn
        self.describe = describe or error_text

    def run(self):
        try:
            result = self.fn()
        except Exception as exc:  # noqa: BLE001 - handed to the GUI thread as text
            self.done.emit(None, self.describe(exc))
            return
        self.done.emit(result, "")


def start(fn, then, *, jobs: list | None = None, describe=None) -> Job:
    """Run ``fn()`` in a detached :class:`Job` (it may outlive the widget that started it) and call
    ``then(result, error)`` on the GUI thread. ``jobs``: a list that holds the job while it runs
    (for :func:`wait_jobs`)."""
    job = detach(Job(fn, describe))
    job.done.connect(then)
    if jobs is not None:
        jobs.append(job)
        job.finished.connect(lambda: jobs.remove(job) if job in jobs else None)
    job.start()
    return job


def wait_jobs(jobs: list, msecs: int = 10000) -> None:
    """Block until every job in ``jobs`` (see :func:`start`) has answered, processing events so
    their ``done`` slots run (tests, screenshots)."""
    from PySide6 import QtWidgets

    while jobs:
        jobs[0].wait(msecs)
        QtWidgets.QApplication.processEvents()


def hold(thread: QtCore.QThread) -> QtCore.QThread:
    """Keep an already started ``thread`` alive until it has finished, as :func:`detach` does."""
    _RUNNING.add(thread)
    ref = weakref.ref(thread)
    thread.finished.connect(lambda: _reap(ref))
    if thread.isFinished():   # it ended before the connection was made
        _reap(ref)
    return thread


def _reap(ref):
    thread = ref()
    if thread is None:
        return
    try:
        thread.wait()   # finished() is emitted just before the thread ends
    except RuntimeError:  # already deleted
        pass
    # dropped on the next turn of the event loop, not inside a slot of its own signal
    QtCore.QTimer.singleShot(0, lambda: _RUNNING.discard(thread))


def alive(obj: QtCore.QObject) -> bool:
    """False once Qt has deleted the C++ side of ``obj`` (a closed tab or dialog)."""
    try:
        obj.objectName()
    except RuntimeError:
        return False
    return True


_closing = False


def closing() -> bool:
    """True once the main window has started to close: a worker must not make a blocking call
    into the GUI thread any more (its event loop is ending, so the call would never return)."""
    return _closing


def set_closing(on: bool = True) -> None:
    global _closing
    _closing = bool(on)


def wait_all(msecs: int = 10000) -> bool:
    """Wait for the detached threads and the global thread pool before the process exits:
    exiting under a running thread is an access violation on Windows. False on timeout.

    Events are processed meanwhile, so a worker blocked in a call to the GUI thread (an AI
    chat's notebook tool, a ``BlockingQueuedConnection``) gets its answer and can end."""
    deadline = QtCore.QDeadlineTimer(msecs)
    pool = QtCore.QThreadPool.globalInstance()
    while True:
        threads = [t for t in list(_RUNNING) if alive(t) and t.isRunning()]
        if not threads and pool.activeThreadCount() == 0:
            return True
        if deadline.hasExpired():
            return False
        QtCore.QCoreApplication.processEvents(QtCore.QEventLoop.ExcludeUserInputEvents, 20)
        if threads:
            threads[0].wait(20)
        else:
            pool.waitForDone(20)


def running() -> int:
    """How many detached threads have not been released yet (tests)."""
    return len(_RUNNING)


class _Relay(QtCore.QObject):
    done = QtCore.Signal(object, object)   # token, payload


_relay: _Relay | None = None


def relay() -> _Relay:
    """The application-lifetime object worker threads emit through (create it on the GUI thread)."""
    global _relay
    if _relay is None:
        _relay = _Relay()
        app = QtCore.QCoreApplication.instance()
        if app is not None and _relay.thread() is not app.thread():
            _relay.moveToThread(app.thread())
    return _relay
