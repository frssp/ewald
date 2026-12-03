"""numba ``parallel=True`` kernels entered from several threads at once.

The desktop app computes frames on a worker thread, runs notebook cells on another, reads files
on a third and warms up the JIT on a fourth, so two parallel kernels can start at the same time.
numba's OpenMP and TBB threading layers allow that; its fallback layer, ``workqueue`` (used where
neither is available: pip's numba on macOS without libomp, some Windows and conda setups), does
not, and terminates the whole process ("The workqueue threading layer is not threadsafe and may
not be accessed concurrently by multiple threads").

:func:`guarded` wraps a parallel kernel so its calls hold one process-wide lock until numba
says which layer it runs on, and only while that layer is ``workqueue`` afterwards: with OpenMP
or TBB the kernels run concurrently as before.

>>> _render = guarded(numba.njit(parallel=True)(_render))
"""
from __future__ import annotations

import threading

_LOCK = threading.RLock()
#: None: not known yet; True: the layer allows concurrent kernels; False: it does not.
_concurrent: bool | None = None
SAFE_LAYERS = ("omp", "tbb")


def layer() -> str | None:
    """The threading layer numba chose (None before the first parallel kernel ran, or without numba)."""
    try:
        import numba

        return numba.threading_layer()
    except Exception:  # noqa: BLE001 - ValueError before any parallel kernel ran; numba missing
        return None


def _note_layer() -> None:
    global _concurrent
    name = layer()
    if name is not None:
        _concurrent = name in SAFE_LAYERS


class guarded:  # noqa: N801 - used like a decorator
    """A numba dispatcher whose calls are serialized unless the threading layer is thread-safe.
    Attributes (``py_func``, ``signatures``, ...) are the dispatcher's."""

    def __init__(self, dispatcher):
        self.__dict__["_dispatcher"] = dispatcher
        self.__dict__["__wrapped__"] = dispatcher
        self.__dict__["__doc__"] = getattr(dispatcher, "__doc__", None)

    def __call__(self, *args, **kwargs):
        if _concurrent:
            return self._dispatcher(*args, **kwargs)
        with _LOCK:
            try:
                return self._dispatcher(*args, **kwargs)
            finally:
                if _concurrent is None:
                    _note_layer()

    def __getattr__(self, name):
        return getattr(self._dispatcher, name)

    def __repr__(self):
        return f"guarded({self._dispatcher!r})"
