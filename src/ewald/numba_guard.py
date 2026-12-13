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

import importlib.util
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


HAVE_NUMBA = importlib.util.find_spec("numba") is not None


def prange(*args):  # pragma: no cover - replaced by numba.prange in the kernel's module when it compiles
    """``range`` until :func:`lazy_jit` compiles a kernel; then the module's ``prange`` is numba's."""
    return range(*args)


def _variant(py_func, parallel: bool):
    """``py_func`` under a name of its own for the serial or the parallel compile. numba's cache
    on disk is keyed by the function's name, bytecode and argument types, not by ``parallel``, so
    one function compiled both ways (the atom-table parser) shared one entry: whichever was
    compiled first was loaded for both, and a "serial" kernel that was really the parallel one
    kept every core spinning on tables of a few hundred rows."""
    import types

    copy = types.FunctionType(py_func.__code__, py_func.__globals__, py_func.__name__,
                              py_func.__defaults__, py_func.__closure__)
    copy.__kwdefaults__ = py_func.__kwdefaults__
    copy.__module__ = py_func.__module__
    copy.__doc__ = py_func.__doc__
    copy.__qualname__ = f"{py_func.__qualname__}__{'parallel' if parallel else 'serial'}"
    return copy


class lazy_jit:  # noqa: N801 - used like a decorator
    """``numba.njit(**options)`` made on the first call, so importing a module with kernels does
    not import numba (about 0.13 s, a third of ``import ewald``). A ``parallel=True`` kernel is
    also :class:`guarded`. The kernel's module imports ``prange`` from here; it is set to
    ``numba.prange`` in that module before the first compile.

    >>> @lazy_jit(parallel=True, cache=True, nogil=True)
    ... def kernel(out):
    ...     for k in prange(len(out)):
    ...         out[k] = k
    """

    def __init__(self, **options):
        self.options = options
        self.py_func = None
        self._dispatcher = None
        self._lock = threading.Lock()

    def __call__(self, *args, **kwargs):
        if self.py_func is None:   # used as @lazy_jit(...): the function comes first
            self.py_func = args[0]
            self.__doc__ = getattr(args[0], "__doc__", None)
            self.__wrapped__ = args[0]
            return self
        return self.dispatcher(*args, **kwargs)

    @property
    def dispatcher(self):
        """The compiled numba dispatcher (made now if it was not)."""
        if self._dispatcher is None:
            with self._lock:
                if self._dispatcher is None:
                    import numba

                    module_globals = self.py_func.__globals__
                    if module_globals.get("prange") is prange:
                        module_globals["prange"] = numba.prange
                    jitted = numba.njit(**self.options)(_variant(self.py_func, bool(self.options.get("parallel"))))
                    self._dispatcher = guarded(jitted) if self.options.get("parallel") else jitted
        return self._dispatcher

    def __repr__(self):
        return f"lazy_jit({getattr(self.py_func, '__name__', '?')}, {self.options})"
