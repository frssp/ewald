"""Parallel numba kernels entered from two threads at once do not kill the process on numba's
``workqueue`` threading layer (the fallback where OpenMP and TBB are missing, e.g. pip's numba
on macOS), and still run concurrently on a thread-safe layer."""
import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("numba")

CODE = textwrap.dedent("""
    import threading
    import numpy as np
    from ewald.data import Cell
    from ewald.neighbors import find_pairs
    from ewald.io._textparse import parse_table

    rng = np.random.default_rng(0)
    pos = rng.random((30000, 3)) * 60.0
    cell = Cell(np.eye(3) * 60.0)
    rows = b"".join(b"%d 1 %.5f %.5f %.5f\\n" % (k, *p) for k, p in enumerate(rng.random((25000, 3))))

    def pairs():
        for _ in range(6):
            find_pairs(pos, cell, 3.0, method="numba")

    def table():
        for _ in range(6):
            parse_table(rows, 25000, 5, [0, 1, 2, 3, 4])

    threads = [threading.Thread(target=f) for f in (pairs, pairs, table)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    import numba
    from ewald import numba_guard
    print("layer", numba.threading_layer(), "concurrent", numba_guard._concurrent)
""")


def _run(layer):
    env = {**os.environ, "NUMBA_THREADING_LAYER": layer} if layer else dict(os.environ)
    return subprocess.run([sys.executable, "-c", CODE], env=env, capture_output=True, encoding="utf-8",
                          errors="replace", timeout=600)


def test_workqueue_layer_serializes_parallel_kernels():
    out = _run("workqueue")
    assert out.returncode == 0, out.stderr[-2000:]
    assert "layer workqueue concurrent False" in out.stdout


def test_default_layer_runs_kernels_concurrently():
    out = _run(None)
    assert out.returncode == 0, out.stderr[-2000:]
    layer = out.stdout.split()[1]
    assert ("concurrent True" in out.stdout) == (layer in ("omp", "tbb"))


def test_guarded_forwards_attributes():
    from ewald import neighbors
    from ewald.numba_guard import guarded

    kernel = neighbors._numba_pairs.dispatcher   # compiled on first use (lazy_jit), guarded
    assert isinstance(kernel, guarded)
    assert kernel.py_func is kernel.__wrapped__.py_func


def test_import_ewald_does_not_import_numba():
    """The table parser and the bond kernels compile on first use (lazy_jit), so ``import ewald``
    leaves numba (a third of the import time) for later."""
    import subprocess
    import sys

    out = subprocess.run([sys.executable, "-c", "import sys, ewald; print('numba' in sys.modules)"],
                         capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split()[-1] == "False"


def test_import_of_the_steps_and_the_window_does_not_import_numba():
    """The neighbor list, the kNN, the planar-fault and the stick kernels compile on first use
    too, so neither ``import ewald.modifiers`` nor the GUI's main module imports numba (0.2 s)."""
    import subprocess
    import sys

    pytest.importorskip("PySide6")
    code = ("import sys, ewald.modifiers, ewald.render; print('numba' in sys.modules)\n"
            "import ewald.gui.app; print('numba' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split()[-2:] == ["False", "False"]


def test_lazy_jit_compiles_on_first_call_and_guards_parallel_kernels():
    pytest.importorskip("numba")
    import numpy as np

    from ewald.io import _textparse
    from ewald.numba_guard import guarded, lazy_jit

    @lazy_jit(cache=False)
    def double(x):
        return 2 * x

    assert double._dispatcher is None and double.py_func(3) == 6
    assert double(3) == 6 and double._dispatcher is not None
    assert isinstance(_textparse._parse_rows_parallel.dispatcher, guarded)
    assert not isinstance(_textparse._parse_rows_serial.dispatcher, guarded)
    rows = b"1 2.5 -3e2\n4 5 6\n"
    np.testing.assert_allclose(_textparse.parse_table(rows, 2, 3, [0, 2]), [[1, -300], [4, 6]])


def test_serial_and_parallel_compiles_of_one_function_do_not_share_a_cache_entry(tmp_path):
    """numba's cache on disk does not know ``parallel``: the atom-table parser, compiled both
    ways from one function, loaded whichever was cached first for both, so the "serial" parser
    of small frames ran on every core. Each compile has a name of its own now, and the serial
    one, loaded in a fresh process after the parallel one was cached, starts no threads."""
    from ewald.io import _textparse

    names = {_textparse._parse_rows_serial.dispatcher.py_func.__qualname__,
             _textparse._parse_rows_parallel.dispatcher.py_func.__qualname__}
    assert names == {"_parse_rows__serial", "_parse_rows__parallel"}
    assert _textparse._parse_rows_serial.py_func is _textparse._parse_rows_parallel.py_func
    code = textwrap.dedent("""
        import sys
        import numba
        from ewald.io._textparse import parse_table
        n = int(sys.argv[1])
        table = parse_table(b"1 2.5 3\\n" * n, n, 3, [0, 1, 2])
        assert table.shape == (n, 3) and table[-1, 1] == 2.5
        try:
            print("layer", numba.threading_layer())
        except ValueError:      # no parallel kernel ran in this process
            print("layer none")
    """)
    env = {**os.environ, "NUMBA_CACHE_DIR": str(tmp_path)}
    for rows, layer in (("30000", None), ("200", "none")):     # parallel first, then serial alone
        out = subprocess.run([sys.executable, "-c", code, rows], env=env, capture_output=True, encoding="utf-8",
                             errors="replace", timeout=600)
        assert out.returncode == 0, out.stderr[-2000:]
        if layer is not None:
            assert out.stdout.split()[-1] == layer
        else:
            assert out.stdout.split()[-1] != "none"
