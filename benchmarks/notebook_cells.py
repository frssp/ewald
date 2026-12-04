"""Notebook GUI timings: what redrawing the cell widgets costs.

    python benchmarks/notebook_cells.py             # Linux without a display: xvfb-run -a python benchmarks/notebook_cells.py
    python benchmarks/notebook_cells.py --repeat 10

Two notebooks. The Cu MD tutorial (run, so its cells have plots): insert a cell, delete it, undo,
and a rebuild that makes every widget anew (``rebuild(fresh=True)``); the first three keep the
widgets of the cells that did not change (D-entries of #150). A generated notebook of 240 cells:
open it (cells past the first screens stand in until they scroll into view, #158), build every
cell, and a rebuild with nothing changed. Prints the median of ``--repeat`` runs in ms. Settings
go to a temporary config folder, so your own preferences are not used or changed. Runs on
Windows, macOS and Linux.
"""
from __future__ import annotations

import argparse
import os
import statistics
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def timed(fn, app, repeat):
    out = []
    for _ in range(repeat):
        app.processEvents()
        t = time.perf_counter()
        fn()
        app.processEvents()
        out.append((time.perf_counter() - t) * 1000)
    return statistics.median(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repeat", type=int, default=5)
    args = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="ewald-cells-")
    os.environ.setdefault("EWALD_CONFIG_DIR", tmp)

    from PySide6 import QtWidgets

    from ewald import settings
    from ewald.gui.app import MainWindow
    import ewald.gui.notebook_panel as npn

    npn.CONFIRM_UNSAVED = False
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow(settings=settings.Settings())
    w.resize(1400, 900)
    w.show()
    rows = []

    path = os.path.join(HERE, os.pardir, "examples", "notebooks", "cu_md_trajectory.py")
    view = w.panel.open_notebook(path, trusted=True)
    view.run_all()
    view.wait(300)
    app.processEvents()

    def insert_delete():
        cell = view.add_cell("code", "x = 1")
        view.delete_cells([cell])

    rows.append(("Cu MD: insert + delete a cell", timed(insert_delete, app, args.repeat)))
    rows.append(("Cu MD: undo (delete) + redo", timed(lambda: (view.undo(), view.redo()), app, args.repeat)))
    rows.append(("Cu MD: rebuild, nothing changed", timed(view.rebuild, app, args.repeat)))
    rows.append(("Cu MD: rebuild(fresh=True)", timed(lambda: view.rebuild(fresh=True), app, args.repeat)))

    long_path = os.path.join(tmp, "long.py")
    with open(long_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(f"# %%\nx{k} = {k}\n" if k % 4 else f"# %% [markdown]\n# Part {k}\n" for k in range(240)))

    def open_long():
        v = w.panel.open_notebook(long_path, trusted=True)
        app.processEvents()
        w.panel.close_tab(w.panel.tabs.indexOf(v))

    rows.append(("240 cells: open (lazy)", timed(open_long, app, args.repeat)))
    view = w.panel.open_notebook(long_path, trusted=True)
    app.processEvents()
    t = time.perf_counter()
    for c in view.notebook.cells:
        view.widget_for(c)
    rows.append(("240 cells: build every stand-in", (time.perf_counter() - t) * 1000))
    rows.append(("240 cells: rebuild, nothing changed", timed(view.rebuild, app, args.repeat)))
    rows.append(("240 cells: select next cell x50",
                 timed(lambda: [view.select(c) for c in view.notebook.cells[:50]], app, args.repeat)))

    width = max(len(r[0]) for r in rows)
    for label, ms in rows:
        print(f"{label:<{width}}  {ms:8.1f} ms")
    w.close()


if __name__ == "__main__":
    main()
