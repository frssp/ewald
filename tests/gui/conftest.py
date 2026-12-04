"""Fixtures of the GUI tests: one QApplication per test module, and every window a test leaves open
closed after it (see docs/developer/testing.md)."""
import os

import pytest

# the main-window test needs a real X server (OpenGL widgets); everything else runs offscreen
os.environ.setdefault("QT_QPA_PLATFORM", "xcb" if os.environ.get("DISPLAY") else "offscreen")
try:
    from PySide6 import QtCore, QtWidgets
except ImportError:   # no GUI extra: every test module here skips itself (importorskip)
    QtCore = QtWidgets = None

from ewald import Pipeline, StaticSource  # noqa: E402
from ewald import modifiers as mods  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from ewald.gui import compute, notebook_panel, notebook_runner

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    notebook_panel.CONFIRM_UNSAVED = False  # no modal "unsaved changes" questions in tests
    compute.BUDGET = None  # every frame is shown before recompute() returns; background tests set it
    notebook_runner.CELL_BUDGET = None  # cells finish before run() returns; background tests set it
    yield app
    # Destroy every window (VTK render windows, in-process kernels) while Qt is still alive;
    # leaving them to interpreter shutdown can segfault after all tests have passed.
    import gc

    for w in app.topLevelWidgets():
        w.close()
        w.deleteLater()
    app.processEvents()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    gc.collect()


@pytest.fixture(autouse=True)
def _close_new_windows(app):
    """Destroy the windows a test leaves open. Every live widget is restyled on a theme switch
    and repolished on show, so leftovers from earlier tests made later GUI tests minutes slower."""
    before = set(app.topLevelWidgets())
    yield
    for w in app.topLevelWidgets():
        if w not in before:
            w.close()
            w.deleteLater()
    app.processEvents()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


@pytest.fixture
def pipe(cu_fcc):
    return Pipeline(StaticSource([cu_fcc, cu_fcc]))


@pytest.fixture
def srtio3_pipe():
    from ase.spacegroup import crystal

    from ewald import DataCollection

    atoms = crystal(["Sr", "Ti", "O"], basis=[(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)], spacegroup=221,
                    cellpar=[3.905] * 3 + [90] * 3)
    return Pipeline(StaticSource(DataCollection.from_ase(atoms)),
                    [mods.CreateBonds(mode="pairwise", pairs=[("Ti", "O", 2.2)]), mods.Replicate((2, 2, 2))])


@pytest.fixture
def cu_path(tmp_path):
    from ase.build import bulk
    from ase.io import write

    atoms = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((3, 3, 3))
    del atoms[[0]]
    path = tmp_path / "cu.extxyz"
    write(path, atoms)
    return str(path)
