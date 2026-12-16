"""Per-step tables know their time and check themselves: ``load_table`` puts a ``Time`` column (ps)
in front of a thermo log, ``check_run`` takes the table or the file and says from when (ps) the run
is equilibrated and what a column's mean is there, and ``show(mark=...)`` marks that time. These
are what Ask AI should use instead of writing its own equilibration test and matplotlib figure."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from ewald import load, load_table, show
from ewald.runinfo import check_run

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def hot_run(tmp_path_factory) -> Path:
    """A 500 K VASP MD run (INCAR POTIM 2 fs, NBLOCK 10) that starts at 2000 K for 1.2 ps."""
    from ewald.llm.eval_data import write_series

    root = write_series("li-series-hot", tmp_path_factory.mktemp("series"))
    return root / "T500"


@pytest.fixture
def no_show(monkeypatch):
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda *a, **k: None)


def test_oszicar_table_has_time_and_units(hot_run):
    t = load_table(hot_run / "OSZICAR")
    assert t.columns[:2] == ["Time", "Step"]
    assert t["Time"][:3] == pytest.approx(np.array([1, 2, 3]) * 2.0 / 1000)   # POTIM 2 fs
    assert t.units["Time"] == "ps" and t.units["Temperature"] == "K" and t.units["Total Energy"] == "eV"
    assert t.path == str(hot_run / "OSZICAR")
    assert t.__copy__().path == t.path


def test_check_run_takes_the_table_or_the_file(hot_run):
    t = load_table(hot_run / "OSZICAR")
    for source in (t, str(hot_run / "OSZICAR")):
        c = check_run(source)
        assert c.equilibrated_from_time == pytest.approx(1.2, abs=0.2)
        assert c.equilibrated_step * 2.0 / 1000 == pytest.approx(c.equilibrated_from_time)
        assert c.equilibrated_from_frame is None and c.num_frames == 0     # a table has no frames
        assert c.mean("Temperature") == pytest.approx(500, abs=10)
        assert c.std("Temperature") < 60
        titles = " | ".join(f.title for f in c.findings)
        assert "SCF converged" in titles and "Temperature at the target" in titles
        # the hot start is not counted as drift: the drift is fitted over the equilibrated part
        assert "Energy drift small" in titles
        d = c.to_dict()
        assert d["equilibrated_from_time"] == c.equilibrated_time and d["equilibrated_from_step"] == c.equilibrated_step
    with pytest.raises(KeyError, match="Temperature"):
        check_run(t).mean("Temp")


def test_check_run_of_a_pipeline_gives_the_time_too(hot_run):
    c = check_run(load(str(hot_run / "XDATCAR")))
    assert c.equilibrated_from_frame is not None
    assert c.equilibrated_from_time == pytest.approx(1.2, abs=0.2)
    assert c.mean("Temperature") == pytest.approx(500, abs=10)


def test_oszicar_with_windows_line_ends(hot_run, tmp_path):
    for name in ("INCAR", "XDATCAR"):
        shutil.copy(hot_run / name, tmp_path / name)
    text = (hot_run / "OSZICAR").read_bytes()
    (tmp_path / "OSZICAR").write_bytes(text.replace(b"\n", b"\r\n"))
    (tmp_path / "INCAR").write_bytes((hot_run / "INCAR").read_bytes().replace(b"\n", b"\r\n"))
    t = load_table(tmp_path / "OSZICAR")
    assert "Time" in t and check_run(t).equilibrated_from_time == pytest.approx(1.2, abs=0.2)


def test_lammps_log_time_and_atom_count(tmp_path):
    src = DATA / "lammps" / "thermo" / "log.lammps"
    t = load_table(src)
    assert t.columns[0] == "Time" and t.units["Temp"] == "K"
    assert t["Time"] == pytest.approx(t["Step"] * 0.002)          # metal units, timestep 0.002 ps
    from ewald.runinfo import _atoms_in_files

    assert _atoms_in_files(str(src)) == int(next(line.split()[-2] for line in src.read_text(encoding="utf-8").splitlines()
                                                 if line.startswith("Loop time of")))
    # a log that prints its own time keeps it and gets no second one
    own = tmp_path / "log.lammps"
    own.write_text("units metal\ntimestep 0.001\nrun 2\nStep Time Temp\n0 0 300\n1 0.001 301\n2 0.002 299\n"
                   "Loop time of 0.1 on 1 procs for 2 steps with 8 atoms\n", encoding="utf-8", newline="\n")
    t = load_table(own)
    assert t.columns == ["Step", "Time", "Temp"]


def test_a_plain_table_gets_no_time(tmp_path):
    f = tmp_path / "e.dat"
    f.write_text("Step E\n1 0.5\n2 0.4\n", encoding="utf-8", newline="\n")
    assert load_table(f).columns == ["Step", "E"]


def test_show_marks(hot_run, no_show):
    t = load_table(hot_run / "OSZICAR")
    c = check_run(t)
    plot = show(t, y="Temperature", mark={"equilibrated": c.equilibrated_from_time})
    ax = plot.figure.axes[0]
    lines = [ln for ln in ax.get_lines() if ln.get_linestyle() == "--"]
    assert len(lines) == 1 and lines[0].get_xdata()[0] == pytest.approx(c.equilibrated_from_time)
    assert "equilibrated" in [x.get_text() for x in ax.get_legend().get_texts()]
    assert plot.figure._ewald_drawing.mark is not None       # the GUI's live plot of a cell's table draws them too
    assert len([ln for ln in show(t, y="Temperature", mark=[0.5, None, 2]).figure.axes[0].get_lines()
                if ln.get_linestyle() == "--"]) == 2      # None (nothing found) is left out
    with pytest.raises(TypeError, match="mark="):
        show(t, y="Temperature", mark="soon")
    stacked = show(t, y=["Temperature", "Total Energy"], layout="stack", mark=1.0)
    assert all(any(ln.get_linestyle() == "--" for ln in ax.get_lines()) for ax in stacked.figure.axes)


def test_show_x_picks_the_x_column(hot_run, no_show):
    """``show(table, x="t")`` was a TypeError (Ask AI tried it): x= names the x axis column."""
    t = load_table(hot_run / "OSZICAR")
    plot = show(t, x="Temperature", y="Total Energy")
    ax = plot.figure.axes[0]
    assert ax.get_xlabel().startswith("Temperature")
    assert list(ax.get_lines()[0].get_xdata()) == pytest.approx(list(t["Temperature"]))
    own = show({"a": [1.0, 2.0, 3.0], "b": [3.0, 1.0, 2.0], "c": [0.0, 1.0, 0.0]}, x="b")
    ax = own.figure.axes[0]
    assert ax.get_xlabel() == "b" and len(ax.get_lines()) == 2      # a and c over b
    with pytest.raises(KeyError, match="Did you mean 'Time'"):
        show(t, x="Tim")
    stacked = show(t, x="Temperature", y=["Total Energy", "Time"], layout="stack")
    assert stacked.figure.axes[-1].get_xlabel().startswith("Temperature")
