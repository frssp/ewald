"""What analyses from papers met on real LAMMPS runs (2026-12-13, LJ argon, Cu EAM heating, a 1 keV
Cu cascade): multi-stage inputs (``fix nvt`` + ``unfix`` + ``fix nve``, ``reset_timestep 0``), dumps
of wrapped ``x y z`` with image flags, Wigner-Seitz defect counts against time, and the powder
pattern of a thermally displaced supercell. Each test writes a small run of that shape."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from ewald import import_file
from ewald.io.thermo import read_lammps_log
from ewald.modifiers import MeanSquaredDisplacement, NonGaussianParameter, WignerSeitzAnalysis
from ewald.runinfo import read_lammps_input, run_info

LOG = """LAMMPS (22 Jul 2025 - Update 4)
units metal
timestep 0.01
fix eq all nvt temp 86.48 86.48 1.0
thermo 1000
run 2000
   Step          Temp          E_pair         E_mol          TotEng         Press
         0   86.48         -60.357709      0             -50.710735     -2358.1938
      1000   80.868862     -51.268241      0             -42.247197      80.861869
      2000   85.1          -51.2           0             -42.1           75.0
Loop time of 1.0 on 1 procs for 2000 steps with 4 atoms

unfix eq
reset_timestep 0
fix prod all nve
thermo_style custom step time temp pe
thermo 10
dump d all custom 10 dump.run id type x y z ix iy iz
run 20
   Step          Time           Temp          PotEng
         0   0              87.63409      -50.086663
        10   0.1            89.401167     -50.290484
        20   0.2            88.5          -50.1
Loop time of 0.1 on 1 procs for 20 steps with 4 atoms
"""


def _dump(frames, box=10.0, time=None) -> str:
    """LAMMPS dump text: ``frames`` are (step, positions, images) of the same atoms."""
    out = []
    for k, (step, pos, img) in enumerate(frames):
        if time is not None:
            out += ["ITEM: TIME", f"{time[k]}"]
        out += ["ITEM: TIMESTEP", str(step), "ITEM: NUMBER OF ATOMS", str(len(pos)),
                "ITEM: BOX BOUNDS pp pp pp", *[f"0 {box}"] * 3, "ITEM: ATOMS id type x y z ix iy iz"]
        out += [f"{i + 1} 1 {x:.6f} {y:.6f} {z:.6f} {a} {b} {c}" for i, ((x, y, z), (a, b, c)) in enumerate(zip(pos, img))]
    return "\n".join(out) + "\n"


def _write(path: Path, text: str, crlf: bool = False):
    path.write_text(text.replace("\n", "\r\n") if crlf else text, encoding="utf-8", newline="")


@pytest.mark.parametrize("crlf", [False, True])
def test_run_info_describes_the_dumped_run_after_unfix(tmp_path, crlf):
    """An equilibration under fix nvt that is unfixed before the dumped fix nve run was reported as
    NVT, and Ask AI then told the user their NVE run was NVT."""
    _write(tmp_path / "log.lammps", LOG, crlf)
    p = read_lammps_input(tmp_path / "log.lammps")
    assert [style for style, _ in p["fixes"]] == ["nve"] and p["runs"] == [2000, 20]
    pos = np.full((4, 3), 1.0)
    _write(tmp_path / "dump.run", _dump([(s, pos, np.zeros((4, 3), int)) for s in (0, 10, 20)]), crlf)
    info = run_info(import_file(tmp_path / "dump.run"))
    assert info.ensemble == "NVE" and info.temperature is None
    # the dump defined before the nvt run: that run is the trajectory's
    _write(tmp_path / "log.lammps", LOG.replace("dump d all custom 10 dump.run id type x y z ix iy iz\n", "")
           .replace("thermo 1000\n", "thermo 1000\ndump d all custom 10 dump.run id type x y z\n")
           .replace("run 20\n", "undump d\nrun 20\n"), crlf)
    assert read_lammps_input(tmp_path / "log.lammps")["fixes"][0][0] == "nvt"


@pytest.mark.parametrize("crlf", [False, True])
def test_log_after_reset_timestep_gives_frames_the_later_run_only(tmp_path, crlf):
    """Step 0 of the production run used to keep E_pair of step 0 of the equilibration (the
    perfect lattice), and steps 1000/2000 of the equilibration stayed in the table."""
    _write(tmp_path / "log.lammps", LOG, crlf)
    t = read_lammps_log(tmp_path / "log.lammps")
    assert list(t["Step"]) == [0, 10, 20]
    assert np.isnan(t["E_pair"]).all() and t["Temp"][0] == pytest.approx(87.63409)
    pos = np.full((4, 3), 1.0)
    _write(tmp_path / "dump.run", _dump([(s, pos, np.zeros((4, 3), int)) for s in (0, 10, 20)]), crlf)
    a = import_file(tmp_path / "dump.run").compute(0).attributes
    assert a["PotEng"] == pytest.approx(-50.086663) and "E_pair" not in a
    # a run continued without a reset still joins its repeated step (the last of one run, first of the next)
    cont = LOG.replace("reset_timestep 0\n", "").replace("         0   0              87.63409", "      2000   0              87.63409") \
        .replace("        10   0.1 ", "      2010   0.1 ").replace("        20   0.2 ", "      2020   0.2 ")
    _write(tmp_path / "log.lammps", cont, crlf)
    t = read_lammps_log(tmp_path / "log.lammps")
    assert list(t["Step"]) == [0, 1000, 2000, 2010, 2020] and t["E_pair"][2] == pytest.approx(-51.2)


def test_unwrapped_true_on_wrapped_positions_is_unwrapped_with_a_warning(tmp_path):
    """``unwrapped=True`` on a dump of wrapped x y z (with ix iy iz) took every boundary crossing
    as a jump of a box length: D of an LJ liquid came out 1.6 times too large."""
    rng = np.random.default_rng(3)
    steps = np.cumsum(rng.normal(0, 0.6, (60, 20, 3)), axis=0)
    true = 5.0 + steps
    img = np.floor(true / 10.0).astype(int)
    _write(tmp_path / "dump.walk", _dump([(10 * k, true[k] - 10.0 * img[k], img[k]) for k in range(60)]))
    plain = import_file(tmp_path / "dump.walk")
    plain.add(MeanSquaredDisplacement(time_per_frame=1.0))
    ref = plain.compute().attributes["MeanSquaredDisplacement.diffusion_coefficient"]
    for step in (MeanSquaredDisplacement(time_per_frame=1.0, unwrapped=True), NonGaussianParameter(unwrapped=True)):
        pipe = import_file(tmp_path / "dump.walk")
        pipe.add(step)
        with pytest.warns(UserWarning, match="positions are wrapped"):
            d = pipe.compute()
    pipe = import_file(tmp_path / "dump.walk")
    pipe.add(MeanSquaredDisplacement(time_per_frame=1.0, unwrapped=True))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = pipe.compute()
    assert d.attributes["MeanSquaredDisplacement.diffusion_coefficient"] == pytest.approx(ref)
    # truly unwrapped positions (xu yu zu) stay as they are, without a warning
    _write(tmp_path / "dump.xu", _dump([(10 * k, true[k], np.zeros((20, 3), int)) for k in range(60)]))
    pipe = import_file(tmp_path / "dump.xu")
    pipe.add(MeanSquaredDisplacement(time_per_frame=1.0, unwrapped=True))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert pipe.compute().attributes["MeanSquaredDisplacement.diffusion_coefficient"] == pytest.approx(ref)


@pytest.mark.parametrize("current", [False, True])
def test_wigner_seitz_counts_carry_the_frame_time(tmp_path, current):
    """In the default output (the reference sites) every frame had the reference frame's Time and
    Timestep, so Frenkel pairs against time of a cascade all fell on t = 0."""
    from ase.build import bulk

    sites = bulk("Cu", "fcc", a=3.615, cubic=True).repeat(2).positions
    moved = sites.copy()
    moved[0] = sites[1] + [0.3, 0.2, 0.1]            # into a neighbor's site: one Frenkel pair
    frames = [(0, sites, np.zeros((32, 3), int)), (100, sites, np.zeros((32, 3), int)), (250, moved, np.zeros((32, 3), int))]
    _write(tmp_path / "dump.cascade", _dump(frames, box=7.23, time=[0.0, 0.1, 0.27]))
    pipe = import_file(tmp_path / "dump.cascade")
    pipe.add(WignerSeitzAnalysis(output_current_config=current))
    a = pipe.compute(2).attributes
    assert (a["Time"], a["Timestep"], a["SourceFrame"]) == (pytest.approx(0.27), 250, 2)
    assert a["WignerSeitz.vacancy_count"] == 1 and a["WignerSeitz.interstitial_count"] == 1
    assert pipe.compute(1).attributes["WignerSeitz.vacancy_count"] == 0


def test_powder_peak_of_a_hot_supercell_is_named_by_the_reflections_that_carry_it():
    """A 6x6x6 Cu cell at 300 K named its (111) peak (10 2 2), a nearly absent reflection at the
    same 2-theta, and counted 30 reflections where 8 carry it."""
    from ase.build import bulk

    from ewald import DataCollection
    from ewald import diffraction as dif

    atoms = bulk("Cu", "fcc", a=3.615, cubic=True).repeat(6)
    atoms.positions += np.random.default_rng(1).normal(0, 0.08, atoms.positions.shape)
    d = DataCollection.from_ase(atoms)
    p = dif.powder_peaks(d.positions, d.types, d.cell, "CuKa")
    top = np.argsort(-p["Intensity"])[:3]
    hkl = [tuple(sorted(np.abs([p["h"][i], p["k"][i], p["l"][i]]))) for i in top]
    assert hkl == [(6, 6, 6), (0, 0, 12), (0, 12, 12)]
    assert list(p["Multiplicity"][top]) == [8, 6, 12]
    assert p["2theta"][top[0]] == pytest.approx(43.35, abs=0.01)
