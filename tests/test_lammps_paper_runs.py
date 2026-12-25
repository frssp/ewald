"""What analyses from papers met on real LAMMPS runs, and the two steps they lacked (vibrational DOS,
Lindemann index; D131) (2026-12-13, LJ argon, Cu EAM heating, a 1 keV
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


def _dump_plain(frames, box=10.0, columns="x y z", time=None) -> str:
    """LAMMPS dump text without image flags: ``frames`` are (step, positions) of the same atoms."""
    out = []
    for k, (step, pos) in enumerate(frames):
        if time is not None:
            out += ["ITEM: TIME", f"{time[k]!r}"]
        out += ["ITEM: TIMESTEP", str(step), "ITEM: NUMBER OF ATOMS", str(len(pos)),
                "ITEM: BOX BOUNDS pp pp pp", *[f"0 {box}"] * 3, f"ITEM: ATOMS id type {columns}"]
        out += [f"{i + 1} 1 {x:.6f} {y:.6f} {z:.6f}" for i, (x, y, z) in enumerate(pos)]
    return "\n".join(out) + "\n"


def test_unwrapped_true_on_wrapped_positions_is_unwrapped_with_a_warning(tmp_path):
    """``unwrapped=True`` on a dump of wrapped x y z (no ix iy iz) took every boundary crossing
    as a jump of a box length: D of an LJ liquid came out 1.6 times too large."""
    rng = np.random.default_rng(3)
    steps = np.cumsum(rng.normal(0, 0.6, (60, 20, 3)), axis=0)
    true = 5.0 + steps
    img = np.floor(true / 10.0).astype(int)
    _write(tmp_path / "dump.walk", _dump_plain([(10 * k, true[k] - 10.0 * img[k]) for k in range(60)]))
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
    # truly unwrapped positions stay as they are, without a warning
    _write(tmp_path / "dump.xu", _dump_plain([(10 * k, true[k]) for k in range(60)]))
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
    assert a["WignerSeitzAnalysis.vacancy_count"] == 1 and a["WignerSeitzAnalysis.interstitial_count"] == 1
    assert pipe.compute(1).attributes["WignerSeitzAnalysis.vacancy_count"] == 0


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


def test_vibrational_dos_finds_the_frequency_of_the_velocities(tmp_path):
    """Atoms vibrating at 5 THz give a VDOS peak at 5 THz (166.8 cm^-1) of unit area."""
    from ewald.kernels import vibrational_dos

    t = np.arange(400) * 0.01                                   # ps
    f, g = vibrational_dos(t, np.cos(2 * np.pi * 5.0 * t), window=200)
    assert f[np.argmax(g)] == pytest.approx(5.0, abs=0.15)
    assert np.sum(0.5 * (g[1:] + g[:-1]) * np.diff(f)) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    phase = rng.uniform(0, 2 * np.pi, (6, 1))
    lines = []
    for k, tk in enumerate(t):
        v = np.cos(2 * np.pi * 5.0 * tk + phase) * np.array([[1.0, 0.5, -0.3]])
        lines += ["ITEM: TIMESTEP", str(10 * k), "ITEM: NUMBER OF ATOMS", "6", "ITEM: BOX BOUNDS pp pp pp",
                  *["0 10"] * 3, "ITEM: ATOMS id type x y z vx vy vz"]
        lines += [f"{i + 1} 1 {i + 1}.0 5.0 5.0 {a:.6f} {b:.6f} {c:.6f}" for i, (a, b, c) in enumerate(v)]
    _write(tmp_path / "dump.vel", "\n".join(lines) + "\n", crlf=True)
    pipe = import_file(tmp_path / "dump.vel")
    from ewald.modifiers import VelocityAutocorrelation

    pipe.add(VelocityAutocorrelation(time_per_frame=0.01, vdos_window=2.0))
    d = pipe.compute()
    vdos = d.tables["vdos"]
    assert d.attributes["VelocityAutocorrelation.vdos_peak"] == pytest.approx(5.0, abs=0.15)
    assert np.asarray(vdos["Wavenumber"])[1] == pytest.approx(np.asarray(vdos["Frequency"])[1] * 33.35641)
    assert d.units[("vdos", "Frequency")] == "THz"
    assert "VDOS from the VACF up to 1.99 ps" in d.attributes["VelocityAutocorrelation.choices"]


def _brute_lindemann(true, box, cutoff, window):
    """Berry's pair index from unwrapped positions by the definition, pairs from the block start."""
    out = []
    for s in range(0, len(true), window):
        x = true[s:s + window]
        d0 = x[0][None] - x[0][:, None]
        img = -np.round(d0 / box) * box
        r = np.linalg.norm(x[:, None, :, :] - x[:, :, None, :] + img[None], axis=-1)   # (T, N, N), j - i
        n = len(x[0])
        near = (r[0] < cutoff) & ~np.eye(n, dtype=bool)
        with np.errstate(invalid="ignore", divide="ignore"):    # the diagonal i == i
            delta = np.sqrt(np.maximum((r ** 2).mean(0) - r.mean(0) ** 2, 0)) / r.mean(0)
        out.append([delta[i][near[i]].mean() for i in range(n)])
    return np.asarray(out)


def test_lindemann_index_matches_the_definition_and_tells_solid_from_liquid(tmp_path):
    rng = np.random.default_rng(5)
    lattice = np.stack(np.meshgrid(*[np.arange(4) * 2.5] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.3
    solid = lattice + rng.normal(0, 0.08, (40, 64, 3))
    walk = lattice + np.cumsum(rng.normal(0, 0.35, (40, 64, 3)), axis=0)
    true = np.concatenate([solid, walk])                        # 40 solid frames, then 40 "molten" ones
    img = np.floor(true / 10.0).astype(int)
    _write(tmp_path / "dump.melt", _dump([(100 * k, true[k] - 10.0 * img[k], img[k]) for k in range(80)]))
    _write(tmp_path / "log.lammps", "units metal\ntimestep 0.002\nrun 7900\n   Step Temp\n"
           + "".join(f"{100 * k} {300 + 10 * k}\n" for k in range(80)) + "Loop time of 1\n")
    pipe = import_file(tmp_path / "dump.melt")
    from ewald.modifiers import LindemannIndex

    pipe.add(LindemannIndex(window=40, cutoff=3.0, time_per_frame=0.2))
    d = pipe.compute(50)
    table = d.tables["lindemann"]
    ref = _brute_lindemann(true, 10.0, 3.0, 40)
    np.testing.assert_allclose(table["Lindemann Index"], ref.mean(1), rtol=1e-6)   # dump has 6 decimals
    np.testing.assert_allclose(d.particles["Lindemann Index"], ref[1], rtol=1e-6)
    assert table["Lindemann Index"][0] < 0.1 < table["Lindemann Index"][1]
    assert list(table["Time"]) == pytest.approx([3.9, 11.9])
    assert list(table["Temp"]) == pytest.approx([300 + 10 * 19.5, 300 + 10 * 59.5])
    assert d.attributes["LindemannIndex.value"] == pytest.approx(ref[1].mean(), rel=1e-6)
    auto = import_file(tmp_path / "dump.melt")
    auto.add(LindemannIndex(window=40))
    picked = auto.compute(0).attributes
    assert picked["LindemannIndex.cutoff"] == pytest.approx(3.0, abs=0.3)   # 1.2 x 2.5 A
    assert "median nearest-neighbor distance" in picked["LindemannIndex.choices"]
    assert "blocks of 40 frames" in picked["LindemannIndex.choices"]
    assert "no time_per_frame" in picked["LindemannIndex.choices"]
    given = d.attributes["LindemannIndex.choices"]
    assert "cutoff 3 Å (given)" in given and "time per frame 0.2 ps" in given


def _sparse_walk(n_frames=40, atoms=30, box=10.0, sigma=2.5, seed=5):
    """A random walk stored so sparsely that atoms often move more than half the box between
    frames: the true positions and the wrapped ones with their image counts."""
    rng = np.random.default_rng(seed)
    true = 5.0 + np.cumsum(rng.normal(0, sigma, (n_frames, atoms, 3)), axis=0)
    img = np.floor(true / box).astype(int)
    return true, true - box * img, img


@pytest.mark.parametrize("crlf", [False, True])
def test_image_flags_unwrap_a_sparse_dump_exactly(tmp_path, crlf):
    """MSD and friends unwrapped by minimum image between stored frames and left the dump's ix iy
    iz unused: in a dump written every few thousand steps an atom that moved more than half the
    box between two frames was put back at the wrong image, and D came out too small."""
    from ewald.kernels import msd_fft
    from ewald.modifiers import AffineTransformation, UnwrapTrajectories, WrapAtoms

    true, wrapped, img = _sparse_walk()
    exact = msd_fft(true)
    _write(tmp_path / "dump.sparse", _dump([(1000 * k, wrapped[k], img[k]) for k in range(len(true))]), crlf)
    _write(tmp_path / "dump.noflags", _dump_plain([(1000 * k, wrapped[k]) for k in range(len(true))]), crlf)

    def msd(path, *above, **kw):
        pipe = import_file(tmp_path / path)
        for step in above:
            pipe.add(step)
        pipe.add(MeanSquaredDisplacement(**kw))
        with warnings.catch_warnings():
            warnings.simplefilter("error")   # no "positions are wrapped" warning: the flags settle it
            return np.asarray(pipe.compute().tables["msd"]["MSD"])

    # the flags are read with the positions in one pass over the file (read_positions), aligned by id
    block = import_file(tmp_path / "dump.sparse").source.read_positions([0, 3, 7])
    assert np.array_equal(block["Periodic Image"], img[[0, 3, 7]])
    assert np.allclose(msd("dump.sparse"), exact, atol=1e-4)
    assert np.allclose(msd("dump.sparse", unwrapped=True), exact, atol=1e-4)
    assert np.allclose(msd("dump.sparse", UnwrapTrajectories()), exact, atol=1e-4)
    # frame by frame (a step above that moves atoms) and after WrapAtoms (counts follow the move)
    assert np.allclose(msd("dump.sparse", AffineTransformation(np.eye(3))), exact, atol=1e-4)
    assert np.allclose(msd("dump.sparse", WrapAtoms()), exact, atol=1e-4)
    # without flags minimum image is all there is, and it misses the long jumps: it says so
    with pytest.warns(RuntimeWarning, match="minimum image"):
        pipe = import_file(tmp_path / "dump.noflags")
        pipe.add(MeanSquaredDisplacement())
        assert not np.allclose(pipe.compute().tables["msd"]["MSD"], exact, rtol=0.05)


def test_image_flags_survive_an_mpi_order(tmp_path):
    """The batch reader sorts each frame's atoms by id: the image counts must move with them."""
    true, wrapped, img = _sparse_walk(n_frames=6, atoms=8)
    rng = np.random.default_rng(1)
    out = []
    for k in range(len(true)):
        order = rng.permutation(8)
        out += ["ITEM: TIMESTEP", str(100 * k), "ITEM: NUMBER OF ATOMS", "8", "ITEM: BOX BOUNDS pp pp pp",
                *["0 10.0"] * 3, "ITEM: ATOMS id type x y z ix iy iz"]
        out += [f"{i + 1} 1 {wrapped[k, i, 0]:.6f} {wrapped[k, i, 1]:.6f} {wrapped[k, i, 2]:.6f} "
                f"{img[k, i, 0]} {img[k, i, 1]} {img[k, i, 2]}" for i in order]
    _write(tmp_path / "dump.mpi", "\n".join(out) + "\n")
    block = import_file(tmp_path / "dump.mpi").source.read_positions(list(range(6)))
    assert np.array_equal(block["Periodic Image"], img)
    assert np.allclose(block["Position"], wrapped, atol=1e-5)


def test_unwrapped_coordinates_are_taken_as_they_are(tmp_path):
    """xu yu zu of a sparse dump are unwrapped already: minimum image between frames folded their
    long jumps back (also with ix iy iz next to them, which must not shift them a second time)."""
    from ewald.kernels import msd_fft
    from ewald.modifiers import UnwrapTrajectories

    true, _, img = _sparse_walk()
    out = []
    for k in range(len(true)):
        out += ["ITEM: TIMESTEP", str(1000 * k), "ITEM: NUMBER OF ATOMS", str(true.shape[1]),
                "ITEM: BOX BOUNDS pp pp pp", *["0 10.0"] * 3, "ITEM: ATOMS id type xu yu zu ix iy iz"]
        out += [f"{i + 1} 1 {x:.6f} {y:.6f} {z:.6f} {a} {b} {c}" for i, ((x, y, z), (a, b, c))
                in enumerate(zip(true[k], img[k]))]
    _write(tmp_path / "dump.xu", "\n".join(out) + "\n")
    pipe = import_file(tmp_path / "dump.xu")
    assert not pipe.compute(3).particles["Periodic Image"].any()
    for above in ((), (UnwrapTrajectories(),)):
        pipe = import_file(tmp_path / "dump.xu")
        for step in above:
            pipe.add(step)
        pipe.add(MeanSquaredDisplacement())
        assert np.allclose(pipe.compute().tables["msd"]["MSD"], msd_fft(true), atol=1e-4)
    assert np.allclose(import_file(tmp_path / "dump.xu").compute(5).positions, true[5], atol=1e-5)


VARIABLE_LOG = """LAMMPS (22 Jul 2025 - Update 4)
units metal
timestep 0.001
fix nve all nve
fix dt all dt/reset 1 NULL 0.001 0.05 units box
dump d all custom 100 dump.cascade id type x y z
dump_modify d time yes
thermo_style custom step time dt temp
thermo 100
run 400
   Step          Time            Dt            Temp
         0   0               0.001          300
       100   0.02            0.0002         900
       200   0.05            0.0003         700
       300   0.13            0.0008         500
       400   0.23            0.001          400
Loop time of 0.1 on 1 procs for 400 steps with 6 atoms
"""


@pytest.mark.parametrize("crlf", [False, True])
def test_variable_timestep_gives_each_frame_its_time(tmp_path, crlf):
    """With fix dt/reset and a dump every 100 steps, run_info took the time per frame from the
    first two frames' ITEM: TIME and applied it to every frame (a cascade's first frames are the
    slowest); now the frames' own times are given and lag analyses count frames."""
    from ewald import msd
    from ewald.runinfo import check_run

    pos = np.random.default_rng(2).uniform(0, 10, (5, 6, 3))
    times = [0.0, 0.02, 0.05, 0.13, 0.23]          # ps: the step grows as the cascade cools
    _write(tmp_path / "log.lammps", VARIABLE_LOG, crlf)
    _write(tmp_path / "dump.cascade", _dump_plain([(100 * k, pos[k]) for k in range(5)], time=times), crlf)
    pipe = import_file(tmp_path / "dump.cascade")
    info = run_info(pipe)
    assert info.time_per_frame is None and info.frame_times == pytest.approx(times)
    assert any("dt/reset" in n for n in info.notes)
    assert any(f.title == "Frames not evenly spaced in time" and f.level == "warning" for f in check_run(pipe).findings)
    assert "unevenly spaced" in " ".join(msd(pipe).choices)
    # dump_modify every/time: frames written by time, the step counts between them differ
    _write(tmp_path / "dump.cascade", _dump_plain([(s, pos[k]) for k, s in enumerate((0, 100, 170, 230, 280))],
                                                  time=[0.0, 0.1, 0.2001, 0.2999, 0.4]), crlf)
    info = run_info(import_file(tmp_path / "dump.cascade"))
    assert info.frame_times is None and info.time_per_frame == pytest.approx(0.1)
    # no ITEM: TIME: the log's Time column at the frames' steps gives the times
    _write(tmp_path / "dump.cascade", _dump_plain([(100 * k, pos[k]) for k in range(5)]), crlf)
    info = run_info(import_file(tmp_path / "dump.cascade"))
    assert info.time_per_frame is None and info.frame_times == pytest.approx(times)
    # nor a Time column: steps times the timestep command would be wrong, so there is no time
    _write(tmp_path / "log.lammps", VARIABLE_LOG.replace("step time dt temp", "step dt temp")
           .replace("Time            Dt", "Dt").replace("   0               0.001", "   0.001")
           .replace("   0.02            0.0002", "   0.0002").replace("   0.05            0.0003", "   0.0003")
           .replace("   0.13            0.0008", "   0.0008").replace("   0.23            0.001 ", "   0.001 "), crlf)
    info = run_info(import_file(tmp_path / "dump.cascade"))
    assert info.time_per_frame is None and any("no ITEM: TIME" in n for n in info.notes)


def test_uneven_frame_times_give_msd_lags_in_time(tmp_path):
    """Frames unevenly spaced in time (fix dt/reset, dump every N steps) with ``frame_times``: the
    MSD averages the pairs of frames by their time difference, in bins of the mean spacing."""
    from ewald import msd

    times = np.array([0.0, 0.02, 0.05, 0.13, 0.23, 0.30, 0.41, 0.50])
    v = np.array([1.0, 0.5, 0.0])
    true = 2.0 + times[:, None, None] * v[None, None, :] + np.zeros((len(times), 3, 3))
    _write(tmp_path / "log.lammps", VARIABLE_LOG.replace("run 400", "run 700"))
    _write(tmp_path / "dump.cascade", _dump_plain([(100 * k, true[k]) for k in range(len(times))],
                                                  time=[float(t) for t in times]))
    pipe = import_file(tmp_path / "dump.cascade")
    pipe.add(MeanSquaredDisplacement(frame_times=list(times), by_type=False))
    table = pipe.compute().tables["msd"]
    t = np.asarray(table["Time"])
    apart = np.array([b - a for i, a in enumerate(times) for b in times[i + 1:]])
    bins = np.rint(apart / (0.5 / 7))            # the mean spacing
    lags = [b for b in np.unique(bins) if b > 0]
    assert t[0] == 0 and np.allclose(t[1:], [apart[bins == b].mean() for b in lags])
    assert np.allclose(table["MSD"][1:], [(v @ v) * (apart[bins == b] ** 2).mean() for b in lags], rtol=1e-6)
    # the verb passes run_info's frame times and says so in the step's choices
    pipe = import_file(tmp_path / "dump.cascade")
    out = msd(pipe)
    assert pipe.modifiers[-1].frame_times == pytest.approx(list(times))
    assert any("binned by their time difference" in c for c in out.choices)
    assert out.units.get("Time") == "ps"


def test_resample_even_interpolates_linearly():
    from ewald.kernels import resample_even

    t = np.array([0.0, 1.0, 3.0])
    v = np.array([[0.0], [1.0], [5.0]])
    grid, out = resample_even(t, v, 1.0)
    assert grid.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert out[:, 0].tolist() == [0.0, 1.0, 3.0, 5.0]
    with pytest.raises(ValueError, match="increase"):
        resample_even(np.array([0.0, 1.0, 1.0]), np.zeros((3, 1)), 0.5)


def test_sparse_dump_unwrapped_by_minimum_image_warns(tmp_path):
    """A dump without ix iy iz stored so rarely that atoms move about half the box between
    frames is unwrapped by minimum image, which folds those steps back: now with a warning."""
    from ewald.modifiers import UnwrapTrajectories

    rng = np.random.default_rng(5)
    true = 5.0 + np.cumsum(rng.normal(0, 4.0, (12, 10, 3)), axis=0)
    _write(tmp_path / "dump.sparse", _dump_plain([(1000 * k, true[k] % 10.0) for k in range(12)]))
    pipe = import_file(tmp_path / "dump.sparse")
    pipe.add(MeanSquaredDisplacement())
    with pytest.warns(RuntimeWarning, match="minimum image"):
        pipe.compute()
    pipe = import_file(tmp_path / "dump.sparse")
    pipe.add(UnwrapTrajectories())
    with pytest.warns(RuntimeWarning, match="half the box"):
        pipe.compute(5)
    # closely stored frames: no warning
    close = 5.0 + np.cumsum(rng.normal(0, 0.2, (12, 10, 3)), axis=0)
    _write(tmp_path / "dump.close", _dump_plain([(10 * k, close[k] % 10.0) for k in range(12)]))
    pipe = import_file(tmp_path / "dump.close")
    pipe.add(MeanSquaredDisplacement())
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        pipe.compute()


def test_ionic_conductivity_in_lj_units_is_not_given_in_s_per_cm(tmp_path):
    """S/cm needs Å, ps, e and K: a reduced-units (lj) run gave a number that meant nothing."""
    from ewald.modifiers import IonicConductivity

    rng = np.random.default_rng(4)
    true = 5.0 + np.cumsum(rng.normal(0, 0.1, (20, 4, 3)), axis=0)
    text = _dump_plain([(10 * k, true[k]) for k in range(20)])
    lj = text.replace("ITEM: TIMESTEP", "ITEM: UNITS\nlj\nITEM: TIMESTEP")
    for name, body, ok in (("dump.metal", text, True), ("dump.lj", lj, False)):
        _write(tmp_path / name, body)
        pipe = import_file(tmp_path / name)
        # equal charges without their drift add up to no charge displacement but round-off
        pipe.add(IonicConductivity(charges={"1": 1.0}, time_per_frame=0.1, temperature=1.0, subtract_drift=False))
        if ok:
            d = pipe.compute()
        else:
            with pytest.warns(RuntimeWarning, match="lj units"):
                d = pipe.compute()
        sigma = d.attributes["IonicConductivity.conductivity"]
        assert np.isfinite(sigma) == ok
        assert np.isfinite(d.attributes["IonicConductivity.haven_ratio"])
        assert ("S/cm" in d.attributes["IonicConductivity.choices"]) != ok
