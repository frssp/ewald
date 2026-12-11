"""Unit labels left after D105 (docs/todo.md): a dump's own ITEM: UNITS / ITEM: TIME, lj time in
τ, VACF from velocities in another time unit (vaspout.h5 Å/fs), energies in the log's unit
style, and units carried by the kernel bridge, TimeAveraging and @all_frames tables."""
import numpy as np
import pytest

from ewald import DataCollection, Pipeline, all_frames, load, msd, run_info, vacf
from ewald.io import StaticSource
from ewald.units import PROPERTY, property_unit, table_units, time_unit
from tests.test_runs import write_lammps_run


def _dump(path, frames=6, units=None, dt=None, every=10, velocity=False):
    out = []
    for k in range(frames):
        if units:
            out += ["ITEM: UNITS", units] if k == 0 else []
        if dt is not None:
            out += ["ITEM: TIME", f"{k * dt:g}"]
        cols = "id type x y z" + (" vx vy vz" if velocity else "")
        out += ["ITEM: TIMESTEP", str(k * every), "ITEM: NUMBER OF ATOMS", "2", "ITEM: BOX BOUNDS pp pp pp",
                "0 10", "0 10", "0 10", f"ITEM: ATOMS {cols}"]
        out += [f"{i + 1} 1 {1 + i * 3 + 0.1 * k} 1 1" + (" 0.1 0 0" if velocity else "") for i in range(2)]
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def test_run_info_reads_the_dumps_units_and_time(tmp_path):
    info = run_info(load(_dump(tmp_path / "dump.lammpstrj", units="real", dt=20.0)))
    assert info.units == "real" and info.kind == "md"
    assert info.time_per_frame == pytest.approx(0.02)          # 20 fs between frames
    assert any("ITEM: TIME" in n for n in info.notes) and any("ITEM: UNITS" in n for n in info.notes)


def test_lj_dump_time_is_tau(tmp_path):
    pipe = load(_dump(tmp_path / "dump.lammpstrj", units="lj", dt=0.05))
    info = run_info(pipe)
    assert info.time_per_frame is None and info.parameters["time_per_frame_tau"] == pytest.approx(0.05)
    table = msd(pipe)
    assert table["Time"][1] == pytest.approx(0.05)
    data = pipe.compute(0)
    assert table_units(data, "msd")["Time"] == "τ" and table_units(data, "msd")["MSD"] == "σ$^2$"
    assert data.units["MeanSquaredDisplacement.diffusion_coefficient"] == "σ$^2$/τ"


def test_lj_run_from_the_log_labels_tau(tmp_path):
    pipe = load(write_lammps_run(tmp_path / "lj", units="lj"))
    assert pipe.compute(0).attributes["Units"] == "lj"     # the log's units command reaches the frames
    table = msd(pipe)
    assert table["Time"][1] == pytest.approx(0.2) and table.units["Time"] == "τ"


def test_time_unit_by_style():
    assert time_unit(0.0) == "frames" and time_unit(0.1) == "ps" and time_unit(0.1, "lj") == "τ"


def test_log_units_label_the_steps_energies(tmp_path):
    pipe = load(write_lammps_run(tmp_path / "real", units="real"))
    data = pipe.compute(0)
    assert data.attributes["Units"] == "real"
    units = table_units(data, "Steps")
    assert units["TotEng"] == units["PotEng"] == "kcal/mol"
    metal = load(write_lammps_run(tmp_path / "metal")).compute(0)
    assert table_units(metal, "Steps")["TotEng"] == "eV"


def test_energy_drift_in_the_logs_units(tmp_path):
    from ewald import check_run

    fix = "fix 1 all nve"
    metal = [f for f in check_run(load(write_lammps_run(tmp_path / "m", fix=fix))).findings
             if f.title.startswith("Energy drift")]
    real = [f for f in check_run(load(write_lammps_run(tmp_path / "r", units="real", fix=fix))).findings
            if f.title.startswith("Energy drift")]
    assert metal and "meV/atom/ps" in metal[0].detail and "kcal/mol" not in metal[0].detail
    assert real and "kcal/mol/atom/ps" in real[0].detail
    lj = [f for f in check_run(load(write_lammps_run(tmp_path / "l", units="lj", fix=fix))).findings
          if f.title.startswith("Energy drift")]
    assert not lj     # no eV for ε: no limit to hold it against


def _velocity_frames(unit, n=40):
    rng = np.random.default_rng(0)
    frames = []
    v = rng.normal(size=(n, 8, 3))
    for k in range(n):
        d = DataCollection(np.zeros((8, 3)) + k * 0.01, ["Li"] * 8)
        d.particles["Velocity"] = v[k]
        d.particles["Particle Identifier"] = np.arange(1, 9)
        if unit:
            d.units[(PROPERTY, "Velocity")] = unit
        frames.append(d)
    return frames


def test_vacf_from_velocities_in_fs_keeps_them_and_labels_d():
    from ewald.modifiers import VelocityAutocorrelation

    ps = Pipeline(StaticSource(_velocity_frames(None)))
    ps.add(VelocityAutocorrelation(time_per_frame=0.002))
    fs = Pipeline(StaticSource(_velocity_frames("Å/fs")))
    fs.add(VelocityAutocorrelation(time_per_frame=0.002))
    a, b = ps.compute(0), fs.compute(0)
    key = "VelocityAutocorrelation.diffusion_coefficient"
    np.testing.assert_allclose(a.tables["vacf"]["VACF"], b.tables["vacf"]["VACF"])   # velocities as read
    assert b.attributes[key] == pytest.approx(a.attributes[key] * 1000.0)            # ∫ dt in fs, not ps
    assert b.units[key] == "Å$^2$/fs" and b.units[("vacf", "D(t)")] == "Å$^2$/fs"
    assert b.units[("vacf", "VACF")] == "(Å/fs)$^2$" and b.units[("vacf", "Time")] == "ps"
    assert key not in a.units                    # unknown velocity unit: D is not labeled


def test_velocity_units_from_readers_and_styles(tmp_path):
    d = DataCollection(np.zeros((1, 3)), ["H"])
    assert property_unit(d, "Velocity") is None
    d.attributes["Units"] = "real"
    assert property_unit(d, "Velocity") == "Å/fs"
    pipe = load(_dump(tmp_path / "dump.lammpstrj", units="metal", velocity=True))
    assert property_unit(pipe.compute(0), "Velocity") == "Å/ps"


def test_vacf_verb_uses_the_runs_time_for_real_units(tmp_path):
    pipe = load(_dump(tmp_path / "dump.lammpstrj", units="real", dt=2.0, velocity=True))
    table = vacf(pipe)
    assert table["Time"][1] == pytest.approx(0.002)
    assert table.units["D(t)"] == "Å$^2$/fs"


def test_time_averaging_keeps_units_and_labels():
    from ewald.modifiers import PythonModifier, TimeAveraging
    from ewald.verbs import Table

    def step(frame, data):
        data.tables["t"] = Table("t", {"Type": np.arange(2), "Count": np.array([frame, 1])}, labels=["A", "B"])
        data.units[("t", "Count")] = "atoms"
        data.attributes["E"] = float(frame)
        data.units["E"] = "kcal/mol"

    pipe = Pipeline(StaticSource([DataCollection(np.zeros((1, 3)), ["H"]) for _ in range(3)]))
    pipe.add(PythonModifier(step))
    pipe.add(TimeAveraging(["table:t", "attribute:E"]))
    data = pipe.compute(0)
    assert data.tables["t[average]"].labels == ["A", "B"]
    assert data.units[("t[average]", "Count")] == "atoms" and data.units["E (Average)"] == "kcal/mol"


def test_all_frames_tables_keep_units_and_labels_when_replayed():
    from ewald.verbs import Table

    @all_frames
    def series(frames, data):
        data.tables["s"] = Table("s", {"Frame": np.arange(len(frames)), "y": np.ones(len(frames))}, labels=["a", "b", "c"])
        data.units[("s", "y")] = "eV"

    pipe = Pipeline(StaticSource([DataCollection(np.zeros((1, 3)), ["H"]) for _ in range(3)]))
    pipe.add(series)
    first, again = pipe.compute(0), pipe.compute(1)       # frame 1 replays what frame 0 computed
    for data in (first, again):
        assert data.units[("s", "y")] == "eV" and data.tables["s"].labels == ["a", "b", "c"]


def test_kernel_frames_carry_units_and_table_labels(tmp_path):
    from ewald.kernel_bridge import load_frame, save_frame
    from ewald.verbs import Table

    d = DataCollection(np.zeros((1, 3)), ["H"])
    d.tables["structures"] = Table("structures", {"Type": np.arange(2), "Count": np.array([3, 4])},
                                   labels=["FCC", "OTHER"], units={"Count": "atoms"})
    d.units[("msd", "Time")] = "ps"
    d.units["MeanSquaredDisplacement.diffusion_coefficient"] = "Å$^2$/ps"
    d.units[(PROPERTY, "Velocity")] = "Å/fs"
    save_frame(d, tmp_path / "f.npz")
    back = load_frame(tmp_path / "f.npz")
    assert back.units == d.units
    t = back.tables["structures"]
    assert t.labels == ["FCC", "OTHER"] and t.units == {"Count": "atoms"} and t.counts == {"FCC": 3, "OTHER": 4}
