"""Trajectory modifiers: MSD/diffusion, VACF, time averaging, time series, trajectory lines."""
import numpy as np
import pytest

from ewald import DataCollection, Pipeline, StaticSource, import_file
from ewald.backend import CPU, Backend
from ewald.data import Cell
from ewald.kernels import (autocorrelation_fft, collect_trajectory, diffusion_fit, fit_lags, green_kubo, msd_fft,
                           particle_msd, path_statistics, trajectory_rdf, trajectory_vacf)
from ewald.modifiers import (CoordinationAnalysis, ExpressionSelection, GenerateTrajectoryLines, MeanSquaredDisplacement,
                             SelectType,
                             TimeAveraging, TimeSeries, VelocityAutocorrelation)


class _NumpyAsGPU:
    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def asnumpy(a):
        return np.asarray(a)


@pytest.fixture(params=["cpu", "fake"])
def backend(request):
    return CPU if request.param == "cpu" else Backend("fake-cuda", _NumpyAsGPU())


BOX = 10.0


class _CountingSource(StaticSource):
    reads = 0

    def compute(self, frame):
        self.reads += 1
        return super().compute(frame)


def _walk_pipeline(rng, T=40, n=60, sigma=0.3, shuffle=True, ids=True, velocities=False):
    """Random walk wrapped into a cubic box; every stored frame shuffles the particle order."""
    true = np.cumsum(rng.normal(scale=sigma, size=(T, n, 3)), axis=0) + rng.random((n, 3)) * BOX
    types = np.array(["A"] * (n // 2) + ["B"] * (n - n // 2))
    frames = []
    for k, x in enumerate(true):
        perm = rng.permutation(n) if shuffle else np.arange(n)
        d = DataCollection((x % BOX)[perm], types[perm], Cell(np.diag([BOX] * 3)))
        if ids:
            d.particles["Particle Identifier"] = perm + 1
        if velocities:
            v = true[min(k + 1, T - 1)] - true[k] if k < T - 1 else np.zeros((n, 3))
            d.particles["Velocity"] = v[perm]
        d.attributes["Timestep"] = 100 * k
        d.attributes["Energy"] = float(k)
        frames.append(d)
    return Pipeline(_CountingSource(frames)), true


def test_msd_modifier_matches_fft_and_einstein(rng, backend):
    pipe, true = _walk_pipeline(rng, T=60, n=400)
    pipe.modifiers.append(MeanSquaredDisplacement(time_per_frame=0.5))
    data = pipe.compute(3, device=backend)
    table = data.tables["msd"]
    np.testing.assert_allclose(table["MSD"], msd_fft(true), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(table["MSD B"], msd_fft(true[:, 200:]), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(table["Time"], np.arange(60) * 0.5)
    # random walk: MSD = 3 sigma^2 t / dt -> D = sigma^2 / (2 dt) = 0.09
    d = data.attributes["MeanSquaredDisplacement.diffusion_coefficient"]
    assert d == pytest.approx(0.09, rel=0.15)
    assert "MeanSquaredDisplacement.diffusion_coefficient.A" in data.attributes
    assert len(table["MSD fit"]) == 60


def test_particle_msd_is_each_atoms_time_averaged_msd(rng, backend):
    x = np.cumsum(rng.normal(size=(30, 9, 3)), axis=0)
    lags = slice(4, 20)
    got = particle_msd(x, lags, backend, chunk_bytes=2000)          # several chunks of particles
    direct = [np.mean([((x[m:, i] - x[:-m, i]) ** 2).sum(-1).mean() for m in range(4, 20)]) for i in range(9)]
    np.testing.assert_allclose(got, direct, rtol=1e-9)
    assert got.mean() == pytest.approx(msd_fft(x)[lags].mean())
    assert fit_lags(100, (0.2, 0.8)) == slice(20, 80)


def test_msd_writes_per_atom_msd_and_top_selection_traces_the_fastest(rng):
    """The atoms with the largest MSD, as steps: MSD writes 'MSD' per atom (matched by id although
    every frame shuffles the order), ExpressionSelection(top=, by=) ranks, trajectory lines trace."""
    pipe, true = _walk_pipeline(rng, T=40, n=60)
    fast = np.arange(60) % 7 == 3                                    # every 7th atom moves 3x farther
    true = true[0] + (true - true[0]) * np.where(fast, 3.0, 1.0)[None, :, None]
    for d, x in zip(pipe.source.frames, true):
        d.positions = (x % BOX)[np.asarray(d["Particle Identifier"]) - 1]
    pipe.modifiers.extend([MeanSquaredDisplacement(), ExpressionSelection("ParticleType == 'A'", top=3, by="MSD"),
                           GenerateTrajectoryLines()])
    data = pipe.compute(5)
    ids = np.asarray(data["Particle Identifier"])
    expected = particle_msd(true, fit_lags(40, (0.2, 0.8)))
    np.testing.assert_allclose(data["MSD"], expected[ids - 1], rtol=1e-9)
    a_fast = np.nonzero(fast[:30])[0] + 1                            # the fast atoms among type A (ids 1..30)
    top3 = (np.arange(1, 31))[np.argsort(-expected[:30])[:3]]
    assert set(top3) <= set(a_fast)
    traced = set(np.unique(data.tables["trajectory-lines"]["Particle Identifier"]).tolist())
    assert traced == set(top3.tolist())
    smallest = ExpressionSelection("True", top=-2, by="MSD")
    pipe.modifiers[1:] = [smallest]
    first = pipe.compute(0)
    picked = np.asarray(first["Particle Identifier"])[first.selection.astype(bool)]
    assert set(picked.tolist()) == set((np.argsort(expected)[:2] + 1).tolist())
    smallest.by = ""
    with pytest.raises(ValueError, match="needs by"):
        pipe.compute(0)


def test_msd_by_axis_shows_diffusion_confined_to_a_plane(rng):
    pipe, true = _walk_pipeline(rng, T=60, n=400, shuffle=False)
    flat = true.copy()
    flat[:, :, 2] = flat[0, :, 2]          # no motion along z: diffusion in the xy plane
    frames = []
    for d, x in zip(pipe.source.frames, flat):
        d = d.copy()
        d.positions = x % BOX
        frames.append(d)
    pipe = Pipeline(StaticSource(frames))
    pipe.modifiers.append(MeanSquaredDisplacement(time_per_frame=0.5, by_axis=True))
    data = pipe.compute(0)
    t, a = data.tables["msd"], data.attributes
    np.testing.assert_allclose(t["MSD x"] + t["MSD y"] + t["MSD z"], t["MSD"], rtol=1e-9, atol=1e-9)
    assert np.allclose(t["MSD z"], 0, atol=1e-9) and "MSD A z" in t
    name = "MeanSquaredDisplacement.diffusion_coefficient"
    # 1D coefficients (slope/2): each in-plane axis has D = sigma^2 / (2 dt) = 0.09, z none
    assert a[name + ".x"] == pytest.approx(0.09, rel=0.15) and a[name + ".z"] == pytest.approx(0, abs=1e-9)
    assert a[name + ".B.y"] == pytest.approx(0.09, rel=0.2)


def test_trajectory_result_is_cached_until_inputs_change(rng):
    pipe, _ = _walk_pipeline(rng, T=12, n=10)
    msd = MeanSquaredDisplacement()
    pipe.modifiers.append(msd)
    pipe.compute(0)
    reads = pipe.source.reads
    for k in range(12):
        pipe.compute(k)
    assert pipe.source.reads - reads <= 12  # one source read per compute, no re-sweep of the trajectory
    first = pipe.compute(0).tables["msd"]["MSD"]
    msd.step = 2
    assert len(pipe.compute(0).tables["msd"]["MSD"]) == 6
    msd.step = 1
    pipe.modifiers.insert(0, SelectType("A"))
    msd.only_selected = True
    sub = pipe.compute(0).tables["msd"]["MSD"]
    assert not np.allclose(sub, first)


def test_msd_only_selected_uses_upstream_selection(rng):
    pipe, true = _walk_pipeline(rng, T=20, n=30)
    pipe.modifiers.extend([SelectType("B"), MeanSquaredDisplacement(only_selected=True, by_type=False)])
    np.testing.assert_allclose(pipe.compute(0).tables["msd"]["MSD"], msd_fft(true[:, 15:]), rtol=1e-9, atol=1e-9)


def test_msd_without_identifiers_and_drift(rng):
    pipe, true = _walk_pipeline(rng, T=20, n=30, shuffle=False, ids=False)
    pipe.modifiers.append(MeanSquaredDisplacement(subtract_drift=True))
    got = pipe.compute(0).tables["msd"]["MSD"]
    np.testing.assert_allclose(got, msd_fft(true - true.mean(1, keepdims=True)), rtol=1e-9, atol=1e-9)


def test_autocorrelation_matches_direct(rng, backend):
    v = rng.normal(size=(25, 7, 3))
    direct = np.array([np.mean(np.sum(v[m:] * v[:len(v) - m], -1)) for m in range(len(v))])
    np.testing.assert_allclose(autocorrelation_fft(v, backend, chunk_bytes=3000), direct, rtol=1e-10, atol=1e-12)


def test_diffusion_helpers():
    t = np.arange(50) * 0.1
    d, icpt, (t0, t1) = diffusion_fit(t, 6 * 0.25 * t + 1.0)
    assert d == pytest.approx(0.25) and icpt == pytest.approx(1.0) and 0 < t0 < t1 < t[-1] + 1e-12
    np.testing.assert_allclose(green_kubo(t, np.full(50, 3.0)), t)


def test_fit_time_fits_the_same_lag_window_in_runs_of_any_length(rng):
    t = np.arange(50) * 0.1
    assert fit_lags(50, time=t, fit_time=(1.0, 2.0)) == slice(10, 21)
    with pytest.raises(ValueError, match="lags run from 0 to 4.9"):
        fit_lags(50, time=t, fit_time=(7.0, 9.0))
    pipe, _ = _walk_pipeline(rng, T=60, n=50)
    windows = []
    for stop in (30, 60):
        pipe.modifiers[:] = [MeanSquaredDisplacement(time_per_frame=0.5, stop=stop, fit_time=(2.0, 6.0))]
        a = pipe.compute(0).attributes
        windows.append((a["MeanSquaredDisplacement.fit_start"], a["MeanSquaredDisplacement.fit_end"]))
    assert windows == [(2.0, 6.0), (2.0, 6.0)]
    pipe.modifiers[:] = [MeanSquaredDisplacement(time_per_frame=0.5, stop=30)]
    a = pipe.compute(0).attributes                # the default fraction (0.2, 0.8) of 30 lags
    assert (a["MeanSquaredDisplacement.fit_start"], a["MeanSquaredDisplacement.fit_end"]) == (3.0, 11.5)


def test_sensitivity_shows_how_a_result_moves_with_a_choice(rng):
    from ewald import sensitivity

    pipe, _ = _walk_pipeline(rng, T=60, n=200)
    msd_step = MeanSquaredDisplacement(time_per_frame=0.5, fit_time=(2.0, 8.0))
    pipe.add(msd_step)
    before = pipe.compute(0).attributes["MeanSquaredDisplacement.diffusion_coefficient"]
    t = sensitivity(pipe, "MeanSquaredDisplacement", "fit_time", [(1.0, 5.0), (2.0, 8.0), (5.0, 20.0)],
                    "MeanSquaredDisplacement.diffusion_coefficient")
    d = t["MeanSquaredDisplacement.diffusion_coefficient"]
    assert t.labels == ["(1.0, 5.0)", "(2.0, 8.0)", "(5.0, 20.0)"] and len(set(d.round(12))) == 3
    assert d[1] == pytest.approx(before)                     # the step's own setting gives its own result
    spread = t.attributes["sensitivity.spread.MeanSquaredDisplacement.diffusion_coefficient"]
    assert spread == pytest.approx((d.max() - d.min()) / abs(before))
    assert pipe.modifiers[-1] is msd_step and msd_step.fit_time == (2.0, 8.0)   # put back as it was
    assert t.attribute("sensitivity.parameter") == "fit_time"   # as Runs.attribute names them
    with pytest.raises(KeyError, match="it has: sensitivity.parameter"):
        t.attribute("diffusion")
    assert pipe.compute(0).attributes["MeanSquaredDisplacement.diffusion_coefficient"] == pytest.approx(before)
    numeric = sensitivity(pipe, msd_step, "stop", [30, 60])     # numbers stay numbers; every attribute
    assert list(numeric.x) == [30.0, 60.0] and "MeanSquaredDisplacement.fit_end" in numeric
    with pytest.raises(ValueError, match="no parameter 'cutoff'"):
        sensitivity(pipe, msd_step, "cutoff", [1, 2])
    with pytest.raises(ValueError, match="not a step of this pipeline"):
        sensitivity(pipe, "CoordinationAnalysis", "cutoff", [1, 2])


def test_vacf_from_positions_and_velocities_agree(rng, backend):
    pipe, true = _walk_pipeline(rng, T=50, n=300, velocities=True)
    pos = VelocityAutocorrelation(velocities="positions", time_per_frame=1.0)
    pipe.modifiers.append(pos)
    a = pipe.compute(0, device=backend)
    v = np.diff(true, axis=0)
    np.testing.assert_allclose(a.tables["vacf"]["VACF"], autocorrelation_fft(v), rtol=1e-9, atol=1e-12)
    assert a.tables["vacf"]["VACF (normalized)"][0] == pytest.approx(1.0)
    # uncorrelated steps: D = (1/3) * c0 * dt / 2 = sigma^2 / 2, like the MSD
    assert a.attributes["VelocityAutocorrelation.diffusion_coefficient"] == pytest.approx(0.045, rel=0.2)
    pos.velocities = "property"
    b = pipe.compute(0, device=backend).tables["vacf"]
    np.testing.assert_allclose(b["VACF"][:-1][:5], autocorrelation_fft(np.concatenate([v, 0 * v[:1]]))[:5],
                               rtol=1e-9)
    table = trajectory_vacf(pipe, velocities="auto")
    assert len(table["VACF"]) == 50  # the 'Velocity' property was found


def test_time_averaging_rdf_attribute_and_property(rng):
    pipe, true = _walk_pipeline(rng, T=6, n=80)
    pipe.modifiers.append(CoordinationAnalysis(cutoff=3.0, number_of_bins=30))
    pipe.modifiers.append(TimeAveraging(("table:coordination-rdf", "attribute:Energy",
                                         "property:Coordination"), step=2))
    data = pipe.compute(1)
    avg = data.tables["coordination-rdf[average]"]
    plain = Pipeline(pipe.source, [CoordinationAnalysis(cutoff=3.0, number_of_bins=30)])
    per_frame = [plain.compute(k).tables["coordination-rdf"]["g(r)"] for k in (0, 2, 4)]
    np.testing.assert_allclose(avg["g(r)"], np.mean(per_frame, 0))
    np.testing.assert_allclose(avg["g(r)"], trajectory_rdf(pipe, 3.0, 30, step=2)["g(r)"])
    assert data.attributes["Energy (Average)"] == pytest.approx(2.0)
    # per-particle average, matched by identifier in the current (shuffled) frame
    coords = []
    for k in (0, 2, 4):
        d = plain.compute(k)
        coords.append(d["Coordination"][np.argsort(d["Particle Identifier"])])
    expect = np.mean(coords, 0)[data["Particle Identifier"] - 1]
    np.testing.assert_allclose(data["Coordination (Average)"], expect)
    with pytest.raises(ValueError, match="operate_on"):
        TimeAveraging("rdf")._targets()


def test_time_series(rng):
    pipe, _ = _walk_pipeline(rng, T=8, n=5)
    pipe.modifiers.append(TimeSeries())
    ts = pipe.compute(0).tables["time-series"]
    np.testing.assert_array_equal(ts["Frame"], np.arange(8))
    np.testing.assert_array_equal(ts["Timestep"], np.arange(8) * 100)
    np.testing.assert_array_equal(ts["Energy"], np.arange(8.0))


def test_trajectory_lines_and_path_statistics(rng, backend):
    pipe, true = _walk_pipeline(rng, T=15, n=20, sigma=1.0)
    pipe.modifiers.extend([SelectType("A"), GenerateTrajectoryLines(stop=10)])
    data = pipe.compute(12, device=backend)
    lines = data.tables["trajectory-lines"]
    assert lines["Position"].shape == (10 * 10, 3)
    np.testing.assert_array_equal(lines["Particle Identifier"], np.repeat(np.arange(1, 11), 10))
    np.testing.assert_array_equal(lines["Time"][:10], np.arange(10) * 100)
    # unwrapped lines reproduce the true path (up to the wrapped start position)
    first = lines["Position"][:10]
    np.testing.assert_allclose(first - first[0], true[:10, 0] - true[0, 0], atol=1e-9)
    path, net, peak = path_statistics(true[:10])
    ids = data["Particle Identifier"]
    sel = ids <= 10
    np.testing.assert_allclose(data["Path Length"][sel], path[ids[sel] - 1])
    np.testing.assert_allclose(data["Net Displacement"][sel], net[ids[sel] - 1])
    np.testing.assert_allclose(data["Max Displacement"][sel], peak[ids[sel] - 1])
    assert np.all(data["Path Length"][~sel] == 0)


def test_collect_trajectory_rejects_missing_ids(rng):
    pipe, _ = _walk_pipeline(rng, T=3, n=6)
    frames = [pipe.source_frame(k) for k in range(3)]
    frames[2] = frames[2].take(np.arange(5))
    with pytest.raises(ValueError, match="identifiers"):
        collect_trajectory(frames)


def test_trajectory_modifiers_on_lazy_readers(lammps_dir, vasp_dir):
    pipe = import_file(lammps_dir / "dump.custom.lammpstrj")
    pipe.modifiers.extend([MeanSquaredDisplacement(), VelocityAutocorrelation(), GenerateTrajectoryLines(),
                           CoordinationAnalysis(cutoff=3.0), TimeAveraging("table:coordination-rdf")])
    data = pipe.compute(pipe.num_frames - 1)
    assert len(data.tables["msd"]["MSD"]) == pipe.num_frames
    assert np.isfinite(data.tables["vacf"]["VACF"]).all()
    assert len(data.tables["vacf"]["VACF"]) == pipe.num_frames  # 'Velocity' read from vx vy vz
    assert "coordination-rdf[average]" in data.tables

    pipe = import_file(vasp_dir / "XDATCAR")
    pipe.modifiers.extend([MeanSquaredDisplacement(time_per_frame=0.002), VelocityAutocorrelation(),
                           GenerateTrajectoryLines(only_selected=False)])
    data = pipe.compute(0)
    assert abs(data.tables["msd"]["MSD"][0]) < 1e-10 and data.tables["msd"]["MSD"][1] > 0
    assert len(data.tables["vacf"]["VACF"]) == pipe.num_frames - 1  # differentiated positions
    assert data.tables["trajectory-lines"]["Position"].shape == (pipe.num_frames * data.count, 3)


def _traced(rng, **lines):
    pipe, true = _walk_pipeline(rng, T=12, n=8, sigma=0.4)
    pipe.modifiers.append(GenerateTrajectoryLines(only_selected=False, **lines))
    return pipe, true


def _lines(data, frame=0, **kw):
    from ewald import scene as ir

    s = ir.build(data, [ir.TrajectoryLinesVis(**kw)], ir.SceneContext(frame=frame))
    return s, (s["trajectories"].primitive if "trajectories" in s else None)


def test_trajectory_lines_color_by_time_window_and_trail(rng):
    """Trajectory lines follow a color map by Time over a chosen Time window or a trail that ends at the
    current frame, with a color bar that spans the map."""
    pipe, _ = _traced(rng, start=2)
    data = pipe.compute(7)
    table = data.tables["trajectory-lines"]
    np.testing.assert_array_equal(table["Frame"][:10], np.arange(2, 12))
    scene, lines = _lines(data, color_by="Time")
    assert lines.rgb is None and lines.point_rgb.shape == (80, 3) and len(lines.strips) == 8
    assert scene.legends == [{"title": "Time", "cmap": "viridis", "range": (200.0, 1100.0)}]
    from ewald.colormaps import get_colormap

    np.testing.assert_allclose(lines.point_rgb[0], get_colormap("viridis")(0.0)[:3])
    np.testing.assert_allclose(lines.point_rgb[9], get_colormap("viridis")(1.0)[:3])
    scene, lines = _lines(data, color_by="Time", time_range=(400, 800), color_range=(0, None))
    drawn = np.concatenate(lines.strips)
    assert set(table["Time"][drawn]) == {400, 500, 600, 700, 800}
    assert scene.legends[0]["range"] == (0.0, 800.0)   # lo fixed, hi from what is drawn
    # trail: the frame shown (the data's SourceFrame) is 7, Time 700; 'True' draws up to it, a number only that much before it
    scene, lines = _lines(data, 7, trail=True, color_by="Time")
    assert set(table["Time"][np.concatenate(lines.strips)]) == set(range(200, 701, 100))
    assert scene.legends[0]["range"] == (200.0, 1100.0)   # the whole path, so colors keep their meaning
    _, lines = _lines(data, 7, trail=True)
    _, lines = _lines(data, 7, trail=250)
    assert set(table["Time"][np.concatenate(lines.strips)]) == {500, 600, 700}
    assert lines.point_rgb is None and lines.rgb.shape == (8, 3)   # atom colors without color_by
    _, lines = _lines(pipe.compute(1), 1, trail=True)
    assert lines is None                                            # frame 1 is before the traced range
    scene, _ = _lines(data, color_by="Time", colorbar=False)
    assert scene.legends == []


def test_trajectory_lines_as_tubes(rng, monkeypatch):
    """style='tube' draws the lines as thin cylinders: one per piece in its color (the mean of its ends for
    a color map), round at both ends of a strip and at bent joints, of ``radius`` (default 0.08)."""
    from ewald import scene
    from ewald.scene import Cylinders, TrajectoryLinesVis

    monkeypatch.setattr(scene, "TUBE_TOLERANCE", 0.0)   # every piece (see the level-of-detail test)

    pipe, _ = _traced(rng)
    data = pipe.compute(5)
    _, lines = _lines(data)
    _, tubes = _lines(data, style="tube")
    assert isinstance(tubes, Cylinders) and tubes.count == len(lines.segments()) == 8 * 11
    seg = lines.segments()
    np.testing.assert_allclose(tubes.start, lines.points[seg[:, 0]])
    np.testing.assert_allclose(tubes.end, lines.points[seg[:, 1]])
    np.testing.assert_allclose(tubes.rgb, lines.segment_colors())
    assert np.all(tubes.radius == 0.08)
    assert np.flatnonzero(tubes.start_cap == 2).tolist() == list(range(0, 88, 11))   # each strip's start
    assert np.all(tubes.start_cap[tubes.start_cap != 2] == 0)
    assert np.all(tubes.end_cap[10::11] == 2)                                        # and its end
    _, lines = _lines(data, color_by="Time", trail=True)
    _, tubes = _lines(data, color_by="Time", trail=True, style="tube", radius=0.2)
    np.testing.assert_allclose(tubes.rgb, lines.segment_colors())
    assert np.all(tubes.radius == 0.2) and tubes.count == len(lines.segments())
    with pytest.raises(ValueError, match="line, tube"):
        TrajectoryLinesVis(style="cylinder")


def test_tubes_merge_nearly_straight_pieces():
    """Level of detail: a smooth path of many short steps becomes a few cylinders that stay within a
    fifth of the radius of every point; corners, strip ends and color changes are kept."""
    from ewald.scene import Lines, line_tubes, simplify_lines

    t = np.linspace(0, np.pi, 2001)
    arc = np.column_stack([10 * np.cos(t), 10 * np.sin(t), np.zeros_like(t)])
    lines = Lines(arc, [np.arange(len(t))], [(1, 0, 0)])
    tubes = line_tubes(lines, 0.1)
    assert 20 < tubes.count < 200                                   # from 2000 pieces
    a, b = tubes.start, tubes.end
    for p in arc[::37]:   # every point of the path is within 0.2 * radius of the drawn tube's axis
        d = b - a
        s = np.clip(np.einsum("ij,ij->i", p - a, d) / np.einsum("ij,ij->i", d, d), 0, 1)
        assert np.linalg.norm(a + s[:, None] * d - p, axis=1).min() < 0.02 + 1e-9
    np.testing.assert_allclose([a[0], b[-1]], [arc[0], arc[-1]])
    assert line_tubes(lines, 0.1, tolerance=0).count == 2000
    corner = Lines([[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 1, 0], [2, 2, 0]], [[0, 1, 2, 3, 4]])
    assert simplify_lines(corner, 0.05).strips[0].tolist() == [0, 2, 4]
    ramp = np.column_stack([np.linspace(0, 1, 5), np.zeros(5), np.zeros(5)])
    colored = Lines(corner.points, [[0, 1, 2]], None, point_rgb=np.vstack([ramp[:3], ramp[:2]]))
    assert simplify_lines(colored, 0.05).strips[0].tolist() == [0, 1, 2]   # a color map keeps its steps


def test_line_tubes_round_only_bent_joints():
    """A straight run has no caps inside (no beads in the vector renderer); a bend gets a round one."""
    from ewald.scene import Lines, line_tubes

    pts = [[0, 0, 0], [1, 0, 0], [2, 0.1, 0], [3, 0.2, 0], [3, 1.2, 0]]
    tubes = line_tubes(Lines(pts, [[0, 1, 2, 3, 4]], [(1, 0, 0)]), 0.1, tolerance=0)
    assert tubes.start_cap.tolist() == [2, 0, 0, 0] and tubes.end_cap.tolist() == [0, 0, 2, 2]
    assert np.allclose(tubes.rgb, (1, 0, 0))


def test_collect_trajectory_matches_by_index_when_the_first_frame_has_no_ids(cu_fcc):
    """A band whose first frame has no identifiers (a POSCAR) and later ones do (OUTCARs) is matched by index."""
    a = cu_fcc.copy()
    b = cu_fcc.copy()
    b.particles["Particle Identifier"] = np.arange(1, b.count + 1)[::-1]
    traj = collect_trajectory([a, b])
    assert traj["Particle Identifier"] is None
    np.testing.assert_array_equal(traj["Position"][1], b.positions)


def test_trajectory_lines_take_the_views_type_colors(rng):
    from ewald import scene as ir

    pipe, _ = _traced(rng)
    data = pipe.compute(3)
    green = {name: "#008000" for name in set(np.asarray(data.types))}
    lines = next(e for e in ir.builtin_elements(type_colors=green) if isinstance(e, ir.TrajectoryLinesVis))
    s = ir.build(data, [lines], ir.SceneContext(frame=3))
    np.testing.assert_allclose(s["trajectories"].primitive.rgb, np.tile([0, 128 / 255, 0], (8, 1)), atol=1e-6)


def test_trajectory_lines_color_by_step_length_and_property(rng):
    pipe, true = _traced(rng)
    data = pipe.compute(0)
    table = data.tables["trajectory-lines"]
    el_scene, lines = _lines(data, color_by="Step Length", colormap="plasma")
    first = table["Particle Identifier"] == 1
    steps = np.linalg.norm(np.diff(true[:, 0], axis=0), axis=1)
    lo, hi = el_scene.legends[0]["range"]
    from ewald.colormaps import get_colormap

    np.testing.assert_allclose(lines.point_rgb[np.flatnonzero(first)[3]],
                               get_colormap("plasma")((steps[2] - lo) / (hi - lo))[:3], atol=1e-9)
    assert hi == pytest.approx(np.linalg.norm(np.diff(true, axis=0), axis=2).max())
    _, lines = _lines(data, color_by="Path Length")      # a particle property: one color per line
    for s in lines.strips:
        assert np.ptp(lines.point_rgb[s], axis=0).max() == 0
    with pytest.raises(KeyError, match="Step Length"):
        _lines(data, color_by="Nope")


def test_lines_vertex_and_segment_colors():
    from ewald.scene import Lines

    pts = np.zeros((4, 3))
    plain = Lines(pts, [[0, 1, 2], [2, 3]], [(1, 0, 0), (0, 0, 1)])
    np.testing.assert_allclose(plain.segment_colors(), [(1, 0, 0), (1, 0, 0), (0, 0, 1)])
    np.testing.assert_allclose(plain.vertex_colors()[[0, 3]], [(1, 0, 0), (0, 0, 1)])
    mapped = Lines(pts, [[0, 1, 2, 3]], point_rgb=[(0, 0, 0), (1, 1, 1), (1, 0, 0), (0, 0, 0)])
    np.testing.assert_allclose(mapped.segment_colors()[0], (0.5, 0.5, 0.5))
    assert Lines(pts, [[0, 1]]).vertex_colors() is None
    np.testing.assert_allclose(Lines(pts, [[0, 1]]).segment_colors((0.2, 0.2, 0.2)), [(0.2, 0.2, 0.2)])


def test_trajectory_view_settings_and_elements(rng):
    """The color map is a pipe.view setting, also as view.elements['Trajectory lines'], and the GUI style
    round-trips it."""
    from ewald.view_style import ViewStyle

    pipe, _ = _traced(rng)
    el = pipe.view.elements["Trajectory lines"]
    el.set(color_by="Time", colormap="magma", time_range=(100, None), trail=True)
    assert pipe.view.trajectory_time_range == [100.0, None] and pipe.view.trajectory_trail is True
    kw = pipe.view.render_kwargs(pipe.compute(5), 5)
    assert kw["trajectory_color_by"] == "Time" and kw["trajectory_colormap"] == "magma" and kw["frame"] == 5
    assert "trajectory_color_by='Time'" in pipe.view.source()
    with pytest.raises(ValueError):
        pipe.view.trajectory_color_range = [5, 1]
    with pytest.raises(ValueError):
        pipe.view.trajectory_trail = -3
    with pytest.raises(KeyError):
        pipe.view.trajectory_colormap = "no-such-map"
    style = ViewStyle()
    style.apply_view(pipe.view)
    assert style.scene_kwargs()["trajectory_time_range"] == [100.0, None]
    settings = style.view_settings()
    assert settings["trajectory_colormap"] == "magma" and settings["trajectory_trail"] is True
    pipe.view.update(**settings)
    assert pipe.view.trajectory_color_by == "Time"
    # tubes: a view setting and an element attribute, carried by the GUI style and sessions
    assert "trajectory_style" not in style.scene_kwargs()   # 'line' is the default
    el.set(style="tube", radius=0.12)
    assert pipe.view.trajectory_style == "tube" and "trajectory_style='tube'" in pipe.view.source()
    kw = pipe.view.render_kwargs(pipe.compute(5), 5)
    assert kw["trajectory_style"] == "tube" and kw["trajectory_radius"] == 0.12
    with pytest.raises(ValueError):
        pipe.view.trajectory_style = "ribbon"
    style.apply_view(pipe.view)
    assert style.scene_kwargs()["trajectory_style"] == "tube" and style.view_settings()["trajectory_style"] == "tube"


def test_overlay_layout_stacks_color_bars():
    from ewald.overlays import overlay_layout

    d = DataCollection(np.zeros((1, 3)), np.array(["A"]), Cell(np.diag([BOX] * 3)))
    d.attributes.update({"ColorCoding.range": (0.0, 1.0), "ColorCoding.property": "Charge"})
    lay = overlay_layout(d, (800, 600), colorbars=[{"title": "Time", "cmap": "magma", "range": (0, 5000)}])
    bars = lay["colorbars"]
    assert [b["title"] for b in bars] == ["Charge", "Time"]
    texts = {it.text: it for it in lay["items"] if hasattr(it, "text")}
    assert texts["Time"].x < texts["Charge"].x                    # side by side, the second to the left
    assert [t for t in ("0", "1000", "2000", "3000", "4000", "5000") if t in texts] == \
        ["0", "1000", "2000", "3000", "4000", "5000"]
    assert "colorbars" not in overlay_layout(d, (800, 600), legend=False, colorbars=bars)


def test_wrapped_trajectory_lines_are_clipped_at_the_cell_faces():
    """A wrapped path (``unwrapped=False``) jumps across the cell where the atom leaves it: as in OVITO
    the step is cut at the face it leaves through and goes on from the opposite one, so there is
    neither a piece (or a tube) through the whole box nor a gap."""
    from ewald.scene import TrajectoryLinesVis, build, SceneContext

    cell = Cell(np.eye(3) * BOX, pbc=(True, True, True))
    frames = []
    for k in range(6):   # x walks 8.75 -> 11.25, wrapped back into the box after 10
        x = (8.75 + 0.5 * k) % BOX
        d = DataCollection(np.array([[x, 5.0, 5.0], [2.0, 2.0, 2.0 + 0.1 * k]]), np.array(["A", "A"]), cell)
        frames.append(d)
    for unwrapped, pieces in ((False, 2), (True, 1)):
        pipe = Pipeline(StaticSource(frames))
        pipe.add(GenerateTrajectoryLines(only_selected=False, unwrapped=unwrapped))
        data = pipe.compute(0)
        for style in ("line", "tube"):
            prim = build(data, [TrajectoryLinesVis(style=style, color_by="Time")],
                         SceneContext())["trajectories"].primitive
            if style == "line":
                assert len(prim.strips) == pieces + 1                      # the moving atom, plus the other one
                if not unwrapped:
                    ends = [prim.points[s][[0, -1], 0].tolist() for s in prim.strips[:2]]
                    assert sorted(ends) == [[0.0, 1.25], [8.75, 10.0]]     # out through x = 10, in at x = 0
                    assert len(prim.point_rgb) == len(prim.points)         # the cut points have colors too
            else:
                assert np.linalg.norm(prim.end - prim.start, axis=1).max() < 1.0   # no tube across the box
                assert prim.count == 5 + 5 + (pieces - 1)                  # the cut step is two pieces
                flat = (prim.start_cap == 1).sum() + (prim.end_cap == 1).sum()
                assert flat == 2 * (pieces - 1)                            # cut ends are flat, the rest round


def test_clip_step_through_an_edge_and_a_point_on_a_face():
    """A step across an edge of the cell leaves through one face, crosses the corner image and comes
    back from the opposite edge; a point lying on a face starts a new piece without a gap."""
    from ewald.scene import _clip_run, _periodic_jumps

    cell = Cell(np.eye(3) * 10.0)
    pts = np.array([[8.5, 5, 5], [9.5, 5, 5], [0.0, 5, 5], [0.5, 5, 5], [9.6, 9.8, 5], [0.4, 0.6, 5]])
    extra, where = [], []
    strips = _clip_run(np.arange(len(pts)), pts, _periodic_jumps(pts, cell), cell, extra, where)
    allp = np.vstack([pts, extra])
    drawn = [allp[s].round(6).tolist() for s in strips]
    assert drawn[0] == [[8.5, 5, 5], [9.5, 5, 5], [10, 5, 5]]
    assert drawn[1][:2] == [[0, 5, 5], [0.5, 5, 5]]
    for s in strips:   # every piece stays inside the cell and no step is longer than half of it
        assert (allp[s] > -1e-9).all() and (allp[s] < 10 + 1e-9).all()
        assert np.linalg.norm(np.diff(allp[s], axis=0), axis=1).max() < 5
    assert drawn[-1][-1] == [0.4, 0.6, 5] and len(where) == len(extra)


def test_clear_caches_forgets_frames_step_results_and_trajectories(rng):
    """Pipeline.clear_caches (View › Redraw from scratch) starts over: no cached frame, step result or
    trajectory a modifier kept across frames; the next compute gives the same answer."""
    from ewald.modifiers import UnwrapTrajectories

    pipe, _ = _traced(rng)
    pipe.add(UnwrapTrajectories())
    before = pipe.compute(5)
    traced = pipe.modifiers[0]
    assert "_result" in traced.__dict__ and pipe._cache
    pipe.clear_caches()
    assert not pipe._cache and not pipe._outputs
    assert all(name not in m.__dict__ for m in pipe.modifiers for name in m.CACHE_ATTRS)
    after = pipe.compute(5)
    np.testing.assert_allclose(after.tables["trajectory-lines"]["Position"], before.tables["trajectory-lines"]["Position"])
    np.testing.assert_allclose(after.positions, before.positions)


def test_msd_curves_is_msd_fft_per_group_and_axis_and_particle_msd(rng, backend):
    from ewald.kernels import fit_lags, msd_curves, msd_fft, particle_msd

    x = np.cumsum(rng.normal(size=(61, 23, 3)), axis=0)
    types = rng.choice(["Li", "S", "P"], 23)
    groups = {t: np.nonzero(types == t)[0] for t in np.unique(types)}
    window = fit_lags(61)
    curves, each = msd_curves(x, groups, window, backend, chunk_bytes=2**14)   # several chunks of atoms
    np.testing.assert_allclose(curves[None].sum(axis=1), msd_fft(x, backend), atol=1e-9)
    for t, idx in groups.items():
        np.testing.assert_allclose(curves[t].sum(axis=1), msd_fft(x[:, idx], backend), atol=1e-9)
        np.testing.assert_allclose(curves[t][:, 2], msd_fft(x[:, idx, 2:3], backend), atol=1e-9)
    np.testing.assert_allclose(each, particle_msd(x, window, backend), atol=1e-9)
    curves, each = msd_curves(x[:2], groups, None, backend)      # too short for a fit window
    assert curves[None].shape == (2, 3) and not each.any()
    assert msd_curves(x[:0], groups, None, backend)[0][None].shape == (0, 3)


def test_trajectory_steps_share_one_pass_over_the_frames(rng):
    """msd, then vacf: the second step takes the frames the first one stacked. A step in
    between that changes the particles, another frame range or a changed file reads again."""
    from ewald.modifiers import AffineTransformation, VanHoveCorrelation

    T = 14
    pipe, _ = _walk_pipeline(rng, T=T, n=10)
    pipe.modifiers.append(MeanSquaredDisplacement())
    alone = pipe.compute(0).tables["msd"]["MSD"]
    reads = pipe.source.reads
    assert reads <= T + 2                                      # the sweep, plus the frame computed
    pipe.modifiers.append(VelocityAutocorrelation(velocities="positions"))
    pipe.modifiers.append(VanHoveCorrelation())
    d = pipe.compute(0)
    assert pipe.source.reads == reads and "vacf" in d.tables   # no second and third sweep
    np.testing.assert_array_equal(d.tables["msd"]["MSD"], alone)
    solo, _ = _walk_pipeline(np.random.default_rng(0), T=T, n=10)
    both, _ = _walk_pipeline(np.random.default_rng(0), T=T, n=10)
    solo.modifiers.append(VelocityAutocorrelation(velocities="positions"))
    both.modifiers.extend([MeanSquaredDisplacement(), VelocityAutocorrelation(velocities="positions")])
    np.testing.assert_allclose(both.compute(0).tables["vacf"]["VACF"], solo.compute(0).tables["vacf"]["VACF"])

    pipe.modifiers.append(MeanSquaredDisplacement(step=2))     # another range: its own sweep
    pipe.compute(0)
    assert pipe.source.reads > reads
    reads = pipe.source.reads
    pipe.modifiers[:] = [MeanSquaredDisplacement(), AffineTransformation(matrix=np.eye(3) * 2.0),
                         VelocityAutocorrelation(velocities="positions")]
    pipe.compute(0)
    assert pipe.source.reads >= reads + 2 * (T - 1)            # the transformation moved the atoms: read again
    pipe.modifiers[:] = [MeanSquaredDisplacement()]
    pipe.compute(0)
    reads = pipe.source.reads
    pipe.invalidate()                                          # the file changed
    assert "_trajectories" not in pipe.__dict__
    import pickle

    pipe.compute(0)
    assert "_trajectories" not in pickle.loads(pickle.dumps(pipe)).__dict__


def test_sweep_over_frames_leaves_caches_and_step_status_alone(rng):
    """``ctx.input_frames`` (what trajectory steps and ``@all_frames`` read through): the same
    data as ``input_frame``, but the frames on screen stay cached and the steps above keep the
    summary of the frame being computed."""
    from ewald.pipeline import ComputeContext
    from ewald.backend import get_backend

    pipe, _ = _walk_pipeline(rng, T=30, n=10)
    select = SelectType("A")
    pipe.modifiers.append(select)
    shown = pipe.compute(3)
    summary, cached, outputs = select.last_output, list(pipe._cache), list(pipe._outputs)
    assert summary["frame"] == 3
    ctx = ComputeContext(3, pipe, get_backend(None), modifier_index=1)
    swept = list(ctx.input_frames(range(30)))
    assert len(swept) == 30 and select.last_output is summary
    assert list(pipe._cache) == cached and list(pipe._outputs) == outputs
    for k in (0, 3, 29):
        ref = ctx.input_frame(k)
        np.testing.assert_array_equal(swept[k].positions, ref.positions)
        np.testing.assert_array_equal(swept[k]["Selection"], ref["Selection"])
    with pytest.raises(ValueError, match="read-only"):
        swept[5].positions[0, 0] = 1.0                         # frozen like any frame of the pipeline
    assert shown.count == 10

    # the memory budget: small frames skip the count, big ones are still trimmed
    pipe.cache_memory = 3 * swept[0].positions.nbytes
    for k in range(8):
        pipe.source_frame(k)
    assert len(pipe._cache) < 8


def test_trajectory_steps_read_positions_straight_from_the_file(tmp_path, monkeypatch):
    """With nothing above that changes particles, MSD takes the positions from
    ``source.read_positions`` (a few reads of the file) instead of frame by frame through the
    pipeline, with the same result; a step that moves atoms, a selection by identifier and
    several files are handled too."""
    from ewald import verbs
    from ewald.io import XdatcarReader
    from ewald.modifiers import AffineTransformation
    from test_vasp_readers import _xdatcar_walk

    paths = [_xdatcar_walk(tmp_path / f"{k}.XDATCAR", frames=30, seed=k) for k in (1, 2)]
    calls = []
    real = XdatcarReader.read_positions

    def counted(self, indices, check=None):
        calls.append(len(indices))
        return real(self, indices, check)

    def results(declined: bool, path, setup=lambda pipe: None):
        monkeypatch.setattr(XdatcarReader, "read_positions",
                            (lambda self, indices, check=None: None) if declined else counted)
        pipe = import_file(path)
        setup(pipe)
        return verbs.msd(pipe), pipe

    plain = {}
    for path in (paths[0], paths):
        calls.clear()
        fast, _ = results(False, path)
        assert calls and sum(calls) == 30 * (2 if isinstance(path, list) else 1)
        slow, _ = results(True, path)
        for column in ("MSD", "MSD Li", "MSD S"):
            np.testing.assert_allclose(fast[column], slow[column], rtol=1e-12, atol=1e-12)
        plain[isinstance(path, list)] = np.asarray(slow["MSD"])

    calls.clear()
    moved, _ = results(False, paths[0], lambda pipe: pipe.add(AffineTransformation(np.diag([2.0, 2, 2]))))
    assert not calls   # positions change above: frame by frame
    np.testing.assert_allclose(moved["MSD"], 4 * plain[False], rtol=1e-9)


def test_selection_steps_above_keep_the_fast_read(tmp_path, monkeypatch):
    """Steps that only change 'Selection' (``selects_only``) leave the positions alone, so MSD
    below them still reads the file in a few pieces, with the same numbers as frame by frame;
    two analyses with a selection step between them share one read. Slice that deletes is not
    a selection step."""
    from ewald import verbs
    from ewald.io import XdatcarReader
    from ewald.modifiers import ExpressionSelection, InvertSelection, MeanSquaredDisplacement, Slice
    from test_vasp_readers import _xdatcar_walk

    path = _xdatcar_walk(tmp_path / "w.XDATCAR", frames=30, seed=3)
    calls = []
    real = XdatcarReader.read_positions

    def counted(self, indices, check=None):
        calls.append(len(indices))
        return real(self, indices, check)

    def run(declined, *above):
        monkeypatch.setattr(XdatcarReader, "read_positions",
                            (lambda self, indices, check=None: None) if declined else counted)
        pipe = import_file(path)
        for m in above:
            pipe.add(m)
        pipe.add(MeanSquaredDisplacement(only_selected=True))
        return pipe, pipe.compute(0).tables["msd"]

    steps = lambda: (SelectType("Li"), ExpressionSelection("Position.Z > 0", top=3, by="Position.X"),  # noqa: E731
                     InvertSelection(), Slice(normal=(0, 0, 1), distance=1.0, select=True))
    calls.clear()
    _, fast = run(False, *steps())
    assert calls == [30]
    _, slow = run(True, *steps())
    np.testing.assert_allclose(fast["MSD"], slow["MSD"], rtol=1e-12, atol=1e-12)

    calls.clear()
    run(False, SelectType("Li"), Slice(normal=(0, 0, 1), distance=1.0))
    assert not calls                                   # Slice deletes atoms: frame by frame

    calls.clear()
    pipe, _ = run(False)
    pipe.add(SelectType("S"))
    pipe.add(MeanSquaredDisplacement())
    pipe.compute(0)
    assert calls == [30]                               # the second MSD shares the first one's read


# --------------------------------------------------------------------------- averaged g(r) of a file, all frames at once

def _rdf_dump(path, rng, n, box, frames=12, bounds="pp pp pp", grow=0.0, tilt=0.0):
    """A LAMMPS dump of ``n`` atoms of two types that jiggle in a cell of ``box`` Angstrom
    (growing by ``grow`` per frame, as under a barostat), ids in scrambled order."""
    box = np.broadcast_to(np.asarray(box, float), (3,))
    frac = rng.random((n, 3))
    types = rng.integers(1, 3, n)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for k in range(frames):
            frac = frac + rng.normal(scale=0.01, size=(n, 3))
            lx, ly, lz = box * (1.0 + grow * k)
            xy = tilt * lx
            pos = (frac % 1.0) @ np.array([[lx, 0, 0], [xy, ly, 0], [0, 0, lz]])
            fh.write(f"ITEM: TIMESTEP\n{k * 10}\nITEM: NUMBER OF ATOMS\n{n}\n")
            if tilt:
                fh.write(f"ITEM: BOX BOUNDS xy xz yz {bounds}\n{min(0.0, xy):.6f} {lx + max(0.0, xy):.6f} {xy:.6f}\n"
                         f"0 {ly:.6f} 0\n0 {lz:.6f} 0\n")
            else:
                fh.write(f"ITEM: BOX BOUNDS {bounds}\n0 {lx:.6f}\n0 {ly:.6f}\n0 {lz:.6f}\n")
            fh.write("ITEM: ATOMS id type x y z\n")
            for i in rng.permutation(n):
                fh.write(f"{i + 1} {types[i]} {pos[i, 0]:.6f} {pos[i, 1]:.6f} {pos[i, 2]:.6f}\n")
    return path


def _averaged_rdf(path, *above, fast=True, monkeypatch=None, **settings):
    cutoff = settings.pop("cutoff", 3.0)
    partial = settings.pop("partial", True)
    pipe = import_file(str(path))
    for step in above:
        pipe.add(step)
    pipe.add(CoordinationAnalysis(cutoff, bins=40, partial=partial))
    pipe.add(TimeAveraging("table:coordination-rdf", **settings))
    if not fast:
        monkeypatch.setattr(TimeAveraging, "_rdf_frames", lambda self, ctx: None)
    return pipe.compute(0)


@pytest.mark.parametrize("case", [
    dict(n=90, box=7.0),                                  # under three cutoffs wide: every pair of a frame
    dict(n=90, box=(7.0, 8.0, 9.5), grow=0.004),          # ... in a cell that changes
    dict(n=90, box=7.0, tilt=0.2),                        # ... triclinic
    dict(n=90, box=7.0, bounds="pp pp ff"),               # ... with an open direction
    dict(n=400, box=13.0),                                # three cutoffs and more: a cell list per frame
    dict(n=400, box=(13.0, 11.0, 16.0), grow=0.004, tilt=0.15),
    dict(n=400, box=(13.0, 11.0, 4.0), bounds="pp pp ff"),
    dict(n=400, box=(13.0, 11.0, 16.0), bounds="ff pp ff"),
])
def test_averaged_rdf_of_a_file_matches_frame_by_frame(tmp_path, rng, monkeypatch, case):
    """TimeAveraging of CoordinationAnalysis reads a file's positions in large pieces and counts
    every frame's pairs in one compiled loop; the table and the first-shell numbers are those
    of the pipeline run frame by frame."""
    pytest.importorskip("numba")
    import ewald.kernels as kernels

    path = _rdf_dump(tmp_path / "a.dump", rng, **case)
    calls = []
    real = kernels.rdf_frames
    monkeypatch.setattr(kernels, "rdf_frames", lambda *a, **k: calls.append(1) or real(*a, **k))
    monkeypatch.setattr(TimeAveraging, "RDF_BLOCK_BYTES", 8 * case["n"] * 24)   # two reads: 8 frames, then 3
    fast = _averaged_rdf(path, start=1, step=1)
    assert len(calls) == 2
    slow = _averaged_rdf(path, start=1, step=1, fast=False, monkeypatch=monkeypatch)
    a, b = fast.tables["coordination-rdf[average]"], slow.tables["coordination-rdf[average]"]
    assert list(a) == list(b) and len(a) == 5                                   # r, g(r), 1-1, 1-2, 2-2
    assert np.asarray(b["g(r)"]).max() > 0.5
    for column in b:
        np.testing.assert_allclose(a[column], b[column], rtol=1e-10, atol=1e-12)
    keys = [k for k in slow.attributes if k.startswith("TimeAveraging.")]
    assert [k for k in fast.attributes if k.startswith("TimeAveraging.")] == keys
    for k in keys:
        if not isinstance(slow.attributes[k], str):
            assert fast.attributes[k] == pytest.approx(slow.attributes[k], rel=1e-9)


def test_averaged_rdf_goes_frame_by_frame_when_the_fast_path_does_not_apply(tmp_path, rng, monkeypatch):
    """A cutoff beyond half the cell (pairs with periodic images), a step above that removes
    atoms and a source without ``read_positions`` are averaged as before."""
    pytest.importorskip("numba")
    import ewald.kernels as kernels
    from ewald.modifiers import DeleteSelected

    path = _rdf_dump(tmp_path / "a.dump", rng, n=60, box=7.0)
    calls = []
    real = kernels.rdf_frames
    monkeypatch.setattr(kernels, "rdf_frames", lambda *a, **k: calls.append(1) or real(*a, **k))
    beyond = _averaged_rdf(path, cutoff=4.5)                       # 4.5 > 7 / 2
    removed = _averaged_rdf(path, SelectType([1]), DeleteSelected())
    assert not calls
    selected = _averaged_rdf(path, SelectType([1]))                # a selection changes nothing here
    assert len(calls) == 1
    monkeypatch.setattr(TimeAveraging, "_rdf_frames", lambda self, ctx: None)
    for got, args, kw in ((beyond, (), dict(cutoff=4.5)), (removed, (SelectType([1]), DeleteSelected()), {}),
                          (selected, (SelectType([1]),), {})):
        want = _averaged_rdf(path, *args, **kw)
        for column, values in want.tables["coordination-rdf[average]"].items():
            np.testing.assert_allclose(got.tables["coordination-rdf[average]"][column], values, rtol=1e-10, atol=1e-12)
    assert list(removed.tables["coordination-rdf[average]"]) == ["r", "g(r)", "g(r) 2-2"]


def test_rdf_frames_declines(rng):
    from ewald.kernels import RDF_ALL_PAIRS_MAX_ATOMS, rdf_frames

    pytest.importorskip("numba")
    pos, cells = rng.random((3, 30, 3)) * 8.0, np.tile(np.eye(3) * 8.0, (3, 1, 1))
    assert rdf_frames(pos, cells, True, 3.0, 20) is not None
    assert rdf_frames(pos, cells, True, 4.5, 20) is None                   # beyond half the cell
    assert rdf_frames(pos, cells, False, 4.5, 20) is not None              # ... which an open cell does not have
    assert rdf_frames(pos[:, :1], cells, True, 3.0, 20) is None            # one atom
    assert rdf_frames(pos, cells * 0.0, True, 3.0, 20) is None             # no cell
    many = rng.random((1, RDF_ALL_PAIRS_MAX_ATOMS + 1, 3)) * 8.0
    assert rdf_frames(many, cells[:1], True, 3.0, 20) is None              # too many for all pairs, too small for cells


@pytest.mark.parametrize("settings", [{}, dict(start=7, step=3), dict(stop=20, only_selected=True)])
@pytest.mark.parametrize("case", [dict(box=7.0), dict(box=(7.0, 8.0, 9.5), grow=0.004, tilt=0.2),
                                  dict(box=7.0, bounds="pp ff pp")])
def test_msd_below_unwrap_reads_the_file_in_pieces(tmp_path, rng, monkeypatch, case, settings):
    """UnwrapTrajectories above a trajectory step no longer sends every frame through the
    pipeline: the file is read in large pieces and unwrapped as the step does it (images counted
    from frame 0 in each frame's cell, also for a range that starts later or skips frames)."""
    from ewald.modifiers import UnwrapTrajectories
    from ewald.modifiers import trajectory as module

    path = _rdf_dump(tmp_path / "a.dump", rng, n=80, frames=40, **case)
    blocks = []
    real = module._unwrapped_block

    def spy(*args, **kwargs):
        blocks.append(real(*args, **kwargs))
        return blocks[-1]

    def msd(fast):
        monkeypatch.setattr(module, "_unwrapped_block", spy if fast else (lambda *a, **k: None))
        pipe = import_file(str(path))
        pipe.add(SelectType([1]))
        pipe.add(UnwrapTrajectories())
        pipe.add(MeanSquaredDisplacement(unwrapped=True, **settings))
        return pipe.compute(0).tables["msd"]

    fast, slow = msd(True), msd(False)
    assert len(blocks) == 1 and blocks[0] is not None
    wrapped = import_file(str(path)).source.read_positions(list(range(40)))["Position"]
    frames = range(40)[slice(settings.get("start", 0), settings.get("stop"), settings.get("step", 1))]
    assert np.abs(blocks[0]["Position"] - wrapped[list(frames)]).max() > 3.0      # atoms did cross the cell
    assert list(fast) == list(slow)
    for column in slow:
        np.testing.assert_allclose(fast[column], slow[column], rtol=1e-9, atol=1e-9)


def test_unwrapped_block_declines(tmp_path, rng, monkeypatch):
    from ewald.modifiers import trajectory as module

    path = _rdf_dump(tmp_path / "a.dump", rng, n=30, frames=6, box=7.0)
    pipe = import_file(str(path))
    first = pipe.compute(0)
    assert module._unwrapped_block(pipe.source, range(6), first) is not None
    monkeypatch.setattr(module, "UNWRAP_BLOCK_BYTES", 5 * 30 * 24)                # too large to hold
    assert module._unwrapped_block(pipe.source, range(6), first) is None
    assert module._unwrapped_block(pipe.source, range(5), first) is not None
    first.particles["Periodic Image"] = np.zeros((30, 3), dtype=np.int32)         # the file's own image counts
    assert module._unwrapped_block(pipe.source, range(5), first) is None


def test_steps_marked_reads_only_leave_the_particles_alone(cu_fcc, rng):
    """``reads_only`` promises that a step leaves count, order, positions, types, selection and
    cell as they are (trajectory steps below it then read the file in large pieces, without it):
    every built-in step that says so is run on a frame and held to it."""
    import inspect

    import ewald.modifiers as M
    from ewald.modifiers.trajectory import _TrajectoryModifier

    data = cu_fcc
    frames = []
    for k in range(3):
        d = data.copy()
        d.positions = data.positions + rng.normal(scale=0.05, size=data.positions.shape)
        d.particles["Selection"] = (np.arange(d.count) % 3 == 0).astype(np.int64)
        d.particles["Particle Identifier"] = np.arange(1, d.count + 1)
        frames.append(d)
    needs = {"ColorCoding": dict(property="Position.X"), "SpatialBinning": dict(property="Position.X"),
             "StructureFactor": dict(q_max=4.0, bins=20)}
    bonded = ("BondAngleDistribution", "BondLengthDistribution", "FindRings")
    checked = []
    for name in M.__all__:
        cls = getattr(M, name)
        if not (inspect.isclass(cls) and getattr(cls, "reads_only", False)) or issubclass(cls, _TrajectoryModifier) \
                or name in ("Modifier",):
            continue
        pipe = Pipeline(StaticSource([f.copy() for f in frames]))
        if name in bonded:
            pipe.add(M.CreateBonds(2.9))
        pipe.add(cls(**needs.get(name, {})))
        out = pipe.compute(1)
        np.testing.assert_array_equal(out.positions, frames[1].positions, err_msg=name)
        np.testing.assert_array_equal(out.types, frames[1].types, err_msg=name)
        np.testing.assert_array_equal(out["Selection"], frames[1]["Selection"], err_msg=name)
        np.testing.assert_array_equal(out["Particle Identifier"], frames[1]["Particle Identifier"], err_msg=name)
        np.testing.assert_array_equal(out.cell.matrix, frames[1].cell.matrix, err_msg=name)
        checked.append(name)
    assert {"CoordinationAnalysis", "CreateBonds", "CommonNeighborAnalysis", "PolyhedralTemplateMatching",
            "VoronoiAnalysis", "ClusterAnalysis", "BondAngleDistribution"} <= set(checked)
    assert len(checked) >= 20


def _averaged_angles(path, *above, fast=True, monkeypatch=None, cutoff=3.0, lower=0.0, bins=36, cosine=False,
                     partition="off", **settings):
    from ewald.modifiers import BondAngleDistribution, CreateBonds

    pipe = import_file(str(path))
    for step in above:
        pipe.add(step)
    pipe.add(CreateBonds(cutoff, lower_cutoff=lower))
    pipe.add(BondAngleDistribution(bins=bins, cosine_mode=cosine, partition=partition))
    pipe.add(TimeAveraging("table:bond-angle-distr", **settings))
    if not fast:
        monkeypatch.setattr(TimeAveraging, "_angle_frames", lambda self, ctx: None)
    return pipe.compute(0)


@pytest.mark.parametrize("case", [
    dict(n=90, box=7.0),
    dict(n=90, box=(7.0, 8.0, 9.5), grow=0.004),          # a cell that changes
    dict(n=90, box=7.0, tilt=0.2),                        # triclinic
    dict(n=90, box=7.0, bounds="pp pp ff"),               # an open direction
    dict(n=90, box=7.0, cosine=True),
    dict(n=90, box=7.0, lower=1.5, bins=180),
    dict(n=500, box=12.0),                                # three cutoffs wide: a cell list per frame
    dict(n=500, box=(12.0, 13.0, 15.0), tilt=0.2, grow=0.004),
    dict(n=500, box=12.0, bounds="pp pp ff", cosine=True),
])
def test_averaged_bond_angles_of_a_file_match_frame_by_frame(tmp_path, rng, monkeypatch, case):
    """TimeAveraging of CreateBonds + BondAngleDistribution reads a file's positions in large
    pieces and counts every frame's angles in one compiled loop; the histogram is the one of the
    pipeline run frame by frame."""
    pytest.importorskip("numba")
    import ewald.kernels as kernels

    options = {k: case.pop(k) for k in ("cosine", "lower", "bins") if k in case}
    path = _rdf_dump(tmp_path / "a.dump", rng, **case)
    calls = []
    real = kernels.bond_angle_frames
    monkeypatch.setattr(kernels, "bond_angle_frames", lambda *a, **k: calls.append(len(a[0])) or real(*a, **k))
    monkeypatch.setattr(TimeAveraging, "RDF_BLOCK_BYTES", 8 * case["n"] * 24)   # two reads: 8 frames, then 3
    fast = _averaged_angles(path, start=1, step=1, **options)
    assert calls == [1, 8, 3]                                  # the first frame as a check, then the reads
    slow = _averaged_angles(path, start=1, step=1, fast=False, monkeypatch=monkeypatch, **options)
    a, b = fast.tables["bond-angle-distr[average]"], slow.tables["bond-angle-distr[average]"]
    assert list(a) == list(b) == ["Cosine" if options.get("cosine") else "Angle", "Count"]
    np.testing.assert_array_equal(a[list(a)[0]], b[list(b)[0]])
    assert np.sum(b["Count"]) > 100
    assert np.sum(a["Count"]) == pytest.approx(np.sum(b["Count"]), rel=1e-12)
    np.testing.assert_allclose(a["Count"], b["Count"], rtol=1e-12, atol=1e-9)
    keys = [k for k in slow.attributes if k.startswith("TimeAveraging.")]
    assert [k for k in fast.attributes if k.startswith("TimeAveraging.")] == keys


def test_averaged_bond_angles_go_frame_by_frame_when_the_fast_path_does_not_apply(tmp_path, rng, monkeypatch):
    """Bond rules, a partitioned histogram, a cutoff beyond half the cell, a step that removes
    atoms and a second bond step are averaged as before."""
    pytest.importorskip("numba")
    import ewald.kernels as kernels
    from ewald.modifiers import BondAngleDistribution, CreateBonds, DeleteSelected

    path = _rdf_dump(tmp_path / "a.dump", rng, n=60, box=7.0)
    calls = []
    real = kernels.bond_angle_frames
    monkeypatch.setattr(kernels, "bond_angle_frames", lambda *a, **k: calls.append(1) or real(*a, **k))
    cases = [((), dict(cutoff=4.5)),                                   # 4.5 > 7 / 2
             ((), dict(partition="particle_type")),
             ((SelectType([1]), DeleteSelected()), {}),
             ((CreateBonds(2.0),), {})]                                 # bonds of two steps
    got = [_averaged_angles(path, *above, **kw) for above, kw in cases]
    pipe = import_file(str(path))
    pipe.add(CreateBonds(mode="pairwise", pairs=[("1", "2", 3.0)]))
    pipe.add(BondAngleDistribution(bins=36))
    pipe.add(TimeAveraging("table:bond-angle-distr"))
    rules = pipe.compute(0)
    assert not calls
    selected = _averaged_angles(path, SelectType([1]))               # a selection changes nothing here
    assert len(calls) == 2                                           # the first frame as a check, one read
    monkeypatch.setattr(TimeAveraging, "_angle_frames", lambda self, ctx: None)
    for have, (above, kw) in zip(got + [selected], cases + [((SelectType([1]),), {})]):
        want = _averaged_angles(path, *above, **kw)
        assert list(have.tables["bond-angle-distr[average]"]) == list(want.tables["bond-angle-distr[average]"])
        for column, values in want.tables["bond-angle-distr[average]"].items():
            np.testing.assert_allclose(have.tables["bond-angle-distr[average]"][column], values, rtol=1e-12, atol=1e-9)
    assert rules.tables["bond-angle-distr[average]"]["Count"].sum() > 0


def test_bond_angle_frames_declines(rng):
    pytest.importorskip("numba")
    import ewald.kernels as kernels

    x = rng.random((3, 20, 3)) * 8.0
    cells = np.broadcast_to(np.eye(3) * 8.0, (3, 3, 3))
    pbc = np.ones(3, bool)
    assert kernels.bond_angle_frames(x, cells, pbc, 3.0).shape == (180,)
    assert kernels.bond_angle_frames(x, cells, pbc, 4.5) is None                    # beyond half the cell
    assert kernels.bond_angle_frames(x, cells, ~pbc, 4.5) is not None               # open: no images
    assert kernels.bond_angle_frames(x[:, :1], cells, pbc, 3.0) is None             # one atom
    assert kernels.bond_angle_frames(x, cells * 0.0, pbc, 3.0) is None              # no volume
    assert kernels.bond_angle_frames(x[:0], cells[:0], pbc, 3.0) is None
    big = rng.random((1, kernels.RDF_ALL_PAIRS_MAX_ATOMS + 1, 3)) * 8.0
    assert kernels.bond_angle_frames(big, cells[:1], pbc, 3.0) is None              # too many for all pairs
    assert kernels.bond_angle_frames(big * 100, cells[:1] * 100, pbc, 3.0) is not None   # a cell list
    assert kernels.bond_angle_frames(np.zeros((1, kernels.RDF_FRAMES_MAX_ATOMS + 1, 3)), cells[:1] * 1000, pbc,
                                     3.0) is None


@pytest.mark.parametrize("pbc", [(True, True, True), (True, True, False), (False, False, False)])
@pytest.mark.parametrize("cosine", [False, True])
def test_bond_angle_frames_cell_list_matches_all_pairs(rng, pbc, cosine):
    """Cells three cutoffs wide are searched with a cell list per frame; the histogram is the one
    of visiting every pair (an angle that lands on a bin edge may move by one bin)."""
    pytest.importorskip("numba")
    import ewald.kernels as kernels

    frames, n = 5, 600
    cells = np.array([[[12.0 + f * 0.1, 0, 0], [1.5, 13.0, 0], [0, 0.8, 14.0]] for f in range(frames)])
    frac = rng.random((frames, n, 3))
    positions = np.einsum("fni,fij->fnj", frac, cells)
    pbc = np.array(pbc)
    args = (np.ascontiguousarray(np.einsum("fni,fij->fnj", positions, np.linalg.inv(cells))), cells, pbc, 3.0,
            0.5, 90, cosine)
    every, listed = np.zeros((4, 90)), np.zeros((4, 90))
    kernels._angle_frames(*args, every)
    widths = np.abs(np.linalg.det(cells))[:, None] / np.stack(
        [np.linalg.norm(np.cross(cells[:, 1], cells[:, 2]), axis=1), np.linalg.norm(np.cross(cells[:, 2], cells[:, 0]),
         axis=1), np.linalg.norm(np.cross(cells[:, 0], cells[:, 1]), axis=1)], axis=1)
    kernels._angle_frames_cells(args[0], cells, np.ascontiguousarray(widths), *args[2:], listed)
    a, b = every.sum(0), listed.sum(0)
    assert a.sum() > 10000 and a.sum() == b.sum()
    assert np.abs(a - b).sum() <= 4
    got = kernels.bond_angle_frames(positions, cells, pbc, 3.0, 90, cosine, 0.5)
    np.testing.assert_array_equal(got, b)
