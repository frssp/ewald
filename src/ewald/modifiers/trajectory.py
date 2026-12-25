"""Trajectory modifiers: analyses that read every frame of a range, not just the current one.

They evaluate the pipeline above themselves at each frame (``ctx.input_frame``), so upstream
selections and transformations apply, and read one frame at a time, so the lazy LAMMPS dump
and XDATCAR readers stay lazy. The result is cached on the modifier and reused at every frame
until a parameter, an upstream modifier or the source changes.
"""
from __future__ import annotations

from itertools import chain

import numpy as np

from ..kernels import (_per_type, autocorrelation_fft, average_tables, collect_trajectory, diffusion_fit,
                       finite_difference_velocities, fit_lags, green_kubo, msd_curves, msd_curves_binned,
                       path_statistics, unwrap, unwrap_images, unwrap_unless, vibrational_dos)
from ..kernels import LONG_STEP, resample_even, warn_long_steps
from ..outputs import Output
from ..pipeline import Modifier


SHARED_TRAJECTORY_BYTES = 512 * 2**20   # a stacked trajectory up to this size is kept for the next step


def _keeps_positions(m) -> bool:
    """True when step ``m`` leaves every particle where it is: it only reads (``reads_only``)
    or only changes 'Selection' (``selects_only``). The trajectory steps read the selection
    from the first frame of their range through the pipeline, so a selection step above never
    needs the other frames to go through it."""
    return not m.enabled or bool(getattr(m, "reads_only", False) or getattr(m, "selects_only", False))


class _TrajectoryModifier(Modifier):
    start: int = 0
    stop: int | None = None
    step: int = 1
    #: True for a step that leaves the particles it reads as they are (count, order, positions,
    #: velocities, types, selection, cell) and only adds results: see ``_shared_key``.
    reads_only: bool = False

    def _frames(self, ctx) -> range:
        from ..kernels import _frame_range

        return _frame_range(ctx.pipeline, self.start, self.stop, self.step)

    def _cached(self, ctx, compute):
        key = (ctx.upstream_key(), repr(self))
        cache = self.__dict__.get("_result")
        if cache is None or cache[0] != key:
            # also by content, for this step in a new pipeline running the same cells (Run all)
            cache = (key, ctx.shared(("trajectory", type(self).__qualname__, key), compute))
            self._result = cache
        return cache[1]

    def _input(self, ctx, only_selected: bool = False, properties=("Position",)):
        """Stacked trajectory of the frame range; ``only_selected`` keeps the particles
        selected in the first frame of the range (all of them if nothing is selected)."""
        frames = self._frames(ctx)
        first = _real(ctx.input_frame(frames[0]))
        ids = idx = None
        if only_selected and "Selection" in first:
            idx = np.nonzero(np.asarray(first["Selection"]) != 0)[0]
            if "Particle Identifier" in first:
                ids, idx = np.asarray(first["Particle Identifier"])[idx], None
        key = self._shared_key(ctx, frames, properties, ids, idx)
        shared = ctx.pipeline.__dict__.setdefault("_trajectories", {})
        with ctx.pipeline._cache_lock:
            hit = shared.get(key)
        if hit is not None:
            return dict(hit)   # the step above read the same frames (msd, then vacf): not again
        traj = self._read_positions(ctx, frames, first, properties, ids, idx)
        if traj is None:
            rest = (_real(d) for d in ctx.input_frames(frames[1:]))
            traj = collect_trajectory(chain([first], rest), properties, particle_ids=ids, indices=idx)
        if sum(getattr(v, "nbytes", 0) for v in traj.values()) <= SHARED_TRAJECTORY_BYTES:
            for v in traj.values():
                if isinstance(v, np.ndarray):
                    v.flags.writeable = False   # shared from here on: steps build new arrays
            with ctx.pipeline._cache_lock:
                shared.clear()                  # one trajectory: the next step's, or a new range
                shared[key] = traj
        return dict(traj)

    def _read_positions(self, ctx, frames, first, properties, ids, idx) -> dict | None:
        """:func:`collect_trajectory` of the positions straight from the file
        (``source.read_positions``: a few large reads instead of one frame at a time through the
        pipeline), when nothing above changes them (every step above is ``reads_only`` or
        ``selects_only``) or the one step that does is :class:`UnwrapTrajectories`, whose
        result :func:`_unwrapped_block` computes for all frames at once. None when that does
        not hold or the reader cannot; the caller then goes frame by frame."""
        source = ctx.pipeline.source
        mods = ctx.pipeline.modifiers[:ctx.modifier_index]
        moving = [m for m in mods if not _keeps_positions(m)]
        if tuple(properties) != ("Position",) or not hasattr(source, "read_positions") \
                or any(type(m) is not UnwrapTrajectories for m in moving) or len(moving) > 1:
            return None
        if moving and first.cell.is_valid and first.cell.pbc.any():
            block = _unwrapped_block(source, frames, first, ctx.check_cancel)
        else:   # (an UnwrapTrajectories step without a periodic cell changes nothing)
            block = source.read_positions(list(frames), ctx.check_cancel)
        if block is None or block["Position"].shape[1:] != (first.count, 3) \
                or not np.allclose(block["Position"][0], first.positions, rtol=0, atol=1e-6):
            return None   # not the particles the pipeline gives (a step above changed them after all)
        if "Particle Identifier" in first:
            have = np.asarray(first["Particle Identifier"])
            want = np.unique(have if ids is None else ids)
            order = np.argsort(have, kind="stable")
            at = np.clip(np.searchsorted(have[order], want), 0, max(len(have) - 1, 0))
            if len(have) == 0 or np.any(have[order][at] != want):
                return None
            take, ident = order[at], want
        else:
            take = np.arange(first.count) if idx is None else np.asarray(idx)
            ident = None
        out = {"Position": block["Position"][:, take], "types": np.asarray(first.types)[take],
               "Particle Identifier": ident, "Index": take, "cells": block["cells"],
               "pbc": first.cell.pbc.copy(), "Timestep": block["Timestep"]}
        if moving and first.cell.is_valid and first.cell.pbc.any():
            # unwrapped by the step above: image counts of 0 tell the analysis not to unwrap them
            # again (by minimum image, which would fold back the jumps of a sparse dump)
            out["Periodic Image"] = np.broadcast_to(np.zeros((1, 1, 3), np.int8), out["Position"].shape)
        elif "Periodic Image" in first:   # ix iy iz of wrapped x y z: unwrap with them
            if "Periodic Image" not in block:
                return None   # frame by frame, which stacks them
            out["Periodic Image"] = np.asarray(block["Periodic Image"])[:, take]
        return out

    def _shared_key(self, ctx, frames, properties, ids, idx) -> tuple:
        """What the stacked trajectory depends on. Steps above that only read the frames
        (``reads_only``: they add tables, attributes and properties of their own) do not count
        when positions or velocities are stacked, so analyses added one after the other share
        one pass over the file; nor do selection steps (``selects_only``): the selection a step
        keeps is in ``pick``."""
        plain = set(properties) <= {"Position", "Velocity"}
        mods = ctx.pipeline.modifiers[:ctx.modifier_index]
        above = tuple((type(m).__name__, repr(m)) for m in mods
                      if m.enabled and not (plain and _keeps_positions(m)))
        pick = None if ids is None and idx is None else np.asarray(ids if ids is not None else idx).tobytes()
        return (id(ctx.pipeline.source), ctx.pipeline.num_frames, above, (frames.start, frames.stop, frames.step),
                tuple(properties), ids is not None, pick)

    def _tpf(self) -> float:
        """The time per stored frame: ``time_per_frame``, else the mean time between the
        ``frame_times`` (frames unevenly spaced in time are resampled onto that spacing,
        :meth:`_even`), else 0 (frame lags)."""
        tpf = getattr(self, "time_per_frame", 0.0) or 0.0
        times = getattr(self, "frame_times", None)
        if not tpf > 0 and times is not None and len(times) >= 2:
            return float(times[-1] - times[0]) / (len(times) - 1)
        return tpf

    def _dt(self):
        """Time between analyzed frames, and whether it is a real time (else frames)."""
        tpf = self._tpf()
        return (tpf * self.step, True) if tpf > 0 else (float(self.step), False)

    def _uneven(self, ctx):
        """The time of every analyzed frame from ``frame_times``, or None when the step has none
        (or a ``time_per_frame``, which goes first)."""
        times = getattr(self, "frame_times", None)
        if times is None or (getattr(self, "time_per_frame", 0.0) or 0.0) > 0:
            return None
        frames = list(self._frames(ctx))
        if len(times) <= frames[-1]:
            raise ValueError(f"{type(self).__name__}: frame_times has {len(times)} times, the trajectory "
                             f"is read up to frame {frames[-1]}")
        t = np.asarray(times, dtype=float)[frames]
        if np.any(np.diff(t) <= 0):
            raise ValueError(f"{type(self).__name__}: frame_times must increase from frame to frame")
        return t if len(t) > 1 else None

    def _clock(self, ctx):
        """The time of every analyzed frame after the first one: its own with ``frame_times``."""
        t = self._uneven(ctx)
        return np.arange(len(self._frames(ctx))) * self._dt()[0] if t is None else t - t[0]

    def _binned_note(self, ctx) -> str:
        """The ``.choices`` line of lags binned by time (empty without ``frame_times``)."""
        if self._uneven(ctx) is None:
            return ""
        return (f"frames unevenly spaced in time (frame_times): pairs of frames binned by their time "
                f"difference, bins {self._dt()[0]:.4g} wide (the mean spacing)")

    def _even(self, ctx, values, backend=None):
        """``values`` (one row per analyzed frame) resampled onto evenly spaced times when the
        step has ``frame_times`` (:func:`ewald.kernels.resample_even`, linear between stored
        frames): lags in time, not in frames, for a variable time step. As they are otherwise."""
        t = self._uneven(ctx)
        if t is None:
            return values
        host = backend.to_numpy(values) if backend is not None else np.asarray(values)
        _, out = resample_even(t, host, self._dt()[0])
        return backend.xp.asarray(out) if backend is not None else out

    def _resampled_note(self) -> str:
        """The ``.choices`` line of resampled ``frame_times`` (empty without them)."""
        times = getattr(self, "frame_times", None)
        if times is None or (getattr(self, "time_per_frame", 0.0) or 0.0) > 0:
            return ""
        return (f"frames unevenly spaced in time (frame_times) resampled linearly onto even times "
                f"{self._dt()[0]:.4g} apart (their mean spacing)")

    def _style(self, data):
        """The unit system of ``data`` (:func:`ewald.units.system`), else the one the run's input
        files named when a verb made this step (``_time_style``: "lj" for a reduced-units run)."""
        from ..units import system

        return system(data) or getattr(self, "_time_style", None)

    def _time_unit(self, data) -> str:
        """What ``time_per_frame`` and the time axes are in: ps, τ (LAMMPS lj) or frame lags."""
        from ..units import time_unit

        return time_unit(self._tpf(), self._style(data))

    def _label_units(self, data, tables=(), times=(), per_time=(), length2=True):
        """Record in ``data.units`` (:mod:`ewald.units`) what the time axes of ``tables`` and the
        attributes ``times`` are in (ps, or frame lags without ``time_per_frame``) and the unit of
        the rates ``per_time`` (length squared per time when ``length2``, else per time). Labels
        only: the numbers stay as computed."""
        from ..units import per_time as per, unit

        tpf = self._tpf()
        style = self._style(data)
        for table in tables:
            data.units[(table, "Time")] = self._time_unit(data)
        for name in times:
            data.units[name] = self._time_unit(data)
        rate = per(unit("length^2", style) if length2 else "1", tpf, style)
        for name in per_time:
            data.units[name] = rate


#: Most bytes of positions :func:`_unwrapped_block` reads (every frame from 0 to the last one asked for).
UNWRAP_BLOCK_BYTES = 1 << 30


def _unwrapped_block(source, frames, first, check=None) -> dict | None:
    """``source.read_positions(frames)`` as an :class:`UnwrapTrajectories` step gives the
    positions: each frame's wrapped positions plus the cell vectors times the periodic images
    the particle has crossed since frame 0, counted between consecutive stored frames in the
    later frame's cell. All frames from 0 are read for that, also when ``frames`` starts later
    or skips some. When the frames carry image counts of their own ('Periodic Image', a LAMMPS
    dump's ``ix iy iz``: the step uses those) and the reader gives them, only ``frames`` are
    read and shifted by them, exactly as the step does. None when the reader cannot, or the
    block would be too large."""
    if "Periodic Image" in first:
        block = source.read_positions(list(frames), check)
        if block is None or "Periodic Image" not in block:
            return None
        cells = np.asarray(block["cells"], dtype=float)
        return {"Position": unwrap_images(block["Position"], block["Periodic Image"], cells, first.cell.pbc),
                "cells": cells, "Timestep": np.asarray(block["Timestep"])}
    last = frames[-1]
    if (last + 1) * first.count * 24 > UNWRAP_BLOCK_BYTES:
        return None
    block = source.read_positions(list(range(last + 1)), check)
    if block is None:
        return None
    x, cells = block["Position"], np.asarray(block["cells"], dtype=float)
    pbc = first.cell.pbc.astype(np.int64)
    out = np.array(x, dtype=float)
    images = np.zeros(x.shape[1:], dtype=np.int64)
    piece = max(1, (64 << 20) // max(x.shape[1] * 24, 1))     # frames per pass: temporaries of 64 MB
    long = 0
    for a in range(1, len(x), piece):
        if check is not None:
            check()
        b = min(a + piece, len(x))
        frac = np.einsum("tni,tij->tnj", x[a:b] - x[a - 1:b - 1], np.linalg.inv(cells[a:b]))
        crossed = np.round(frac)
        long += int(np.count_nonzero(np.any(np.abs(frac - crossed)[..., pbc != 0] > LONG_STEP, axis=-1)))
        counts = images[None] - np.cumsum(crossed.astype(np.int64) * pbc, axis=0)
        images = counts[-1]
        out[a:b] += np.einsum("tni,tij->tnj", counts.astype(float), cells[a:b])
    warn_long_steps(long, len(x) - 1, x.shape[1])
    pick = np.asarray(frames)
    return {"Position": out[pick], "cells": cells[pick], "Timestep": np.asarray(block["Timestep"])[pick]}


def _real(data):
    """``data`` without the see-through copies an :class:`OverlayFrames` step above appended."""
    if "Overlay Frame" not in data:
        return data
    copy = np.asarray(data["Overlay Frame"]) >= 0
    return data.delete(copy) if copy.any() else data


def _scatter_to_frame(data, traj, values, fill=0.0):
    """Per-particle ``values`` (in the order of a :func:`collect_trajectory` result ``traj``)
    placed onto the particles of ``data``: by identifier when there are identifiers, else by
    index in the first analyzed frame."""
    out = np.full((data.count,) + values.shape[1:], fill, dtype=float)
    ids = traj["Particle Identifier"]
    if ids is None or "Particle Identifier" not in data:
        index = np.asarray(traj["Index"])
        ok = index < data.count
        out[index[ok]] = values[ok]
        return out
    here = np.asarray(data["Particle Identifier"])
    if len(ids) == 0:
        return out
    pos = np.clip(np.searchsorted(ids, here), 0, len(ids) - 1)
    hit = ids[pos] == here
    out[hit] = values[pos[hit]]
    return out


class MeanSquaredDisplacement(_TrajectoryModifier):
    """Time-averaged mean squared displacement over a frame range and the diffusion coefficient.

    Positions are unwrapped across periodic boundaries (skip with ``unwrapped=True`` for LAMMPS
    ``xu yu zu``) and matched by 'Particle Identifier'. Every frame is a time origin (FFT
    algorithm). Writes ``tables['msd']`` with ``Time``, ``MSD``, per-type ``MSD <type>`` and the
    Einstein fit ``MSD fit``, and attributes ``MeanSquaredDisplacement.diffusion_coefficient``
    (``.<type>`` per type) from a linear fit over ``fit_range`` (fraction of the lags), or over
    the lags between ``fit_time=(t0, t1)`` (units of ``time_per_frame``, frames without it) when
    given: use it to compare runs of different length, whose fractions are different times.
    ``.fit_start`` and ``.fit_end`` are the first and last lag time of the fit, and
    ``.choices`` says them in words (:mod:`ewald.choices`).
    ``time_per_frame`` is the time between stored frames (e.g. ps, giving D in A^2/ps;
    1 A^2/ps = 1e-4 cm^2/s); 0 reports lags in frames. Frames stored unevenly in time (a
    variable time step, LAMMPS ``fix dt/reset`` with a dump every N steps) take ``frame_times``
    instead, the time of every stored frame from frame 0 (:func:`ewald.run_info` gives them;
    the ``msd`` verb passes them): pairs of frames are averaged by their time difference, in
    bins of the mean spacing, and ``Time`` is each bin's mean, so lags are times, not frame
    counts (the spread of times in a bin makes ballistic motion up to 9 % too large at the first lag). ``subtract_drift`` removes the
    center-of-mass motion; ``only_selected`` uses the particles selected at frame ``start``.
    ``by_axis`` adds the MSD along x, y and z of each column (``MSD x``, ``MSD Li z``, ...) and
    their one-dimensional diffusion coefficients (``.x``, ``.Li.z``, slope/2): how anisotropic the
    diffusion is, e.g. Li moving in a plane or along a channel only.
    Also writes the particle property 'MSD': each particle's own time-averaged MSD (A^2), averaged
    over the lags of ``fit_range``, so the atoms with the largest MSD are
    ``ExpressionSelection("ParticleType == 'Li'", top=5, by="MSD")`` (0 for untraced particles).
    """

    outputs = (
        Output("table", "msd", "MSD against lag time",
               columns=(("Time", "ps"), ("MSD", "Å^2"), "MSD <type>", "MSD fit", "MSD <axis>", "MSD <type> <axis>")),
        Output("attribute", "{step}.diffusion_coefficient", "D of the linear (Einstein) fit", unit="Å^2/ps"),
        Output("attribute", "{step}.diffusion_coefficient.<type>", "D per particle type", unit="Å^2/ps"),
        Output("attribute", "{step}.diffusion_coefficient.<axis>", "1D D along x, y, z (also .<type>.<axis>)",
               unit="Å^2/ps", when="by_axis=True"),
        Output("attribute", "{step}.fit_start", "first lag of the fit", unit="ps"),
        Output("attribute", "{step}.fit_end", "last lag of the fit", unit="ps"),
        Output("property", "MSD", "each particle's own MSD over the fit lags", unit="Å^2"),
    )

    reads_only = True

    def __init__(self, start: int = 0, stop: int | None = None, step: int = 1, time_per_frame: float = 0.0,
                 fit_range: tuple = (0.2, 0.8), by_type: bool = True, unwrapped: bool = False,
                 subtract_drift: bool = False, only_selected: bool = False, by_axis: bool = False,
                 fit_time: tuple | None = None, frame_times: list | None = None):
        self.start = start
        self.stop = stop
        self.step = step
        self.time_per_frame = time_per_frame
        self.fit_range = fit_range
        self.by_type = by_type
        self.unwrapped = unwrapped
        self.subtract_drift = subtract_drift
        self.only_selected = only_selected
        self.by_axis = by_axis
        self.fit_time = fit_time
        self.frame_times = frame_times

    def modify(self, data, ctx):
        table, attrs, traj, per_particle = self._cached(ctx, lambda: self._compute(ctx))
        data.tables["msd"] = dict(table)
        data.attributes.update(attrs)
        self._label_units(data, ["msd"], ["MeanSquaredDisplacement.fit_start", "MeanSquaredDisplacement.fit_end"],
                          [a for a in attrs if ".diffusion_coefficient" in a])
        data.particles["MSD"] = _scatter_to_frame(data, traj, per_particle)
        if "MeanSquaredDisplacement.fit_start" in attrs:
            from .. import choices

            unit = self._time_unit(data)
            choices.note(data.attributes, "MeanSquaredDisplacement",
                         choices.window(attrs["MeanSquaredDisplacement.fit_start"], attrs["MeanSquaredDisplacement.fit_end"],
                                        unit, choices.fit_how(self.fit_range, getattr(self, "fit_time", None))),
                         self._binned_note(ctx) or choices.time_per_frame(self.time_per_frame, unit))

    def _compute(self, ctx):
        be = ctx.backend
        traj = self._input(ctx, self.only_selected)
        x = traj["Position"]
        x = unwrap_unless(x, traj["cells"], traj["pbc"], self.unwrapped, be, type(self).__name__,
                          images=traj.get("Periodic Image"))
        if self.subtract_drift:
            x = x - x.mean(axis=1, keepdims=True)
        dt, _ = self._dt()
        names = np.unique(traj["types"])
        groups = {str(t): np.nonzero(traj["types"] == t)[0] for t in names} if self.by_type and len(names) > 1 else {}
        fit_time = getattr(self, "fit_time", None)
        times = self._uneven(ctx)

        def window(time):
            return fit_lags(len(time), self.fit_range, time, fit_time) if len(time) > 2 else slice(1, None)

        # one pass gives the total, each type, each axis and every particle's own
        if times is None:
            time = np.arange(x.shape[0]) * dt
            curves, per_particle = msd_curves(x, groups, window(time) if len(time) > 2 else None, be)
        else:
            time, curves, per_particle = msd_curves_binned(x, times, dt, groups, window if len(times) > 2 else None, be)
        table = {"Time": time, "MSD": curves[None].sum(axis=1)}
        for t in groups:
            table[f"MSD {t}"] = curves[t].sum(axis=1)
        if getattr(self, "by_axis", False):
            for col, key in [("MSD", None)] + [(f"MSD {t}", t) for t in groups]:
                for k, axis in enumerate("xyz"):
                    table[f"{col} {axis}"] = curves[key][:, k]
        attrs = {}
        name = "MeanSquaredDisplacement.diffusion_coefficient"
        for col in [c for c in table if c.startswith("MSD")]:
            dims = 1 if col[-2:] in (" x", " y", " z") else 3
            d, icpt, (t0, t1) = diffusion_fit(table["Time"], table[col], self.fit_range, dims, fit_time)
            attrs[name + col[3:].replace(" ", ".")] = d
            if col == "MSD":
                table["MSD fit"] = 6.0 * d * table["Time"] + icpt
                attrs["MeanSquaredDisplacement.fit_start"], attrs["MeanSquaredDisplacement.fit_end"] = t0, t1
        index = {k: traj[k] for k in ("Particle Identifier", "Index")}
        return table, attrs, index, per_particle


class VelocityAutocorrelation(_TrajectoryModifier):
    """Velocity autocorrelation function and the Green-Kubo diffusion coefficient.

    ``velocities``: 'property' uses 'Velocity' (LAMMPS ``vx vy vz``), 'positions' differentiates
    unwrapped positions (XDATCAR), 'auto' picks the property when present. Writes
    ``tables['vacf']`` with ``Time``, ``VACF``, ``VACF (normalized)``, per-type ``VACF <type>`` and
    the running integral ``D(t)`` = (1/3) int VACF dt, and the attribute
    ``VelocityAutocorrelation.diffusion_coefficient``: ``D(t)`` averaged over the second half of
    ``0 .. max_lag_fraction`` of the lags, and ``.choices`` (where the velocities came from, the
    averaging window; :mod:`ewald.choices`). Also writes the vibrational density of states,
    the cosine transform of the VACF (:func:`ewald.kernels.vibrational_dos`), as
    ``tables['vdos']``: ``Frequency`` (THz with ``time_per_frame`` in ps; cycles per frame
    without it), ``Wavenumber`` (cm$^{-1}$, with ps), ``VDOS`` and per-type ``VDOS <type>``,
    each of unit area, and the attribute ``VelocityAutocorrelation.vdos_peak`` (frequency of the
    highest peak). ``vdos_window`` is how much of the VACF is transformed, in the units of
    ``time_per_frame`` (frames without it); None takes a quarter of the lags up to
    ``max_lag_fraction`` (the whole of them made a 20 ps Cu run a forest of noise peaks). It is
    tapered to zero there: a shorter window gives smoother, broader peaks (resolution about
    1 / window). From a Velocity property whose unit is known
    (:func:`ewald.units.property_unit`: vaspout.h5 Å/fs, a LAMMPS dump's unit style) ``D`` is
    in that length squared per that time (Å$^2$/fs for vaspout.h5), with the time axis in ps
    as ``time_per_frame``; the velocities are used as read. ``frame_times`` (the time of every
    stored frame, for frames unevenly spaced in time) resamples the velocities linearly onto even
    times of their mean spacing.
    """

    outputs = (
        Output("table", "vacf", columns=(("Time", "ps"), "VACF", "VACF (normalized)", "VACF <type>", ("D(t)", "Å^2/ps"))),
        Output("table", "vdos", "vibrational DOS, unit area",
               columns=(("Frequency", "THz"), ("Wavenumber", "cm^-1"), "VDOS", "VDOS <type>")),
        Output("attribute", "{step}.diffusion_coefficient", "Green-Kubo D", unit="Å^2/ps"),
        Output("attribute", "{step}.vdos_peak", "frequency of the highest VDOS peak", unit="THz"),
    )

    reads_only = True

    def __init__(self, start: int = 0, stop: int | None = None, step: int = 1, time_per_frame: float = 0.0,
                 velocities: str = "auto", by_type: bool = True, max_lag_fraction: float = 0.5,
                 only_selected: bool = False, vdos_window: float | None = None, frame_times: list | None = None):
        self.start = start
        self.stop = stop
        self.step = step
        self.time_per_frame = time_per_frame
        self.velocities = velocities
        self.by_type = by_type
        self.max_lag_fraction = max_lag_fraction
        self.only_selected = only_selected
        self.vdos_window = vdos_window
        self.frame_times = frame_times

    def modify(self, data, ctx):
        table, attrs = self._cached(ctx, lambda: self._compute(ctx))
        attrs = dict(attrs)
        vdos = attrs.pop("_vdos", None)
        source, velocity_unit, d_unit = attrs.pop("_source", None), attrs.pop("_velocity_unit", None), \
            attrs.pop("_d_unit", None)
        data.tables["vacf"] = dict(table)
        data.attributes.update(attrs)
        self._note_choices(data, table, source)
        positions = source == "positions"
        self._label_units(data, ["vacf"], per_time=list(attrs) if positions else ())
        if positions:
            data.units[("vacf", "D(t)")] = data.units["VelocityAutocorrelation.diffusion_coefficient"]
        elif d_unit is not None:
            # from a Velocity property D is in the property's length squared per its time unit
            # (vaspout.h5: Å/fs, so Å²/fs), the time axis in ps: labels, the velocities as read
            data.units["VelocityAutocorrelation.diffusion_coefficient"] = data.units[("vacf", "D(t)")] = d_unit
        if velocity_unit is not None:
            squared = f"({velocity_unit})$^2$"
            for col in table:
                if col.startswith("VACF") and "normalized" not in col:
                    data.units[("vacf", col)] = squared
        if vdos is not None:
            from ..units import FRAMES

            vdos = dict(vdos)
            unit = self._time_unit(data)
            if unit == "ps":
                vdos = {"Frequency": vdos["Frequency"], "Wavenumber": vdos["Frequency"] * 33.35641, **
                        {k: v for k, v in vdos.items() if k != "Frequency"}}
                data.units[("vdos", "Wavenumber")] = "cm$^{-1}$"
            data.tables["vdos"] = vdos
            data.units[("vdos", "Frequency")] = "THz" if unit == "ps" else \
                ("1/frame" if unit == FRAMES else f"1/{unit}")
            data.units["VelocityAutocorrelation.vdos_peak"] = data.units[("vdos", "Frequency")]

    def _note_choices(self, data, table, source):
        """Where the velocities came from and the window D was averaged over (:mod:`ewald.choices`)."""
        from .. import choices

        t = np.asarray(table["Time"])
        if len(t) < 2 or source not in ("property", "positions"):
            return
        hi = max(2, int(self.max_lag_fraction * len(t)))
        unit = self._time_unit(data)
        how = {"property": "from the 'Velocity' property", "positions": "from finite differences of unwrapped positions"}
        choices.note(data.attributes, "VelocityAutocorrelation",
                     f"velocities {how[source]}" + (" (velocities='auto')" if self.velocities == "auto" else ""),
                     f"D averaged over D(t) at {t[hi // 2]:.3g}-{t[min(hi, len(t)) - 1]:.3g} {unit} "
                     f"(max_lag_fraction {self.max_lag_fraction:g})",
                     f"VDOS from the VACF up to {t[self._vdos_lags(len(t)) - 1]:.3g} {unit}"
                     + (" (vdos_window=None: a quarter of that window)" if getattr(self, "vdos_window", None) is None else ""),
                     self._resampled_note() or choices.time_per_frame(self.time_per_frame, unit))

    def _vdos_lags(self, n: int) -> int:
        """How many VACF lags (of ``n``) the vibrational DOS transforms."""
        hi = max(2, int(self.max_lag_fraction * n))
        w = getattr(self, "vdos_window", None)
        lags = max(2, hi // 4) if w is None else max(2, int(round(w / self._dt()[0])))
        return min(lags, n)

    def _compute(self, ctx):
        be = ctx.backend
        source = self.velocities
        if source == "auto":
            source = "property" if "Velocity" in ctx.input_frame(self._frames(ctx)[0]) else "positions"
        self._velocity_source = source
        dt, _ = self._dt()
        extra = {"_source": source}
        scale = 1.0   # time axis -> the velocities' time unit, for the Green-Kubo integral
        if source == "property":
            from ..units import FRAMES, TIME_IN_PS, property_unit

            first = ctx.input_frame(self._frames(ctx)[0])
            vu = property_unit(first, "Velocity")
            axis = self._time_unit(first)
            if vu is not None and "/" in vu:
                extra["_velocity_unit"] = vu
                length, vt = vu.split("/", 1)
                if axis != FRAMES and (vt == axis or (vt in TIME_IN_PS and axis in TIME_IN_PS)):
                    scale = 1.0 if vt == axis else TIME_IN_PS[axis] / TIME_IN_PS[vt]
                    extra["_d_unit"] = f"{length}$^2$/{vt}"
            traj = self._input(ctx, self.only_selected, ("Velocity",))
            v = self._even(ctx, traj["Velocity"], be)
        elif source == "positions":
            traj = self._input(ctx, self.only_selected)
            x = unwrap(traj["Position"], traj["cells"], traj["pbc"], be, images=traj.get("Periodic Image"))
            v = finite_difference_velocities(self._even(ctx, x, be), dt, be)
        else:
            raise ValueError(f"velocities must be 'auto', 'property' or 'positions', not {self.velocities!r}")
        c = autocorrelation_fft(v, be)
        if len(c) == 0:
            raise ValueError("need at least two frames to differentiate positions")
        t = np.arange(len(c)) * dt
        table = {"Time": t, "VACF": c, "VACF (normalized)": c / c[0] if c[0] != 0 else c * 0.0}
        if self.by_type:
            _per_type(autocorrelation_fft, v, traj["types"], be, "VACF", table)
        running = green_kubo(t * scale, c)
        table["D(t)"] = running
        hi = max(2, int(self.max_lag_fraction * len(running)))
        d = float(np.mean(running[hi // 2:hi])) if len(running) > 1 else float("nan")
        attrs = {"VelocityAutocorrelation.diffusion_coefficient": d, **extra}
        if len(t) > 2:
            window = self._vdos_lags(len(t))
            vdos = {}
            for col in [c for c in table if c == "VACF" or c.startswith("VACF ") and c != "VACF (normalized)"]:
                f, g = vibrational_dos(t, table[col], window)
                vdos.setdefault("Frequency", f)
                vdos["VDOS" + col[4:]] = g
            attrs["_vdos"] = vdos
            band = vdos["Frequency"] > 0
            attrs["VelocityAutocorrelation.vdos_peak"] = float(vdos["Frequency"][band][np.argmax(vdos["VDOS"][band])]) \
                if band.any() else float("nan")
        return table, attrs


def _first_shell_attributes(data, table):
    """``TimeAveraging.first_*`` of an averaged g(r) table (the class docstring of TimeAveraging)."""
    from .. import choices
    from ..kernels import first_shell, shell_count

    r = np.asarray(table["r"], float)
    volume = data.cell.volume if data.cell.is_valid else 0.0
    types = np.asarray(data.types) if data.count else np.array([])
    found = False
    for column, g in table.items():
        if column != "g(r)" and not column.startswith("g(r) "):
            continue
        shell = first_shell(r, g)
        if shell is None:
            continue
        found = True
        peak, low, height = shell
        pair = column[len("g(r) "):] if column != "g(r)" else ""
        suffix = f".{pair}" if pair else ""
        data.attributes[f"TimeAveraging.first_peak{suffix}"] = float(r[peak])
        data.attributes[f"TimeAveraging.first_peak_height{suffix}"] = height
        data.attributes[f"TimeAveraging.first_minimum{suffix}"] = float(r[low])
        if volume <= 0:
            continue
        if not pair:
            data.attributes["TimeAveraging.first_shell"] = shell_count(r, g, low + 1, (data.count - 1) / volume)
            continue
        a, sep, b = pair.partition("-")
        if not sep or "-" in b:
            continue
        n_a, n_b = int((types == a).sum()), int((types == b).sum())
        if n_a and n_b:
            data.attributes[f"TimeAveraging.first_shell.{a}-{b}"] = shell_count(r, g, low + 1, (n_b - (a == b)) / volume)
            if a != b:
                data.attributes[f"TimeAveraging.first_shell.{b}-{a}"] = shell_count(r, g, low + 1, n_a / volume)
    if found:
        choices.note(data.attributes, "TimeAveraging",
                     "first peak and minimum of the averaged g(r) smoothed over 0.1 A, first_shell integrates it to "
                     "first_minimum")


class TimeAveraging(_TrajectoryModifier):
    """Average upstream results over a frame range (OVITO's TimeAveragingModifier).

    ``operate_on`` names one or more inputs: ``'table:<name>'`` (e.g. ``'table:coordination-rdf'``
    after CoordinationAnalysis gives the time-averaged g(r)) writes ``tables['<name>[average]']``;
    ``'attribute:<name>'`` writes the attribute ``'<name> (Average)'``; ``'property:<name>'``
    writes the per-particle property ``'<name> (Average)'`` (particles matched by identifier).
    An averaged g(r) also writes ``.first_peak``/``.first_shell``.

    Those (``TimeAveraging.first_peak``, ``.first_peak_height``, ``.first_minimum`` and
    ``.first_shell``, for a table with ``r`` and ``g(r)`` columns) are found as for :class:`CoordinationAnalysis` (whose values come from one frame each),
    per pair (``.first_shell.A-B``: B atoms around an A atom) for partial columns; ``first_shell``
    integrates the averaged g(r) up to the minimum with the current frame's density.
    """

    outputs = (
        Output("table", "<name>[average]", "a table averaged over frames", when="operate_on='table:<name>'"),
        Output("attribute", "<name> (Average)", when="operate_on='attribute:<name>'"),
        Output("property", "<name> (Average)", when="operate_on='property:<name>'"),
        Output("attribute", "{step}.first_peak", "of the averaged g(r) (also .first_peak_height, .first_minimum)",
               unit="Å", when="operate_on='table:coordination-rdf'"),
        Output("attribute", "{step}.first_peak_height", when="operate_on='table:coordination-rdf'"),
        Output("attribute", "{step}.first_minimum", unit="Å", when="operate_on='table:coordination-rdf'"),
        Output("attribute", "{step}.first_shell", "neighbors in the first shell", when="operate_on='table:coordination-rdf'"),
        Output("attribute", "{step}.first_peak.<A>-<B>", "per pair of a partial g(r) (also the other three)"),
        Output("attribute", "{step}.first_peak_height.<A>-<B>"),
        Output("attribute", "{step}.first_minimum.<A>-<B>"),
        Output("attribute", "{step}.first_shell.<A>-<B>"),
    )

    def __init__(self, operate_on="table:coordination-rdf", start: int = 0, stop: int | None = None,
                 step: int = 1):
        self.operate_on = operate_on
        self.start = start
        self.stop = stop
        self.step = step

    def _targets(self):
        items = [self.operate_on] if isinstance(self.operate_on, str) else list(self.operate_on)
        out = []
        for item in items:
            kind, _, name = item.partition(":")
            if kind not in ("table", "attribute", "property") or not name:
                raise ValueError(f"operate_on entries look like 'table:<name>', 'attribute:<name>' or "
                                 f"'property:<name>', not {item!r}")
            out.append((kind, name))
        return out

    def modify(self, data, ctx):
        results = self._cached(ctx, lambda: self._compute(ctx))
        for (kind, name), value in results.items():
            if kind == "table":
                new = f"{name}[average]"
                source = dict.get(data.tables, name)   # the frame's own table: what goes with it
                labels = getattr(source, "labels", None)
                if labels is not None:   # a counting table's row names (structure types)
                    from ..verbs import Table

                    data.tables[new] = Table(new, dict(value), labels=labels, units=getattr(source, "units", None))
                else:
                    data.tables[new] = dict(value)
                for (table, col), unit in [(k, u) for k, u in data.units.items() if isinstance(k, tuple) and k[0] == name]:
                    data.units[(new, col)] = unit
                if "r" in value and "g(r)" in value:
                    _first_shell_attributes(data, value)
            elif kind == "attribute":
                data.attributes[f"{name} (Average)"] = value
                if name in data.units:
                    data.units[f"{name} (Average)"] = data.units[name]
            else:
                traj, mean = value
                data.particles[f"{name} (Average)"] = _scatter_to_frame(data, traj, mean, np.nan)

    def _compute(self, ctx):
        targets = self._targets()
        tables = {name: [] for kind, name in targets if kind == "table"}
        attrs = {name: [] for kind, name in targets if kind == "attribute"}
        props = [name for kind, name in targets if kind == "property"]
        prop_frames = []

        def frames():
            for k, d in zip(self._frames(ctx), ctx.input_frames(self._frames(ctx))):
                d = _real(d)
                for name in tables:
                    if name not in d.tables:
                        raise KeyError(f"frame {k} has no table {name!r}; tables: {list(d.tables)}")
                    tables[name].append(d.tables[name])
                for name in attrs:
                    if name not in d.attributes:
                        raise KeyError(f"frame {k} has no attribute {name!r}")
                    attrs[name].append(float(d.attributes[name]))
                yield d

        if targets == [("table", "coordination-rdf")]:
            table = self._rdf_frames(ctx)
            if table is not None:
                return {targets[0]: table}
        if targets == [("table", "bond-angle-distr")]:
            table = self._angle_frames(ctx)
            if table is not None:
                return {targets[0]: table}
        if props:
            traj = collect_trajectory(frames(), props)
            for name in props:
                prop_frames.append((name, (traj, np.asarray(traj[name], dtype=float).mean(axis=0))))
        else:
            for _ in frames():
                pass
        out = {("table", n): average_tables(v) for n, v in tables.items()}
        out.update({("attribute", n): float(np.mean(v)) for n, v in attrs.items()})
        out.update({("property", n): v for n, v in prop_frames})
        return {t: out[t] for t in targets}


    #: bytes of positions :meth:`_rdf_frames` reads at a time
    RDF_BLOCK_BYTES = 64 * 2**20

    def _rdf_frames(self, ctx):
        """The averaged g(r) of the :class:`CoordinationAnalysis` above without running the
        pipeline frame by frame: the positions come straight from the file in large reads and
        every frame's pairs are counted in one compiled loop (:func:`ewald.kernels.rdf_frames`).
        For the small cells of ab initio MD that is what the time went into (20000 frames of 200
        atoms: a minute, now seconds). None when it does not apply and :meth:`_compute` goes on
        as before: a GPU run, a step above that moves, removes or relabels atoms, a reader
        without ``read_positions``, a large cell, a cutoff beyond half the cell."""
        from ..kernels import RDF_FRAMES_MAX_ATOMS, rdf_frames
        from .analysis import CoordinationAnalysis

        source = ctx.pipeline.source
        mods = [m for m in ctx.pipeline.modifiers[:ctx.modifier_index] if m.enabled]
        made = [m for m in mods if isinstance(m, CoordinationAnalysis)]
        if not made or type(made[-1]) is not CoordinationAnalysis or ctx.xp is not np \
                or not hasattr(source, "read_positions") \
                or not all(isinstance(m, CoordinationAnalysis) or _keeps_positions(m) for m in mods):
            return None
        step, frames = made[-1], self._frames(ctx)
        step._check_positive("cutoff", "bins")
        if len(frames) < 2:
            return None
        first = _real(ctx.input_frame(frames[0]))
        if "coordination-rdf" not in first.tables or not first.cell.is_valid \
                or not 2 <= first.count <= RDF_FRAMES_MAX_ATOMS \
                or np.any(first.cell.perpendicular_widths()[first.cell.pbc] < 2 * step.cutoff):
            return None   # before anything is read: rdf_frames would refuse these
        per_read = max(1, int(self.RDF_BLOCK_BYTES // max(first.count * 24, 1)))
        if per_read < 8 and len(frames) > per_read:
            return None   # frames too large to spread over the cores: one frame at a time does that
        tables, weights, types = [], [], None
        for k in range(0, len(frames), per_read):
            ctx.check_cancel()
            part = frames[k:k + per_read]
            if k == 0:   # checked against the pipeline's first frame, atoms in its order
                traj = self._read_positions(ctx, part, first, ("Position",), None, None)
                if traj is None or len(traj["Index"]) != first.count:
                    return None
                take, types = traj["Index"], traj["types"]
                positions, cells = traj["Position"], traj["cells"]
            else:
                block = source.read_positions(list(part), ctx.check_cancel)
                if block is None or block["Position"].shape[1] != first.count:
                    return None
                positions, cells = block["Position"][:, take], block["cells"]
            table = rdf_frames(positions, cells, first.cell.pbc, step.cutoff, step.bins,
                               types if step.partial else None)
            if table is None:
                return None
            tables.append(table)
            weights.append(len(part))
        out = dict(tables[0])
        for column in out:
            if column != "r":
                out[column] = np.average([t[column] for t in tables], axis=0, weights=weights)
        return out


    def _angle_frames(self, ctx):
        """The averaged bond-angle histogram of ``CreateBonds(cutoff)`` and
        ``BondAngleDistribution`` above without running the pipeline frame by frame, as
        :meth:`_rdf_frames` does for g(r) (:func:`ewald.kernels.bond_angle_frames`; 20000 frames
        of 200 atoms: 48 s, now seconds). None when it does not apply and :meth:`_compute` goes
        on as before: bonds by pair rules or covalent radii, bonds from the file or from a
        second step, a partitioned histogram, a GPU run, a step above that moves, removes or
        relabels atoms, a reader without ``read_positions``, more atoms than
        :func:`~ewald.kernels.bond_angle_frames` takes, a cutoff beyond half the cell, or a first frame whose histogram the
        compiled loop does not reproduce."""
        from ..kernels import RDF_FRAMES_MAX_ATOMS, bond_angle_frames
        from .bonds import CreateBonds
        from .topology import BondAngleDistribution

        source = ctx.pipeline.source
        mods = [m for m in ctx.pipeline.modifiers[:ctx.modifier_index] if m.enabled]
        bonding = [m for m in mods if isinstance(m, CreateBonds)]
        counting = [m for m in mods if isinstance(m, BondAngleDistribution)]
        if len(bonding) != 1 or not counting or type(bonding[0]) is not CreateBonds \
                or type(counting[-1]) is not BondAngleDistribution or bonding[0].mode != "uniform" \
                or mods.index(bonding[0]) > mods.index(counting[-1]) \
                or str(counting[-1].partition).lower() != "off" or ctx.xp is not np \
                or not hasattr(source, "read_positions") or not all(_keeps_positions(m) for m in mods):
            return None
        make, step, frames = bonding[0], counting[-1], self._frames(ctx)
        cutoff, lower, bins = float(make.cutoff), float(make.lower_cutoff), max(1, int(step.bins))
        if len(frames) < 2 or not cutoff > 0:
            return None
        first = _real(ctx.input_frame(frames[0]))
        ours = first.tables.get("bond-angle-distr")
        if ours is None or first.bonds is None or not first.cell.is_valid \
                or first.bonds.count != first.attributes.get("CreateBonds.num_bonds") \
                or not 2 <= first.count <= RDF_FRAMES_MAX_ATOMS \
                or np.any(first.cell.perpendicular_widths()[first.cell.pbc] < 2 * cutoff):
            return None   # before anything is read (bonds from the file too: the counts differ)
        per_read = max(1, int(self.RDF_BLOCK_BYTES // max(first.count * 24, 1)))
        total = np.zeros(bins)
        for k in range(0, len(frames), per_read):
            ctx.check_cancel()
            part = frames[k:k + per_read]
            if k == 0:   # checked against the pipeline's first frame, atoms in its order
                traj = self._read_positions(ctx, part, first, ("Position",), None, None)
                if traj is None or len(traj["Index"]) != first.count:
                    return None
                positions, cells = traj["Position"], traj["cells"]
                check = bond_angle_frames(positions[:1], cells[:1], first.cell.pbc, cutoff, bins,
                                          step.cosine_mode, lower)
                # the pipeline's own first frame must come out the same (an angle on a bin edge may differ)
                if check is None or check.sum() != np.sum(ours["Count"]) \
                        or np.abs(check - np.asarray(ours["Count"])).sum() > 4:
                    return None
            else:
                block = source.read_positions(list(part), ctx.check_cancel)
                if block is None or block["Position"].shape[1] != first.count:
                    return None
                positions, cells = block["Position"], block["cells"]
            counts = bond_angle_frames(positions, cells, first.cell.pbc, cutoff, bins, step.cosine_mode, lower)
            if counts is None:
                return None
            total += counts
        out = {name: np.asarray(column) for name, column in ours.items()}
        out["Count"] = total / len(frames)
        return out


class TimeSeries(_TrajectoryModifier):
    """Global attributes as a function of time (OVITO's TimeSeriesModifier).

    ``operate_on`` is an attribute name or a tuple of names; None takes every numeric
    attribute of the first frame. Writes ``tables['time-series']`` with ``Frame``,
    ``Timestep`` and one column per attribute. Use it for any number per frame that a step or
    the file already gives (``'PolyhedralTemplateMatching.counts.FCC'``, ``'WignerSeitzAnalysis.vacancy_count'``,
    a thermo column such as ``'Temp'``) instead of a Python loop over frames.
    """

    outputs = (
        Output("table", "time-series", "one row per frame", columns=("Frame", "Timestep", "<attribute>")),
    )

    reads_only = True

    def __init__(self, operate_on=None, start: int = 0, stop: int | None = None, step: int = 1):
        self.operate_on = operate_on
        self.start = start
        self.stop = stop
        self.step = step

    def modify(self, data, ctx):
        data.tables["time-series"] = dict(self._cached(ctx, lambda: self._compute(ctx)))

    def _compute(self, ctx):
        frames = self._frames(ctx)
        names = [self.operate_on] if isinstance(self.operate_on, str) else self.operate_on
        cols = {"Frame": [], "Timestep": []}
        for k, d in zip(frames, ctx.input_frames(frames)):
            if names is None:
                names = [a for a, v in d.attributes.items() if a not in ("Timestep", "Frame")
                         and isinstance(v, (int, float, np.number)) and not isinstance(v, bool)]
            cols["Frame"].append(k)
            cols["Timestep"].append(d.attributes.get("Timestep", k))
            for a in names:
                cols.setdefault(a, []).append(float(d.attributes[a]) if a in d.attributes else np.nan)
        return {k: np.asarray(v) for k, v in cols.items()}


class GenerateTrajectoryLines(_TrajectoryModifier):
    """Particle paths over a frame range, drawn as lines, plus path metrics.

    Traces the particles selected at frame ``start`` (all of them when nothing is selected or
    ``only_selected`` is False). Writes ``tables['trajectory-lines']`` with one row per particle
    and frame (``Position``, ``Particle Identifier``, ``Time`` (the timestep), ``Frame``), and the
    particle properties 'Path Length' (summed step lengths), 'Net Displacement' and 'Max Displacement' (from the
    position at ``start``); untraced particles get 0. ``unwrapped`` (OVITO: ``unwrap_trajectories``) keeps paths
    continuous across periodic boundaries; wrapped paths are drawn broken where a particle crosses the cell.
    """

    outputs = (
        Output("table", "trajectory-lines", "one row per particle and frame",
               columns=(("Position", "Å"), "Particle Identifier", "Time", "Frame")),
        Output("property", "Path Length", "summed step lengths", unit="Å"),
        Output("property", "Net Displacement", "from the position at start", unit="Å"),
        Output("property", "Max Displacement", "from the position at start", unit="Å"),
    )

    ALIASES = {"unwrap_trajectories": "unwrapped"}

    def __init__(self, only_selected: bool = True, start: int = 0, stop: int | None = None, step: int = 1,
                 unwrapped: bool = True):
        self.only_selected = only_selected
        self.start = start
        self.stop = stop
        self.step = step
        self.unwrapped = unwrapped

    def modify(self, data, ctx):
        lines, traj, stats = self._cached(ctx, lambda: self._compute(ctx))
        data.tables["trajectory-lines"] = dict(lines)
        for name, values in stats.items():
            data.particles[name] = _scatter_to_frame(data, traj, values)

    def _compute(self, ctx):
        be = ctx.backend
        traj = self._input(ctx, self.only_selected)
        x = traj["Position"]
        unwrapped = unwrap(x, traj["cells"], traj["pbc"], be, images=traj.get("Periodic Image"))
        path, net, peak = path_statistics(unwrapped, be)
        shown = be.to_numpy(unwrapped) if self.unwrapped else x
        T, n = shown.shape[:2]
        ids = traj["Particle Identifier"]
        line_ids = ids if ids is not None else np.arange(n)
        frames = np.asarray(list(self._frames(ctx)))
        lines = {"Position": shown.transpose(1, 0, 2).reshape(-1, 3),
                 "Particle Identifier": np.repeat(line_ids, T),
                 "Time": np.tile(traj["Timestep"] if len(traj["Timestep"]) == T else frames, n),
                 "Frame": np.tile(frames if len(frames) == T else np.arange(T), n)}
        stats = {"Path Length": path, "Net Displacement": net, "Max Displacement": peak}
        index = {k: traj[k] for k in ("Particle Identifier", "Index")}
        return lines, index, stats


class OverlayFrames(_TrajectoryModifier):
    """Every frame of ``start:stop:step`` drawn at once: the current frame opaque, the others
    as see-through copies of the atoms (``transparency`` 0..1), e.g. all images of a NEB band
    over the image shown on the timeline.

    Only atoms that sit more than ``min_displacement`` (Angstrom) away from where they are in
    the current frame get a copy, so the atoms that move leave a translucent trail and the rest
    of the structure is drawn once. Copies are placed at the minimum image next to the current
    position, matched by 'Particle Identifier' when there are identifiers, else by index.
    They are appended after the real particles with the current frame's properties (type,
    color, radius), 'Transparency', 'Overlay Frame' (the frame each copy comes from; -1 for
    the real particles), no selection and zero vector properties, so put this modifier last.
    The display bonds are searched on the real particles only, so copies are drawn without bonds.
    """

    outputs = (
        Output("property", "Transparency", "see-through copies of the other frames"),
        Output("property", "Overlay Frame", "the frame each particle copy comes from"),
        Output("attribute", "{step}.count", "copies added"),
    )

    def __init__(self, transparency: float = 0.7, min_displacement: float = 0.1, start: int = 0,
                 stop: int | None = None, step: int = 1):
        self.transparency = transparency
        self.min_displacement = min_displacement
        self.start = start
        self.stop = stop
        self.step = step

    def modify(self, data, ctx):
        frames = self._cached(ctx, lambda: self._compute(ctx))
        here = ctx.frame % ctx.pipeline.num_frames
        x = np.asarray(data.positions, float)
        ids = np.asarray(data["Particle Identifier"]) if "Particle Identifier" in data else None
        src, pos, origin = [], [], []
        for k, (kids, kx) in frames.items():
            if k == here:
                continue
            if ids is not None and kids is not None:
                order = np.argsort(kids)
                at = np.clip(np.searchsorted(kids, ids, sorter=order), 0, len(kids) - 1)
                found = kids[order[at]] == ids
                own, theirs = np.flatnonzero(found), order[at[found]]
            elif len(kx) == len(x):
                own = theirs = np.arange(len(x))
            else:
                raise ValueError(f"frame {k} has {len(kx)} atoms and frame {here} has {len(x)}, and there "
                                 f"are no particle identifiers to match them")
            d = data.cell.minimum_image(kx[theirs] - x[own])
            moved = np.linalg.norm(d, axis=1) > self.min_displacement
            src.append(own[moved])
            pos.append(x[own[moved]] + d[moved])
            origin.append(np.full(int(moved.sum()), k))
        src = np.concatenate(src) if src else np.zeros(0, int)
        n, m = data.count, len(src)
        new = {}
        for name, v in data.particles.items():
            v = np.asarray(v)
            if name == "Position":
                extra = np.concatenate(pos) if m else np.zeros((0, 3))
            elif name == "Selection" or name in data.vectors:
                extra = np.zeros((m,) + v.shape[1:], v.dtype)
            else:
                extra = v[src]
            new[name] = np.concatenate([v, extra])
        base = np.asarray(data["Transparency"], float) if "Transparency" in data else np.zeros(n)
        new["Transparency"] = np.concatenate([base, np.full(m, float(np.clip(self.transparency, 0, 1)))])
        new["Overlay Frame"] = np.concatenate([np.full(n, -1), np.concatenate(origin) if m else np.zeros(0, int)])
        data.particles = new
        data.attributes["OverlayFrames.count"] = m

    def _compute(self, ctx):
        out = {}
        for k, d in zip(self._frames(ctx), ctx.input_frames(self._frames(ctx))):
            ids = np.asarray(d["Particle Identifier"]) if "Particle Identifier" in d else None
            out[k] = (ids, np.asarray(d.positions, float))
        return out


def _match_identifiers(ref_ids, ids):
    """Index into ``ref_ids`` of every entry of ``ids`` (-1 where it is missing)."""
    order = np.argsort(ref_ids, kind="stable")
    pos = np.clip(np.searchsorted(ref_ids[order], ids), 0, max(len(order) - 1, 0))
    if not len(order):
        return np.full(len(ids), -1, np.int64)
    found = ref_ids[order][pos] == ids
    return np.where(found, order[pos], -1)


class FreezeProperty(Modifier):
    """Copy a particle property as it was at frame ``freeze_at`` to every frame
    (OVITO's FreezePropertyModifier).

    Typical use: keep the selection, the structure type or the coordination of the starting
    configuration, e.g. ``FreezeProperty("Structure Type", "Initial Structure", freeze_at=0)``
    after CNA, then select the atoms that were fcc at the start. The frozen values come from
    the pipeline above this modifier at ``freeze_at``. Particles are matched by
    'Particle Identifier' when present, else by index; particles that did not exist at
    ``freeze_at`` get zero. ``destination_property`` defaults to ``source_property``.
    """

    outputs = (
        Output("property", "<destination_property>", "the source property as it was at freeze_at"),
    )

    def __init__(self, source_property: str = "Selection", destination_property: str | None = None,
                 freeze_at: int = 0):
        self.source_property = source_property
        self.destination_property = destination_property
        self.freeze_at = freeze_at

    def _frozen(self, data, ctx):
        frame = self.freeze_at % ctx.pipeline.num_frames
        key = (ctx.upstream_key(), self.source_property, frame)
        cache = self.__dict__.get("_cache")
        if cache is None or cache[0] != key:
            ref = data if frame == ctx.frame else ctx.input_frame(frame)
            if self.source_property not in ref:
                raise KeyError(f"no particle property {self.source_property!r} at frame {frame}")
            ids = np.asarray(ref["Particle Identifier"]) if "Particle Identifier" in ref else None
            cache = (key, np.asarray(ref[self.source_property]), ids)
            self._cache = cache
        return cache[1], cache[2]

    def modify(self, data, ctx):
        values, ids = self._frozen(data, ctx)
        if ids is not None and "Particle Identifier" in data:
            index = _match_identifiers(ids, np.asarray(data["Particle Identifier"]))
            out = np.zeros((data.count,) + values.shape[1:], values.dtype)
            hit = index >= 0
            out[hit] = values[index[hit]]
        elif len(values) == data.count:
            out = values
        else:
            raise ValueError(f"frame {ctx.frame} has {data.count} particles, frame {self.freeze_at} had "
                             f"{len(values)}, and there are no identifiers to match them")
        data.particles[self.destination_property or self.source_property] = out


class UnwrapTrajectories(Modifier):
    """Undo the wrapping of particles at periodic boundaries, so trajectories are continuous
    (OVITO's UnwrapTrajectoriesModifier).

    With a 'Periodic Image' property (LAMMPS ``ix iy iz``) the positions are shifted by those
    image counts and the counts reset to zero. Otherwise every crossing is detected by following
    the trajectory from frame 0 (a particle must move less than half a cell width between
    stored frames); particles are matched by 'Particle Identifier', else by index. Bond periodic
    images are adjusted so bonds stay the same. Checkpoints along the trajectory keep a jump to
    a distant frame from replaying it from the start.
    """

    outputs = (
        Output("property", "Position", "continuous across periodic boundaries"),
        Output("property", "Periodic Image", "set to zero"),
    )

    max_checkpoints = 16

    def modify(self, data, ctx):
        cell = data.cell
        if not (cell.is_valid and cell.pbc.any()):
            return None
        if "Periodic Image" in data:
            img = np.asarray(data["Periodic Image"]).astype(np.int64)
            data.particles["Periodic Image"] = np.zeros_like(data["Periodic Image"])
        else:
            img = self._images(data, ctx)
        img = img * cell.pbc.astype(np.int64)
        if not img.any():
            return None
        data.positions = data.positions + img @ cell.matrix
        if data.bonds is not None and data.bonds.count:
            i, j = data.bonds.topology.T
            data.bonds.properties["Periodic Image"] = (data.bonds.pbc_images + img[i] - img[j]).astype(np.int32)
        return None

    @staticmethod
    def _state(d, ids):
        """Positions of ``d`` in the order of the reference identifiers ``ids`` (None: by index)."""
        if ids is None:
            return np.asarray(d.positions, float), None
        index = _match_identifiers(np.asarray(d["Particle Identifier"]), ids)
        if (index < 0).any() or d.count != len(ids):
            raise ValueError("UnwrapTrajectories: particles appear or vanish between frames")
        return np.asarray(d.positions, float)[index], index

    def _images(self, data, ctx):
        n = ctx.pipeline.num_frames
        key = ctx.upstream_key()
        st = self.__dict__.get("_unwrap")
        if st is None or st["key"] != key:
            first = data if ctx.frame == 0 else ctx.input_frame(0)
            ids = np.asarray(first["Particle Identifier"]) if "Particle Identifier" in first else None
            st = {"key": key, "ids": ids, "stride": max(1, -(-n // self.max_checkpoints)),
                  "points": {0: (np.asarray(first.positions, float), np.zeros((first.count, 3), np.int64))}}
            self._unwrap = st
        ids = st["ids"]
        start = max(k for k in st["points"] if k <= ctx.frame)
        prev, img = st["points"][start]
        img = img.copy()
        for k in range(start + 1, ctx.frame + 1):
            d = data if k == ctx.frame else ctx.input_frame(k)
            pos, _ = self._state(d, ids)
            if ids is None and len(pos) != len(prev):
                raise ValueError("UnwrapTrajectories: the particle count changes and there are no identifiers")
            f = (pos - prev) @ np.linalg.inv(d.cell.matrix)
            img -= np.round(f).astype(np.int64) * d.cell.pbc.astype(np.int64)
            long = int(np.count_nonzero(np.any(np.abs(f - np.round(f))[:, d.cell.pbc] > LONG_STEP, axis=-1)))
            if long and not st.get("warned"):
                st["warned"] = True   # once per trajectory: the frames are as far apart everywhere
                warn_long_steps(long, 1, len(pos), stacklevel=2)
            prev = pos
            if k % st["stride"] == 0 or k == ctx.frame:
                st["points"][k] = (pos, img.copy())
        # drop the previous "last frame" point unless it is a checkpoint
        for k in [k for k in st["points"] if k % st["stride"] and k != ctx.frame]:
            del st["points"][k]
        if ids is None:
            if len(img) != data.count:
                raise ValueError("UnwrapTrajectories: the particle count changes and there are no identifiers")
            return img
        _, index = self._state(data, ids)  # data order -> reference order
        out = np.empty_like(img)
        out[index] = img
        return out
