"""Ion transport: ionic conductivity and Haven ratio, van Hove correlation, self intermediate
scattering, the non-Gaussian parameter and site-to-site hopping.

Like the other trajectory modifiers they evaluate the pipeline above themselves at every frame
of ``start:stop:step`` (``ctx.input_frame``), cache the result and show it at every frame.
Lengths are in Angstrom, ``time_per_frame`` is the time between stored frames (ps for the
conductivity in S/cm); with ``time_per_frame=0`` times are in frames.
"""
from __future__ import annotations

import numpy as np

from ..backend import get_backend
from ..kernels import (conductivity_from_slope, decay_time, diffusion_fit, displacement_moments,
                       displacement_moments_binned, lag_pairs, lindemann_index, msd_binned, msd_fft,
                       non_gaussian_parameter, self_intermediate_scattering, self_scattering_binned, unwrap_unless,
                       van_hove_distinct, van_hove_self)
from ..neighbors import find_pairs
from ..outputs import Output
from .trajectory import _scatter_to_frame, _TrajectoryModifier


def _selected(traj, only_selected: bool):
    """Mask of the particles of a trajectory that were selected in its first frame (all of them
    when ``only_selected`` is off or nothing is selected)."""
    n = traj["Position"].shape[1]
    if only_selected and "Selection" in traj:
        sel = np.asarray(traj["Selection"][0]) != 0
        if sel.any():
            return sel
    return np.ones(n, bool)


def _lags(times, n_frames: int):
    """Lags in analyzed frames: the given ones, or 4 roughly log-spaced lags."""
    if times is None or (not np.isscalar(times) and len(times) == 0):
        top = max(1, n_frames // 2)
        return sorted({max(1, int(round(top ** f))) for f in (0.0, 1 / 3, 2 / 3, 1.0)})
    return [int(t) for t in np.atleast_1d(times)]


def _masses(types):
    from ase.data import atomic_masses, atomic_numbers

    from ..radii import element_of

    out = np.ones(len(types))
    for name in np.unique(types):
        sym = element_of(name)
        if sym:
            out[np.asarray(types) == name] = atomic_masses[atomic_numbers[sym]]
    return out


#: the ``.choices`` line of steps that take each frame's own time (:class:`LindemannIndex`, :class:`SiteHopping`)
OWN_TIMES = "frames unevenly spaced in time: each frame's own time (frame_times)"

#: the unit styles :class:`IonicConductivity` can give S/cm in (Å, e; ewald's times in ps)
CONDUCTIVITY_STYLES = (None, "metal", "real")


class IonicConductivity(_TrajectoryModifier):
    """Ionic conductivity from the collective charge displacement, its Nernst-Einstein estimate
    and the Haven ratio.

    sigma = lim d/dt < |sum_i q_i dr_i(t)|^2 > / (6 V kB T) (Einstein-Helfand, every frame a
    time origin) and sigma_NE = sum_i q_i^2 < |dr_i(t)|^2 > / (6 V kB T), which leaves out the
    cross correlations between ions; the Haven ratio is sigma_NE / sigma. Both slopes come from
    a linear fit over ``fit_range`` (fraction of the lags), or over the lags between
    ``fit_time=(t0, t1)`` (units of ``time_per_frame``) when given. ``charges`` maps type names to
    charges in e; None takes the 'Charge' property of frame ``start``, else formal oxidation
    states guessed from the types (as the ionic radii do). ``only_selected`` sums over the
    particles selected at ``start`` (e.g. only Li, giving its own conductivity and Haven ratio).
    ``subtract_drift`` removes the center-of-mass motion of all particles first.

    Writes ``tables['conductivity']`` (``Time``, ``Charge MSD`` in e^2 A^2, ``Charge MSD fit``,
    ``Nernst-Einstein MSD``) and attributes ``IonicConductivity.conductivity`` and
    ``.nernst_einstein_conductivity`` (S/cm, NaN without ``time_per_frame`` in ps),
    ``.haven_ratio``, ``.volume`` (A^3, mean over frames), ``.temperature`` (K) and ``.choices``
    (the charges and where they came from, the fit window; :mod:`ewald.choices`).
    ``frame_times`` (the time of every stored frame from frame 0, for frames unevenly spaced in
    time: :func:`ewald.run_info` gives them) averages pairs of frames
    binned by their time difference, in bins of the mean spacing.
    """

    outputs = (
        Output("table", "conductivity",
               columns=(("Time", "ps"), ("Charge MSD", "e^2 Å^2"), "Charge MSD fit", "Nernst-Einstein MSD")),
        Output("attribute", "{step}.conductivity", "Einstein-Helfand sigma (NaN without time_per_frame)", unit="S/cm"),
        Output("attribute", "{step}.nernst_einstein_conductivity", "sigma without cross correlations", unit="S/cm"),
        Output("attribute", "{step}.haven_ratio", "sigma_NE / sigma"),
        Output("attribute", "{step}.volume", "mean over frames", unit="Å^3"),
        Output("attribute", "{step}.temperature", unit="K"),
    )

    reads_only = True

    def __init__(self, temperature: float = 300.0, time_per_frame: float = 0.0, charges: dict | None = None,
                 start: int = 0, stop: int | None = None, step: int = 1, fit_range: tuple = (0.2, 0.8),
                 unwrapped: bool = False, subtract_drift: bool = True, only_selected: bool = False,
                 fit_time: tuple | None = None, frame_times: list | None = None):
        self.temperature = temperature
        self.time_per_frame = time_per_frame
        self.charges = charges
        self.start = start
        self.stop = stop
        self.step = step
        self.fit_range = fit_range
        self.unwrapped = unwrapped
        self.subtract_drift = subtract_drift
        self.only_selected = only_selected
        self.fit_time = fit_time
        self.frame_times = frame_times

    def modify(self, data, ctx):
        table, attrs = self._cached(ctx, lambda: self._compute(ctx))
        data.tables["conductivity"] = dict(table)
        data.attributes.update(attrs)
        self._label_units(data, ["conductivity"])
        data.units["IonicConductivity.conductivity"] = data.units["IonicConductivity.nernst_einstein_conductivity"] = "S/cm"
        style = self._style(data)
        if style not in CONDUCTIVITY_STYLES:
            # S/cm needs Å, ps, e and K: reduced (lj) or other lengths give a number that means nothing
            from .. import choices
            from ..units import unit

            for name in ("IonicConductivity.conductivity", "IonicConductivity.nernst_einstein_conductivity"):
                data.attributes[name] = float("nan")
                data.units.pop(name, None)
            note = (f"no conductivity in S/cm: the run is in LAMMPS {style} units (lengths in {unit('length', style)}), "
                    "so both conductivities are NaN; the Haven ratio and the charge MSD stand")
            choices.note(data.attributes, "IonicConductivity", note)
            if not self.__dict__.get("_warned_style"):
                import warnings

                self._warned_style = True
                warnings.warn(f"IonicConductivity: {note}", RuntimeWarning, stacklevel=2)

    def _charges(self, first, traj):
        types = np.asarray(traj["types"]).astype(str)
        if self.charges is not None:
            given = {str(k): float(v) for k, v in dict(self.charges).items()}
            missing = sorted(set(types) - set(given))
            if missing:
                raise ValueError(f"charges has no value for types {missing}")
            return np.array([given[t] for t in types])
        if "Charge" in traj:
            return np.asarray(traj["Charge"][0], float)
        from ..radii import guess_oxidation_states

        states = guess_oxidation_states(first)
        unknown = sorted(t for t in set(types) if states.get(t, (None,))[0] is None)
        if unknown:
            raise ValueError(f"no charge for types {unknown}: pass charges={{type: charge}} or a 'Charge' property")
        return np.array([float(states[t][0]) for t in types])

    def _compute(self, ctx):
        be = ctx.backend
        xp = be.xp
        first = ctx.input_frame(self._frames(ctx)[0])
        props = ["Position"] + [p for p in ("Selection", "Charge") if p in first]
        traj = self._input(ctx, False, tuple(props))
        q = self._charges(first, traj)
        x = traj["Position"]
        x = unwrap_unless(x, traj["cells"], traj["pbc"], self.unwrapped, be, type(self).__name__,
                          images=traj.get("Periodic Image"))
        x = xp.asarray(x)
        if self.subtract_drift:
            w = xp.asarray(_masses(traj["types"]))
            x = x - (xp.tensordot(x, w, axes=([1], [0])) / w.sum())[:, None, :]
        sel = _selected(traj, self.only_selected)
        xs, qs = x[:, xp.asarray(np.nonzero(sel)[0])], xp.asarray(q[sel])
        dt, real_time = self._dt()
        total = (xs * qs[None, :, None]).sum(axis=1)[:, None, :]       # (T, 1, 3) charge displacement
        times = self._uneven(ctx)
        if times is None:
            t = np.arange(x.shape[0]) * dt
            charge_msd, ne_msd = msd_fft(total, be), msd_fft(xs * qs[None, :, None], be)
        else:
            t, charge_msd = msd_binned(total, times, dt, be)
            _, ne_msd = msd_binned(xs * qs[None, :, None], times, dt, be)
        ne_msd = ne_msd * int(sel.sum())
        fit_time = getattr(self, "fit_time", None)
        d_sigma, icpt, (t0, t1) = diffusion_fit(t, charge_msd, self.fit_range, fit_time=fit_time)
        d_ne, _, _ = diffusion_fit(t, ne_msd, self.fit_range, fit_time=fit_time)
        volume = float(np.mean(np.abs(np.linalg.det(traj["cells"]))))
        table = {"Time": t, "Charge MSD": charge_msd, "Charge MSD fit": 6.0 * d_sigma * t + icpt,
                 "Nernst-Einstein MSD": ne_msd}

        def sigma(d):
            if not real_time or self.temperature <= 0 or volume <= 0:
                return float("nan")
            return conductivity_from_slope(d, volume, self.temperature)

        name = "IonicConductivity."
        attrs = {name + "conductivity": sigma(d_sigma), name + "nernst_einstein_conductivity": sigma(d_ne),
                 name + "haven_ratio": d_ne / d_sigma if d_sigma > 0 else float("nan"),
                 name + "volume": volume, name + "temperature": float(self.temperature)}
        from .. import choices
        from ..units import time_unit

        choices.note(attrs, "IonicConductivity", self._charge_note(traj, q),
                     choices.window(t0, t1, time_unit(self._tpf()), choices.fit_how(self.fit_range, fit_time)),
                     f"temperature {self.temperature:g} K (given)",
                     self._binned_note(ctx) or choices.time_per_frame(self.time_per_frame))
        return table, attrs

    def _charge_note(self, traj, q) -> str:
        """Which charges were used and where they came from."""
        if self.charges is not None:
            where = "given"
        elif "Charge" in traj:
            return "charges from the 'Charge' property"
        else:
            where = "guessed formal oxidation states"
        types = np.asarray(traj["types"]).astype(str)
        seen = {}
        for t, c in zip(types, q):
            seen.setdefault(t, c)
        return f"charges {', '.join(f'{t} {c:+g}' for t, c in seen.items())} ({where})"


class VanHoveCorrelation(_TrajectoryModifier):
    """Van Hove correlation function at a few times: the self part (how far one ion gets,
    with peaks at the hop distances) and the distinct part (where the other ions are).

    ``times`` are lags in analyzed frames (None: 4 log-spaced lags up to half the range).
    ``part`` is 'self', 'distinct' or 'both'. Writes ``tables['van-hove']`` with ``r`` and, for
    every lag, ``4πr²Gs(t=...)`` (radial probability density of the displacement length,
    integrating to 1), ``Gs(t=...)`` and ``Gd(t=...)`` (normalized like g(r); g(r) at t=0).
    Time labels are in units of ``time_per_frame`` (frames when it is 0). Displacements use
    up to ``max_origins`` time origins; the distinct part, which needs a pair search per
    origin, uses up to a fifth of them. ``only_selected`` uses the particles selected at ``start``.
    ``frame_times`` (the time of every stored frame from frame 0, for frames unevenly spaced in
    time: :func:`ewald.run_info` gives them) makes ``times`` multiples
    of the mean spacing: a lag takes the pairs of frames that far apart to within half of it.
    """

    outputs = (
        Output("table", "van-hove", "per lag t",
               columns=(("r", "Å"), "4πr²Gs(t=<t>)", "Gs(t=<t>)", "Gd(t=<t>)")),
    )

    reads_only = True

    ALIASES = {"nbins": "bins"}

    def __init__(self, times: tuple | None = None, part: str = "self", r_max: float = 6.0, bins: int = 120,
                 time_per_frame: float = 0.0, start: int = 0, stop: int | None = None, step: int = 1,
                 max_origins: int = 100, unwrapped: bool = False, only_selected: bool = False,
                 frame_times: list | None = None):
        self.times = times
        self.part = part
        self.r_max = r_max
        self.bins = bins
        self.time_per_frame = time_per_frame
        self.start = start
        self.stop = stop
        self.step = step
        self.max_origins = max_origins
        self.unwrapped = unwrapped
        self.only_selected = only_selected
        self.frame_times = frame_times

    def modify(self, data, ctx):
        from .. import choices

        data.tables["van-hove"] = dict(self._cached(ctx, lambda: self._compute(ctx)))
        choices.note(data.attributes, "VanHoveCorrelation", self._binned_note(ctx))

    def _compute(self, ctx):
        if self.part not in ("self", "distinct", "both"):
            raise ValueError(f"part must be 'self', 'distinct' or 'both', not {self.part!r}")
        be = ctx.backend
        traj = self._input(ctx, self.only_selected)
        x = traj["Position"]
        lags = _lags(self.times, x.shape[0])
        dt, _ = self._dt()
        times = self._uneven(ctx)

        def pairs(lags, most):
            return None if times is None else lag_pairs(times, dt, lags, most)

        table = {}
        if self.part in ("self", "both"):
            u = unwrap_unless(x, traj["cells"], traj["pbc"], self.unwrapped, be, type(self).__name__,
                          images=traj.get("Periodic Image"))
            r, p = van_hove_self(u, lags, self.r_max, self.bins, self.max_origins, be, pairs(lags, self.max_origins))
            table["r"] = r
            with np.errstate(divide="ignore", invalid="ignore"):
                for m, row in zip(lags, p):
                    table[f"4πr²Gs(t={m * dt:g})"] = row
                    table[f"Gs(t={m * dt:g})"] = row / (4 * np.pi * r * r)
        if self.part in ("distinct", "both"):
            widths = [np.min(_widths(c, traj["pbc"])) for c in traj["cells"]]
            r_max = min(self.r_max, 0.5 * min(widths) * 0.999)
            if "r" in table and r_max < self.r_max:
                raise ValueError(f"r_max={self.r_max} is more than half the cell width ({2 * r_max:.3g}); "
                                 f"lower it for part='both'")
            lags, most = [0] + [m for m in lags if m != 0], max(1, self.max_origins // 5)
            r, g = van_hove_distinct(x, traj["cells"], traj["pbc"], lags, r_max, self.bins, most, be,
                                     pairs(lags, most))
            table.setdefault("r", r)
            for m, row in zip(lags, g):
                table[f"Gd(t={m * dt:g})"] = row
        return table


def _widths(matrix, pbc):
    from ..data import Cell

    w = Cell(np.asarray(matrix), pbc=pbc).perpendicular_widths()
    return np.where(np.asarray(pbc, bool), w, np.inf)


class SelfIntermediateScattering(_TrajectoryModifier):
    """Self intermediate scattering function F_s(q, t) and its relaxation time.

    F_s(q, t) = < exp(i q . dr(t)) >, averaged over the analyzed particles, every time origin
    (FFT) and ``directions`` orientations of q (powder average). ``q`` is a modulus in 1/A or a
    tuple of them; None uses 2 pi / d with d = (V / N)^(1/3) the mean spacing of the analyzed
    particles, the scale of one hop. Writes ``tables['intermediate-scattering']`` (``Time`` and
    ``Fs(q=...)`` per q) and ``SelfIntermediateScattering.relaxation_time`` (time at which F_s
    of the first q drops below 1/e; ``.relaxation_time.<i>`` for the i-th q when there are
    several) and ``.q``. ``only_selected`` uses the particles selected at ``start``.
    ``frame_times`` (the time of every stored frame from frame 0, for frames unevenly spaced in
    time: :func:`ewald.run_info` gives them) averages pairs of frames
    binned by their time difference, in bins of the mean spacing, over up to 200 time origins and
    every orientation of q (``sin(q r) / (q r)``, without ``directions``).
    """

    outputs = (
        Output("table", "intermediate-scattering", columns=(("Time", "ps"), "Fs(q=<q>)")),
        Output("attribute", "{step}.relaxation_time", "time at which Fs of the first q drops below 1/e", unit="ps"),
        Output("attribute", "{step}.relaxation_time.<i>", "for the i-th q", unit="ps"),
        Output("attribute", "{step}.q", "the q used", unit="1/Å"),
    )

    reads_only = True

    def __init__(self, q=None, directions: int = 16, time_per_frame: float = 0.0, start: int = 0,
                 stop: int | None = None, step: int = 1, unwrapped: bool = False, only_selected: bool = False,
                 frame_times: list | None = None):
        self.q = q
        self.directions = directions
        self.time_per_frame = time_per_frame
        self.start = start
        self.stop = stop
        self.step = step
        self.unwrapped = unwrapped
        self.only_selected = only_selected
        self.frame_times = frame_times

    def modify(self, data, ctx):
        from .. import choices

        table, attrs = self._cached(ctx, lambda: self._compute(ctx))
        data.tables["intermediate-scattering"] = dict(table)
        data.attributes.update(attrs)
        choices.note(data.attributes, "SelfIntermediateScattering", self._binned_note(ctx))
        self._label_units(data, ["intermediate-scattering"], [a for a in attrs if ".relaxation_time" in a])

    def _compute(self, ctx):
        be = ctx.backend
        traj = self._input(ctx, self.only_selected)
        x = traj["Position"]
        if self.q is None:
            volume = float(np.mean(np.abs(np.linalg.det(traj["cells"]))))
            qs = [2 * np.pi / (volume / max(x.shape[1], 1)) ** (1 / 3)]
        else:
            qs = [float(v) for v in np.atleast_1d(self.q)]
        u = unwrap_unless(x, traj["cells"], traj["pbc"], self.unwrapped, be, type(self).__name__,
                          images=traj.get("Periodic Image"))
        dt, _ = self._dt()
        times = self._uneven(ctx)
        if times is None:
            t, fs = np.arange(x.shape[0]) * dt, self_intermediate_scattering(u, qs, self.directions, be)
        else:
            t, fs = self_scattering_binned(u, qs, times, dt, backend=be)
        table = {"Time": t}
        name = "SelfIntermediateScattering."
        attrs = {name + "q": qs[0]}
        for k, (qv, row) in enumerate(zip(qs, fs)):
            table[f"Fs(q={qv:.4g})"] = row
            tau = decay_time(t, row)
            if k == 0:
                attrs[name + "relaxation_time"] = tau
            if len(qs) > 1:
                attrs[f"{name}relaxation_time.{k}"] = tau
        return table, attrs


class NonGaussianParameter(_TrajectoryModifier):
    """Non-Gaussian parameter alpha_2(t) = 3 <dr^4> / (5 <dr^2>^2) - 1 of the displacements.

    It is 0 for Gaussian (Fickian) motion and peaks at the time scale of hops or caging.
    Averages over the analyzed particles and up to ``max_origins`` time origins. Writes
    ``tables['non-gaussian']`` (``Time``, ``MSD``, ``MQD`` = <dr^4>, ``alpha2``) and attributes
    ``NonGaussianParameter.max`` and ``.peak_time``. ``only_selected`` uses the particles
    selected at ``start``.
    ``frame_times`` (the time of every stored frame from frame 0, for frames unevenly spaced in
    time: :func:`ewald.run_info` gives them) averages pairs of frames
    binned by their time difference, in bins of the mean spacing. The spread of times within a
    bin adds a little to ``alpha2`` at the shortest lags (below 0.1 at the first one).
    """

    outputs = (
        Output("table", "non-gaussian", columns=(("Time", "ps"), ("MSD", "Å^2"), ("MQD", "Å^4"), "alpha2")),
        Output("attribute", "{step}.max", "largest alpha2"),
        Output("attribute", "{step}.peak_time", "lag of the largest alpha2", unit="ps"),
    )

    reads_only = True

    def __init__(self, time_per_frame: float = 0.0, start: int = 0, stop: int | None = None, step: int = 1,
                 max_origins: int = 200, unwrapped: bool = False, only_selected: bool = False,
                 frame_times: list | None = None):
        self.time_per_frame = time_per_frame
        self.start = start
        self.stop = stop
        self.step = step
        self.max_origins = max_origins
        self.unwrapped = unwrapped
        self.only_selected = only_selected
        self.frame_times = frame_times

    def modify(self, data, ctx):
        from .. import choices

        table, attrs = self._cached(ctx, lambda: self._compute(ctx))
        data.tables["non-gaussian"] = dict(table)
        data.attributes.update(attrs)
        choices.note(data.attributes, "NonGaussianParameter", self._binned_note(ctx))
        self._label_units(data, ["non-gaussian"], ["NonGaussianParameter.peak_time"])

    def _compute(self, ctx):
        be = ctx.backend
        traj = self._input(ctx, self.only_selected)
        x = traj["Position"]
        u = unwrap_unless(x, traj["cells"], traj["pbc"], self.unwrapped, be, type(self).__name__,
                          images=traj.get("Periodic Image"))
        dt, _ = self._dt()
        times = self._uneven(ctx)
        if times is None:
            r2, r4 = displacement_moments(u, self.max_origins, be)
            t = np.arange(len(r2)) * dt
        else:
            t, r2, r4 = displacement_moments_binned(u, times, dt, self.max_origins, be)
        a2 = non_gaussian_parameter(r2, r4)
        table = {"Time": t, "MSD": r2, "MQD": r4, "alpha2": a2}
        ok = np.isfinite(a2)
        k = int(np.nanargmax(np.where(ok, a2, -np.inf))) if ok.any() else 0
        return table, {"NonGaussianParameter.max": float(a2[k]) if ok.any() else float("nan"),
                       "NonGaussianParameter.peak_time": float(t[k]) if ok.any() else float("nan")}


class LindemannIndex(_TrajectoryModifier):
    """Lindemann index: how much neighbor distances fluctuate, the classic melting criterion.

    For each pair of atoms closer than ``cutoff`` at the start of a block of ``window`` frames,
    ``sqrt(<r_ij^2> - <r_ij>^2) / <r_ij>`` over the block (Berry's pair index), averaged over
    each atom's pairs (:func:`ewald.kernels.lindemann_index`). A crystal stays below about 0.1;
    melting shows as a jump to 0.2-0.3. ``window`` 0 is one block of the whole frame range;
    in a heating run, blocks of a few ps follow the index with temperature. ``cutoff`` 0 takes
    1.2 times the median nearest-neighbor distance of the first frame (between the first and
    second shells of a close-packed metal).

    Writes ``tables['lindemann']`` with ``Time`` (middle of each block; frames without
    ``time_per_frame``), ``Lindemann Index`` (mean over the atoms), and the block's mean
    temperature (``Temp`` or ``Temperature``) when the frames carry a thermo table
    (``tables['Steps']``); the particle property 'Lindemann Index' of the block holding the
    current frame (NaN for an atom without neighbors, 0 outside the frame range) and the
    attributes ``LindemannIndex.value`` (that block's mean) and ``LindemannIndex.cutoff``, and
    ``LindemannIndex.choices`` (:mod:`ewald.choices`: the cutoff and how it was picked, the
    blocks, the time per frame). ``only_selected`` uses the particles selected at ``start``.
    ``frame_times`` (the time of every stored frame from frame 0, for frames unevenly spaced in
    time: :func:`ewald.run_info` gives them) puts each block at its own
    time; ``window`` still counts frames and every frame weighs the same.
    """

    outputs = (
        Output("table", "lindemann", "one row per block",
               columns=(("Time", "ps"), "Lindemann Index", ("Temp", "K"))),
        Output("property", "Lindemann Index", "per atom, block of the current frame"),
        Output("attribute", "{step}.value", "mean index of that block"),
        Output("attribute", "{step}.cutoff", "neighbor cutoff used", unit="Å"),
    )

    reads_only = True

    def __init__(self, window: int = 0, cutoff: float = 0.0, time_per_frame: float = 0.0, start: int = 0,
                 stop: int | None = None, step: int = 1, only_selected: bool = False,
                 frame_times: list | None = None):
        self.window = window
        self.cutoff = cutoff
        self.time_per_frame = time_per_frame
        self.start = start
        self.stop = stop
        self.step = step
        self.only_selected = only_selected
        self.frame_times = frame_times

    def modify(self, data, ctx):
        table, per_atom, starts, cutoff, traj, steps = self._cached(ctx, lambda: self._compute(ctx))
        table = dict(table)
        temp = self._temperatures(data, steps, starts)
        if temp is not None:
            table[temp[0]] = temp[1]
        data.tables["lindemann"] = table
        frames = self._frames(ctx)
        block = None
        if ctx.frame in frames and len(starts):
            k = frames.index(ctx.frame)
            block = int(np.searchsorted(starts, k, side="right") - 1)
        values = per_atom[block] if block is not None else np.zeros(per_atom.shape[1])
        data.particles["Lindemann Index"] = _scatter_to_frame(data, traj, values)
        data.attributes["LindemannIndex.value"] = float(table["Lindemann Index"][block]) if block is not None \
            else float("nan")
        data.attributes["LindemannIndex.cutoff"] = cutoff
        self._note_choices(data, cutoff, traj, self._uneven(ctx) is not None)
        self._label_units(data, ["lindemann"])
        if temp is not None:
            data.units[("lindemann", temp[0])] = "K"

    def _note_choices(self, data, cutoff, traj, own_times: bool = False):
        """Record the cutoff and block length this step picked itself (:mod:`ewald.choices`)."""
        from .. import choices

        if self.cutoff and self.cutoff > 0:
            picked = f"cutoff {cutoff:.3g} Å (given)"
        else:
            picked = f"cutoff {cutoff:.3g} Å (1.2 x the median nearest-neighbor distance of the first frame, cutoff=0)"
        n = len(traj["Position"])
        if self.window and self.window > 0:
            block = f"blocks of {int(self.window)} frames (window)"
        else:
            block = f"one block of all {n} frames (window=0)"
        choices.note(data.attributes, "LindemannIndex", picked, block,
                     OWN_TIMES if own_times else choices.time_per_frame(self.time_per_frame, self._time_unit(data)))

    def _temperatures(self, data, steps, starts):
        """Mean thermo temperature over each block's steps, or None without a thermo table."""
        thermo = data.tables.get("Steps") if "Steps" in data.tables else None
        if thermo is None or not len(starts):
            return None
        name = next((c for c in ("Temp", "Temperature") if c in thermo), None)
        if name is None or "Step" not in thermo:
            return None
        s = np.asarray(thermo["Step"], dtype=float)
        v = np.asarray(thermo[name], dtype=float)
        ends = list(starts[1:]) + [len(steps)]
        out = []
        for a, b in zip(starts, ends):
            lo, hi = float(steps[a]), float(steps[b - 1])
            inside = (s >= lo) & (s <= hi) & np.isfinite(v)
            out.append(float(v[inside].mean()) if inside.any() else float("nan"))
        return name, np.asarray(out)

    def _compute(self, ctx):
        be = ctx.backend
        traj = self._input(ctx, self.only_selected)
        x = traj["Position"]
        u = unwrap_unless(x, traj["cells"], traj["pbc"], False, be, type(self).__name__,
                          images=traj.get("Periodic Image"))
        u = np.asarray(be.to_numpy(u))
        cutoff = float(self.cutoff)
        if cutoff <= 0:
            cutoff = _auto_cutoff(x[0], traj["cells"][0], traj["pbc"], be)
        window = int(self.window) if self.window and self.window > 0 else len(u)
        starts, per_atom = lindemann_index(u, traj["cells"], traj["pbc"], cutoff, window, be)
        clock = self._clock(ctx)
        ends = np.minimum(starts + window, len(u))
        with np.errstate(invalid="ignore"):
            mean = np.array([np.nanmean(row) if np.isfinite(row).any() else np.nan for row in per_atom])
        table = {"Time": 0.5 * (clock[starts] + clock[ends - 1]), "Lindemann Index": mean}
        return table, per_atom, starts, cutoff, traj, np.asarray(traj["Timestep"])


def _auto_cutoff(positions, cell, pbc, backend) -> float:
    """1.2 times the median nearest-neighbor distance (from a search out to 4 A, then 8 A)."""
    from ..data import Cell

    c = Cell(np.asarray(cell, float), pbc=pbc)
    frac = c.to_fractional(np.asarray(positions, float))
    pos = (frac - np.floor(frac) * np.asarray(pbc, float)) @ c.matrix
    be = get_backend(backend)
    for reach in (4.0, 8.0, 16.0):
        i, _, _, dist = find_pairs(pos, c, reach, be)
        i, dist = np.asarray(be.to_numpy(i)), np.asarray(be.to_numpy(dist))
        if len(i) and len(np.unique(i)) == len(pos):
            nearest = np.full(len(pos), np.inf)
            np.minimum.at(nearest, i, dist)
            return 1.2 * float(np.median(nearest))
    raise ValueError("LindemannIndex: no neighbors within 16 A; pass cutoff=")


def _drop_short_visits(seq, stay, edges=None):
    """``seq`` (one ion's site per frame) with every stay shorter than ``stay`` after the first
    one counted at the site before it. ``stay`` is in frames, or in the units of ``edges``: the
    time each frame starts, and the end of the last one."""
    if len(seq) < 2 or (edges is None and stay <= 1):
        return seq
    if edges is None:
        edges = np.arange(len(seq) + 1)
    out = seq.copy()
    change = np.flatnonzero(np.diff(seq)) + 1
    starts, ends = np.r_[0, change], np.r_[change, len(seq)]
    current = seq[0]
    for a, b in zip(starts[1:], ends[1:]):
        if edges[b] - edges[a] >= stay * (1 - 1e-9):
            current = seq[a]
        out[a:b] = current
    return out


def density_sites(positions, cells, pbc, min_distance: float = 1.5, resolution: float = 0.2,
                  smoothing: float = 0.3, threshold: float = 0.02) -> np.ndarray:
    """Sites of mobile ions from their time-averaged density: ``positions`` ``(T, n, 3)`` in the
    cells ``(T, 3, 3)``; the maxima of the density on a ``resolution`` grid (fractional
    coordinates, so a changing cell is followed), smoothed by ``smoothing`` (A), at least
    ``threshold`` times the highest and ``min_distance`` apart; Cartesian positions in the first
    cell, highest first."""
    from scipy import ndimage

    x = np.asarray(positions, float)
    cells = np.asarray(cells, float)
    pbc = np.asarray(pbc, bool)
    frac = np.einsum("tnj,tjk->tnk", x, np.linalg.inv(cells)).reshape(-1, 3)
    frac[:, pbc] %= 1.0
    lengths = np.linalg.norm(cells[0], axis=1)
    lo = np.where(pbc, 0.0, frac.min(0) if len(frac) else 0.0)
    hi = np.where(pbc, 1.0, frac.max(0) + 1e-9 if len(frac) else 1.0)
    bins = np.maximum(4, np.ceil(lengths * (hi - lo) / resolution).astype(int))
    hist, _ = np.histogramdd(frac, bins=bins, range=list(zip(lo, hi)))
    sigma = smoothing / np.maximum(lengths * (hi - lo) / bins, 1e-9)
    modes = ["wrap" if p else "constant" for p in pbc]
    rho = hist
    for axis in range(3):
        rho = ndimage.gaussian_filter1d(rho, sigma[axis], axis=axis, mode=modes[axis])
    peaks = (rho == ndimage.maximum_filter(rho, size=3, mode=modes)) & (rho >= threshold * rho.max()) & (rho > 0)
    idx = np.argwhere(peaks)
    order = np.argsort(-rho[peaks])
    centers = lo + (idx[order] + 0.5) * (hi - lo) / bins
    chosen = []
    for f in centers:
        if chosen:
            d = np.asarray(chosen) - f
            d[:, pbc] -= np.round(d[:, pbc])
            if np.min(np.linalg.norm(d @ cells[0], axis=1)) < min_distance:
                continue
        chosen.append(f)
    return np.asarray(chosen, float).reshape(-1, 3) @ cells[0]


class SiteHopping(_TrajectoryModifier):
    """Site occupancy, hops between sites and residence times of mobile ions.

    The mobile ions are the particles selected at frame ``start`` (all particles if nothing is
    selected). ``sites`` are the positions of those ions at ``start`` (None), an ``(M, 3)``
    array of Cartesian positions in the cell of frame ``start``, or a structure file whose atoms
    (of type ``site_type`` when given) are the sites, e.g. the ideal Li sublattice with its
    vacancies. ``sites="density"`` finds the sites in the run itself: the maxima of the ions'
    time-averaged density over the analyzed frames (a 0.2 A grid smoothed by 0.3 A, maxima at least
    2 % of the highest and ``min_site_distance`` apart), so empty sites the ions visit count too.
    Sites keep their fractional coordinates when the cell changes. An ion belongs to
    its nearest site; with ``site_radius`` > 0 it changes site only once it comes closer than
    ``site_radius`` to a new one, which ignores rattling across the boundary between sites. With
    ``min_stay`` > 0 (units of ``time_per_frame``, frames without it) a visit to another site
    counts only when the ion stays there that long (also at the end of the run); a shorter one
    is counted at the site it came from, which drops back-and-forth flickers between close sites.

    Writes ``tables['site-hops']`` (one row per hop: ``Frame``, ``Time``, ``Particle
    Identifier``, ``From Site``, ``To Site``, ``Distance``), ``tables['residence-times']``
    (histogram of completed stays) and ``tables['site-occupancy']`` (fraction of the analyzed
    frames each site is occupied), the particle properties 'Site Index' (at the current frame,
    -1 outside the analyzed frames or for ions not analyzed) and 'Hop Count', and attributes
    ``SiteHopping.hops``, ``.hop_rate`` (hops per ion per time), ``.mean_residence_time``
    (mean completed stay) and ``.jump_diffusion_coefficient`` (sum of squared hop lengths /
    (6 N t), the uncorrelated random-walk D to compare with the tracer D for the correlation
    factor; A^2 per unit of ``time_per_frame``) and ``.choices``: how sites and hops were defined, in
    words (:mod:`ewald.choices`).
    ``frame_times`` (the time of every stored frame from frame 0, for frames unevenly spaced in
    time: :func:`ewald.run_info` gives them) times hops, stays and rates by
    each frame's own time; ``Occupancy`` stays a fraction of the frames.
    """

    outputs = (
        Output("table", "site-hops", "one row per hop",
               columns=("Frame", ("Time", "ps"), "Particle Identifier", "From Site", "To Site", ("Distance", "Å"))),
        Output("table", "residence-times", "histogram of completed stays", columns=(("Time", "ps"), "Count")),
        Output("table", "site-occupancy", "fraction of frames each site is occupied",
               columns=("Site", "Occupancy", "X", "Y", "Z")),
        Output("property", "Site Index", "site at the current frame (-1: none)"),
        Output("property", "Hop Count", "hops of each ion"),
        Output("attribute", "{step}.hops", "number of hops"),
        Output("attribute", "{step}.sites", "number of sites"),
        Output("attribute", "{step}.hop_rate", "hops per ion per time", unit="1/ps"),
        Output("attribute", "{step}.mean_residence_time", "mean completed stay", unit="ps"),
        Output("attribute", "{step}.jump_diffusion_coefficient", "uncorrelated random-walk D", unit="Å^2/ps"),
    )

    reads_only = True

    ALIASES = {"nbins": "bins"}

    def __init__(self, sites=None, site_type: str = "", site_radius: float = 0.0, time_per_frame: float = 0.0,
                 start: int = 0, stop: int | None = None, step: int = 1, only_selected: bool = False,
                 bins: int = 50, min_stay: float = 0.0, min_site_distance: float = 1.5,
                 frame_times: list | None = None):
        self.sites = sites
        self.site_type = site_type
        self.site_radius = site_radius
        self.min_stay = min_stay
        self.min_site_distance = min_site_distance
        self.time_per_frame = time_per_frame
        self.start = start
        self.stop = stop
        self.step = step
        self.only_selected = only_selected
        self.bins = bins
        self.frame_times = frame_times

    def modify(self, data, ctx):
        res = self._cached(ctx, lambda: self._compute(ctx))
        for name in ("site-hops", "residence-times", "site-occupancy"):
            data.tables[name] = dict(res[name])
        data.attributes.update(res["attributes"])
        self._label_units(data, ["site-hops", "residence-times"], ["SiteHopping.mean_residence_time"],
                          ["SiteHopping.jump_diffusion_coefficient"])
        self._label_units(data, per_time=["SiteHopping.hop_rate"], length2=False)
        frames = list(self._frames(ctx))
        here = ctx.frame % ctx.pipeline.num_frames
        current = res["assign"][frames.index(here)] if here in frames else np.full(len(res["hops"]), -1)
        data.particles["Site Index"] = _scatter_to_frame(data, res["index"], current.astype(float), -1).astype(int)
        data.particles["Hop Count"] = _scatter_to_frame(data, res["index"], res["hops"].astype(float)).astype(int)

    def _site_positions(self, traj, ions):
        cell0 = traj["cells"][0]
        if self.sites is None:
            return np.asarray(traj["Position"][0][ions], float)
        if isinstance(self.sites, str) and self.sites.lower() == "density":
            return density_sites(traj["Position"][:, ions], traj["cells"], traj["pbc"],
                                 getattr(self, "min_site_distance", 1.5))
        if isinstance(self.sites, (str, bytes)) or hasattr(self.sites, "__fspath__"):
            from .. import import_file

            d = import_file(self.sites).compute(0)
            pos = np.asarray(d.positions, float)
            if self.site_type:
                pos = pos[np.asarray(d.types).astype(str) == str(self.site_type)]
            if d.cell.is_valid:  # same fractional coordinates in this trajectory's cell
                pos = pos @ np.linalg.inv(d.cell.matrix) @ cell0
            return pos
        pos = np.asarray(self.sites, float).reshape(-1, 3)
        return pos

    def _choices(self, sites: int, own_times: bool = False) -> str:
        """How sites and hops were defined, in words (:mod:`ewald.choices`)."""
        from .. import choices
        from ..units import time_unit

        if self.sites is None:
            where = f"{sites} sites at the ions' positions at frame {self.start} (sites=None: empty sites are not counted)"
        elif isinstance(self.sites, str) and self.sites.lower() == "density":
            where = (f"{sites} sites at the maxima of the ions' time-averaged density "
                     f"(at least {getattr(self, 'min_site_distance', 1.5):g} Å apart)")
        elif isinstance(self.sites, (str, bytes)) or hasattr(self.sites, "__fspath__"):
            where = f"{sites} sites from {self.sites}" + (f" (type {self.site_type})" if self.site_type else "")
        else:
            where = f"{sites} sites given as positions"
        radius = (f"an ion changes site within {self.site_radius:g} Å of a new one" if self.site_radius > 0
                  else "an ion belongs to its nearest site (site_radius 0: rattling at a boundary counts as hops)")
        stay = getattr(self, "min_stay", 0.0) or 0.0
        unit = time_unit(self._tpf())
        kept = (f"a hop counts after a stay of {stay:g} {unit}" if stay > 0
                else "every change of site is a hop (min_stay 0)")
        out = {}
        choices.note(out, "SiteHopping", where, radius, kept,
                     OWN_TIMES if own_times else choices.time_per_frame(self.time_per_frame))
        return out["SiteHopping.choices"]

    def _compute(self, ctx):
        from scipy.spatial import cKDTree

        first = ctx.input_frame(self._frames(ctx)[0])
        props = ("Position", "Selection") if "Selection" in first else ("Position",)
        traj = self._input(ctx, False, props)
        ions = np.nonzero(_selected(traj, self.only_selected))[0]
        x = np.asarray(traj["Position"][:, ions], float)
        cells, pbc = traj["cells"], np.asarray(traj["pbc"], bool)
        sites = self._site_positions(traj, ions)
        if len(sites) == 0:
            raise ValueError("no sites")
        site_frac = sites @ np.linalg.inv(cells[0])
        site_frac[:, pbc] %= 1.0
        shifts = np.array(np.meshgrid(*[[-1, 0, 1] if p else [0] for p in pbc], indexing="ij")).reshape(3, -1).T
        T, n, M = x.shape[0], x.shape[1], len(sites)
        assign = np.zeros((T, n), int)
        for k in range(T):
            frac = x[k] @ np.linalg.inv(cells[k])
            frac[:, pbc] %= 1.0
            images = (site_frac[None] + shifts[:, None]).reshape(-1, 3) @ cells[k]
            dist, idx = cKDTree(images).query(frac @ cells[k])
            near = idx % M
            if k and self.site_radius > 0:
                near = np.where(dist < self.site_radius, near, assign[k - 1])
            assign[k] = near
        dt, _ = self._dt()
        min_stay = getattr(self, "min_stay", 0.0) or 0.0
        clock, own_times = self._clock(ctx), self._uneven(ctx) is not None
        if min_stay > 0 and n:
            stay, edges = (min_stay, np.r_[clock, clock[-1] + dt]) if own_times else \
                (int(np.ceil(min_stay / dt - 1e-9)), None)
            assign = np.stack([_drop_short_visits(assign[:, i], stay, edges) for i in range(n)], axis=1)
        frames = np.asarray(list(self._frames(ctx)))
        moved = assign[1:] != assign[:-1]                       # (T-1, n)
        step_k, ion_k = np.nonzero(moved)
        a, b = assign[step_k, ion_k], assign[step_k + 1, ion_k]
        d = (site_frac[b] - site_frac[a])
        d[:, pbc] -= np.round(d[:, pbc])
        length = np.linalg.norm(d @ cells[0], axis=1)
        ids = traj["Particle Identifier"]
        pid = (ids[ions] if ids is not None else np.asarray(traj["Index"])[ions])[ion_k]
        hops = {"Frame": frames[step_k + 1], "Time": clock[step_k + 1], "Particle Identifier": pid,
                "From Site": a, "To Site": b, "Distance": length}
        stays = []
        for i in range(n):
            when = np.nonzero(moved[:, i])[0]
            if len(when) > 1:
                stays.append(np.diff(clock[when + 1]))
        stays = np.concatenate(stays) if stays else np.zeros(0)
        hi = max(float(stays.max()) if len(stays) else dt, dt)
        counts, edges = np.histogram(stays, bins=max(1, int(self.bins)), range=(0.0, hi))
        occupied = np.zeros(M)
        for k in range(T):
            occupied[np.unique(assign[k])] += 1
        total_time = float(clock[-1])
        count = len(step_k)
        attrs = {"SiteHopping.hops": int(count), "SiteHopping.sites": int(M),
                 "SiteHopping.hop_rate": count / (n * total_time) if n and total_time > 0 else float("nan"),
                 "SiteHopping.mean_residence_time": float(stays.mean()) if len(stays) else float("nan"),
                 "SiteHopping.jump_diffusion_coefficient":
                     float((length ** 2).sum() / (6 * n * total_time)) if n and total_time > 0 else float("nan"),
                 "SiteHopping.choices": self._choices(M, own_times)}
        index = {"Particle Identifier": ids[ions] if ids is not None else None,
                 "Index": np.asarray(traj["Index"])[ions]}
        return {"site-hops": hops, "attributes": attrs, "assign": assign, "hops": moved.sum(0),
                "index": index, "residence-times": {"Time": 0.5 * (edges[1:] + edges[:-1]), "Count": counts},
                "site-occupancy": {"Site": np.arange(M), "Occupancy": occupied / T,
                                   "X": sites[:, 0], "Y": sites[:, 1], "Z": sites[:, 2]}}
