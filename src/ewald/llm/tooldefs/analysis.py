"""Analysis tools: RDF, symmetry, diffraction, MSD, run checks.

Part of :class:`ewald.llm.tools.Toolset`: ``register(toolset)`` adds these tools to it, in the
order the model sees them (the order is part of the cached prompt)."""
from __future__ import annotations

import numpy as np

from .. import describe as _describe
from ..tools import FRAME_P, _obj, downsample


def register(self) -> None:
    """Add this group's tools to the :class:`~ewald.llm.tools.Toolset` ``self``."""
    T = self.tool
    frame_p = FRAME_P

    @T("compute_rdf",
       "Radial distribution function g(r) of a frame (total, plus partial pairs). Returns peak positions "
       "and a downsampled table.",
       _obj({"frame": frame_p, "cutoff": {"type": "number", "description": "r_max in Angstrom (default 6)"},
             "bins": {"type": "integer"}, "partial": {"type": "boolean"}}))
    def compute_rdf(frame=None, cutoff=6.0, bins=200, partial=True):
        from ...kernels import rdf

        data = self._need_pipeline().compute(self._frame(frame))
        types = data.types if partial and len(np.unique(data.types)) > 1 else None
        table = rdf(data.positions, data.cell, cutoff, bins, types=types)
        return {"peaks": _describe.rdf_peaks(data, rmax=cutoff, nbins=bins, partial=partial),
                "table": downsample(table)}

    @T("analyze_symmetry",
       "Space group (Hermann-Mauguin and number), point group, crystal system and the Wyckoff site of every "
       "symmetry-unique atom of a frame (spglib). symprec is the distance tolerance in Angstrom.",
       _obj({"frame": frame_p, "symprec": {"type": "number", "description": "default 0.01"}}))
    def analyze_symmetry(frame=None, symprec=0.01):
        from ...modifiers.symmetry import SymmetryAnalysis

        data = self._need_pipeline().compute(self._frame(frame)).copy()
        SymmetryAnalysis(symprec=symprec).modify(data, None)
        out = {k.split(".", 1)[1]: v for k, v in data.attributes.items() if k.startswith("SymmetryAnalysis.")}
        frac = data.cell.to_fractional(data.positions) % 1.0
        eq = data["Equivalent Atom"]
        out["sites"] = [{"index": int(i), "type": str(data.types[i]), "wyckoff": str(data["Wyckoff Position"][i]),
                         "site_symmetry": str(data["Site Symmetry"][i]),
                         "fractional": np.round(frac[i], 4).tolist()} for i in np.unique(eq)[:40]]
        return out

    @T("compute_diffraction",
       "Powder X-ray or neutron diffraction peaks of a frame (2-theta, d, hkl, relative intensity; strongest "
       "first), or the structure factor S(q) when kind='sq'.",
       _obj({"frame": frame_p, "kind": {"type": "string", "enum": ["xrd", "neutron", "sq"]},
             "wavelength": {"type": "string", "description": "Angstrom or 'CuKa', 'MoKa', ... (default CuKa)"},
             "two_theta_max": {"type": "number"}, "q_max": {"type": "number"}}))
    def compute_diffraction(frame=None, kind="xrd", wavelength="CuKa", two_theta_max=90.0, q_max=10.0):
        from ... import diffraction as dif

        data = self._need_pipeline().compute(self._frame(frame))
        if kind == "sq":
            table = dif.structure_factor(data.positions, data.cell, q_max, 200, types=data.types)
            return {"table": downsample(table)}
        p = dif.powder_peaks(data.positions, data.types, data.cell, wavelength,
                             "neutron" if kind == "neutron" else "xray", (5.0, two_theta_max))
        order = np.argsort(-p["Intensity"])[:25]
        return {"num_peaks": int(len(p["2theta"])), "wavelength": dif.wavelength_of(wavelength),
                "peaks": [{"2theta": round(float(p["2theta"][i]), 3), "d": round(float(p["d"][i]), 4),
                           "hkl": [int(p["h"][i]), int(p["k"][i]), int(p["l"][i])],
                           "intensity": round(float(p["Intensity"][i]), 2),
                           "multiplicity": int(p["Multiplicity"][i])} for i in order]}

    @T("compute_msd",
       "Time-averaged mean squared displacement over source frames (unwrapped, matched by identifier), per "
       "type, with a linear-regime fit D = slope/6, and how the MSD splits over x, y and z ('axes': the "
       "fraction along each, 1/3 each for isotropic diffusion; near 0 along an axis means no transport "
       "along it, e.g. diffusion in a plane or along a channel). timestep_fs (time between stored frames) "
       "defaults to what the run's INCAR / log.lammps says (see check_run); with it D is in cm^2/s, else in "
       "A^2 per frame.",
       _obj({"start": {"type": "integer"}, "stop": {"type": "integer"}, "step": {"type": "integer"},
             "timestep_fs": {"type": "number"},
             "fit_range": {"type": "array", "items": {"type": "number"},
                           "description": "fraction of lags used for the fit, default [0.1, 0.5]"},
             "unwrapped": {"type": "boolean", "description": "coordinates are already unwrapped"}}))
    def compute_msd(start=0, stop=None, step=1, timestep_fs=None, fit_range=(0.1, 0.5), unwrapped=False):
        from ...kernels import trajectory_msd
        from ...runinfo import run_info

        if timestep_fs is None and run_info(self._need_pipeline()).time_per_frame:
            timestep_fs = run_info(self._need_pipeline()).time_per_frame * 1000.0
        table = trajectory_msd(self._need_pipeline(), start, stop, step, unwrapped=unwrapped, by_axis=True)
        axes = {k: table.pop(k) for k in [k for k in table if k[-2:] in (" x", " y", " z")]}
        lag = np.asarray(table["lag"], float)
        lo, hi = (int(f * len(lag)) for f in fit_range)
        hi = max(hi, lo + 2)
        fits = {}
        for k, msd in table.items():
            if k == "lag" or len(lag) < 3:
                continue
            slope, icpt = np.polyfit(lag[lo:hi], np.asarray(msd)[lo:hi], 1)
            d = slope / 6.0
            entry = {"slope_A2_per_frame": float(slope), "intercept_A2": float(icpt)}
            if timestep_fs:
                entry["D_cm2_per_s"] = float(d / timestep_fs * 1e-1)  # A^2/fs -> cm^2/s
            else:
                entry["D_A2_per_frame"] = float(d)
            end = min(hi, len(lag)) - 1
            parts = {a: float(np.asarray(axes[f"{k} {a}"])[end]) for a in "xyz" if f"{k} {a}" in axes}
            total = sum(parts.values())
            if total > 0:
                entry["axes"] = {a: round(v / total, 3) for a, v in parts.items()}
            fits[k] = entry
        return {"fit_lags": [float(lag[lo]), float(lag[min(hi, len(lag)) - 1])] if len(lag) else [],
                "fits": fits, "table": downsample(table)}

    @T("check_run",
       "What the loaded run is and whether it can be trusted, from its input and log files (INCAR, OSZICAR, "
       "OUTCAR, log.lammps): code, kind (md/relax/static/neb), ensemble, target temperature, MD time step and "
       "time per stored frame, then findings: SCF steps that hit NELM, relaxation not converged, the first "
       "equilibrated frame of MD, temperature off target, energy drift, LAMMPS warnings/errors, atoms too close. "
       "Call it first on a new MD or relaxation output, and cite its findings.",
       _obj({}))
    def check_run():
        from ...runinfo import check_run as _check

        return _check(self._need_pipeline()).to_dict()
