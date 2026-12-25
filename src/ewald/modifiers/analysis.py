"""Structure analysis modifiers with CPU/GPU backends."""
from __future__ import annotations

import numpy as np

from ..kernels import rdf_from_pairs
from ..neighbors import find_pairs
from ..outputs import Output
from ..pipeline import Modifier


class CoordinationAnalysis(Modifier):
    """Coordination numbers within ``cutoff`` and the radial distribution function.

    Writes 'Coordination', ``tables['coordination-rdf']`` (``r``, ``g(r)``, ``g(r) A-B`` if
    ``partial``) and the first shell: ``.first_peak``, ``.first_minimum``, ``.first_shell``.
    Runs on the pipeline's device (``compute(device="cuda")``).

    Those (``CoordinationAnalysis.first_peak``, ``.first_peak_height``, ``.first_minimum``,
    ``.first_shell``) are there when the cutoff reaches past the first minimum: ``first_peak`` is r
    of the first clear maximum and ``first_peak_height`` g there, ``first_minimum`` the r of the minimum
    after it (a natural coordination cutoff), ``first_shell`` the mean number of neighbors closer
    than that, counted from the distances rather than the histogram. Per pair the names end in
    ``.A-B``, and ``first_shell.A-B`` is the mean number of B atoms around an A atom (both orders
    are given). ``CoordinationAnalysis.choices`` says how peak and minimum were found.
    """

    outputs = (
        Output("property", "Coordination", "neighbors within cutoff"),
        Output("table", "coordination-rdf", "radial distribution function",
               columns=(("r", "Å"), "g(r)", "g(r) <A>-<B>")),
        Output("attribute", "{step}.first_peak", "r of the first g(r) maximum", unit="Å"),
        Output("attribute", "{step}.first_peak_height", "g(r) at the first peak"),
        Output("attribute", "{step}.first_minimum", "r of the first minimum after it", unit="Å"),
        Output("attribute", "{step}.first_shell", "neighbors in the first shell (integral of g(r) to the minimum)"),
        Output("attribute", "{step}.first_peak.<A>-<B>", "first peak, minimum and shell per pair "
               "(also .first_peak_height, .first_minimum, .first_shell)", when="partial=True"),
        Output("attribute", "{step}.first_peak_height.<A>-<B>", when="partial=True"),
        Output("attribute", "{step}.first_minimum.<A>-<B>", when="partial=True"),
        Output("attribute", "{step}.first_shell.<A>-<B>", "<B> neighbors per <A> in the first shell", when="partial=True"),
    )

    ALIASES = {"number_of_bins": "bins"}   # OVITO's name
    #: it only adds results, so trajectory steps below read the file in large pieces
    #: (``_TrajectoryModifier.reads_only``)
    reads_only = True

    def __init__(self, cutoff: float = 3.2, bins: int = 200, partial: bool = False):
        self.cutoff = cutoff
        self.bins = bins
        self.partial = partial

    def modify(self, data, ctx):
        self._check_positive("cutoff", "bins")
        be, xp = ctx.backend, ctx.xp
        n = data.count
        # Half list (i < j): half the pairs to find, histogram and transfer.
        i, j, _, dist = find_pairs(data.positions, data.cell, self.cutoff, be, half=True)
        coord = xp.bincount(i, minlength=n) + xp.bincount(j, minlength=n)
        data.particles["Coordination"] = be.to_numpy(coord).astype(np.int64)
        volume = data.cell.volume if data.cell.is_valid else np.prod(np.ptp(data.positions, 0) + 1e-9)
        data.tables["coordination-rdf"] = rdf_from_pairs(
            dist, n, volume, self.cutoff, self.bins, be, half=True,
            i=i, j=j, types=data.types if self.partial else None)
        self._first_shells(data, be, i, j, dist)

    def _first_shells(self, data, be, i, j, dist):
        """The first-shell attributes (class docstring) of the g(r) columns just written."""
        from .. import choices
        from ..kernels import first_shell

        table = data.tables["coordination-rdf"]
        r = np.asarray(table["r"])
        attrs = data.attributes
        dist = be.to_numpy(dist)
        names, codes = (np.unique(np.asarray(data.types), return_inverse=True) if self.partial else ((), None))
        counts = np.bincount(codes, minlength=len(names)) if codes is not None else None
        found = missing = 0
        for column, g in table.items():
            if column == "r":
                continue
            shell = first_shell(r, g)
            pair = column[len("g(r) "):] if column != "g(r)" else ""
            suffix = f".{pair}" if pair else ""
            if shell is None:
                missing += 1
                continue
            found += 1
            peak, low, height = shell
            rmin = float(r[low])
            attrs[f"CoordinationAnalysis.first_peak{suffix}"] = float(r[peak])
            attrs[f"CoordinationAnalysis.first_peak_height{suffix}"] = height
            attrs[f"CoordinationAnalysis.first_minimum{suffix}"] = rmin
            close = dist < rmin
            if not pair:
                attrs["CoordinationAnalysis.first_shell"] = 2.0 * int(close.sum()) / max(data.count, 1)
                continue
            a, b = pair.split("-", 1) if pair.count("-") == 1 else (None, None)
            ia = int(np.searchsorted(names, a)) if a is not None else -1
            ib = int(np.searchsorted(names, b)) if b is not None else -1
            if not (0 <= ia < len(names) and names[ia] == a and 0 <= ib < len(names) and names[ib] == b):
                continue
            ti, tj = codes[be.to_numpy(i)[close]], codes[be.to_numpy(j)[close]]
            if ia == ib:
                n_ab = 2 * int(((ti == ia) & (tj == ia)).sum())
                attrs[f"CoordinationAnalysis.first_shell.{a}-{a}"] = n_ab / max(int(counts[ia]), 1)
            else:
                n_ab = int((((ti == ia) & (tj == ib)) | ((ti == ib) & (tj == ia))).sum())
                attrs[f"CoordinationAnalysis.first_shell.{a}-{b}"] = n_ab / max(int(counts[ia]), 1)
                attrs[f"CoordinationAnalysis.first_shell.{b}-{a}"] = n_ab / max(int(counts[ib]), 1)
        if found:
            choices.note(attrs, "CoordinationAnalysis",
                         "first peak and first minimum of this frame's g(r) smoothed over 0.1 A, first_shell "
                         "counts neighbors closer than first_minimum (a time average is steadier: "
                         "TimeAveraging('table:coordination-rdf') writes TimeAveraging.first_*)")
        if missing:
            choices.note(attrs, "CoordinationAnalysis",
                         f"no first minimum within cutoff {self.cutoff:g} A for {missing} g(r) column(s): "
                         "raise cutoff to get first_shell")


class CalculateDisplacements(Modifier):
    """Displacement from a reference frame (minimum-image convention).

    Particles are matched by 'Particle Identifier' when present, otherwise by index.
    Writes 'Displacement' (vector) and 'Displacement Magnitude', and the attribute
    'CalculateDisplacements.msd' (mean squared displacement).
    """

    outputs = (
        Output("property", "Displacement", "vector from the reference position (minimum image)", unit="Å"),
        Output("property", "Displacement Magnitude", unit="Å"),
        Output("attribute", "{step}.msd", "mean squared displacement from the reference", unit="Å^2"),
    )

    reads_only = True   # adds results, moves nothing: trajectory steps below read the file in pieces

    def __init__(self, reference_frame: int = 0, minimum_image: bool = True):
        self.reference_frame = reference_frame
        self.minimum_image = minimum_image

    def modify(self, data, ctx):
        be, xp = ctx.backend, ctx.xp
        ref = ctx.source_frame(self.reference_frame)
        ref_pos = ref.positions
        if "Particle Identifier" in data and "Particle Identifier" in ref:
            ref_ids = ref["Particle Identifier"]
            order = np.argsort(ref_ids)
            idx = np.searchsorted(ref_ids[order], data["Particle Identifier"])
            idx = np.clip(idx, 0, len(order) - 1)
            if np.any(ref_ids[order][idx] != data["Particle Identifier"]):
                raise ValueError("some particle identifiers are missing in the reference frame")
            ref_pos = ref_pos[order][idx]
        elif ref.count != data.count:
            raise ValueError("particle count differs from reference and no identifiers to match")
        d = xp.asarray(data.positions) - xp.asarray(ref_pos)
        if self.minimum_image and data.cell.is_valid and data.cell.pbc.any():
            # Use the current cell (OVITO default 'off' affine mapping).
            inv = xp.asarray(np.linalg.inv(data.cell.matrix))
            f = d @ inv
            f = f - xp.round(f) * xp.asarray(data.cell.pbc.astype(float))
            d = f @ xp.asarray(data.cell.matrix)
        disp = be.to_numpy(d)
        data.particles["Displacement"] = disp
        mag = np.linalg.norm(disp, axis=1)
        data.particles["Displacement Magnitude"] = mag
        data.attributes["CalculateDisplacements.msd"] = float(np.mean(mag ** 2)) if len(mag) else 0.0
