"""Cavities of porous frameworks (MOFs, zeolites, cages): tables, attributes and see-through spheres."""
from __future__ import annotations

import numpy as np

from ..cavities import DEFAULT_PROBE, find_cavities, sphere_mesh
from ..outputs import Output
from ..pipeline import Modifier

#: sphere colors by cavity kind (D146: see-through, pockets blue, channels orange)
KIND_COLORS = {"pocket": (0.30, 0.55, 0.95), "channel": (0.95, 0.55, 0.20)}


class Cavities(Modifier):
    """Cavities of a porous framework (MOF, zeolite, cage) that a guest of radius ``probe`` fits in.

    The clearance (distance to the nearest atom surface, van der Waals radii from the Alvarez
    table) is computed on a grid of ``spacing`` A over the periodic cell; the space where a guest
    centre fits (clearance >= ``probe`` A, default 1.26: about N2 or CO2) is cut into cavities at its
    windows. A space is a cavity of its own when its widest clearance stands above the window
    leading out of it by at least the fraction ``depth`` (default 1/3) of its rise above the probe;
    windows at least ``separation`` A wide always join (off when None). A cavity that runs into its
    own periodic image through such a window is a ``channel`` (periodic in 1-3 directions), else a
    ``pocket``. With ``exclude_selected``, selected atoms (guests in the pores) are left out.

    Writes table ``cavities`` (one row per cavity, widest first: Label C1, C2, ...; Kind; Periodic
    Dimensions; Volume, the A^3 a guest centre reaches; Widest Clearance, the radius of the largest
    sphere that fits; Widest Point), table ``cavity-windows`` (the widest window between each pair
    of cavities: From, To, Clearance, Position), the attributes below and, with ``spheres``, the
    surface ``cavities``: a see-through sphere of the widest clearance at each widest point, pockets
    blue and channels orange. Needs a cell periodic in all three directions and element names as
    types. The method follows the rules cavitas states for its cavity engine (see
    docs/user/modifiers.md); the code is EWALD's own.
    """

    outputs = (
        Output("table", "cavities", "one row per cavity, widest first",
               columns=("Label", "Kind", "Periodic Dimensions", ("Volume", "A^3"), ("Widest Clearance", "A"),
                        ("Widest Point", "A"))),
        Output("table", "cavity-windows", "the widest window between each pair of cavities",
               columns=("From", "To", ("Clearance", "A"), ("Position", "A"))),
        Output("attribute", "{step}.count", "number of cavities"),
        Output("attribute", "{step}.channels", "number of cavities that run through the crystal"),
        Output("attribute", "{step}.volume", "volume a guest centre reaches, all cavities", unit="A^3"),
        Output("attribute", "{step}.void_fraction", "that volume over the cell volume"),
        Output("attribute", "{step}.largest_clearance", "radius of the largest sphere that fits", unit="A"),
        Output("surface", "cavities", "a see-through sphere per cavity", when="spheres=True"),
    )

    def __init__(self, probe: float = DEFAULT_PROBE, depth: float | None = None, separation: float | None = None,
                 exclude_selected: bool = False, spacing: float = 0.3, spheres: bool = True):
        self.probe = probe
        self.depth = depth
        self.separation = separation
        self.exclude_selected = exclude_selected
        self.spacing = spacing
        self.spheres = spheres

    def modify(self, data, ctx=None):
        cell = data.cell
        if cell is None or not cell.is_valid or not all(cell.pbc):
            raise ValueError("Cavities needs a cell periodic in all three directions")
        excluded = None
        if self.exclude_selected and "Selection" in data:
            excluded = np.asarray(data["Selection"]) != 0
        found = find_cavities(data.positions, data.types, cell.matrix, origin=cell.origin, probe=float(self.probe),
                              depth=self.depth, separation=self.separation, spacing=float(self.spacing),
                              excluded=excluded)
        labels = np.array([f"C{k + 1}" for k in range(found.count)], dtype=str)
        out = data.copy()
        out.tables["cavities"] = {
            "Label": labels,
            "Kind": found.kind.astype(str),
            "Periodic Dimensions": found.periodic_dimensions,
            "Volume": found.volume,
            "Widest Clearance": found.clearance_max,
            "Widest Point": found.widest_point,
        }
        out.tables["cavity-windows"] = {
            "From": labels[found.window_pairs[:, 0]] if found.count else np.zeros(0, str),
            "To": labels[found.window_pairs[:, 1]] if found.count else np.zeros(0, str),
            "Clearance": found.window_clearance,
            "Position": found.window_point,
        }
        volume = float(found.volume.sum())
        name = type(self).__name__
        a = out.attributes
        a[f"{name}.count"] = int(found.count)
        a[f"{name}.channels"] = int((found.periodic_dimensions > 0).sum())
        a[f"{name}.volume"] = volume
        a[f"{name}.void_fraction"] = volume / float(abs(np.linalg.det(cell.matrix)))
        a[f"{name}.largest_clearance"] = float(found.clearance_max.max()) if found.count else 0.0
        if self.spheres and found.count:
            colors = np.array([KIND_COLORS[k] for k in found.kind], float)
            out.surfaces = {**out.surfaces, "cavities": sphere_mesh(found.widest_point, found.clearance_max, colors)}
        return out
