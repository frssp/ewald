"""Per-type colors and radii, renderer-neutral: what every renderer, the scene and the GUI use
for particles that carry no 'Color' or 'Radius' property (re-exported by :mod:`ewald.render`)."""
from __future__ import annotations

import numpy as np

from .colormaps import to_rgb as _rgb
from .data import DataCollection

_FALLBACK_PALETTE = np.array([
    [0.97, 0.38, 0.26], [0.25, 0.52, 0.93], [0.36, 0.78, 0.36], [0.98, 0.80, 0.20],
    [0.65, 0.40, 0.85], [0.20, 0.80, 0.80], [0.95, 0.55, 0.75], [0.60, 0.60, 0.60]])

# view keys that change radii
_RADIUS_KEYS = ("type_radii", "radius_preset", "oxidation_states", "coordination")


def _element(t: str):
    from ase.data import atomic_numbers

    from .radii import element_of

    return atomic_numbers.get(element_of(t))


def type_color(t: str, index: int = 0) -> np.ndarray:
    """Default color of a particle type: Jmol for elements, a palette otherwise (also for the
    elements past Mt, Z > 109, which the Jmol table does not cover)."""
    from ase.data import chemical_symbols

    from .themes import element_color

    z = _element(t)
    rgb = element_color(chemical_symbols[z]) if z else None
    return np.array(rgb if rgb is not None else _FALLBACK_PALETTE[index % len(_FALLBACK_PALETTE)], float)


def type_radius(t: str, scale: float = 0.8, preset: str = "covalent") -> float:
    """Default radius of a particle type: ``scale`` x the ``preset`` radius (see :mod:`ewald.radii`)."""
    from .radii import element_radius

    r = element_radius(str(t), preset)
    return float(r * scale) if r is not None else 0.5


_last_groups: tuple = (None, None)  # (types array, result): one scene build asks several times


def type_groups(types, max_scan: int = 32):
    """Distinct types in order of first appearance and each particle's index into them.

    One vectorized comparison per type: ~20x faster than ``dict.fromkeys`` or
    ``np.unique`` on millions of string labels; many types fall back to ``np.unique``.
    The last result is kept for the same array object (arrays of a DataCollection are never
    changed in place), since radii, colors and the scene all group the same frame's types.
    """
    global _last_groups
    if isinstance(types, np.ndarray) and _last_groups[0] is types and max_scan == 32:
        names, inverse = _last_groups[1]
        return list(names), inverse
    out = _type_groups(np.asarray(types), max_scan)
    if isinstance(types, np.ndarray) and max_scan == 32:
        _last_groups = (types, (list(out[0]), out[1]))
    return out


def _type_groups(types, max_scan):
    inverse = np.zeros(len(types), dtype=np.int32)
    names: list = []
    left = np.ones(len(types), bool)
    while len(types) and len(names) < max_scan:
        i = int(np.argmax(left))
        if not left[i]:
            break
        match = types == types[i]
        inverse[match] = len(names)
        names.append(types[i].item())
        left &= ~match
    rest = np.flatnonzero(left)
    if not len(rest):
        return names, inverse
    uniq, first, inv = np.unique(types[rest], return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty(len(order), dtype=np.int32)
    rank[order] = np.arange(len(order), dtype=np.int32)
    inverse[rest] = len(names) + rank[inv.ravel()]
    names.extend(uniq[order].tolist())
    return names, inverse


def _color_table(names, type_colors=None) -> np.ndarray:
    return np.array([_rgb(c) if (c := (type_colors or {}).get(t)) is not None else type_color(t, k)
                     for k, t in enumerate(names)], float).reshape(-1, 3)


def _radius_table(names, scale=0.8, type_radii=None, data=None, radius_preset="covalent",
                  oxidation_states=None, coordination=None) -> np.ndarray:
    """Radius per type name: ``type_radii`` first, else ``scale`` x the preset radius (0.5 if unknown)."""
    type_radii = type_radii or {}
    table = {}
    if data is not None and any(type_radii.get(t) is None for t in names):
        from .radii import resolve

        table = resolve(data, radius_preset, oxidation_states, coordination).radii
    return np.array([r if (r := type_radii.get(t)) is not None
                     else (table[str(t)] * scale if str(t) in table else 0.5) for t in names], float)


def default_colors(data: DataCollection, type_colors: dict | None = None) -> np.ndarray:
    """Per-particle RGB: the 'Color' property, else per-type colors (overrides first)."""
    if "Color" in data:
        return np.asarray(data["Color"], float)
    names, inverse = type_groups(data.types)
    return _color_table(names, type_colors)[inverse]


def default_radii(data: DataCollection, scale: float = 0.8, type_radii: dict | None = None,
                  radius_preset: str = "covalent", oxidation_states: dict | None = None,
                  coordination: dict | None = None) -> np.ndarray:
    """Per-particle radii: the 'Radius' property, else ``type_radii``, else ``scale`` x the preset radius.

    ``radius_preset`` is one of :data:`ewald.radii.PRESETS` ('covalent', 'atomic', 'vdW', 'ionic', ...);
    the ionic presets use ``oxidation_states``/``coordination`` per type, or guess them.
    """
    if "Radius" in data:
        return np.asarray(data["Radius"], float)
    names, inverse = type_groups(data.types)
    return _radius_table(names, scale, type_radii, data, radius_preset, oxidation_states, coordination)[inverse]
