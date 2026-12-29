"""Cavities of a periodic framework: the empty space a guest of radius ``probe`` fits in, cut into cavities.

The method (EWALD's own; the rules follow the ones cavitas states for its cavity engine,
https://github.com/deng-group/cavitas, docs/cavity-component.md, but no code is taken from it):

1. **Clearance.** On a grid over the cell, the clearance of a point is its distance to the nearest
   atom *surface*: ``min_j |r - r_j| - R_j`` with van der Waals radii ``R`` (Alvarez by default),
   over every periodic image. A guest centre fits where the clearance is at least ``probe``.
2. **Basins.** Points that fit are joined from the widest down (a watershed on the clearance with a
   union-find that remembers, for every point, which periodic image of its basin it is in). Every
   local maximum starts a basin; where two basins first touch, the point is their window.
3. **Cavity or not.** At a window of clearance ``w``, the basin with the lower peak ``p`` stays a
   cavity of its own only when it stands clearly above the window: ``p - w >= depth * (p - probe)``
   and ``p - w >= noise``. Otherwise it is a bulge of its neighbour and the two join. Windows at least
   ``separation`` wide always join, and so do basins whose peaks are nearer than two probe radii (two
   guest centres cannot both sit there).
4. **Channels.** A basin that meets a periodic image of itself through a window it would join by
   the same rule runs through the crystal: a channel, periodic in as many directions as independent
   lattice vectors it meets itself by (1-3). Otherwise it is a pocket.
5. **Numbers.** Volume = the grid points of the cavity times the volume per point (the volume a guest
   centre can reach). The widest point is the cavity's grid maximum refined off the grid; its
   clearance is the radius of the largest sphere that fits.

Everything is in Angstrom. :func:`find_cavities` returns plain arrays; ``Cavities`` (the step,
:mod:`ewald.modifiers.cavities`) puts them into tables, attributes and a sphere mesh.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .numba_guard import lazy_jit

#: default probe radius (A): the clearance a guest centre needs
DEFAULT_PROBE = 1.26
#: a basin less than this far (A) above its window is never a cavity of its own (grid noise)
NOISE = 0.05
#: default fraction of a basin's rise above the probe its window must lie below it
DEFAULT_DEPTH = 1.0 / 3.0
#: the most grid points a search makes before asking for a coarser spacing
MAX_POINTS = 16_000_000


@dataclass
class CavitySearch:
    """What :func:`find_cavities` found. Cavity arrays are ordered widest first."""

    probe: float
    clearance_max: np.ndarray          # per cavity: widest clearance (A)
    widest_point: np.ndarray           # per cavity: Cartesian point of it (A, in the cell's frame)
    volume: np.ndarray                 # per cavity: volume a guest centre reaches (A^3)
    periodic_dimensions: np.ndarray    # per cavity: 0 for a pocket, 1-3 for a channel
    window_pairs: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.int64))   # cavity indices
    window_clearance: np.ndarray = field(default_factory=lambda: np.zeros(0))
    window_point: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    labels: np.ndarray | None = None   # cavity index per grid point (-1: no guest centre fits)
    clearance: np.ndarray | None = None   # the clearance grid

    @property
    def count(self) -> int:
        return len(self.volume)

    @property
    def kind(self) -> np.ndarray:
        return np.where(self.periodic_dimensions > 0, "channel", "pocket")


def vdw_radii(types) -> np.ndarray:
    """Alvarez van der Waals radius (A) of each element name in ``types``; ValueError for a type
    that is no element."""
    from .radii import _table_radius, element_of

    types = np.asarray(types).astype(str)
    names, inverse = np.unique(types, return_inverse=True)
    radii = np.array([(_table_radius(element_of(n), "vdW") or np.nan) if element_of(n) else np.nan
                      for n in names], float)
    bad = [str(n) for n, r in zip(names, radii) if not np.isfinite(r) or r <= 0]
    if bad:
        raise ValueError(f"no van der Waals radius for type(s) {bad}: cavities need element names as particle "
                         "types (load numbered LAMMPS types with type_map={1: 'Zn', ...}) or radii=")
    return radii[inverse]


def grid_shape(matrix, spacing: float) -> tuple[int, int, int]:
    lengths = np.linalg.norm(np.asarray(matrix, float), axis=1)
    return tuple(int(max(4, np.ceil(L / spacing))) for L in lengths)


def clearance_grid(positions, radii, matrix, shape, origin=None) -> np.ndarray:
    """Distance from every grid point (fractional ``i/n``) to the nearest atom surface, periodic in
    all three directions. One KD-tree per distinct radius over enough periodic images that the
    nearest one is always among them."""
    from scipy.spatial import cKDTree

    m = np.asarray(matrix, float)
    origin = np.zeros(3) if origin is None else np.asarray(origin, float)
    pos = np.asarray(positions, float) - origin
    frac = np.linalg.solve(m.T, pos.T).T % 1.0
    pos = frac @ m
    axes = [np.arange(n) / n for n in shape]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3) @ m
    # every point lies within half the longest cell diagonal of an image of any atom
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float) @ m
    reach = 0.5 * max(np.linalg.norm(a - b) for a in corners for b in corners) + 1e-6
    volume = abs(np.linalg.det(m))
    widths = [volume / np.linalg.norm(np.cross(m[(k + 1) % 3], m[(k + 2) % 3])) for k in range(3)]
    reps = [int(np.ceil(reach / w)) + 1 for w in widths]
    shifts = np.stack(np.meshgrid(*[np.arange(-r, r + 1) for r in reps], indexing="ij"), -1).reshape(-1, 3) @ m
    out = np.full(len(g), np.inf)
    radii = np.asarray(radii, float)
    for r in np.unique(radii):
        mine = pos[radii == r]
        images = (mine[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
        d, _ = cKDTree(images).query(g, k=1, workers=-1)
        np.minimum(out, d - r, out=out)
    return out.reshape(shape)


@lazy_jit(cache=True, nogil=True)
def _find(parent, off, x):  # pragma: no cover - compiled
    """Root of ``x`` and the image offset of ``x`` in the root's frame (path compressed)."""
    root = x
    sx = 0
    sy = 0
    sz = 0
    while parent[root] != root:
        sx += off[root, 0]
        sy += off[root, 1]
        sz += off[root, 2]
        root = parent[root]
    # compress: point every node on the path straight at the root with its total offset
    node = x
    tx, ty, tz = sx, sy, sz
    while parent[node] != root and parent[node] != node:
        nxt = parent[node]
        ox, oy, oz = off[node, 0], off[node, 1], off[node, 2]
        parent[node] = root
        off[node, 0] = tx
        off[node, 1] = ty
        off[node, 2] = tz
        tx -= ox
        ty -= oy
        tz -= oz
        node = nxt
    return root, sx, sy, sz


#: the compiled :func:`_find` that :func:`_watershed` calls (set before its first compile)
_find_nb = None


@lazy_jit(cache=True, nogil=True)
def _watershed(order, clear, nx, ny, nz, probe, depth, noise, separation, near2, frac_cart,
               parent, off, peak, events, n_events):  # pragma: no cover - compiled
    """Join the points in ``order`` (widest first). ``events`` rows: kind (0 window between two
    roots, 1 the root meets its own image), root a, root b, point, clearance, shift x, y, z.

    ``near2``: squared distance (A^2) under which two peaks join; ``frac_cart`` the cell matrix."""
    nyz = ny * nz
    done = np.zeros(nx * ny * nz, np.bool_)
    for idx in range(len(order)):
        v = order[idx]
        c = clear[v]
        parent[v] = v
        off[v, 0] = 0
        off[v, 1] = 0
        off[v, 2] = 0
        peak[v] = v
        done[v] = True
        i = v // nyz
        j = (v // nz) % ny
        k = v % nz
        for nb in range(27):
            if nb == 13:
                continue
            di = nb // 9 - 1
            dj = (nb // 3) % 3 - 1
            dk = nb % 3 - 1
            ii = i + di
            jj = j + dj
            kk = k + dk
            sx = 0
            sy = 0
            sz = 0
            if ii >= nx:
                ii -= nx
                sx = 1
            elif ii < 0:
                ii += nx
                sx = -1
            if jj >= ny:
                jj -= ny
                sy = 1
            elif jj < 0:
                jj += ny
                sy = -1
            if kk >= nz:
                kk -= nz
                sz = 1
            elif kk < 0:
                kk += nz
                sz = -1
            u = ii * nyz + jj * nz + kk
            if not done[u]:
                continue
            ru, ux, uy, uz = _find_nb(parent, off, u)
            rv, vx, vy, vz = _find_nb(parent, off, v)
            pu = clear[peak[ru]]
            pv = clear[peak[rv]]
            if ru == rv:
                # u sits in image (ux,uy,uz) of the root, v in (vx,vy,vz); adjacent means u = v + s
                dx = ux - vx - sx
                dy = uy - vy - sy
                dz = uz - vz - sz
                if dx != 0 or dy != 0 or dz != 0:
                    rise = pu - c
                    join = c >= probe and (rise < depth * (pu - probe) or rise < noise or c >= separation)
                    if n_events[0] < len(events):
                        e = n_events[0]
                        events[e, 0] = 1.0 if join else 0.0
                        events[e, 1] = ru
                        events[e, 2] = ru
                        events[e, 3] = v
                        events[e, 4] = c
                        events[e, 5] = dx
                        events[e, 6] = dy
                        events[e, 7] = dz
                        n_events[0] += 1
                continue
            low = pu if pu < pv else pv
            rise = low - c
            join = rise < depth * (low - probe) or rise < noise or c >= separation
            if not join and c >= probe:
                # peaks nearer than two probe radii (nearest images) join too, through a window a guest crosses
                a = peak[ru]
                b = peak[rv]
                fa0 = (a // nyz) / nx
                fa1 = ((a // nz) % ny) / ny
                fa2 = (a % nz) / nz
                fb0 = (b // nyz) / nx
                fb1 = ((b // nz) % ny) / ny
                fb2 = (b % nz) / nz
                best = 1e300
                for ax in range(-1, 2):
                    for ay in range(-1, 2):
                        for az in range(-1, 2):
                            d0 = fb0 - fa0 + ax
                            d1 = fb1 - fa1 + ay
                            d2 = fb2 - fa2 + az
                            x = d0 * frac_cart[0, 0] + d1 * frac_cart[1, 0] + d2 * frac_cart[2, 0]
                            y = d0 * frac_cart[0, 1] + d1 * frac_cart[1, 1] + d2 * frac_cart[2, 1]
                            z = d0 * frac_cart[0, 2] + d1 * frac_cart[1, 2] + d2 * frac_cart[2, 2]
                            r2 = x * x + y * y + z * z
                            if r2 < best:
                                best = r2
                join = best < near2
            if join:
                # hang the root with the lower peak under the other; keep v = u - s consistent
                if pu < pv or (pu == pv and ru > rv):
                    parent[ru] = rv
                    off[ru, 0] = vx + sx - ux
                    off[ru, 1] = vy + sy - uy
                    off[ru, 2] = vz + sz - uz
                else:
                    parent[rv] = ru
                    off[rv, 0] = ux - sx - vx
                    off[rv, 1] = uy - sy - vy
                    off[rv, 2] = uz - sz - vz
            elif n_events[0] < len(events):
                e = n_events[0]
                events[e, 0] = 2.0
                events[e, 1] = ru
                events[e, 2] = rv
                events[e, 3] = v
                events[e, 4] = c
                n_events[0] += 1


def _refine(point, trees, start_clear, reach):
    """The clearance maximum near ``point``, or the grid point: the centre of the largest sphere
    clear of the nearby atom spheres, ``max t`` with ``|x - c_j| - R_j >= t`` for the nearest atoms
    (SLSQP; smooth constraints, where the clearance itself has creases)."""
    from scipy.optimize import minimize

    point = np.asarray(point, float)
    centres, radii = [], []
    for r, tree in trees:
        k = min(12, tree.n)
        _, idx = tree.query(point, k=k)
        centres.append(tree.data[np.atleast_1d(idx)])
        radii.append(np.full(len(np.atleast_1d(idx)), r))
    c = np.concatenate(centres)
    rr = np.concatenate(radii)
    order = np.argsort(np.linalg.norm(c - point, axis=1) - rr)[:16]
    c, rr = c[order], rr[order]

    def cons(z):
        return np.linalg.norm(c - z[:3], axis=1) - rr - z[3]

    z0 = np.append(point, start_clear)
    res = minimize(lambda z: -z[3], z0, method="SLSQP", constraints=[{"type": "ineq", "fun": cons}],
                   options={"maxiter": 200, "ftol": 1e-10})
    if np.all(np.isfinite(res.x)) and np.linalg.norm(res.x[:3] - point) <= reach:
        x = np.asarray(res.x[:3], float)
        exact = min(tree.query(x, k=1)[0] - r for r, tree in trees)   # with every atom, not only the nearest 16
        if exact >= start_clear - 1e-9:
            return x, float(exact)
    return point, float(start_clear)


def find_cavities(positions, types=None, matrix=None, *, radii=None, origin=None, probe: float = DEFAULT_PROBE,
                  depth: float | None = None, separation: float | None = None, spacing: float = 0.3,
                  excluded=None, keep_grid: bool = False) -> CavitySearch:
    """Cavities a guest centre of clearance ``probe`` (A) fits in, in the periodic cell ``matrix``
    (rows a, b, c; origin ``origin``). Radii are ``radii`` or the Alvarez van der Waals radii of
    ``types``; atoms in ``excluded`` (indices or a mask) are left out. See the module docstring for
    ``depth`` (default 1/3) and ``separation`` (off by default)."""
    from scipy.spatial import cKDTree

    m = np.asarray(matrix, float).reshape(3, 3)
    pos = np.asarray(positions, float).reshape(-1, 3)
    origin = np.zeros(3) if origin is None else np.asarray(origin, float)
    r = vdw_radii(types) if radii is None else np.broadcast_to(np.asarray(radii, float), (len(pos),))
    if excluded is not None and len(np.atleast_1d(excluded)):
        ex = np.asarray(excluded)
        keep = ~ex if ex.dtype == bool else ~np.isin(np.arange(len(pos)), ex)
        pos, r = pos[keep], np.asarray(r)[keep]
    if not len(pos):
        raise ValueError("no atoms left to make a framework")
    if probe <= 0:
        raise ValueError("probe must be positive")
    shape = grid_shape(m, spacing)
    npts = int(np.prod(shape))
    if npts > MAX_POINTS:
        raise ValueError(f"a {shape[0]}x{shape[1]}x{shape[2]} grid ({npts:,} points) is too large: use the unit "
                         f"cell, or a larger spacing (now {spacing} A)")
    clear = clearance_grid(pos, r, m, shape, origin)
    flat = clear.ravel()
    # the clearance changes by at most the distance moved, so a maximum between grid points lies at
    # most half a voxel diagonal above the grid: take points that close below the probe too, and keep
    # only cavities whose refined maximum reaches the probe (volumes count points at the probe or above)
    vox = m / np.array(shape)[:, None]
    half_diag = 0.5 * max(np.linalg.norm(vox[0] * a + vox[1] * b + vox[2] * c)
                          for a in (-1, 1) for b in (-1, 1) for c in (-1, 1))
    fits = np.flatnonzero(flat >= probe - half_diag)
    depth = DEFAULT_DEPTH if depth is None else float(depth)
    sep = np.inf if separation is None else float(separation)
    if not len(fits):
        empty = np.zeros(0)
        return CavitySearch(probe, empty, np.zeros((0, 3)), empty, np.zeros(0, np.int64),
                            labels=np.full(shape, -1) if keep_grid else None, clearance=clear if keep_grid else None)
    global _find_nb
    if _find_nb is None:
        _find_nb = _find.dispatcher
    order = fits[np.argsort(-flat[fits], kind="stable")].astype(np.int64)
    parent = np.full(npts, -1, np.int64)
    off = np.zeros((npts, 3), np.int64)
    peak = np.full(npts, -1, np.int64)
    events = np.zeros((max(64, 4 * int(len(fits) ** (2 / 3)) + 1024), 8))
    n_events = np.zeros(1, np.int64)
    _watershed(order, flat, shape[0], shape[1], shape[2], float(probe), depth, NOISE, sep, (2 * probe) ** 2, m,
               parent, off, peak, events, n_events)
    if n_events[0] >= len(events):   # more windows than room: search again with room for all of them
        events = np.zeros((6 * len(fits) + 64, 8))
        n_events[0] = 0
        parent[:] = -1
        _watershed(order, flat, shape[0], shape[1], shape[2], float(probe), depth, NOISE, sep, (2 * probe) ** 2,
                   m, parent, off, peak, events, n_events)
    events = events[:n_events[0]]

    roots = np.empty(len(fits), np.int64)
    for n, p in enumerate(fits):
        roots[n] = _find(parent, off, int(p))[0]
    uniq, label_of_fit = np.unique(roots, return_inverse=True)
    peaks = peak[uniq]
    cmax_grid = flat[peaks]
    counts = np.bincount(label_of_fit, weights=(flat[fits] >= probe).astype(float), minlength=len(uniq))
    volume = counts * abs(np.linalg.det(m)) / npts

    def root_index(x):
        return int(np.searchsorted(uniq, _find(parent, off, int(x))[0]))

    # channels: the independent lattice vectors a cavity meets its own image by, through windows it joins
    shifts: dict[int, list] = {}
    pair_best: dict[tuple, tuple] = {}
    for kind, a, b, v, c, dx, dy, dz in events:
        ia, ib = root_index(a), root_index(b)
        if kind == 1.0 and ia == ib:
            shifts.setdefault(ia, []).append((dx, dy, dz))
        elif ia != ib:
            key = (min(ia, ib), max(ia, ib))
            if key not in pair_best or c > pair_best[key][0]:
                pair_best[key] = (c, int(v))
    dims = np.array([np.linalg.matrix_rank(np.array(shifts[i], float)) if i in shifts else 0
                     for i in range(len(uniq))], np.int64)

    # widest points refined off the grid
    frac = np.stack(np.unravel_index(peaks, shape), -1) / np.array(shape)
    points = frac @ m
    corners = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], float) @ m
    pos0 = (np.linalg.solve(m.T, (pos - origin).T).T % 1.0) @ m
    trees = []
    for rr in np.unique(r):
        mine = pos0[np.asarray(r) == rr]
        trees.append((rr, cKDTree((mine[None] + corners[:, None]).reshape(-1, 3))))
    cmax = cmax_grid.copy()
    # a basin can hold several maxima closer together than the noise depth: refine from each grid
    # point that could lie below one (within a voxel diagonal of the basin's grid peak), best first
    vals = flat[fits]
    for n in range(len(uniq)):
        mine = np.flatnonzero((label_of_fit == n) & (vals >= cmax_grid[n] - 2 * half_diag))
        mine = mine[np.argsort(-vals[mine])][:12]
        for q in mine:
            start = (np.array(np.unravel_index(fits[q], shape)) / np.array(shape)) @ m
            x, value = _refine(start, trees, vals[q], max(1.0, 3 * half_diag))
            if value > cmax[n]:
                points[n], cmax[n] = x, value
    real = cmax >= probe
    if not real.all():   # basins of points just under the probe whose maximum does not reach it
        keep_idx = np.flatnonzero(real)
        remap = np.full(len(uniq), -1, np.int64)
        remap[keep_idx] = np.arange(len(keep_idx))
        label_of_fit = remap[label_of_fit]
        uniq, peaks, cmax, points = uniq[keep_idx], peaks[keep_idx], cmax[keep_idx], points[keep_idx]
        volume, dims = volume[keep_idx], dims[keep_idx]
        pair_best = {(int(remap[a]), int(remap[b])): v for (a, b), v in pair_best.items()
                     if remap[a] >= 0 and remap[b] >= 0}

    order_out = np.lexsort((-volume, -np.round(cmax, 6)))
    rank = np.empty_like(order_out)
    rank[order_out] = np.arange(len(order_out))
    pairs, wclear, wpoint = [], [], []
    for (ia, ib), (c, v) in sorted(pair_best.items(), key=lambda kv: -kv[1][0]):
        pairs.append(sorted((int(rank[ia]), int(rank[ib]))))
        wclear.append(c)
        wpoint.append((np.array(np.unravel_index(v, shape)) / np.array(shape)) @ m + origin)
    labels = None
    if keep_grid:
        labels = np.full(npts, -1, np.int64)
        inside = (label_of_fit >= 0) & (flat[fits] >= probe)
        labels[fits[inside]] = rank[label_of_fit[inside]]
        labels = labels.reshape(shape)
    return CavitySearch(
        probe=float(probe), clearance_max=cmax[order_out], widest_point=points[order_out] + origin,
        volume=volume[order_out], periodic_dimensions=dims[order_out],
        window_pairs=np.array(pairs, np.int64).reshape(-1, 2), window_clearance=np.array(wclear, float),
        window_point=np.array(wpoint, float).reshape(-1, 3), labels=labels, clearance=clear if keep_grid else None)


def sphere_mesh(centers, radii, colors, transparency: float = 0.65, subdivisions: int = 2):
    """One icosphere per center, as a :class:`ewald.mesh.SurfaceMesh` with smooth normals."""
    from .mesh import SurfaceMesh

    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                  [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5],
                  [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]], np.int64)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    for _ in range(subdivisions):
        edges = {}
        verts = list(v)
        faces = []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in edges:
                p = verts[a] + verts[b]
                verts.append(p / np.linalg.norm(p))
                edges[key] = len(verts) - 1
            return edges[key]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            faces += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        v, f = np.array(verts), np.array(faces, np.int64)
    centers = np.asarray(centers, float).reshape(-1, 3)
    radii = np.asarray(radii, float).reshape(-1)
    colors = np.asarray(colors, float).reshape(-1, 3)
    nv, nf = len(v), len(f)
    vertices = (v[None] * radii[:, None, None] + centers[:, None]).reshape(-1, 3)
    normals = np.tile(v, (len(centers), 1))
    faces = (f[None] + nv * np.arange(len(centers))[:, None, None]).reshape(-1, 3)
    face_colors = np.repeat(colors, nf, axis=0)
    return SurfaceMesh(vertices, faces, {"Color": face_colors, "Region": np.repeat(np.arange(len(centers)), nf)},
                       transparency=transparency, vertex_properties={"Normal": normals})
