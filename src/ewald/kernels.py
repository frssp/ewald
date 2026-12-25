"""Backend-agnostic analysis kernels (numpy on CPU, CuPy on GPU).

Everything here takes a ``backend`` (``"cpu"``, ``"cuda"``, ``"auto"`` or a
:class:`~ewald.backend.Backend`) and is written against its array module, so the
GPU path runs the same code that the CPU tests check.

>>> from ewald.kernels import rdf, trajectory_msd
>>> table = rdf(data.positions, data.cell, cutoff=6.0, types=data.types, backend="cuda")
>>> msd = trajectory_msd(pipeline, device="cuda")   # {"lag": ..., "MSD": ..., "MSD Cu": ...}
>>> D, _, _ = diffusion_fit(msd["lag"] * dt, msd["MSD"])
"""
from __future__ import annotations

import numpy as np

from .backend import format_bytes, get_backend
from .data import Cell
from .neighbors import find_pairs
from .numba_guard import HAVE_NUMBA, lazy_jit, prange  # noqa: F401 - prange: numba's in the kernels


# --------------------------------------------------------------------------- RDF

def rdf_from_pairs(dist, n: int, volume: float, cutoff: float, nbins: int, backend=None,
                   half: bool = False, i=None, j=None, types=None):
    """g(r) table from a pair list (as returned by :func:`find_pairs`).

    ``half`` says whether the list holds each pair once (i < j) or twice.
    With ``types`` (one label per particle) and ``i``/``j``, partial
    ``g(r) A-B`` columns are added for every unordered type pair.
    """
    be = get_backend(backend)
    xp = be.xp
    edges = np.linspace(0.0, cutoff, nbins + 1)
    r = 0.5 * (edges[1:] + edges[:-1])
    shell = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    unordered = 1.0 if half else 0.5     # pair-list entries per unordered pair
    dr = cutoff / nbins
    b = xp.minimum((dist / dr).astype(xp.int64), nbins - 1)
    table = {"r": r}
    hist = be.to_numpy(xp.bincount(b, minlength=nbins)) * unordered
    npairs = n * (n - 1) / 2.0
    table["g(r)"] = hist * volume / (npairs * shell) if npairs > 0 else hist * 0.0
    if types is not None:
        if i is None or j is None:
            raise ValueError("partial g(r) needs the pair indices i and j")
        types = np.asarray(types)
        names, codes = np.unique(types, return_inverse=True)
        nt = len(names)
        # one histogram per ordered type pair, and its float copy: labels that differ on every
        # atom (identifiers passed as types) would ask for n^2 of them
        need = 16.0 * nt * nt * nbins
        short = be.short_of_memory(need)
        if short is not None:
            raise MemoryError(f"partial g(r) for {nt} particle types needs too much memory: {nt} x {nt} "
                              f"type pairs of {nbins} bins take {format_bytes(need)}, and {short[1]}. Use "
                              "partial=False (types=None), fewer bins, or types with fewer distinct values.")
        counts = np.bincount(codes, minlength=nt)
        c = xp.asarray(codes)
        ti, tj = c[i], c[j]
        key = (xp.minimum(ti, tj) * nt + xp.maximum(ti, tj)) * nbins + b
        h = be.to_numpy(xp.bincount(key, minlength=nt * nt * nbins)).reshape(nt, nt, nbins) * unordered
        for a in range(nt):
            for bb in range(a, nt):
                pairs = counts[a] * (counts[a] - 1) / 2.0 if a == bb else counts[a] * counts[bb]
                table[f"g(r) {names[a]}-{names[bb]}"] = h[a, bb] * volume / (max(pairs, 1) * shell)
    return table


#: Most atoms per frame :func:`rdf_frames` takes: above it few frames fit into one read, and the
#: frame-by-frame search, which spreads one frame over the cores, is the better tool.
RDF_FRAMES_MAX_ATOMS = 200_000
#: Up to this many atoms a frame's pairs are all visited when the cell is under three cutoffs wide.
RDF_ALL_PAIRS_MAX_ATOMS = 2048
_RDF_CHUNKS = 64   # frames are summed in this many groups whatever the number of cores


@lazy_jit(parallel=True, cache=True, nogil=True)
def _rdf_frames(frac, mats, weights, pbc, cutoff, nbins, codes, nt, acc):  # pragma: no cover - compiled
    """Adds ``weights[f]`` per pair of frame ``f`` to ``acc[chunk, key, bin]``: key 0 is every
    pair, key ``1 + min(ta, tb) * nt + max(ta, tb)`` the pair's types (``nt`` > 0)."""
    F, N = frac.shape[0], frac.shape[1]
    C = acc.shape[0]
    p0, p1, p2 = pbc[0], pbc[1], pbc[2]
    scale = nbins / cutoff
    for c in prange(C):
        for f in range(c * F // C, (c + 1) * F // C):
            m = mats[f]
            w = weights[f]
            for i in range(N - 1):
                a0, a1, a2 = frac[f, i, 0], frac[f, i, 1], frac[f, i, 2]
                ti = codes[i]
                for j in range(i + 1, N):
                    f0 = frac[f, j, 0] - a0
                    f1 = frac[f, j, 1] - a1
                    f2 = frac[f, j, 2] - a2
                    if p0:
                        f0 -= np.rint(f0)
                    if p1:
                        f1 -= np.rint(f1)
                    if p2:
                        f2 -= np.rint(f2)
                    x = f0 * m[0, 0] + f1 * m[1, 0] + f2 * m[2, 0]
                    y = f0 * m[0, 1] + f1 * m[1, 1] + f2 * m[2, 1]
                    z = f0 * m[0, 2] + f1 * m[1, 2] + f2 * m[2, 2]
                    r = np.sqrt(x * x + y * y + z * z)
                    if r < cutoff:
                        b = min(int(r * scale), nbins - 1)
                        acc[c, 0, b] += w
                        if nt > 0:
                            tj = codes[j]
                            acc[c, 1 + min(ti, tj) * nt + max(ti, tj), b] += w


@lazy_jit(parallel=True, cache=True, nogil=True)
def _rdf_frames_cells(frac, mats, weights, widths, pbc, cutoff, nbins, codes, nt, acc):  # pragma: no cover - compiled
    """:func:`_rdf_frames` with a cell list per frame (cells at least ``cutoff`` wide, at least
    three along every periodic direction: the caller checks), for cells of many cutoffs."""
    F, N = frac.shape[0], frac.shape[1]
    C = acc.shape[0]
    scale = nbins / cutoff
    for c in prange(C):
        cid = np.empty(N, np.int64)
        scid = np.empty(N, np.int64)
        scode = np.empty(N, np.int64)
        w3 = np.empty((N, 3))
        s3 = np.empty((N, 3))
        nb = np.empty(3, np.int64)
        lo = np.empty(3)
        span = np.empty(3)
        for f in range(c * F // C, (c + 1) * F // C):
            m = mats[f]
            w = weights[f]
            for k in range(3):
                if pbc[k]:
                    lo[k], span[k] = 0.0, 1.0
                    for i in range(N):
                        w3[i, k] = frac[f, i, k] - np.floor(frac[f, i, k])
                else:
                    a, b = frac[f, 0, k], frac[f, 0, k]
                    for i in range(N):
                        w3[i, k] = frac[f, i, k]
                        a, b = min(a, w3[i, k]), max(b, w3[i, k])
                    lo[k], span[k] = a, max(b - a, 1e-12)
                nb[k] = max(1, int(np.floor(span[k] * widths[f, k] / cutoff)))
            while nb[0] * nb[1] * nb[2] > 4 * N + 27 and (nb[0] > 3 or nb[1] > 3 or nb[2] > 3):
                for k in range(3):
                    if nb[k] > 3:
                        nb[k] = max(3, nb[k] // 2)
            ncell = nb[0] * nb[1] * nb[2]
            start = np.zeros(ncell + 1, np.int64)
            for i in range(N):
                b0 = min(max(int((w3[i, 0] - lo[0]) / span[0] * nb[0]), 0), nb[0] - 1)
                b1 = min(max(int((w3[i, 1] - lo[1]) / span[1] * nb[1]), 0), nb[1] - 1)
                b2 = min(max(int((w3[i, 2] - lo[2]) / span[2] * nb[2]), 0), nb[2] - 1)
                cid[i] = (b0 * nb[1] + b1) * nb[2] + b2
                start[cid[i] + 1] += 1
            for k in range(ncell):
                start[k + 1] += start[k]
            fill = start[:ncell].copy()
            for i in range(N):       # atoms in cell order: a cell's atoms lie next to each other
                q = fill[cid[i]]
                fill[cid[i]] += 1
                s3[q, 0], s3[q, 1], s3[q, 2] = w3[i, 0], w3[i, 1], w3[i, 2]
                scid[q] = cid[i]
                scode[q] = codes[i]
            for p in range(N):
                a0, a1, a2 = s3[p, 0], s3[p, 1], s3[p, 2]
                ti = scode[p]
                c2 = scid[p] % nb[2]
                c1 = (scid[p] // nb[2]) % nb[1]
                c0 = scid[p] // (nb[1] * nb[2])
                for o0 in range(0, 2):
                    n0 = c0 + o0
                    h0 = 0.0   # the neighbor cell's periodic shift, in cell vectors
                    if n0 >= nb[0]:
                        if not pbc[0]:
                            continue
                        n0 -= nb[0]
                        h0 = 1.0
                    for o1 in range(-1, 2):
                        if o0 == 0 and o1 < 0:
                            continue   # a pair of cells once: the other cell's turn finds it
                        n1 = c1 + o1
                        h1 = 0.0
                        if n1 < 0 or n1 >= nb[1]:
                            if not pbc[1]:
                                continue
                            h1 = -1.0 if n1 < 0 else 1.0
                            n1 = (n1 + nb[1]) % nb[1]
                        for o2 in range(-1, 2):
                            if o0 == 0 and o1 == 0 and o2 < 0:
                                continue
                            n2 = c2 + o2
                            h2 = 0.0
                            if n2 < 0 or n2 >= nb[2]:
                                if not pbc[2]:
                                    continue
                                h2 = -1.0 if n2 < 0 else 1.0
                                n2 = (n2 + nb[2]) % nb[2]
                            cell = (n0 * nb[1] + n1) * nb[2] + n2
                            first = start[cell]
                            if o0 == 0 and o1 == 0 and o2 == 0:
                                first = p + 1   # its own cell: the atoms after it
                            b0, b1, b2 = a0 - h0, a1 - h1, a2 - h2
                            for q in range(first, start[cell + 1]):
                                f0 = s3[q, 0] - b0
                                f1 = s3[q, 1] - b1
                                f2 = s3[q, 2] - b2
                                x = f0 * m[0, 0] + f1 * m[1, 0] + f2 * m[2, 0]
                                y = f0 * m[0, 1] + f1 * m[1, 1] + f2 * m[2, 1]
                                z = f0 * m[0, 2] + f1 * m[1, 2] + f2 * m[2, 2]
                                r = np.sqrt(x * x + y * y + z * z)
                                if r < cutoff:
                                    b = min(int(r * scale), nbins - 1)
                                    acc[c, 0, b] += w
                                    if nt > 0:
                                        tj = scode[q]
                                        acc[c, 1 + min(ti, tj) * nt + max(ti, tj), b] += w


@lazy_jit(parallel=True, cache=True, nogil=True)
def _angle_frames(frac, mats, pbc, cutoff, lower, nbins, cosine, acc):  # pragma: no cover - compiled
    """Adds 1 to ``acc[chunk, bin]`` for every pair of bonds at an atom, in every frame: bonds
    are the pairs of atoms from ``lower`` up to (not including) ``cutoff`` apart, the bin is the
    angle between two of them (degrees over 0-180, or its cosine over -1..1 with ``cosine``)."""
    F, N = frac.shape[0], frac.shape[1]
    C = acc.shape[0]
    p0, p1, p2 = pbc[0], pbc[1], pbc[2]
    for c in prange(C):
        vec = np.empty((N, 3))     # the bonds of one atom
        length = np.empty(N)
        for f in range(c * F // C, (c + 1) * F // C):
            m = mats[f]
            for i in range(N):
                a0, a1, a2 = frac[f, i, 0], frac[f, i, 1], frac[f, i, 2]
                count = 0
                for j in range(N):
                    if j == i:
                        continue
                    f0 = frac[f, j, 0] - a0
                    f1 = frac[f, j, 1] - a1
                    f2 = frac[f, j, 2] - a2
                    if p0:
                        f0 -= np.rint(f0)
                    if p1:
                        f1 -= np.rint(f1)
                    if p2:
                        f2 -= np.rint(f2)
                    x = f0 * m[0, 0] + f1 * m[1, 0] + f2 * m[2, 0]
                    y = f0 * m[0, 1] + f1 * m[1, 1] + f2 * m[2, 1]
                    z = f0 * m[0, 2] + f1 * m[1, 2] + f2 * m[2, 2]
                    r = np.sqrt(x * x + y * y + z * z)
                    if r < cutoff and r >= lower and r > 0.0:
                        vec[count, 0], vec[count, 1], vec[count, 2] = x, y, z
                        length[count] = r
                        count += 1
                for u in range(count - 1):
                    for v in range(u + 1, count):
                        cos = (vec[u, 0] * vec[v, 0] + vec[u, 1] * vec[v, 1] + vec[u, 2] * vec[v, 2]) \
                            / (length[u] * length[v])
                        cos = min(max(cos, -1.0), 1.0)
                        if cosine:
                            b = int((cos + 1.0) * (nbins / 2.0))
                        else:
                            b = int(np.arccos(cos) * (180.0 / np.pi) * (nbins / 180.0))
                        acc[c, min(max(b, 0), nbins - 1)] += 1.0


@lazy_jit(parallel=True, cache=True, nogil=True)
def _angle_frames_cells(frac, mats, widths, pbc, cutoff, lower, nbins, cosine, acc):  # pragma: no cover - compiled
    """:func:`_angle_frames` with a cell list per frame (cells at least ``cutoff`` wide, at least
    three along every periodic direction: the caller checks), for cells of many cutoffs."""
    F, N = frac.shape[0], frac.shape[1]
    C = acc.shape[0]
    for c in prange(C):
        cid = np.empty(N, np.int64)
        scid = np.empty(N, np.int64)
        w3 = np.empty((N, 3))
        s3 = np.empty((N, 3))
        nb = np.empty(3, np.int64)
        lo = np.empty(3)
        span = np.empty(3)
        vec = np.empty((64, 3))    # the bonds of one atom (grown when an atom has more)
        length = np.empty(64)
        for f in range(c * F // C, (c + 1) * F // C):
            m = mats[f]
            for k in range(3):
                if pbc[k]:
                    lo[k], span[k] = 0.0, 1.0
                    for i in range(N):
                        w3[i, k] = frac[f, i, k] - np.floor(frac[f, i, k])
                else:
                    a, b = frac[f, 0, k], frac[f, 0, k]
                    for i in range(N):
                        w3[i, k] = frac[f, i, k]
                        a, b = min(a, w3[i, k]), max(b, w3[i, k])
                    lo[k], span[k] = a, max(b - a, 1e-12)
                nb[k] = max(1, int(np.floor(span[k] * widths[f, k] / cutoff)))
            while nb[0] * nb[1] * nb[2] > 4 * N + 27 and (nb[0] > 3 or nb[1] > 3 or nb[2] > 3):
                for k in range(3):
                    if nb[k] > 3:
                        nb[k] = max(3, nb[k] // 2)
            ncell = nb[0] * nb[1] * nb[2]
            start = np.zeros(ncell + 1, np.int64)
            for i in range(N):
                b0 = min(max(int((w3[i, 0] - lo[0]) / span[0] * nb[0]), 0), nb[0] - 1)
                b1 = min(max(int((w3[i, 1] - lo[1]) / span[1] * nb[1]), 0), nb[1] - 1)
                b2 = min(max(int((w3[i, 2] - lo[2]) / span[2] * nb[2]), 0), nb[2] - 1)
                cid[i] = (b0 * nb[1] + b1) * nb[2] + b2
                start[cid[i] + 1] += 1
            for k in range(ncell):
                start[k + 1] += start[k]
            fill = start[:ncell].copy()
            for i in range(N):       # atoms in cell order: a cell's atoms lie next to each other
                q = fill[cid[i]]
                fill[cid[i]] += 1
                s3[q, 0], s3[q, 1], s3[q, 2] = w3[i, 0], w3[i, 1], w3[i, 2]
                scid[q] = cid[i]
            for p in range(N):
                a0, a1, a2 = s3[p, 0], s3[p, 1], s3[p, 2]
                c2 = scid[p] % nb[2]
                c1 = (scid[p] // nb[2]) % nb[1]
                c0 = scid[p] // (nb[1] * nb[2])
                count = 0
                for o0 in range(-1, 2):
                    n0 = c0 + o0
                    h0 = 0.0   # the neighbor cell's periodic shift, in cell vectors
                    if n0 < 0 or n0 >= nb[0]:
                        if not pbc[0]:
                            continue
                        h0 = -1.0 if n0 < 0 else 1.0
                        n0 = (n0 + nb[0]) % nb[0]
                    for o1 in range(-1, 2):
                        n1 = c1 + o1
                        h1 = 0.0
                        if n1 < 0 or n1 >= nb[1]:
                            if not pbc[1]:
                                continue
                            h1 = -1.0 if n1 < 0 else 1.0
                            n1 = (n1 + nb[1]) % nb[1]
                        for o2 in range(-1, 2):
                            n2 = c2 + o2
                            h2 = 0.0
                            if n2 < 0 or n2 >= nb[2]:
                                if not pbc[2]:
                                    continue
                                h2 = -1.0 if n2 < 0 else 1.0
                                n2 = (n2 + nb[2]) % nb[2]
                            cell = (n0 * nb[1] + n1) * nb[2] + n2
                            b0, b1, b2 = a0 - h0, a1 - h1, a2 - h2
                            for q in range(start[cell], start[cell + 1]):
                                if q == p:
                                    continue
                                f0 = s3[q, 0] - b0
                                f1 = s3[q, 1] - b1
                                f2 = s3[q, 2] - b2
                                x = f0 * m[0, 0] + f1 * m[1, 0] + f2 * m[2, 0]
                                y = f0 * m[0, 1] + f1 * m[1, 1] + f2 * m[2, 1]
                                z = f0 * m[0, 2] + f1 * m[1, 2] + f2 * m[2, 2]
                                r = np.sqrt(x * x + y * y + z * z)
                                if r < cutoff and r >= lower and r > 0.0:
                                    if count == len(length):
                                        grown = np.empty((2 * count, 3))
                                        grown[:count] = vec
                                        vec = grown
                                        longer = np.empty(2 * count)
                                        longer[:count] = length
                                        length = longer
                                    vec[count, 0], vec[count, 1], vec[count, 2] = x, y, z
                                    length[count] = r
                                    count += 1
                for u in range(count - 1):
                    for v in range(u + 1, count):
                        cos = (vec[u, 0] * vec[v, 0] + vec[u, 1] * vec[v, 1] + vec[u, 2] * vec[v, 2]) \
                            / (length[u] * length[v])
                        cos = min(max(cos, -1.0), 1.0)
                        if cosine:
                            b = int((cos + 1.0) * (nbins / 2.0))
                        else:
                            b = int(np.arccos(cos) * (180.0 / np.pi) * (nbins / 180.0))
                        acc[c, min(max(b, 0), nbins - 1)] += 1.0


def bond_angle_frames(positions, cells, pbc, cutoff: float, bins: int = 180, cosine: bool = False,
                      lower_cutoff: float = 0.0):
    """Bond-angle histograms summed over the frames of a stacked trajectory (``positions``
    (frames, atoms, 3), ``cells`` (frames, 3, 3)): what ``CreateBonds(cutoff)`` and
    ``BondAngleDistribution(bins)`` count frame by frame, in one compiled loop over all frames on
    every core, without bond lists. Returns the counts per bin (floats; divide by the number of
    frames for the mean), or None when the loop is the wrong tool and the caller goes frame by
    frame: no numba, a cell without volume, a cutoff beyond half a periodic cell width in some
    frame (an atom bonded to several images of another), more than :data:`RDF_FRAMES_MAX_ATOMS`
    atoms, or more than :data:`RDF_ALL_PAIRS_MAX_ATOMS` in a cell under three cutoffs wide along
    a periodic direction (where every pair of atoms is visited; a wider cell is searched with a
    cell list per frame)."""
    positions = np.asarray(positions, dtype=np.float64)
    cells = np.ascontiguousarray(cells, dtype=np.float64)
    pbc = np.broadcast_to(np.asarray(pbc, dtype=np.bool_), (3,)).copy()
    F, N = positions.shape[0], positions.shape[1]
    if not HAVE_NUMBA or F == 0 or not 2 <= N <= RDF_FRAMES_MAX_ATOMS or not cutoff > 0 or bins < 1:
        return None
    volumes = np.abs(np.linalg.det(cells))
    if not np.all(volumes > 1e-12):
        return None
    a, b, c = cells[:, 0], cells[:, 1], cells[:, 2]
    widths = volumes[:, None] / np.stack([np.linalg.norm(np.cross(b, c), axis=1),
                                          np.linalg.norm(np.cross(c, a), axis=1),
                                          np.linalg.norm(np.cross(a, b), axis=1)], axis=1)
    if np.any(widths[:, pbc] < 2 * cutoff):
        return None
    cells_list = bool(np.all(widths[:, pbc] >= 3 * cutoff)) and N >= 64
    if not cells_list and N > RDF_ALL_PAIRS_MAX_ATOMS:
        return None
    frac = np.ascontiguousarray(np.einsum("fni,fij->fnj", positions, np.linalg.inv(cells)))
    # each group keeps a few arrays of the atoms: fewer groups for big frames (256 MB at most)
    acc = np.zeros((min(_RDF_CHUNKS, F, max(4, (256 << 20) // (N * 80))), int(bins)))
    if cells_list:
        _angle_frames_cells(frac, cells, np.ascontiguousarray(widths), pbc, float(cutoff), float(lower_cutoff),
                            int(bins), bool(cosine), acc)
    else:
        _angle_frames(frac, cells, pbc, float(cutoff), float(lower_cutoff), int(bins), bool(cosine), acc)
    return acc.sum(axis=0)


def rdf_frames(positions, cells, pbc, cutoff: float, bins: int = 200, types=None) -> dict | None:
    """The g(r) table of :func:`rdf_from_pairs` averaged over the frames of a stacked trajectory
    (``positions`` (frames, atoms, 3), ``cells`` (frames, 3, 3), the same atoms in every frame),
    with ``g(r) A-B`` columns when ``types`` is given: every frame's own g(r), normalized with
    that frame's volume, then the mean, as ``TimeAveraging`` of ``CoordinationAnalysis`` gives.
    All frames go through one compiled loop over the pairs on every core, with no pair list.

    None when that loop is the wrong tool and the caller should go frame by frame: no numba, more
    than :data:`RDF_FRAMES_MAX_ATOMS` atoms, fewer than two, a cell without volume, or a cutoff
    beyond half a periodic cell width in some frame (pairs with periodic images, see
    :func:`ewald.neighbors.find_pairs`). A cell at least three cutoffs wide along its periodic
    directions in every frame is searched with a cell list, a smaller one by visiting all pairs
    (up to :data:`RDF_ALL_PAIRS_MAX_ATOMS` atoms)."""
    positions = np.asarray(positions, dtype=np.float64)
    cells = np.ascontiguousarray(cells, dtype=np.float64)
    pbc = np.broadcast_to(np.asarray(pbc, dtype=np.bool_), (3,)).copy()
    F, N = positions.shape[0], positions.shape[1]
    if not HAVE_NUMBA or F == 0 or not 2 <= N <= RDF_FRAMES_MAX_ATOMS or not cutoff > 0:
        return None
    volumes = np.abs(np.linalg.det(cells))
    if not np.all(volumes > 1e-12):
        return None
    a, b, c = cells[:, 0], cells[:, 1], cells[:, 2]
    widths = volumes[:, None] / np.stack([np.linalg.norm(np.cross(b, c), axis=1),
                                          np.linalg.norm(np.cross(c, a), axis=1),
                                          np.linalg.norm(np.cross(a, b), axis=1)], axis=1)
    if np.any(widths[:, pbc] < 2 * cutoff):
        return None
    names, codes, nt = (), np.zeros(N, dtype=np.int64), 0
    if types is not None:
        names, codes = np.unique(np.asarray(types), return_inverse=True)
        codes, nt = np.ascontiguousarray(codes, dtype=np.int64), len(names)
        if nt > 64:   # labels that differ on nearly every atom: the frame-by-frame path says so
            return None
    frac = np.ascontiguousarray(np.einsum("fni,fij->fnj", positions, np.linalg.inv(cells)))
    acc = np.zeros((min(_RDF_CHUNKS, F), 1 + nt * nt, bins))
    if np.all(widths[:, pbc] >= 3 * cutoff) and N >= 64:
        _rdf_frames_cells(frac, cells, volumes, np.ascontiguousarray(widths), pbc, float(cutoff), int(bins),
                          codes, nt, acc)
    elif N <= RDF_ALL_PAIRS_MAX_ATOMS:
        _rdf_frames(frac, cells, volumes, pbc, float(cutoff), int(bins), codes, nt, acc)
    else:
        return None
    hist = acc.sum(axis=0) / F            # mean over the frames of (pairs in the bin) x volume
    edges = np.linspace(0.0, cutoff, bins + 1)
    shell = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    table = {"r": 0.5 * (edges[1:] + edges[:-1]), "g(r)": hist[0] / (N * (N - 1) / 2.0 * shell)}
    if nt:
        counts = np.bincount(codes, minlength=nt)
        for x in range(nt):
            for y in range(x, nt):
                pairs = counts[x] * (counts[x] - 1) / 2.0 if x == y else counts[x] * counts[y]
                table[f"g(r) {names[x]}-{names[y]}"] = hist[1 + x * nt + y] / (max(pairs, 1) * shell)
    return table


def first_shell(r, g, smooth: float = 0.1, reach: float = 0.25) -> tuple[int, int, float] | None:
    """Bins of the first peak and the first minimum of a g(r) curve and the peak's height,
    ``(peak, minimum, height)``, or None
    when it has no clear first peak followed by a minimum below 60 % of it (a gas, or a cutoff that
    ends inside the first shell). The curve is smoothed over ``smooth`` Angstrom (at least 3 bins)
    to find them, so a fine histogram of one frame does not stop at a noise spike; the peak is the
    first maximum of the smoothed curve within ``reach`` Angstrom on both sides that is above 30 % of
    the highest one (not the highest: diamond's second shell is higher), the minimum the first such
    minimum after it, and a minimum that is a flat zero between shells (a crystal) is the middle of
    the gap. Position and height are those of the smoothed curve: the highest bin of one frame's
    fine histogram is mostly noise."""
    r, g = np.asarray(r, float), np.asarray(g, float)
    if len(g) < 3 or not np.any(g > 0):
        return None
    dr = float(r[1] - r[0]) if len(r) > 1 else 1.0
    w = max(3, int(round(smooth / dr)) | 1)
    s = np.convolve(g, np.ones(w) / w, mode="same")
    h = max(1, int(round(reach / dr)))
    top = s.max()

    def extreme(k, fn):
        lo, hi = max(k - h, 0), min(k + h + 1, len(s))
        return s[k] == fn(s[lo:hi])

    ipk = next((k for k in range(1, len(s) - 1) if s[k] >= 0.3 * top and s[k] > s[k - 1] and extreme(k, np.max)), None)
    if ipk is None:
        return None
    for k in range(ipk + 1, len(s) - 1):
        if s[k] < 0.6 * s[ipk] and s[k] <= s[k - 1] and s[k] <= s[k + 1] and extreme(k, np.min):
            end = k
            while end + 1 < len(s) and s[end + 1] <= s[k] + 1e-9:
                end += 1
            return ipk, (k + end) // 2, float(s[ipk])
    return None


def shell_count(r, g, minimum: int, density: float) -> float:
    """Neighbors closer than bin ``minimum`` from a g(r) curve: 4 pi rho times the integral of
    g r^2 dr (each bin a shell), for a g(r) that has no pair list behind it (a time average)."""
    r, g = np.asarray(r, float), np.asarray(g, float)
    dr = float(r[1] - r[0]) if len(r) > 1 else 0.0
    edges = np.concatenate([[max(r[0] - dr / 2, 0.0)], r + dr / 2])
    shell = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    return float(density * np.sum((g * shell)[:minimum]))


def _bins(bins, kwargs, old: str = "nbins"):
    """``bins``, also accepted under its old name (``nbins``) in ``kwargs``; default 200."""
    if old in kwargs:
        if bins is not None:
            raise TypeError(f"give bins or {old}, not both")
        bins = kwargs.pop(old)
    if kwargs:
        raise TypeError(f"unexpected keyword argument {next(iter(kwargs))!r}")
    return 200 if bins is None else int(bins)


def rdf(positions, cell: Cell, cutoff: float, bins: int | None = None, types=None, backend=None,
        method: str = "auto", **kwargs):
    """Radial distribution function (total, plus partials when ``types`` is given) in ``bins``
    shells up to ``cutoff`` (default 200; ``nbins`` is the old name)."""
    nbins = _bins(bins, kwargs)
    be = get_backend(backend)
    pos = np.asarray(positions, dtype=float)
    i, j, _, dist = find_pairs(pos, cell, cutoff, be, half=True, method=method)
    volume = cell.volume if cell.is_valid else float(np.prod(np.ptp(pos, 0) + 1e-9))
    return rdf_from_pairs(dist, len(pos), volume, cutoff, nbins, be, half=True,
                          i=i, j=j, types=types)


# --------------------------------------------------------------------------- MSD

def unwrap(positions, cells=None, pbc=(True, True, True), backend=None, images=None):
    """Undo periodic wrapping of a trajectory ``(T, N, 3)``.

    With ``images`` (``(T, N, 3)`` integer image counts, a LAMMPS dump's ``ix iy iz``) every
    position is shifted by its frame's cell vectors times its counts: exact however far apart
    the stored frames are (:func:`unwrap_images`). Without them, frame-to-frame steps are taken
    under minimum image in each frame's own cell (``cells`` is ``(3, 3)`` or ``(T, 3, 3)``), so
    particles must move less than half a cell width between stored frames. Returns a backend array.
    """
    be = get_backend(backend)
    xp = be.xp
    if images is not None and cells is not None and np.any(pbc):
        return xp.asarray(unwrap_images(positions, images, cells, pbc))
    x = xp.asarray(positions, dtype=xp.float64)
    if cells is None or not np.any(pbc) or len(x) < 2:
        return x
    cells = np.asarray(cells, dtype=float)
    if cells.ndim == 2:
        cells = np.broadcast_to(cells, (len(x), 3, 3))
    warn_long_steps(long_steps(positions, cells, pbc), x.shape[0] - 1, x.shape[1])
    if xp is np and HAVE_NUMBA:   # one pass per atom on every core, no (T, N, 3) temporaries
        out = np.empty_like(x)
        _unwrap_numba(np.ascontiguousarray(x), np.ascontiguousarray(cells[1:]),
                      np.ascontiguousarray(np.linalg.inv(cells[1:])), np.asarray(pbc, dtype=np.float64), out)
        return out
    mats = xp.asarray(cells[1:])
    invs = xp.asarray(np.linalg.inv(cells[1:]))
    step = x[1:] - x[:-1]                               # (T-1, N, 3)
    f = xp.matmul(step, invs)
    f = f - xp.round(f) * xp.asarray(np.asarray(pbc, dtype=float))
    step = xp.matmul(f, mats)
    out = xp.empty_like(x)
    out[0] = x[0]
    out[1:] = x[0][None] + xp.cumsum(step, axis=0)
    return out


def unwrap_images(positions, images, cells, pbc=(True, True, True)) -> np.ndarray:
    """Wrapped positions ``(T, N, 3)`` plus each frame's cell vectors times the image counts
    ``images`` (``(T, N, 3)``, LAMMPS ``ix iy iz``) along the periodic axes, as LAMMPS itself
    unwraps (``xu = x + ix * lx + ...``): exact for any distance between stored frames,
    which minimum-image unwrapping is not (an atom that moved more than half a cell between two
    stored frames of a sparse dump is put back at the wrong image). numpy, in float64."""
    x = np.asarray(positions, dtype=np.float64)
    if not np.any(images):   # unwrapped already (counts reset to 0 by UnwrapTrajectories)
        return x
    img = np.asarray(images).astype(np.float64) * np.asarray(pbc, dtype=np.float64)
    cells = np.asarray(cells, dtype=float)
    if cells.ndim == 2:
        return x + img @ cells
    return x + np.einsum("tni,tij->tnj", img, cells)


def wrapped_jumps(positions, cells=None, pbc=(True, True, True), chunk: int = 64) -> int:
    """How many frame-to-frame steps of a ``(T, N, 3)`` trajectory cross more than half the
    cell along a periodic axis: steps of wrapped coordinates (an atom leaving one side comes back
    in at the other), which no unwrapped trajectory takes between closely stored frames. Read in
    pieces of ``chunk`` frames, so a large trajectory needs no ``(T, N, 3)`` temporary."""
    x = np.asarray(positions)
    if cells is None or not np.any(pbc) or len(x) < 2:
        return 0
    cells = np.asarray(cells, dtype=float)
    if cells.ndim == 2:
        cells = np.broadcast_to(cells, (len(x), 3, 3))
    axes = np.asarray(pbc, dtype=bool)
    count = 0
    for a in range(1, len(x), chunk):
        b = min(a + chunk, len(x))
        step = np.asarray(x[a:b], dtype=np.float64) - np.asarray(x[a - 1:b - 1], dtype=np.float64)
        f = np.matmul(step, np.linalg.inv(cells[a:b]))
        count += int(np.count_nonzero(np.abs(f[..., axes]) > 0.5))
    return count


#: A frame-to-frame step longer than this fraction of the cell (after minimum image) is too long
#: to be sure of: the atom may as well have gone the other way round (:func:`long_steps`).
LONG_STEP = 0.35


def long_steps(positions, cells=None, pbc=(True, True, True), limit: float = LONG_STEP, chunk: int = 64) -> int:
    """How many frame-to-frame steps of a wrapped ``(T, N, 3)`` trajectory are longer than
    ``limit`` of the cell along a periodic axis after minimum image: the steps minimum-image
    unwrapping (:func:`unwrap` without image counts) cannot be sure of, since an atom that moved
    half a cell or more between stored frames is folded back the short way. Many of them mean
    the frames are stored too far apart (a sparse dump without ``ix iy iz``). Read in pieces of
    ``chunk`` frames."""
    x = np.asarray(positions)
    if cells is None or not np.any(pbc) or len(x) < 2:
        return 0
    cells = np.asarray(cells, dtype=float)
    if cells.ndim == 2:
        cells = np.broadcast_to(cells, (len(x), 3, 3))
    axes = np.asarray(pbc, dtype=bool)
    count = 0
    for a in range(1, len(x), chunk):
        b = min(a + chunk, len(x))
        step = np.asarray(x[a:b], dtype=np.float64) - np.asarray(x[a - 1:b - 1], dtype=np.float64)
        f = np.matmul(step, np.linalg.inv(cells[a:b]))[..., axes]
        count += int(np.count_nonzero(np.any(np.abs(f - np.round(f)) > limit, axis=-1)))
    return count


def warn_long_steps(count: int, steps: int, atoms: int, stacklevel: int = 3):
    """Warn that ``count`` of the ``steps * atoms`` frame-to-frame steps were too long to unwrap
    by minimum image with certainty (:func:`long_steps`)."""
    if count <= 0:
        return
    import warnings

    warnings.warn(f"unwrapping by minimum image: {count} of {steps * atoms} frame-to-frame steps of the atoms "
                  f"are longer than {LONG_STEP:.0%} of the cell, so those atoms may have moved half the box or "
                  "more between stored frames and been folded back the short way (MSD and D too small). "
                  "Write the image flags (LAMMPS dump ... ix iy iz, or xu yu zu) or store frames more often.",
                  RuntimeWarning, stacklevel=stacklevel)


def resample_even(times, values, step: float):
    """``values`` (``(T, ...)``, one row per time of ``times``, increasing) linearly interpolated
    onto the even times ``times[0], times[0] + step, ...`` up to ``times[-1]``: frames stored
    unevenly in time (a variable time step, LAMMPS ``fix dt/reset``) as the VACF needs them.
    Interpolated positions would shrink short displacements: :func:`msd_curves_binned`. Returns ``(even_times, resampled)``."""
    t = np.asarray(times, dtype=float)
    v = np.asarray(values)
    if len(t) != len(v):
        raise ValueError(f"{len(t)} times for {len(v)} frames")
    if len(t) < 2 or not step > 0:
        return t, v
    if np.any(np.diff(t) <= 0):
        raise ValueError("frame times must increase from frame to frame")
    grid = t[0] + np.arange(int(np.floor((t[-1] - t[0]) / step + 1e-9)) + 1) * step
    i = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, len(t) - 2)
    w = ((grid - t[i]) / (t[i + 1] - t[i])).reshape((-1,) + (1,) * (v.ndim - 1))
    return grid, v[i] * (1.0 - w) + v[i + 1] * w


def lag_pairs(times, step: float, lags, max_pairs: int | None = None):
    """For each lag ``m`` of ``lags`` the pairs of frames whose times are ``m * step`` apart, to
    within half a ``step``: ``[(origins, ends), ...]``, evenly thinned to ``max_pairs``. Lag 0 is
    every frame with itself. For frames unevenly spaced in time, where a lag is no fixed number
    of frames."""
    t = np.asarray(times, dtype=float)
    out = []
    for m in lags:
        if m == 0:
            o = e = np.arange(len(t))
        else:
            lo = np.maximum(np.searchsorted(t, t + (m - 0.5) * step), np.arange(len(t)) + 1)
            n = np.maximum(np.searchsorted(t, t + (m + 0.5) * step) - lo, 0)
            o = np.repeat(np.arange(len(t)), n)
            e = np.arange(len(o)) - np.repeat(np.cumsum(n) - n, n) + np.repeat(lo, n)
        pick = _origins(len(o) - 1, max_pairs)
        out.append((o[pick], e[pick]))
    return out


def binned_lags(times, step: float, origins, values):
    """Averages over pairs of frames binned by their time difference, in bins ``step`` wide
    around its multiples (lag 0: a frame with itself only). ``values(o)`` gives the quantities
    of frame ``o`` with every frame from ``o`` on, ``(columns, T - o)``.

    Returns ``(time, averages)``: the mean time difference of the pairs in each bin and the
    ``(columns, bins)`` averages; bins without a pair are left out."""
    t = np.asarray(times, dtype=float)
    size = int(np.rint((t[-1] - t[0]) / step)) + 1
    count, lag, total = np.zeros(size), np.zeros(size), None
    for o in origins:
        dt = t[o:] - t[o]
        b = np.rint(dt / step).astype(int)
        keep = b > 0        # two frames closer than half a bin are not lag 0
        keep[0] = True
        rows = np.atleast_2d(values(int(o)))[:, keep]
        b = b[keep]
        if total is None:
            total = np.zeros((len(rows), size))
        count += np.bincount(b, minlength=size)
        lag += np.bincount(b, dt[keep], minlength=size)
        for acc, row in zip(total, rows):
            acc += np.bincount(b, row, minlength=size)
    have = count > 0
    return lag[have] / count[have], total[:, have] / count[have]


def msd_binned(unwrapped, times, step: float, backend=None):
    """Mean squared displacement (averaged over atoms, every frame a time origin) of frames
    unevenly spaced in time: ``(time, msd)`` with the lags of :func:`binned_lags`."""
    time, curves, _ = msd_curves_binned(unwrapped, times, step, backend=backend)
    return time, curves[None].sum(axis=1)


def msd_curves_binned(unwrapped, times, step: float, groups=None, window=None, backend=None, block: int = 256):
    """:func:`msd_curves` of frames unevenly spaced in time, with the lags of :func:`binned_lags`:
    ``(time, curves, per_particle)``. ``window(time)`` gives the slice of these lags
    ``per_particle`` is averaged over (None: not computed, zeros).

    Every pair of frames counts: ``|a - b|^2 = a^2 + b^2 - 2 a.b`` with the products of ``block``
    time origins at once, O(T^2 N) but all of it matrix products."""
    be = get_backend(backend)
    xp = be.xp
    x = xp.asarray(unwrapped, dtype=xp.float64)
    T, n = x.shape[0], x.shape[1]
    groups = {None: np.arange(n), **{k: np.asarray(v, dtype=np.int64) for k, v in (groups or {}).items()}}
    if n == 0 or T == 0:
        return np.zeros(T), {k: np.zeros((T, 3)) for k in groups}, np.zeros(n)
    t = np.asarray(times, dtype=float)
    x = x - x[:1]
    size = int(np.rint((t[-1] - t[0]) / step)) + 1

    def pairs(a):
        """The bin of every origin ``a..a+block`` with every frame from ``a`` on, and which count."""
        dt = t[None, a:] - t[a:a + block, None]
        bins = np.rint(dt / step).astype(np.int64)
        i, j = np.indices(bins.shape)
        use = (i == j) | ((j > i) & (bins > 0))      # two frames closer than half a bin are not lag 0
        return dt, bins, use

    count, lag = np.zeros(size), np.zeros(size)
    curves = {k: np.zeros((size, 3)) for k in groups}
    parts = {k: x if k is None else x[:, xp.asarray(idx)] for k, idx in groups.items()}
    for a in range(0, T, block):
        dt, bins, use = pairs(a)
        b = bins[use]
        count += np.bincount(b, minlength=size)
        lag += np.bincount(b, dt[use], minlength=size)
        for name, part in parts.items():
            for k in range(3):
                p, q = part[a:a + block, :, k], part[a:, :, k]
                d2 = (p * p).sum(axis=1)[:, None] + (q * q).sum(axis=1)[None] - 2.0 * xp.matmul(p, q.T)
                curves[name][:, k] += np.bincount(b, np.maximum(be.to_numpy(d2), 0.0)[use], minlength=size)
    have = np.nonzero(count)[0]
    time = lag[have] / count[have]
    curves = {k: v[have] / count[have, None] / max(len(groups[k]), 1) for k, v in curves.items()}
    if window is None:
        return time, curves, np.zeros(n)
    picked = have[window(time)]
    if len(picked) == 0:
        raise ValueError(f"no lags in the window for {len(have)} lags")
    weight = np.zeros(size)                          # the mean over the lags of each lag's mean
    weight[picked] = 1.0 / count[picked] / len(picked)
    flat = x.reshape(T, -1)
    each = xp.zeros(flat.shape[1])
    for a in range(0, T, block):
        _, bins, use = pairs(a)
        w = xp.asarray(np.where(use, weight[np.where(use, bins, 0)], 0.0))
        p, q = flat[a:a + block], flat[a:]
        each += xp.matmul(w.sum(axis=0), q * q) + xp.matmul(w.sum(axis=1), p * p) - 2.0 * (p * xp.matmul(w, q)).sum(axis=0)
    return time, curves, np.maximum(be.to_numpy(each.reshape(n, 3).sum(axis=1)), 0.0)


def displacement_moments_binned(unwrapped, times, step: float, max_origins: int | None = 200, backend=None):
    """:func:`displacement_moments` of frames unevenly spaced in time:
    ``(time, <|dr|^2>, <|dr|^4>)`` with the lags of :func:`binned_lags`."""
    be = get_backend(backend)
    x = be.xp.asarray(unwrapped, dtype=be.xp.float64)

    def row(o):
        d2 = ((x[o:] - x[o][None]) ** 2).sum(-1)
        return np.stack([be.to_numpy(d2.mean(1)), be.to_numpy((d2 * d2).mean(1))])

    time, (r2, r4) = binned_lags(times, step, _origins(len(x) - 1, max_origins), row)
    return time, r2, r4


def self_scattering_binned(unwrapped, q, times, step: float, max_origins: int | None = 200, backend=None):
    """:func:`self_intermediate_scattering` of frames unevenly spaced in time:
    ``(time, F)`` with the lags of :func:`binned_lags` and ``F`` of shape ``(len(q), lags)``. The
    average over the orientations of ``q`` is the exact one, ``sin(q r) / (q r)``."""
    be = get_backend(backend)
    xp = be.xp
    x = xp.asarray(unwrapped, dtype=xp.float64)
    qs = np.atleast_1d(np.asarray(q, dtype=float))

    def row(o):
        r = xp.sqrt(((x[o:] - x[o][None]) ** 2).sum(-1))
        return np.stack([be.to_numpy(xp.sinc(r * (float(v) / np.pi)).mean(1)) for v in qs])

    return binned_lags(times, step, _origins(len(x) - 1, max_origins), row)


def unwrap_unless(positions, cells, pbc, unwrapped: bool, backend=None, who: str = "this step", images=None):
    """:func:`unwrap` the trajectory, or with ``unwrapped`` take the positions as they are,
    unless they jump across the cell between frames (:func:`wrapped_jumps`): then they are
    wrapped coordinates after all (a LAMMPS dump's ``x y z`` with image flags ``ix iy iz``, not
    ``xu yu zu``), which as given would make every boundary crossing a jump of a cell length and
    the MSD and D far too large. Those are unwrapped anyway, with a warning that says so.
    With ``images`` (the dump's ``ix iy iz`` of wrapped ``x y z``; the reader leaves them out
    of unwrapped ``xu yu zu``) the positions are unwrapped with them, exactly, either way."""
    if images is not None:
        return unwrap(positions, cells, pbc, backend, images=images)
    if not unwrapped:
        return unwrap(positions, cells, pbc, backend)
    jumps = wrapped_jumps(positions, cells, pbc)
    if jumps:
        import warnings

        warnings.warn(f"{who}: unwrapped=True, but atoms jump across the periodic cell between frames "
                      f"{jumps} times: these positions are wrapped (e.g. a LAMMPS dump's x y z rather than "
                      "xu yu zu), so they were unwrapped as with unwrapped=False", stacklevel=3)
        return unwrap(positions, cells, pbc, backend)
    be = get_backend(backend)
    return be.xp.asarray(positions, dtype=be.xp.float64)


@lazy_jit(parallel=True, cache=True, nogil=True)
def _unwrap_numba(x, mats, invs, pbc, out):  # pragma: no cover - compiled
    T, N = x.shape[0], x.shape[1]
    for n in prange(N):
        for c in range(3):
            out[0, n, c] = x[0, n, c]
        for t in range(1, T):
            d0 = x[t, n, 0] - x[t - 1, n, 0]
            d1 = x[t, n, 1] - x[t - 1, n, 1]
            d2 = x[t, n, 2] - x[t - 1, n, 2]
            m, v = mats[t - 1], invs[t - 1]
            f0 = d0 * v[0, 0] + d1 * v[1, 0] + d2 * v[2, 0]
            f1 = d0 * v[0, 1] + d1 * v[1, 1] + d2 * v[2, 1]
            f2 = d0 * v[0, 2] + d1 * v[1, 2] + d2 * v[2, 2]
            f0 -= np.round(f0) * pbc[0]
            f1 -= np.round(f1) * pbc[1]
            f2 -= np.round(f2) * pbc[2]
            for c in range(3):
                out[t, n, c] = out[t - 1, n, c] + f0 * m[0, c] + f1 * m[1, c] + f2 * m[2, c]


def _fft(xp, T: int):
    """``(rfft, irfft, nfft)`` along axis 0 for autocorrelations of ``T`` samples: on the CPU
    SciPy's transform on every core at the next fast length (numpy's runs on one core, and a
    length such as 2 x 20000 is slow for it); on the GPU the array module's own."""
    if xp is np:
        import scipy.fft as sf

        nfft = sf.next_fast_len(2 * T, real=True)
        return (lambda a: sf.rfft(a, n=nfft, axis=0, workers=-1),
                lambda a: sf.irfft(a, n=nfft, axis=0, workers=-1), nfft)
    nfft = 2 * T
    return (lambda a: xp.fft.rfft(a, n=nfft, axis=0)), (lambda a: xp.fft.irfft(a, n=nfft, axis=0)), nfft


def _acf_sum(x, xp, chunk_bytes):
    """sum over atoms and components of sum_t x(t) x(t+m), for every lag m, via FFT."""
    T = x.shape[0]
    rfft, irfft, nfft = _fft(xp, T)
    per_atom = int(np.prod(x.shape[2:], dtype=np.int64)) or 1
    chunk = max(1, int(chunk_bytes // (nfft * per_atom * 16)))
    acf = xp.zeros(T)
    for s in range(0, x.shape[1], chunk):
        F = rfft(x[:, s:s + chunk])
        acf += irfft(F * F.conj())[:T].reshape(T, -1).sum(axis=1)
    return acf


def msd_fft(positions, backend=None, chunk_bytes=2**28):
    """Time-averaged mean squared displacement for all lags of an unwrapped
    trajectory ``(T, N, 3)``, using the FFT algorithm (O(T log T) per atom).

    Returns a length-T array: ``msd[m] = < |x(t+m) - x(t)|^2 >_{t, atoms}``.
    """
    be = get_backend(backend)
    xp = be.xp
    x = xp.asarray(positions, dtype=xp.float64)
    T, n = x.shape[0], x.shape[1]
    if n == 0 or T == 0:
        return np.zeros(T)
    lags = xp.arange(T, 0, -1, dtype=xp.float64)        # T - m
    # S1 term is linear in |x|^2, so sum over atoms first.
    D = (x * x).sum(axis=(1, 2))                        # (T,)
    csum = xp.cumsum(D)
    rsum = xp.cumsum(D[::-1])
    Q = 2.0 * D.sum() - xp.concatenate([xp.zeros(1), csum[:-1] + rsum[:-1]])
    s1 = Q / lags
    s2 = _acf_sum(x, xp, chunk_bytes) / lags             # position autocorrelation
    return be.to_numpy((s1 - 2.0 * s2) / n)


def particle_msd(positions, lags=None, backend=None, chunk_bytes=2**28):
    """Each particle's own time-averaged MSD of an unwrapped trajectory ``(T, N, 3)``, averaged
    over the lags ``lags`` (a slice of lag indices; all lags but 0 by default), as a length-N
    array: ``<|x_i(t+m) - x_i(t)|^2>_{t, m in lags}``. Its mean over the particles is the mean of
    :func:`msd_fft` over the same lags. Same FFT algorithm, in chunks of particles."""
    be = get_backend(backend)
    xp = be.xp
    x = xp.asarray(positions, dtype=xp.float64)
    T, n = x.shape[0], x.shape[1]
    if n == 0 or T < 2:
        return np.zeros(n)
    m = np.arange(T)[lags if lags is not None else slice(1, None)]
    if len(m) == 0:
        raise ValueError(f"no lags in {lags} for {T} frames")
    rfft, irfft, nfft = _fft(xp, T)
    chunk = max(1, int(chunk_bytes // (nfft * 3 * 16)))
    count = xp.asarray((T - m).astype(np.float64))[:, None]
    m_x = xp.asarray(m)
    out = []
    for s in range(0, n, chunk):
        c = x[:, s:s + chunk]                                    # (T, k, 3)
        D = (c * c).sum(axis=2)                                  # (T, k)
        csum, rsum = xp.cumsum(D, axis=0), xp.cumsum(D[::-1], axis=0)
        Q = 2.0 * D.sum(axis=0)[None] - xp.concatenate([xp.zeros((1, c.shape[1])), csum[:-1] + rsum[:-1]])
        F = rfft(c)
        acf = irfft(F * F.conj())[:T].sum(axis=2)   # (T, k)
        out.append(((Q[m_x] - 2.0 * acf[m_x]) / count).mean(axis=0))
    return be.to_numpy(xp.concatenate(out))


def msd_curves(positions, groups=None, lags=None, backend=None, chunk_bytes=2**28):
    """Everything :class:`~ewald.modifiers.MeanSquaredDisplacement` reports, from one pass of
    transforms over the particles of an unwrapped trajectory ``(T, N, 3)`` (:func:`msd_fft` for
    all atoms, again for each type and axis, and :func:`particle_msd` each transformed every
    particle on their own).

    ``groups`` maps a name to the particle indices of a group (e.g. one per type). Returns
    ``(curves, per_particle)``: ``curves[name]`` is a ``(T, 3)`` array, the group's MSD along
    x, y and z for every lag (their sum is its MSD; ``curves[None]`` is all particles), and
    ``per_particle`` is :func:`particle_msd` over ``lags`` (None: not computed, zeros).
    """
    be = get_backend(backend)
    xp = be.xp
    x = xp.asarray(positions, dtype=xp.float64)
    T, n = x.shape[0], x.shape[1]
    groups = {None: np.arange(n), **{k: np.asarray(v, dtype=np.int64) for k, v in (groups or {}).items()}}
    if n == 0 or T == 0:
        return {k: np.zeros((T, 3)) for k in groups}, np.zeros(n)
    member = {k: np.isin(np.arange(n), idx) for k, idx in groups.items() if k is not None}
    sq = {k: xp.zeros((T, 3)) for k in groups}     # sum over the group's atoms of x(t)^2, per axis
    acf = {k: xp.zeros((T, 3)) for k in groups}    # ... of sum_t x(t) x(t+m)
    m = None if lags is None or T < 2 else np.arange(T)[lags]
    if m is not None and len(m) == 0:
        raise ValueError(f"no lags in {lags} for {T} frames")
    if m is not None:
        count, m_x = xp.asarray((T - m).astype(np.float64))[:, None], xp.asarray(m)
    rfft, irfft, nfft = _fft(xp, T)
    chunk = max(1, int(chunk_bytes // (nfft * 3 * 16)))
    per_particle = []
    for s in range(0, n, chunk):
        c = x[:, s:s + chunk]                                    # (T, k, 3)
        D3 = c * c
        F = rfft(c)
        A3 = irfft(F * F.conj())[:T]                             # (T, k, 3)
        sq[None] += D3.sum(axis=1)
        acf[None] += A3.sum(axis=1)
        for name, mask in member.items():
            sel = xp.asarray(np.nonzero(mask[s:s + chunk])[0])
            if len(sel):
                sq[name] += D3[:, sel].sum(axis=1)
                acf[name] += A3[:, sel].sum(axis=1)
        if m is not None:
            D = D3.sum(axis=2)                                   # (T, k)
            csum, rsum = xp.cumsum(D, axis=0), xp.cumsum(D[::-1], axis=0)
            Q = 2.0 * D.sum(axis=0)[None] - xp.concatenate([xp.zeros((1, c.shape[1])), csum[:-1] + rsum[:-1]])
            per_particle.append(((Q[m_x] - 2.0 * A3.sum(axis=2)[m_x]) / count).mean(axis=0))
    left = xp.arange(T, 0, -1, dtype=xp.float64)[:, None]        # T - m time origins
    curves = {}
    for name, idx in groups.items():
        D = sq[name]
        csum, rsum = xp.cumsum(D, axis=0), xp.cumsum(D[::-1], axis=0)
        Q = 2.0 * D.sum(axis=0)[None] - xp.concatenate([xp.zeros((1, 3)), csum[:-1] + rsum[:-1]])
        curves[name] = be.to_numpy((Q - 2.0 * acf[name]) / left / max(len(idx), 1))
    return curves, (be.to_numpy(xp.concatenate(per_particle)) if per_particle else np.zeros(n))


def fit_lags(n: int, fit_range=(0.2, 0.8), time=None, fit_time=None) -> slice:
    """The lag indices :func:`diffusion_fit` fits over for ``n`` lags: the fraction ``fit_range``
    of them, or with ``fit_time=(t0, t1)`` the lags whose ``time`` lies in ``t0..t1``, so runs of
    different length fit the same window."""
    if fit_time is not None:
        t = np.arange(n, dtype=float) if time is None else np.asarray(time, dtype=float)
        t0, t1 = (float(v) for v in fit_time)
        lo, hi = int(np.searchsorted(t, t0, "left")), int(np.searchsorted(t, t1, "right"))
        if hi - lo < 2:
            raise ValueError(f"fit_time={tuple(fit_time)} holds {max(hi - lo, 0)} lag(s); "
                             f"the lags run from {t[0]:g} to {t[-1]:g} in steps of {t[1] - t[0]:g}")
        return slice(lo, hi)
    lo = min(int(fit_range[0] * n), n - 2)
    return slice(max(lo, 0), max(int(np.ceil(fit_range[1] * n)), lo + 2))


def autocorrelation_fft(vectors, backend=None, chunk_bytes=2**28):
    """Time-averaged autocorrelation ``c[m] = < v(t) . v(t+m) >_{t, atoms}`` of a
    ``(T, N, 3)`` series (e.g. velocities for the VACF), via FFT. Returns length T."""
    be = get_backend(backend)
    xp = be.xp
    v = xp.asarray(vectors, dtype=xp.float64)
    T, n = v.shape[0], v.shape[1]
    if n == 0 or T == 0:
        return np.zeros(T)
    lags = xp.arange(T, 0, -1, dtype=xp.float64)
    return be.to_numpy(_acf_sum(v, xp, chunk_bytes) / lags / n)


def diffusion_fit(time, msd, fit_range=(0.2, 0.8), dimensions: int = 3, fit_time=None):
    """Einstein relation: fit ``msd = 2 d D t + c`` over the fraction ``fit_range`` of the lags,
    or over the lags with ``time`` in ``fit_time=(t0, t1)`` when given.

    Returns ``(D, intercept, (t_first, t_last))``; D is in length^2 per unit of ``time``.
    The first lags (ballistic) and the last ones (few time origins) are excluded by default.
    """
    t = np.asarray(time, dtype=float)
    y = np.asarray(msd, dtype=float)
    if len(t) < 3:
        return float("nan"), float("nan"), (float("nan"), float("nan"))
    window = fit_lags(len(t), fit_range, t, fit_time)
    lo, hi = window.start, window.stop
    slope, icpt = np.polyfit(t[lo:hi], y[lo:hi], 1)
    return float(slope / (2 * dimensions)), float(icpt), (float(t[lo]), float(t[hi - 1]))


def green_kubo(time, vacf, dimensions: int = 3):
    """Green-Kubo diffusion coefficient ``D = (1/d) int_0^t <v(0).v(t)> dt`` (trapezoid rule).

    Returns the running integral (same length as ``time``); its plateau is D.
    """
    t = np.asarray(time, dtype=float)
    c = np.asarray(vacf, dtype=float)
    if len(t) < 2:
        return np.zeros(len(t))
    steps = 0.5 * (c[1:] + c[:-1]) * np.diff(t)
    return np.concatenate([[0.0], np.cumsum(steps)]) / dimensions


def vibrational_dos(time, vacf, window: int | None = None, pad: int = 4):
    """Vibrational density of states: the cosine transform of a velocity autocorrelation
    function ``vacf`` at lags ``time`` (evenly spaced), the power spectrum of the velocities.

    The first ``window`` lags (all when None) are tapered with the falling half of a Hann window,
    so the transform does not ring where the VACF is cut; a shorter window gives smoother,
    broader peaks (frequency resolution about ``1 / (window * dt)``). The VACF is zero-padded to
    ``pad`` times the window. Returns ``(frequency, dos)``: frequency in cycles per unit of
    ``time`` (THz for ps), ``dos`` normalized to unit area (zeros for a zero VACF)."""
    t = np.asarray(time, dtype=float)
    c = np.asarray(vacf, dtype=float)
    if len(c) < 2:
        return np.zeros(0), np.zeros(0)
    n = len(c) if window is None else int(min(max(window, 2), len(c)))
    dt = float(t[1] - t[0])
    taper = 0.5 * (1.0 + np.cos(np.pi * np.arange(n) / n))      # 1 at lag 0, -> 0 at lag n
    m = max(int(pad), 1) * 2 * n
    a = np.zeros(m)
    a[:n] = c[:n] * taper
    a[m - n + 1:] = a[1:n][::-1]                                  # even extension: a cosine transform
    dos = np.fft.rfft(a).real * dt
    freq = np.fft.rfftfreq(m, dt)
    area = float(np.sum(0.5 * (dos[1:] + dos[:-1]) * np.diff(freq)))
    return freq, (dos / area if area > 0 else np.zeros_like(dos))


def lindemann_index(unwrapped, cells, pbc, cutoff: float, window: int, backend=None):
    """Pair Lindemann index (Berry) of an unwrapped trajectory ``(T, N, 3)`` in blocks of
    ``window`` frames: for each pair (i, j) closer than ``cutoff`` at the block's first frame,
    ``sqrt(<r_ij^2> - <r_ij>^2) / <r_ij>`` over the block, averaged over the pairs of each atom.

    Pairs keep the periodic image they had at the block's first frame, taken in each frame's
    own cell, so a pair stays one pair while its atoms cross the boundary. Returns
    ``(starts, per_atom)``: the first frame of each block and an array ``(blocks, N)`` (NaN for
    an atom with no neighbor). Blocks shorter than two frames are left out."""
    be = get_backend(backend)
    x = np.asarray(be.to_numpy(unwrapped) if not isinstance(unwrapped, np.ndarray) else unwrapped, dtype=float)
    cells = np.asarray(cells, dtype=float)
    if cells.ndim == 2:
        cells = np.broadcast_to(cells, (len(x), 3, 3))
    T, N = x.shape[0], x.shape[1]
    window = max(int(window), 2)
    starts = [s for s in range(0, T, window) if min(s + window, T) - s >= 2]
    out = np.full((len(starts), N), np.nan)
    axes = np.asarray(pbc, dtype=float)
    for b, s in enumerate(starts):
        e = min(s + window, T)
        cell0 = Cell(cells[s], pbc=pbc)
        frac = cell0.to_fractional(x[s])
        wrapped = (frac - np.floor(frac) * axes) @ cells[s]       # find_pairs wants positions in the cell
        i, j, _, _ = find_pairs(wrapped, cell0, cutoff, half=True)
        i, j = np.asarray(be.to_numpy(i)), np.asarray(be.to_numpy(j))
        if len(i) == 0:
            continue
        d0 = (x[s, j] - x[s, i]) @ np.linalg.inv(cells[s])
        image = -np.round(d0) * axes                               # nearest image at the first frame
        r = np.empty((e - s, len(i)))
        for k in range(s, e):
            r[k - s] = np.linalg.norm(x[k, j] - x[k, i] + image @ cells[k], axis=1)
        mean = r.mean(0)
        delta = np.sqrt(np.maximum((r ** 2).mean(0) - mean ** 2, 0.0)) / mean
        total = np.bincount(i, delta, N) + np.bincount(j, delta, N)
        count = np.bincount(i, minlength=N) + np.bincount(j, minlength=N)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[b] = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return np.asarray(starts, dtype=np.int64), out


def path_statistics(unwrapped, backend=None):
    """Per-particle path metrics of an unwrapped trajectory ``(T, N, 3)``.

    Returns numpy arrays ``(path_length, net_displacement, max_displacement)``:
    summed frame-to-frame step lengths, ``|x(T-1) - x(0)|`` and ``max_t |x(t) - x(0)|``.
    """
    be = get_backend(backend)
    xp = be.xp
    x = xp.asarray(unwrapped, dtype=xp.float64)
    if x.shape[0] == 0:
        z = np.zeros(x.shape[1])
        return z, z.copy(), z.copy()
    path = xp.sqrt(((x[1:] - x[:-1]) ** 2).sum(-1)).sum(0)
    disp = xp.sqrt(((x - x[0][None]) ** 2).sum(-1))
    return be.to_numpy(path), be.to_numpy(disp[-1]), be.to_numpy(disp.max(0))


def collect_trajectory(frames, properties=("Position",), particle_ids=None, indices=None):
    """Stack per-particle ``properties`` of an iterable of frames into ``(T, N, ...)`` arrays.

    Reads one frame at a time (lazy LAMMPS dump / XDATCAR readers stay lazy). Particles are
    matched across frames by 'Particle Identifier' when present, in ascending id order, else
    by index. ``particle_ids`` (or ``indices`` without identifiers) restricts the output to
    those particles. Returns a dict with the stacked properties plus ``types`` (N,),
    ``Particle Identifier`` (N,) or None, ``Index`` (N,: indices in the first frame), ``cells`` (T, 3, 3), ``pbc`` and ``Timestep`` (T,).
    When positions are stacked and the frames carry image counts ('Periodic Image', a LAMMPS
    dump's ``ix iy iz``), those come along as ``Periodic Image`` (T, N, 3) for :func:`unwrap`.
    """
    out = {name: [] for name in properties}
    images = None   # [] once the first frame has 'Periodic Image' and positions are stacked
    cells, steps = [], []
    first = None
    for k, data in enumerate(frames):
        # identifiers match particles only when the first frame has them too; else by index
        if "Particle Identifier" in data and (first is None or ident is not None):
            ids = np.asarray(data["Particle Identifier"])
            if first is None:
                want = np.unique(ids if particle_ids is None else np.asarray(particle_ids))
            order = np.argsort(ids, kind="stable")
            pos = np.searchsorted(ids[order], want)
            pos = np.clip(pos, 0, max(len(ids) - 1, 0))
            if len(ids) == 0 and len(want) or np.any(ids[order][pos] != want):
                raise ValueError(f"frame {k} is missing some particle identifiers of the first frame")
            take = order[pos]
        else:
            if first is None:
                want = np.arange(data.count) if indices is None else np.asarray(indices)
            elif ident is not None:
                raise ValueError(f"frame {k} has no 'Particle Identifier' but the first frame has")
            elif data.count != n0:
                raise ValueError(f"frame {k} has {data.count} particles, expected {n0} "
                                 "(no 'Particle Identifier' to match them)")
            take = want
        if first is None:
            first, n0, index = data, data.count, take
            types = np.asarray(data.types)[take]
            ident = np.asarray(data["Particle Identifier"])[take] if "Particle Identifier" in data else None
            if "Position" in properties and "Periodic Image" in data and "Periodic Image" not in properties:
                images = []
        for name in properties:
            if name not in data:
                raise KeyError(f"frame {k} has no property {name!r}")
            out[name].append(np.asarray(data[name])[take])
        if images is not None:
            if "Periodic Image" in data:
                images.append(np.asarray(data["Periodic Image"])[take].astype(np.int32))
            else:
                images = None   # a frame without counts: unwrap by minimum image instead
        cells.append(data.cell.matrix)
        steps.append(data.attributes.get("Timestep", k))
    if first is None:
        raise ValueError("no frames to analyze")
    result = {name: np.stack(v) for name, v in out.items()}
    if images is not None:
        stacked = np.stack(images)
        result["Periodic Image"] = stacked if stacked.any() else \
            np.broadcast_to(np.zeros((1, 1, 3), np.int8), stacked.shape)   # unwrapped already: no memory
    result.update({"types": types, "Particle Identifier": ident, "Index": index, "cells": np.stack(cells),
                   "pbc": first.cell.pbc.copy(), "Timestep": np.asarray(steps)})
    return result


def _per_type(fn, x, types, be, prefix, table):
    """Add ``<prefix> <type>`` columns computed by ``fn`` on each type's particles."""
    names = np.unique(types)
    if len(names) > 1:
        xp = be.xp
        x = xp.asarray(x)
        for name in names:
            sel = xp.asarray(np.nonzero(types == name)[0])
            table[f"{prefix} {name}"] = fn(x[:, sel], be)
    return table


def msd_axes(fn, x, be, column, table):
    """Add ``<column> x``, ``<column> y`` and ``<column> z``: ``fn`` on each Cartesian component of
    ``x`` (the MSD along one axis; an isotropic diffuser has a third of the total on each)."""
    xp = be.xp
    x = xp.asarray(x)
    for k, axis in enumerate("xyz"):
        table[f"{column} {axis}"] = fn(x[:, :, k:k + 1], be)
    return table


def _frame_range(pipeline, start, stop, step) -> range:
    """The frames ``start:stop:step`` of ``pipeline``, counted as ``pipe.frames()`` and a slice
    count them: a ``stop`` past the end ends at the last frame (it used to read frames from
    the start again), negative values count from the end. An empty range raises ValueError."""
    frames = range(*slice(start, stop, step).indices(pipeline.num_frames))
    if len(frames) == 0:
        raise ValueError(f"empty frame range start={start}, stop={stop}, step={step} "
                         f"for {pipeline.num_frames} frames")
    return frames


def trajectory_msd(pipeline, start: int = 0, stop: int | None = None, step: int = 1,
                   device=None, by_type: bool = True, unwrapped: bool = False, by_axis: bool = False):
    """Time-averaged MSD over the source frames of ``pipeline``.

    Particles are matched across frames by 'Particle Identifier' when present.
    Positions are unwrapped with :func:`unwrap` unless ``unwrapped=True``
    (e.g. LAMMPS ``xu yu zu`` columns). Returns a table with ``lag`` (in frames,
    multiplied by ``step``), ``MSD`` and, with ``by_type``, ``MSD <type>``; ``by_axis``
    adds ``<column> x|y|z`` for each (:func:`msd_axes`).
    """
    be = get_backend(device or pipeline.device)
    traj = collect_trajectory(pipeline.source_frame(k) for k in _frame_range(pipeline, start, stop, step))
    x = traj["Position"]
    x = unwrap_unless(x, traj["cells"], traj["pbc"], unwrapped, be, "trajectory_msd",
                      images=traj.get("Periodic Image"))
    table = {"lag": np.arange(len(traj["cells"])) * step, "MSD": msd_fft(x, be)}
    if by_type:
        _per_type(msd_fft, x, traj["types"], be, "MSD", table)
    if by_axis:
        _add_axes(table, x, traj["types"], be)
    return table


def _add_axes(table, x, types, be):
    """``msd_axes`` of every ``MSD`` / ``MSD <type>`` column of ``table``."""
    names = np.unique(types)
    xp = be.xp
    for col in [c for c in table if c == "MSD" or c.startswith("MSD ")]:
        if col == "MSD":
            msd_axes(msd_fft, x, be, col, table)
        else:
            sel = xp.asarray(np.nonzero(types == col[4:])[0])
            if len(names) > 1:
                msd_axes(msd_fft, xp.asarray(x)[:, sel], be, col, table)
    return table


def finite_difference_velocities(unwrapped, dt: float = 1.0, backend=None):
    """Velocities ``(x(t+1) - x(t)) / dt`` at the T-1 midpoints of an unwrapped trajectory."""
    be = get_backend(backend)
    x = be.xp.asarray(unwrapped, dtype=be.xp.float64)
    return (x[1:] - x[:-1]) / dt


def trajectory_vacf(pipeline, start: int = 0, stop: int | None = None, step: int = 1,
                    device=None, by_type: bool = True, time_per_frame: float = 1.0,
                    velocities: str = "auto"):
    """Velocity autocorrelation over the source frames of ``pipeline``.

    ``velocities="property"`` uses the 'Velocity' property (LAMMPS ``vx vy vz``),
    ``"positions"`` differentiates unwrapped positions (XDATCAR has no velocities),
    ``"auto"`` picks the property when the first frame has it. ``time_per_frame`` is the
    time between stored frames before ``step``. Returns a table with ``Time``, ``VACF``,
    ``VACF (normalized)`` and, with ``by_type``, ``VACF <type>``.
    """
    be = get_backend(device or pipeline.device)
    frames = _frame_range(pipeline, start, stop, step)
    if velocities == "auto":
        velocities = "property" if "Velocity" in pipeline.source_frame(frames[0]) else "positions"
    return vacf_table((pipeline.source_frame(k) for k in frames), time_per_frame * step,
                      velocities, be, by_type)


def vacf_table(frames, dt: float, velocities: str, backend, by_type: bool = True):
    """VACF table from an iterable of frames ``dt`` apart (see :func:`trajectory_vacf`)."""
    be = get_backend(backend)
    if velocities == "property":
        traj = collect_trajectory(frames, ("Velocity",))
        v = traj["Velocity"]
    elif velocities == "positions":
        traj = collect_trajectory(frames)
        x = unwrap(traj["Position"], traj["cells"], traj["pbc"], be, images=traj.get("Periodic Image"))
        v = finite_difference_velocities(x, dt, be)
    else:
        raise ValueError(f"velocities must be 'auto', 'property' or 'positions', not {velocities!r}")
    c = autocorrelation_fft(v, be)
    table = {"Time": np.arange(len(c)) * dt, "VACF": c,
             "VACF (normalized)": c / c[0] if len(c) and c[0] != 0 else c * 0.0}
    if by_type:
        _per_type(autocorrelation_fft, v, traj["types"], be, "VACF", table)
    return table


def trajectory_rdf(pipeline, cutoff: float, bins: int | None = None, start: int = 0, stop: int | None = None,
                   step: int = 1, partial: bool = False, device=None, **kwargs):
    """Time-averaged g(r) (total, plus partials with ``partial``) over the source frames, in
    ``bins`` shells (default 200; ``nbins`` is the old name)."""
    nbins = _bins(bins, kwargs)
    be = get_backend(device or pipeline.device)
    return average_tables(
        rdf(d.positions, d.cell, cutoff, nbins, types=d.types if partial else None, backend=be)
        for d in (pipeline.source_frame(k) for k in _frame_range(pipeline, start, stop, step)))


def average_tables(tables):
    """Column-wise mean of tables with the same columns (the first column, e.g. ``r``,
    is kept from the first table). Columns missing from some tables average over the others."""
    sums, counts, first = {}, {}, None
    for t in tables:
        if first is None:
            first = t
        for k, v in t.items():
            v = np.asarray(v, dtype=float)
            if k in sums:
                if sums[k].shape != v.shape:
                    raise ValueError(f"column {k!r} changes shape between frames")
                sums[k] = sums[k] + v
            else:
                sums[k] = v.copy()
            counts[k] = counts.get(k, 0) + 1
    if first is None:
        raise ValueError("no frames to average")
    keys = list(first) + [k for k in sums if k not in first]
    key0 = keys[0]
    return {k: (np.asarray(first[k]) if k == key0 else sums[k] / counts[k]) for k in keys}


# --------------------------------------------------------------------------- ion transport

# e^2 / (A * ps * J): converts q^2 [e^2] * D [A^2/ps] / (V [A^3] * kB T [J]) to S/m
_SIGMA_SI = 1.602176634e-19 ** 2 * 1e-20 / 1e-12 / 1e-30
_KB = 1.380649e-23


def conductivity_from_slope(diffusivity, volume: float, temperature: float) -> float:
    """Ionic conductivity in S/cm from ``diffusivity`` = slope / 6 of a charge MSD
    (e^2 A^2/ps), the cell ``volume`` (A^3) and ``temperature`` (K): sigma = D_q / (V kB T)."""
    return float(diffusivity) * _SIGMA_SI / (volume * _KB * temperature) / 100.0


_MOMENT_CHUNKS = 64   # time origins are summed in this many groups whatever the number of cores


@lazy_jit(parallel=True, cache=True, nogil=True)
def _moments(x, origins, acc):  # pragma: no cover - compiled
    """Adds, for every origin ``o`` and lag ``m``, the sums over atoms of ``|x[o+m] - x[o]|^2``
    and of its square to ``acc[chunk, 0, m]`` and ``acc[chunk, 1, m]``."""
    T, n, dim = x.shape
    chunks = acc.shape[0]
    count = len(origins)
    for c in prange(chunks):
        for k in range(c * count // chunks, (c + 1) * count // chunks):
            o = origins[k]
            for t in range(o, T):
                s2 = 0.0
                s4 = 0.0
                for i in range(n):
                    d2 = 0.0
                    for a in range(dim):
                        d = x[t, i, a] - x[o, i, a]
                        d2 += d * d
                    s2 += d2
                    s4 += d2 * d2
                acc[c, 0, t - o] += s2
                acc[c, 1, t - o] += s4


def displacement_moments(unwrapped, max_origins: int | None = 200, backend=None):
    """``<|dr|^2>`` and ``<|dr|^4>`` for every lag of an unwrapped trajectory ``(T, N, 3)``,
    averaged over atoms and up to ``max_origins`` evenly spaced time origins (all if None).
    Returns numpy arrays of length T (lag 0 is 0)."""
    be = get_backend(backend)
    xp = be.xp
    x = xp.asarray(unwrapped, dtype=xp.float64)
    T, n = x.shape[0], x.shape[1]
    r2, r4, count = xp.zeros(T), xp.zeros(T), np.zeros(T)
    if T == 0 or n == 0:
        return np.zeros(T), np.zeros(T)
    if xp is np and HAVE_NUMBA:   # one compiled pass per origin, origins spread over the cores
        origins = _origins(T - 1, max_origins).astype(np.int64)
        acc = np.zeros((min(_MOMENT_CHUNKS, len(origins)), 2, T))
        _moments(np.ascontiguousarray(x.reshape(T, n, -1)), origins, acc)
        for o in origins:
            count[:T - o] += n
        count = np.maximum(count, 1)
        return acc[:, 0].sum(axis=0) / count, acc[:, 1].sum(axis=0) / count
    for o in _origins(T - 1, max_origins):
        d2 = ((x[o:] - x[o][None]) ** 2).sum(-1)           # (T-o, N)
        r2[:T - o] += d2.sum(1)
        r4[:T - o] += (d2 * d2).sum(1)
        count[:T - o] += n
    count = np.maximum(count, 1)
    return be.to_numpy(r2) / count, be.to_numpy(r4) / count


def non_gaussian_parameter(r2, r4, dimensions: int = 3):
    """alpha_2(t) = d <dr^4> / ((d + 2) <dr^2>^2) - 1 (0 for Gaussian displacements; NaN at t=0)."""
    r2, r4 = np.asarray(r2, float), np.asarray(r4, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = dimensions * r4 / ((dimensions + 2) * r2 * r2) - 1.0
    return np.where(r2 > 0, a, np.nan)


def _origins(last: int, max_origins: int | None):
    """Time origins 0..last (inclusive), evenly thinned to at most ``max_origins``."""
    if last < 0:
        return np.zeros(0, int)
    if max_origins is None or last + 1 <= max_origins:
        return np.arange(last + 1)
    return np.unique(np.linspace(0, last, int(max_origins)).round().astype(int))


def van_hove_self(unwrapped, lags, r_max: float, nbins: int = 100, max_origins: int | None = 100,
                  backend=None, pairs=None):
    """Self part of the van Hove function for each lag (frames) in ``lags``.

    Returns ``(r, P)`` with bin centers ``r`` and ``P`` of shape ``(len(lags), nbins)``: the
    radial probability density ``4 pi r^2 G_s(r, t)`` of the displacement length, normalized
    so its integral up to ``r_max`` is the fraction of displacements shorter than ``r_max``.
    ``pairs`` gives the ``(origins, ends)`` frames of each lag instead (:func:`lag_pairs`).
    """
    be = get_backend(backend)
    xp = be.xp
    x = xp.asarray(unwrapped, dtype=xp.float64)
    T, n = x.shape[0], x.shape[1]
    edges = np.linspace(0.0, r_max, nbins + 1)
    dr = edges[1] - edges[0]
    out = np.zeros((len(lags), nbins))
    for row, m in enumerate(lags):
        m = int(m)
        origins = _origins(T - 1 - m, max_origins) if pairs is None else pairs[row][0]
        if len(origins) == 0 or n == 0:
            out[row] = np.nan
            continue
        o, e = xp.asarray(origins), xp.asarray(origins + m if pairs is None else pairs[row][1])
        d = xp.sqrt(((x[e] - x[o]) ** 2).sum(-1)).ravel()
        h = xp.histogram(d, bins=xp.asarray(edges))[0]
        out[row] = be.to_numpy(h) / (len(origins) * n * dr)
    return 0.5 * (edges[1:] + edges[:-1]), out


def van_hove_distinct(positions, cells, pbc, lags, r_max: float, nbins: int = 100,
                      max_origins: int | None = 20, backend=None, pairs=None):
    """Distinct part ``G_d(r, t)`` for each lag in ``lags``, normalized like g(r)
    (``G_d(r, 0) = g(r)``, tending to 1 at large r).

    ``positions`` is a wrapped or unwrapped trajectory ``(T, N, 3)`` (minimum image is taken in
    the cell of the origin frame); ``r_max`` is clipped to half the narrowest periodic width.
    Returns ``(r, G)`` with ``G`` of shape ``(len(lags), nbins)``. ``pairs`` gives the
    ``(origins, ends)`` frames of each lag instead (:func:`lag_pairs`).
    """
    be = get_backend(backend)
    x = np.asarray(positions, dtype=float)
    cells = np.asarray(cells, dtype=float)
    if cells.ndim == 2:
        cells = np.broadcast_to(cells, (len(x), 3, 3))
    T, n = x.shape[0], x.shape[1]
    edges = np.linspace(0.0, r_max, nbins + 1)
    shell = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    out = np.zeros((len(lags), nbins))
    for row, m in enumerate(lags):
        m = int(m)
        origins = _origins(T - 1 - m, max_origins) if pairs is None else pairs[row][0]
        if len(origins) == 0 or n < 2:
            out[row] = np.nan
            continue
        ends = origins + m if pairs is None else pairs[row][1]
        hist = np.zeros(nbins)
        volume = 0.0
        for o, e in zip(origins, ends):
            hist += _cross_histogram(x[o], x[e], cells[o], pbc, r_max, nbins, be)
            volume += abs(np.linalg.det(cells[o]))
        rho = (n - 1) / (volume / len(origins))       # n (n - 1) ordered pairs, as in rdf()
        out[row] = hist / (len(origins) * n * rho * shell)
    return 0.5 * (edges[1:] + edges[:-1]), out


def _cross_histogram(a, b, matrix, pbc, r_max: float, nbins: int, be, chunk_bytes=2**26):
    """Histogram of the minimum-image distances |b_j - a_i|, i != j, below ``r_max``."""
    xp = be.xp
    inv = xp.asarray(np.linalg.inv(matrix))
    mat = xp.asarray(matrix)
    per = xp.asarray(np.asarray(pbc, dtype=float))
    fa, fb = xp.matmul(xp.asarray(a), inv), xp.matmul(xp.asarray(b), inv)
    n = len(a)
    hist = xp.zeros(nbins, dtype=xp.int64)
    chunk = max(1, int(chunk_bytes // (len(b) * 3 * 8 * 4)))
    cols = xp.arange(len(b))
    for s in range(0, n, chunk):
        f = fb[None] - fa[s:s + chunk, None]
        f = f - xp.round(f) * per
        d = xp.sqrt((xp.matmul(f, mat) ** 2).sum(-1))
        d = xp.where(cols[None] == xp.arange(s, min(s + chunk, n))[:, None], r_max, d)   # j == i
        k = (d / (r_max / nbins)).astype(xp.int64)
        k = k[k < nbins]
        hist += xp.bincount(k, minlength=nbins)[:nbins]
    return be.to_numpy(hist).astype(float)


def fibonacci_directions(count: int):
    """``count`` nearly uniform unit vectors on the upper half sphere (``q`` and ``-q`` give the
    same self intermediate scattering function)."""
    k = np.arange(count) + 0.5
    z = 1.0 - k / count                                   # (0, 1]
    phi = np.pi * (3.0 - np.sqrt(5.0)) * k
    s = np.sqrt(1.0 - z * z)
    return np.stack([s * np.cos(phi), s * np.sin(phi), z], axis=1)


@lazy_jit(parallel=True, cache=True, nogil=True)
def _scattering_phases(x, first, last, qd, z):  # pragma: no cover - compiled
    """``z[a, d, t] = exp(i qd[d] . x[first + a, t])`` for atoms ``first..last``; zero past the
    last frame (the padding of the transform). ``x`` is ``(N, T, 3)``: an atom's path is contiguous."""
    T = x.shape[1]
    D = qd.shape[0]
    for a in prange(last - first):
        i = first + a
        for t in range(T):
            px, py, pz = x[i, t, 0], x[i, t, 1], x[i, t, 2]
            for d in range(D):
                p = px * qd[d, 0] + py * qd[d, 1] + pz * qd[d, 2]
                z[a, d, t] = complex(np.cos(p), np.sin(p))
        for d in range(D):
            for t in range(T, z.shape[2]):
                z[a, d, t] = 0.0


@lazy_jit(parallel=True, cache=True, nogil=True)
def _scattering_power(F, acc):  # pragma: no cover - compiled
    """Adds ``|F[a, d, k]|^2`` to ``acc[a % chunks, k]``."""
    count, D, n = F.shape
    chunks = acc.shape[0]
    for c in prange(chunks):
        for a in range(c, count, chunks):
            for d in range(D):
                for k in range(n):
                    acc[c, k] += F[a, d, k].real * F[a, d, k].real + F[a, d, k].imag * F[a, d, k].imag


def _scattering_compiled(x, qs, directions, chunk_bytes):
    """:func:`self_intermediate_scattering` on the CPU: the phases in a compiled loop over the
    cores, the transforms by scipy on every core, and one inverse transform per q, of the power
    spectrum summed over atoms and directions (the sum and the transform commute), instead of
    one per atom and direction."""
    import scipy.fft as sf

    T, n = x.shape[0], x.shape[1]
    dirs = fibonacci_directions(directions)
    D = len(dirs)
    nfft = sf.next_fast_len(2 * T, real=False)
    chunk = max(1, min(n, int(chunk_bytes // (nfft * D * 16))))
    paths = np.ascontiguousarray(x.transpose(1, 0, 2))
    z = np.empty((chunk, D, nfft), dtype=np.complex128)
    lags = np.arange(T, 0, -1, dtype=np.float64)
    out = np.zeros((len(qs), T))
    for row, qv in enumerate(qs):
        acc = np.zeros((min(_MOMENT_CHUNKS, chunk), nfft))
        for s in range(0, n, chunk):
            stop = min(s + chunk, n)
            part = z[:stop - s]
            _scattering_phases(paths, s, stop, qv * dirs, part)
            _scattering_power(sf.fft(part, axis=2, workers=-1, overwrite_x=True), acc)
        out[row] = sf.ifft(acc.sum(axis=0))[:T].real / lags / (n * D)
    return out


def self_intermediate_scattering(unwrapped, q, directions: int = 16, backend=None, chunk_bytes=2**27):
    """Self intermediate scattering function ``F_s(q, t) = < exp(i q.(r(t0+t) - r(t0))) >`` for
    every lag of an unwrapped trajectory ``(T, N, 3)``, averaged over atoms, every time origin
    (FFT) and ``directions`` orientations of ``q`` (powder average). ``q`` is a number or a
    sequence of moduli (1/length). Returns an array ``(len(q), T)``."""
    be = get_backend(backend)
    xp = be.xp
    x = xp.asarray(unwrapped, dtype=xp.float64)
    qs = np.atleast_1d(np.asarray(q, dtype=float))
    T, n = x.shape[0], x.shape[1]
    if T == 0 or n == 0:
        return np.zeros((len(qs), T))
    if xp is np and HAVE_NUMBA and x.shape[2] == 3:
        return _scattering_compiled(x, qs, max(1, int(directions)), chunk_bytes)
    dirs = xp.asarray(fibonacci_directions(max(1, int(directions))))
    proj = xp.matmul(x, dirs.T)                           # (T, N, D)
    nfft = 2 * T
    chunk = max(1, int(chunk_bytes // (nfft * proj.shape[2] * 32)))
    lags = xp.arange(T, 0, -1, dtype=xp.float64)
    out = np.zeros((len(qs), T))
    for row, qv in enumerate(qs):
        acc = xp.zeros(T)
        for s in range(0, n, chunk):
            z = xp.exp(1j * qv * proj[:, s:s + chunk])
            F = xp.fft.fft(z, n=nfft, axis=0)
            acc += xp.fft.ifft(F * F.conj(), n=nfft, axis=0)[:T].real.reshape(T, -1).sum(axis=1)
        out[row] = be.to_numpy(acc / lags) / (n * proj.shape[2])
    return out


def decay_time(time, values, level: float = np.exp(-1.0)) -> float:
    """First time at which ``values`` falls below ``level`` (linear interpolation), else NaN."""
    t, y = np.asarray(time, float), np.asarray(values, float)
    below = np.nonzero(y < level)[0]
    if len(below) == 0 or below[0] == 0:
        return float("nan")
    k = below[0]
    return float(t[k - 1] + (y[k - 1] - level) / (y[k - 1] - y[k]) * (t[k] - t[k - 1]))


# --------------------------------------------------------------------------- clusters

def _scatter_min(xp, out, idx, vals):
    """``out[idx] = min(out[idx], vals)`` with repeated indices, using only
    sort/gather/scatter so it runs on any array module."""
    if idx.size == 0:
        return out
    order = xp.lexsort(xp.stack([vals, idx]))
    idx, vals = idx[order], vals[order]
    first = xp.ones(idx.shape, dtype=bool)
    first[1:] = idx[1:] != idx[:-1]
    idx, vals = idx[first], vals[first]
    out[idx] = xp.minimum(out[idx], vals)
    return out


def connected_components(n: int, i, j, backend=None, method: str = "auto"):
    """Label the connected components of the graph with ``n`` nodes and edges (i, j).

    Returns ``(labels, count)``: labels are 0..count-1, numbered in order of
    each component's lowest node index, as a backend array. ``method="xp"``
    (GPU default) uses min-label hooking with pointer jumping on the array
    module; on CPU ``"auto"`` uses scipy's union-find.
    """
    be = get_backend(backend)
    xp = be.xp
    if method == "auto":
        method = "scipy" if xp is np else "xp"
    if method == "scipy":
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components as cc

        ii, jj = be.to_numpy(i), be.to_numpy(j)
        g = coo_matrix((np.ones(len(ii), dtype=np.int8), (ii, jj)), shape=(n, n))
        count, labels = cc(g, directed=False)
        # renumber by lowest member, like the xp path
        first = np.full(count, n, dtype=np.int64)
        np.minimum.at(first, labels, np.arange(n))
        rank = np.empty(count, dtype=np.int64)
        rank[np.argsort(first)] = np.arange(count)
        return xp.asarray(rank[labels]), int(count)
    if method != "xp":
        raise ValueError(f"unknown method {method!r}; use 'auto', 'scipy' or 'xp'")
    i = xp.asarray(i, dtype=xp.int64)
    j = xp.asarray(j, dtype=xp.int64)
    parent = xp.arange(n, dtype=xp.int64)
    while True:
        pi, pj = parent[i], parent[j]
        lo, hi = xp.minimum(pi, pj), xp.maximum(pi, pj)
        new = _scatter_min(xp, parent.copy(), hi, lo)    # hook larger root onto smaller
        while True:                                       # pointer jumping to roots
            nxt = new[new]
            if bool((nxt == new).all()):
                break
            new = nxt
        if bool((new == parent).all()):
            break
        parent = new
    roots = parent == xp.arange(n, dtype=xp.int64)
    rank = xp.cumsum(roots.astype(xp.int64)) - 1          # roots are their component's min index
    return rank[parent], int(roots.sum())


def unwrap_clusters(positions, i, j, delta, labels, count: int, backend=None, method: str = "auto"):
    """Make each cluster contiguous across periodic boundaries.

    Walks the bonds (i, j) with vectors ``delta = r_j - r_i`` (a half or full
    pair list) outward from each cluster's lowest-index particle, as OVITO
    does. ``"scipy"`` (CPU default) is a breadth-first search; ``"xp"`` (GPU
    default) expands all clusters one bond layer per step and takes the
    lowest-index parent, which gives the same coordinates unless a cluster
    percolates through the cell. Returns a backend array.
    """
    be = get_backend(backend)
    xp = be.xp
    if method == "auto":
        method = "scipy" if xp is np else "xp"
    labels = be.to_numpy(labels) if method == "scipy" else xp.asarray(labels)
    pos = np.asarray(positions, dtype=float)
    n = len(pos)
    if method == "scipy":
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import breadth_first_order

        ii, jj, dd = be.to_numpy(i), be.to_numpy(j), be.to_numpy(delta)
        src, dst = np.concatenate([ii, jj]), np.concatenate([jj, ii])
        step = np.concatenate([dd, -dd])
        seeds = np.full(count, n, dtype=np.int64)
        np.minimum.at(seeds, labels, np.arange(n))
        # a virtual root linked to every seed turns the forest into one BFS tree
        rows = np.concatenate([src, np.full(count, n)])
        cols = np.concatenate([dst, seeds])
        g = csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(n + 1, n + 1))
        order, pred = breadth_first_order(g, n, directed=True, return_predecessors=True)
        nodes = order[1:]
        parent = pred[nodes]
        tree = parent != n
        nodes, parent = nodes[tree], parent[tree]
        key = src * n + dst
        srt = np.argsort(key)
        stp = step[srt[np.searchsorted(key[srt], parent * n + nodes)]]
        out = pos.copy()
        done = np.zeros(n, bool)
        done[seeds] = True
        while len(nodes):                    # resolve parents before children
            ready = done[parent]
            out[nodes[ready]] = out[parent[ready]] + stp[ready]
            done[nodes[ready]] = True
            nodes, parent, stp = nodes[~ready], parent[~ready], stp[~ready]
        return xp.asarray(out)
    if method != "xp":
        raise ValueError(f"unknown method {method!r}; use 'auto', 'scipy' or 'xp'")
    i = xp.asarray(i, dtype=xp.int64)
    j = xp.asarray(j, dtype=xp.int64)
    d = xp.asarray(delta)
    src, dst = xp.concatenate([i, j]), xp.concatenate([j, i])
    step = xp.concatenate([d, -d])
    out = xp.asarray(pos).copy()
    known = xp.zeros(n, dtype=bool)
    seeds = _scatter_min(xp, xp.full(count, n, dtype=xp.int64), labels,
                         xp.arange(n, dtype=xp.int64))
    known[seeds] = True
    while True:
        alive = ~known[dst]
        src, dst, step = src[alive], dst[alive], step[alive]
        front = known[src]
        if not bool(front.any()):
            break
        s, t, dd = src[front], dst[front], step[front]
        order = xp.argsort(t * n + s)
        s, t, dd = s[order], t[order], dd[order]
        first = xp.ones(t.shape, dtype=bool)
        first[1:] = t[1:] != t[:-1]
        s, t, dd = s[first], t[first], dd[first]
        out[t] = out[s] + dd
        known[t] = True
    return out


def cluster_properties(unwrapped, labels, count: int, masses=None, backend=None):
    """Per-cluster size, center of mass, gyration tensor and radius of gyration
    from contiguous (unwrapped) coordinates, mass-weighted if ``masses`` given.

    Returns numpy arrays ``(size, com, gyration_tensor, rg)``; the tensor
    columns are XX, YY, ZZ, XY, XZ, YZ. Clusters with zero total mass get 0.
    """
    be = get_backend(backend)
    xp = be.xp
    lab = xp.asarray(labels, dtype=xp.int64)
    x = xp.asarray(unwrapped, dtype=xp.float64)
    n = len(x)
    w = xp.ones(n) if masses is None else xp.asarray(np.asarray(masses, dtype=float))
    size = xp.bincount(lab, minlength=count)
    msum = xp.bincount(lab, weights=w, minlength=count)
    msafe = xp.where(msum > 0, msum, 1.0)
    com = xp.stack([xp.bincount(lab, weights=w * x[:, k], minlength=count) for k in range(3)], 1)
    com = com / msafe[:, None]
    com[msum <= 0] = 0.0
    d = x - com[lab]
    comps = (d[:, 0] * d[:, 0], d[:, 1] * d[:, 1], d[:, 2] * d[:, 2],
             d[:, 0] * d[:, 1], d[:, 0] * d[:, 2], d[:, 1] * d[:, 2])
    gyr = xp.stack([xp.bincount(lab, weights=w * c, minlength=count) for c in comps], 1)
    gyr = gyr / msafe[:, None]
    rg = xp.sqrt(gyr[:, :3].sum(1))
    return be.to_numpy(size), be.to_numpy(com), be.to_numpy(gyr), be.to_numpy(rg)
