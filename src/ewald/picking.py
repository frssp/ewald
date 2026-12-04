"""Picking math shared by both 3D views (the VTK view and the legacy OpenGL 1.x view for ``ssh -X``):
the ray under a window position and the first sphere it hits. Qt- and VTK-free, so both views pick
the same atom for the same click, and it is tested without a display."""
from __future__ import annotations

import numpy as np


def ray_from_matrix(view_projection, x: float, y: float, width: int, height: int):
    """World-space ray ``(origin, unit direction)`` under window position (x, y from the top-left) of a
    ``width`` x ``height`` view whose world-to-clip matrix is ``view_projection`` (4 x 4, column
    vectors: ``clip = M @ [x, y, z, 1]``)."""
    inv = np.linalg.inv(np.asarray(view_projection, float))
    ndc_x, ndc_y = 2 * x / width - 1, 1 - 2 * y / height
    near = inv @ [ndc_x, ndc_y, -1, 1]
    far = inv @ [ndc_x, ndc_y, 1, 1]
    near, far = near[:3] / near[3], far[:3] / far[3]
    d = far - near
    return near, d / np.linalg.norm(d)


def ray_spheres(origin, direction, centers, radii):
    """Index of the first sphere (``centers`` M x 3, ``radii`` M) the ray hits, or None."""
    centers = np.asarray(centers, float).reshape(-1, 3)
    radii = np.broadcast_to(np.asarray(radii, float), (len(centers),))
    oc = centers - origin
    t = oc @ direction
    d2 = np.einsum("ij,ij->i", oc, oc) - t * t
    r2 = radii * radii
    hit = np.flatnonzero(d2 <= r2)
    if not len(hit):
        return None
    t_hit = t[hit] - np.sqrt(np.maximum(r2[hit] - d2[hit], 0))
    return int(hit[np.argmin(t_hit)])
