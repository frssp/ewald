"""The camera basis every renderer and overlay shares.

A camera is a dict with ``position``, ``focal_point`` and ``up`` (VTK's convention; the GUI,
``default_camera`` and sessions all write it). :func:`basis` turns it into orthonormal
(right, up, forward) vectors, also when ``up`` is parallel to the view direction.
"""
from __future__ import annotations

import numpy as np


def basis(camera: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Unit (right, up, forward) vectors of ``camera`` and its eye-to-focal distance.

    ``forward`` points into the screen, ``right`` x ``up`` = -``forward`` (right-handed screen
    axes). ``up`` is made perpendicular to the view; when it lies along the view (or is missing
    or zero) any perpendicular is used, so the result never contains NaN. A camera whose
    position equals its focal point looks along -z.
    """
    pos = np.asarray(camera["position"], float)
    fwd = np.asarray(camera["focal_point"], float) - pos
    dist = float(np.linalg.norm(fwd))
    fwd = fwd / dist if dist > 1e-12 else np.array([0.0, 0.0, -1.0])
    up = np.asarray(camera.get("up") if camera.get("up") is not None else (0, 0, 1), float)
    right = np.cross(fwd, up)
    if np.linalg.norm(right) < 1e-9 * max(1.0, float(np.linalg.norm(up))):
        right = np.cross(fwd, [0.0, 1.0, 0.0] if abs(fwd[1]) < 0.9 else [1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    return right, np.cross(right, fwd), fwd, dist
