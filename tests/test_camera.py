"""One camera basis for the vector renderer, the ray tracer, overlays and framing."""
import numpy as np
import pytest

from ewald import camera, framing, overlays, vector


@pytest.mark.parametrize("cam", [
    {"position": (10, -5, 3), "focal_point": (0, 0, 0), "up": (0, 0, 1)},
    {"position": (0, 0, 10), "focal_point": (0, 0, 0), "up": (0, 0, 1)},   # up along the view
    {"position": (0, 0, 10), "focal_point": (0, 0, 0), "up": (0, 0, 0)},   # no up at all
    {"position": (0, 5, 0), "focal_point": (0, 0, 0), "up": (0, 1, 0)},    # up along the view, y
    {"position": (1, 1, 1), "focal_point": (1, 1, 1), "up": (0, 1, 0)},    # eye at the focal point
    {"position": (3, 4, 5), "focal_point": (0, 0, 0)},                     # up missing
])
def test_basis_is_orthonormal_right_handed(cam):
    right, up, fwd, dist = camera.basis(cam)
    m = np.array([right, up, fwd])
    assert np.isfinite(m).all()
    assert m @ m.T == pytest.approx(np.eye(3), abs=1e-12)
    assert np.cross(right, up) == pytest.approx(-fwd)
    assert dist == pytest.approx(np.linalg.norm(np.subtract(cam["focal_point"], cam["position"])))


def test_every_user_shares_the_basis():
    cam = {"position": (10, -5, 3), "focal_point": (1, 2, 0), "up": (0.2, 0, 1)}
    right, up, fwd, dist = camera.basis(cam)
    assert np.array(overlays.camera_axes(cam)) == pytest.approx(np.array([right, up, fwd]))
    eye, r2, u2, f2 = vector._basis(cam)
    assert np.array([r2, u2, f2]) == pytest.approx(np.array([right, up, fwd])) and tuple(eye) == (10, -5, 3)
    pos, focal, back, u3, r3, d3 = framing._basis(cam)
    assert back == pytest.approx(-fwd) and u3 == pytest.approx(up) and r3 == pytest.approx(right)
    assert d3 == pytest.approx(dist)
    assert np.dot(up, (0.2, 0, 1)) > 0      # up keeps the camera's sense
