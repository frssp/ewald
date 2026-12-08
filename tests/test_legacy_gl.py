"""The OpenGL 1.x viewport for SSH X11 forwarding: geometry, camera and picking math (no GL context)."""
import numpy as np
import pytest

pytest.importorskip("pyvista")
from ewald.gui import legacy_gl  # noqa: E402  (Qt-free)
from ewald.gui.legacy_gl import CameraPlotter, align_matrices, pick_ray  # noqa: E402
from ewald.picking import ray_spheres  # noqa: E402


def test_unit_geometry():
    v, f = legacy_gl.unit_sphere(12)
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1)
    assert f.max() < len(v) and f.dtype == np.uint32
    v, n, f = legacy_gl.unit_cylinder(8)
    assert v[:, 2].min() == 0 and v[:, 2].max() == 1 and f.max() < len(v)
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1)
    for top in (False, True):   # flat bond caps (D50): disks at either end, wound to face outward
        v, n, f = legacy_gl.unit_disk(8, top)
        side = 1.0 if top else -1.0
        assert np.all(v[:, 2] == (1 if top else 0)) and np.all(n == [0, 0, side]) and f.max() < len(v)
        tri = v[f]
        assert (np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2] * side > 0).all()


def test_align_matrices_map_unit_cylinder_to_segments():
    start = np.array([[0.0, 0, 0], [1, 2, 3], [0, 0, 0]])
    end = np.array([[0.0, 0, 2], [4, 6, 3], [1, 1e-9, 0]])
    m = align_matrices(start, end, [0.5, 0.2, 0.1])
    for k in range(3):
        mat = m[k].T  # stored column-major
        np.testing.assert_allclose((mat @ [0, 0, 0, 1])[:3], start[k], atol=1e-12)
        np.testing.assert_allclose((mat @ [0, 0, 1, 1])[:3], end[k], atol=1e-9)
        side = (mat @ [1, 0, 0, 0])[:3]  # radius direction: perpendicular, of length r
        assert abs(side @ (end[k] - start[k])) < 1e-9
        np.testing.assert_allclose(np.linalg.norm(side), [0.5, 0.2, 0.1][k])


def test_ray_spheres_returns_nearest_hit():
    centers = np.array([[0.0, 0, 5], [0, 0, 2], [3, 0, 2]])
    radii = np.array([1.0, 0.5, 0.5])
    assert ray_spheres(np.zeros(3), np.array([0, 0, 1.0]), centers, radii) == 1
    assert ray_spheres(np.zeros(3), np.array([0, 1.0, 0]), centers, radii) is None


@pytest.mark.parametrize("parallel", [True, False])
def test_camera_fit_and_pick_ray_through_screen_center(parallel):
    from ewald import DataCollection
    from ewald.render import apply_camera_state, camera_state, setup_camera

    ase = pytest.importorskip("ase.build")
    data = DataCollection.from_ase(ase.bulk("Cu", "fcc", a=3.615, cubic=True).repeat(2))
    p = CameraPlotter()
    p.bounds = np.array([0, 7.23, 0, 7.23, 0, 7.23])
    setup_camera(p, data, "iso", parallel)
    cam = p.camera
    np.testing.assert_allclose(cam.focal_point, [3.615] * 3, atol=1e-6)
    # the view direction is kept, and the whole box is inside the view
    d = np.asarray(cam.focal_point) - cam.position
    np.testing.assert_allclose(d / np.linalg.norm(d), -np.ones(3) / np.sqrt(3), atol=1e-6)
    origin, direction = pick_ray(p, 100, 75, 200, 150)
    np.testing.assert_allclose(direction, d / np.linalg.norm(d), atol=1e-6)
    i = ray_spheres(origin, direction, data.positions, np.full(data.count, 1.28))
    assert i is not None and np.linalg.norm(np.cross(data.positions[i] - cam.focal_point, direction)) < 1.28
    # corners of the box project inside the window
    proj, view = p.matrices(200 / 150)
    corners = np.array([[x, y, z, 1] for x in (0, 7.23) for y in (0, 7.23) for z in (0, 7.23)])
    clip = corners @ (proj.T @ view.T).T
    ndc = clip[:, :3] / clip[:, 3:]
    assert np.abs(ndc).max() <= 1
    # labels are placed where the same matrices put a point: the focal point at the window's center
    xy, ok = legacy_gl.LegacyRenderer.project([cam.focal_point, cam.position], proj, view, 200, 150)
    np.testing.assert_allclose(xy[0], [100, 75], atol=1e-6)
    assert ok.tolist() == [True, False]   # the camera's own position is not in front of it
    state = camera_state(p)  # sessions and the render page see a PyVista-like plotter
    q = CameraPlotter()
    apply_camera_state(q, state)
    assert camera_state(q) == pytest.approx(state)


def test_viewport_backend_choice(monkeypatch):
    from ewald.gui import QtStartupError, viewport_backend

    for k in ("EWALD_VIEWPORT", "SSH_CONNECTION", "SSH_CLIENT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DISPLAY", ":0")
    assert viewport_backend() == "vtk" and viewport_backend("legacy-gl") == "legacy-gl"
    monkeypatch.setenv("SSH_CONNECTION", "1.2.3.4 5 6.7.8.9 22")
    monkeypatch.setenv("DISPLAY", "localhost:10.0")
    assert viewport_backend("auto") == "legacy-gl" and viewport_backend("vtk") == "vtk"
    monkeypatch.setenv("EWALD_VIEWPORT", "vtk")
    assert viewport_backend("legacy-gl") == "vtk"
    monkeypatch.setenv("EWALD_VIEWPORT", "metal")
    with pytest.raises(QtStartupError):
        viewport_backend()


@pytest.mark.parametrize("found, backend", [
    (((4, 6), "NVIDIA GeForce RTX 4070/PCIe/SSE2"), "vtk"),
    (((3, 2), "Intel(R) HD Graphics"), "vtk"),
    (((1, 1), "GDI Generic"), "legacy-gl"),                    # Windows' own OpenGL: VMs, Remote Desktop
    (((3, 1), "Intel(R) HD Graphics 3000"), "legacy-gl"),
    ((None, "OSError: [WinError 126] opengl32.dll"), "legacy-gl"),
])
def test_windows_without_opengl_3_2_uses_the_software_legacy_viewport(monkeypatch, found, backend):
    import ewald.gui as gui

    for k in ("EWALD_VIEWPORT", "SSH_CONNECTION", "SSH_CLIENT", "EWALD_SKIP_GL_PROBE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("EWALD_OPENGL", "")   # restored after the test: the GUI may set it below
    monkeypatch.delenv("EWALD_OPENGL")
    monkeypatch.setattr(gui, "_windows", lambda: True)
    monkeypatch.setattr(gui, "_windows_gl_cache", [])
    probes = []
    monkeypatch.setattr(gui, "_wgl_probe", lambda: probes.append(1) or found)
    assert gui.viewport_backend("auto") == backend
    assert gui.viewport_backend("vtk") == "vtk"                 # an explicit choice is kept
    gui.viewport_backend("auto")
    assert probes == [1]                                        # asked once per process

    attrs = []
    monkeypatch.setattr("PySide6.QtCore.QCoreApplication.setAttribute", lambda a, on=True: attrs.append(a))
    note = gui.use_software_gl_if_needed(backend)
    if backend == "vtk":
        assert note is None and not attrs
    else:
        from PySide6 import QtCore

        assert attrs == [QtCore.Qt.AA_UseSoftwareOpenGL] and "software rendering" in note
        # VTK's offscreen pictures would meet the system's OpenGL 1.1 too: they are ray traced
        from ewald.render import opengl_available, opengl_unavailable_reason

        assert __import__("os").environ["EWALD_OPENGL"] == "0" and not opengl_available() and "ray traced" in note
        assert "less than OpenGL 3.2" in opengl_unavailable_reason()
        assert (found[1] if found[0] is None else "GDI Generic" if found[0] == (1, 1) else "3.1") in note


def test_opengl_check_is_windows_only(monkeypatch):
    import ewald.gui as gui

    monkeypatch.setattr(gui, "_windows", lambda: False)
    monkeypatch.setattr(gui, "_wgl_probe", lambda: pytest.fail("probed off Windows"))
    assert not gui.windows_needs_software_gl()
    assert gui.parse_gl_version("4.6.0 NVIDIA 551.23") == (4, 6) and gui.parse_gl_version("1.1.0") == (1, 1)
    assert gui.parse_gl_version("garbage") is None
    monkeypatch.setattr(gui, "_windows", lambda: True)
    monkeypatch.setattr(gui, "_windows_gl_cache", [])
    monkeypatch.setenv("EWALD_SKIP_GL_PROBE", "1")
    assert not gui.windows_needs_software_gl()


class RecordingGL:
    """A stand-in for libGL that records every call (no context needed)."""

    def __init__(self):
        self.calls, self._next = [], 0

    def glGenLists(self, n):
        self._next += 1
        return self._next

    def __getattr__(self, name):
        if not name.startswith("gl"):
            raise AttributeError(name)
        return lambda *args: self.calls.append((name, args))


def test_flat_style_lines_and_light_follow_the_other_renderers():
    """D51: flat atoms are unlit inside a dark hull, lines are line_pixels wide on every draw, and the
    default light is the ray tracer's key light plus a head light."""
    from ewald import DataCollection
    from ewald.data import Cell
    from ewald.render import DEFAULT_LIGHT, FLAT_OUTLINE, apply_camera_state, default_camera
    from ewald.scene import build

    data = DataCollection([[0, 0, 0], [2.0, 0, 0]], ["Cu", "Cu"], Cell(np.diag([4.0, 4.0, 4.0])))
    gl = RecordingGL()
    r = legacy_gl.LegacyRenderer(gl)
    r.setup_state()
    r.compile(build(data, bonds=2.5), flat=True)
    assert ("glCullFace", (legacy_gl.GL_FRONT,)) in gl.calls
    assert ("glColor4d", (FLAT_OUTLINE, FLAT_OUTLINE, FLAT_OUTLINE, 1.0)) in gl.calls
    assert list(r._line_width.values()) == [("pixels", 2.0)]          # the cell
    plotter = CameraPlotter()
    apply_camera_state(plotter, default_camera(data, (400, 1600)))
    gl.calls.clear()
    r.draw(plotter, 400, 1600, axes=False)
    assert ("glLineWidth", (2.0,)) in gl.calls                        # 2 px at 1600 px high
    pos = [a for n, a in gl.calls if n == "glLightfv" and a[0] == legacy_gl.GL_LIGHT0 and a[1] == 0x1203][0][2]
    d = np.asarray(DEFAULT_LIGHT) / np.linalg.norm(DEFAULT_LIGHT)
    assert np.allclose(list(pos)[:3], d, atol=1e-6)


def test_both_views_pick_through_the_same_ray():
    """The VTK view (``viewport.camera_ray``) and the legacy GL view (``legacy_gl.pick_ray``) both
    unproject through :func:`ewald.picking.ray_from_matrix`, so a click under the same camera gives
    the same ray and the same atom."""
    pytest.importorskip("PySide6")
    from ewald.gui.viewport import camera_ray
    from ewald.picking import ray_from_matrix

    p = CameraPlotter()
    p.camera.position, p.camera.focal_point, p.camera.up = (0, 0, 10), (0, 0, 0), (0, 1, 0)
    p.reset_camera_clipping_range()
    for x, y in ((100, 75), (20, 130)):
        legacy = pick_ray(p, x, y, 200, 150)
        vtk = camera_ray(p.camera, x, y, 200, 150)
        assert np.allclose(legacy[0], vtk[0]) and np.allclose(legacy[1], vtk[1])
    o, d = ray_from_matrix(np.eye(4), 100, 75, 200, 150)   # identity: the view axis through the center
    assert np.allclose(o, (0, 0, -1)) and np.allclose(d, (0, 0, 1))
    assert ray_spheres(o, d, [[0, 0, 5], [0, 0, 2], [3, 0, 0]], [1, 1, 1]) == 1
