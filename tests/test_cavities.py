"""Cavities: EWALD's own cavity finder (D147), checked on analytic cases and cavitas's numbers."""
import numpy as np
import pytest

from ewald.cavities import find_cavities, sphere_mesh, vdw_radii
from ewald.data import Cell, DataCollection
from ewald.modifiers import Cavities

R_SI, R_C = 2.19, 1.77     # Alvarez van der Waals radii


def _data(positions, types, matrix, origin=(0, 0, 0), pbc=(True, True, True)):
    cell = Cell(np.asarray(matrix, float), origin=np.asarray(origin, float), pbc=pbc)
    return DataCollection(np.asarray(positions, float), list(types), cell)


def test_simple_cubic_body_centre_is_one_pocket():
    # one Si in a 7 A cube: the largest sphere sits at the body centre, 7*sqrt(3)/2 - R
    found = find_cavities(np.zeros((1, 3)), ["Si"], np.eye(3) * 7.0, probe=1.26)
    assert found.count == 1 and list(found.kind) == ["pocket"]
    assert found.clearance_max[0] == pytest.approx(7 * np.sqrt(3) / 2 - R_SI, abs=2e-3)
    assert found.widest_point[0] == pytest.approx([3.5, 3.5, 3.5], abs=0.02)


def test_tube_is_a_one_dimensional_channel():
    # a C chain every 2 A along z in an 8x8 A section: the space around it runs along z
    found = find_cavities(np.zeros((1, 3)), ["C"], np.diag([8.0, 8.0, 2.0]), probe=1.26)
    assert found.count == 1 and list(found.kind) == ["channel"]
    assert found.periodic_dimensions[0] == 1
    assert found.clearance_max[0] == pytest.approx(np.sqrt(33) - R_C, abs=2e-3)   # (4, 4, 1)


def test_slab_gap_is_a_two_dimensional_channel():
    found = find_cavities(np.zeros((1, 3)), ["C"], np.diag([3.0, 3.0, 10.0]), probe=1.26)
    assert found.count == 1 and found.periodic_dimensions[0] == 2


def test_dense_crystal_has_none():
    a = 3.61   # fcc Cu: no space for even a small probe
    pos = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]]) * a
    found = find_cavities(pos, ["Cu"] * 4, np.eye(3) * a, probe=0.05)
    assert found.count == 0 and found.volume.size == 0


def test_triclinic_matches_cavitas():
    # cavitas 0.4.3 (2026-12-28) on this cell at probe 0.3 A: four pockets, widest
    # 0.808, 0.654, 0.483, 0.454 A; the three widest agree within 0.01 A
    from ase.geometry import cellpar_to_cell
    pos = [[0.0, 0.0, 0.0], [1.01, 0.71, 1.1], [2.85, 3.0, 2.75], [4.64, 3.98, 2.75], [2.12, 1.37, 4.4],
           [1.57, 4.69, 3.85]]
    matrix = cellpar_to_cell([5.1, 5.07, 5.652, 81.005, 97.114, 75.141])
    found = find_cavities(np.array(pos), ["Al", "O", "Si", "O", "O", "O"], matrix, probe=0.3, spacing=0.2)
    assert found.count == 4
    assert found.clearance_max[:3] == pytest.approx([0.808, 0.654, 0.483], abs=0.01)


def test_supercell_repeats_the_cavities_and_volume():
    pos = np.zeros((1, 3))
    one = find_cavities(pos, ["Si"], np.eye(3) * 7.0, probe=1.26)
    grid = np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)], float) * 7.0
    eight = find_cavities(grid, ["Si"] * 8, np.eye(3) * 14.0, probe=1.26)
    assert eight.count == 8
    assert eight.clearance_max == pytest.approx(np.full(8, one.clearance_max[0]), abs=2e-3)
    assert eight.volume.sum() == pytest.approx(8 * one.volume.sum(), rel=0.03)


def test_origin_and_shift_move_the_widest_point():
    found = find_cavities(np.full((1, 3), 10.0), ["Si"], np.eye(3) * 7.0, origin=np.full(3, 10.0))
    assert found.widest_point[0] == pytest.approx([13.5, 13.5, 13.5], abs=0.02)


def test_depth_zero_splits_every_window_and_separation_joins():
    # two Si per cell along x leave two bulges joined by a wide window
    pos = np.array([[0, 0, 0], [3.2, 0, 0]], float)
    matrix = np.diag([9.0, 7.0, 7.0])
    default = find_cavities(pos, ["Si", "Si"], matrix, probe=1.0)
    split = find_cavities(pos, ["Si", "Si"], matrix, probe=1.0, depth=0.0)
    joined = find_cavities(pos, ["Si", "Si"], matrix, probe=1.0, depth=0.0, separation=0.0)
    assert split.count >= default.count
    assert joined.count == 1


def test_radii_errors_name_type_map():
    with pytest.raises(ValueError, match="type_map"):
        vdw_radii(np.array([1, 2]))
    assert vdw_radii(["Si", "C"]) == pytest.approx([R_SI, R_C])


def test_sphere_mesh_colors_and_transparency():
    mesh = sphere_mesh(np.zeros((2, 3)), np.array([1.0, 2.0]), np.array([[1, 0, 0], [0, 0, 1]], float))
    assert mesh.face_count == 2 * 320
    assert mesh.vertices.max() == pytest.approx(2.0, abs=1e-6)
    assert mesh.transparency == pytest.approx(0.65)


def test_step_writes_tables_attributes_and_spheres():
    data = _data([[0, 0, 0]], ["Si"], np.eye(3) * 7.0)
    before = data.positions.copy()
    out = Cavities().modify(data)
    assert out is not data and np.array_equal(data.positions, before)
    t = out.tables["cavities"]
    assert list(np.asarray(t["Label"])) == ["C1"] and list(np.asarray(t["Kind"])) == ["pocket"]
    a = out.attributes
    assert a["Cavities.count"] == 1 and a["Cavities.channels"] == 0
    assert a["Cavities.void_fraction"] == pytest.approx(a["Cavities.volume"] / 343.0)
    assert a["Cavities.largest_clearance"] == pytest.approx(7 * np.sqrt(3) / 2 - R_SI, abs=2e-3)
    assert "cavities" in out.surfaces and "cavities" not in data.surfaces
    assert "cavities" not in Cavities(spheres=False).modify(data).surfaces


def test_step_leaves_out_selected_guests():
    # a guest atom in the pore fills it; excluding the selection brings the pocket back
    data = _data([[0, 0, 0], [3.5, 3.5, 3.5]], ["Si", "Si"], np.eye(3) * 7.0)
    assert Cavities().modify(data).attributes["Cavities.largest_clearance"] < 2.0
    data.particles["Selection"] = np.array([0, 1])
    out = Cavities(exclude_selected=True).modify(data)
    assert out.attributes["Cavities.largest_clearance"] == pytest.approx(7 * np.sqrt(3) / 2 - R_SI, abs=2e-3)


def test_step_needs_a_periodic_cell():
    data = _data([[0, 0, 0]], ["Si"], np.eye(3) * 7.0, pbc=(True, True, False))
    with pytest.raises(ValueError, match="periodic"):
        Cavities().modify(data)


def test_step_in_a_pipeline():
    from ewald.io import StaticSource
    from ewald.pipeline import Pipeline
    pipe = Pipeline(StaticSource(_data([[0, 0, 0]], ["Si"], np.eye(3) * 7.0)))
    pipe.add(Cavities())
    assert pipe.compute(0).attributes["Cavities.count"] == 1
