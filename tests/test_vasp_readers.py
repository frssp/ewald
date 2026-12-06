"""VASP readers checked against the hand-made fixtures in tests/data/vasp."""
import gzip
import shutil

import numpy as np
import pytest

from ewald import import_file
from ewald.io import XdatcarReader, open_reader
from ewald.io.xdatcar import is_xdatcar, species_name


def test_poscar_vasp5_direct(vasp_dir):
    d = import_file(vasp_dir / "POSCAR").compute(0)
    assert d.count == 8 and set(d.types) == {"Si"}
    np.testing.assert_allclose(d.cell.matrix, np.eye(3) * 5.43)
    np.testing.assert_allclose(d.positions[4], [1.3575] * 3)


def test_poscar_vasp4_takes_species_from_comment(vasp_dir):
    d = import_file(vasp_dir / "POSCAR.vasp4").compute(0)
    assert list(d.types) == ["Ga", "As"]
    np.testing.assert_allclose(d.positions[1], [1.4125] * 3)


def test_poscar_selective_dynamics_cartesian_scaled(vasp_dir):
    d = import_file(vasp_dir / "POSCAR.selective").compute(0)
    np.testing.assert_allclose(d.cell.matrix.diagonal(), [3.3, 3.3, 11.0])
    np.testing.assert_allclose(d.positions[1], [1.65, 1.65, 2.2])  # Cartesian coords are scaled too
    np.testing.assert_array_equal(d["Selective Dynamics"],
                                  [[False, False, False], [True, True, True], [False, False, True]])


def test_poscar_negative_scale_is_volume(vasp_dir):
    d = import_file(vasp_dir / "POSCAR.negscale").compute(0)
    assert d.cell.volume == pytest.approx(64.0)


def test_contcar_velocities_in_angstrom_per_fs(vasp_dir):
    d = import_file(vasp_dir / "CONTCAR").compute(0)
    assert list(d.types) == ["O", "H", "H"]
    np.testing.assert_allclose(d["Velocity"], np.diag([1e-3, 2e-3, 3e-3]), atol=1e-12)
    assert "Momentum" not in d


def test_contcar_vasp64_species_hash(vasp_dir):
    assert list(import_file(vasp_dir / "CONTCAR.vasp64").compute(0).types) == ["Fe", "O"]


@pytest.mark.parametrize("label,name", [("Fe_pv/2c5c46b5", "Fe"), ("Si_GW", "Si"), ("O", "O"),
                                        ("H.75", "H"), ("Mg/a1b2", "Mg")])
def test_species_name(label, name):
    assert species_name(label) == name


def test_outcar_trajectory_energy_forces_stress(vasp_dir):
    pipe = import_file(vasp_dir / "OUTCAR")
    assert pipe.num_frames == 2
    d0, d1 = pipe.compute(0), pipe.compute(1)
    assert list(d0.types) == ["Si", "O", "O"]
    assert d0.attributes["Energy"] == pytest.approx(-20.45)  # energy(sigma->0)
    assert d1.attributes["Energy"] == pytest.approx(-20.55)
    np.testing.assert_allclose(d0["Force"][0], [0.1, 0, 0])
    np.testing.assert_allclose(d1.positions[1], [1.49, 0, 0])
    assert np.shape(d0.attributes["Stress"]) == (6,)


def test_vasprun_variable_cell(vasp_dir):
    pipe = import_file(vasp_dir / "vasprun.xml")
    assert pipe.num_frames == 2
    d = pipe.compute(1)
    np.testing.assert_allclose(d.cell.matrix.diagonal(), [5.1, 5.0, 5.0])
    np.testing.assert_allclose(d.positions[1], [0.298 * 5.1, 0, 0])
    np.testing.assert_allclose(d["Force"][1], [-0.005, 0, 0])
    assert d.attributes["Energy"] == pytest.approx(-20.55)


def test_xdatcar_fixed_cell_fixture(vasp_dir):
    pipe = import_file(vasp_dir / "XDATCAR")
    assert pipe.num_frames == 3
    d = pipe.compute(2)
    assert d.attributes["Timestep"] == 3
    np.testing.assert_allclose(d.positions[0], [0.03 * 5.43, 0, 0])


def test_xdatcar_npt_with_vasp64_labels(vasp_dir):
    pipe = import_file(vasp_dir / "XDATCAR.npt")
    assert pipe.num_frames == 3
    d = pipe.compute(-1)
    assert list(d.types) == ["Mg", "O"]
    assert d.attributes["Timestep"] == 30
    np.testing.assert_allclose(d.cell.matrix, np.eye(3) * 4.2)
    np.testing.assert_allclose(d.positions[1], [2.1] * 3)


def test_xdatcar_truncated_last_frame_is_skipped(vasp_dir, tmp_path):
    text = (vasp_dir / "XDATCAR").read_text().splitlines(keepends=True)
    path = tmp_path / "XDATCAR"
    path.write_text("".join(text[:-3]))  # job killed while writing frame 3
    with pytest.warns(UserWarning, match="incomplete"):
        pipe = import_file(path)
    assert pipe.num_frames == 2


def test_xdatcar_detected_by_content_and_gzip(vasp_dir, tmp_path):
    plain = tmp_path / "md_run.traj"
    shutil.copy(vasp_dir / "XDATCAR", plain)
    assert is_xdatcar(plain)
    assert isinstance(open_reader(plain), XdatcarReader)
    gz = tmp_path / "XDATCAR.gz"
    gz.write_bytes(gzip.compress((vasp_dir / "XDATCAR").read_bytes()))
    assert import_file(gz).num_frames == 3
    assert not is_xdatcar(vasp_dir / "POSCAR")


def test_crlf_line_endings(vasp_dir, tmp_path):
    for name in ("XDATCAR", "POSCAR"):
        lf = (vasp_dir / name).read_bytes().replace(b"\r\n", b"\n")
        (tmp_path / name).write_bytes(lf.replace(b"\n", b"\r\n"))
    assert import_file(tmp_path / "XDATCAR").num_frames == 3
    assert import_file(tmp_path / "POSCAR").compute(0).count == 8


def test_xdatcar_and_outcar_tables_read_in_one_piece_or_line_by_line(vasp_dir, tmp_path):
    """Atom tables go through ``io.base.read_table`` (one read, the compiled parser); a table it
    cannot take (VASP ran two columns together, the file ends early) is read line by line as
    before, from the same place."""
    import io

    from ewald.io.base import read_lines, read_table

    fh = io.BytesIO(b"0.1 0.2 0.3\r\n 0.4\t0.5 0.6 T T F\n0.7 0.8 0.9\nnext block\n")
    np.testing.assert_allclose(read_table(fh, 3, 3), [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]])
    for bad in (b"0.1 0.2 0.3\n0.5 -0.63265286-0.11227753\n", b"0.1 0.2 0.3\n", b"0.1 0.2 0.3\n0.1 0.2\n"):
        fh = io.BytesIO(b"header\n" + bad)
        fh.readline()
        assert read_table(fh, 2, 3) is None and fh.tell() == len(b"header\n")   # back where it was
    lines = [b"%d %d\n" % (k, k * k) for k in range(500)]   # lines growing longer than the first
    assert read_lines(io.BytesIO(b"".join(lines)), 400).splitlines()[:400] == [x.strip() for x in lines[:400]]
    assert read_lines(io.BytesIO(b"1 2\n3 4"), 5) == b"1 2\n3 4" and read_lines(io.BytesIO(b""), 3) == b""

    text = (vasp_dir / "XDATCAR").read_text(encoding="utf-8").splitlines(keepends=True)
    ref = import_file(vasp_dir / "XDATCAR").compute(1).positions
    row = [i for i, line in enumerate(text) if "configuration" in line][1] + 1   # first atom of frame 1
    a, b, c = (float(v) for v in text[row].split()[:3])
    text[row] = f"  {a:.8f} {b - 1:.8f}{c - 1:.8f}\n"       # '-0.75000000-0.75000000': no space between
    path = tmp_path / "XDATCAR"
    path.write_text("".join(text), encoding="utf-8", newline="\n")
    got = import_file(path).compute(1)
    frac = np.linalg.solve(got.cell.matrix.T, (got.positions - ref).T).T
    np.testing.assert_allclose(frac[0], [0, -1, -1], atol=1e-7)
    np.testing.assert_allclose(frac[1:], 0, atol=1e-7)


def _xdatcar_walk(path, n=7, frames=40, cartesian_from=None, seed=3):
    rng = np.random.default_rng(seed)
    frac = rng.random((n, 3))
    lines = ["walk\n", "1.0\n", "5.0 0 0\n", "0 6.0 0\n", "0.5 0 7.0\n", "Li S\n", f"{n - 3} 3\n"]
    for k in range(frames):
        frac = (frac + 0.02 * rng.standard_normal((n, 3))) % 1
        if cartesian_from is not None and k >= cartesian_from:
            lines.append(f"Cartesian configuration= {k + 1}\n")
            rows = frac @ np.array([[5.0, 0, 0], [0, 6.0, 0], [0.5, 0, 7.0]])
        else:
            lines.append(f"Direct configuration= {k + 1}\n")
            rows = frac
        lines += [f"  {a:.8f}  {b:.8f}  {c:.8f}\n" for a, b, c in rows]
    path.write_text("".join(lines), encoding="utf-8", newline="\n")
    return path


@pytest.mark.parametrize("name", ["XDATCAR", "XDATCAR.npt", "walk", "walk-cartesian", "walk-crlf"])
def test_xdatcar_read_positions_matches_frame_by_frame(vasp_dir, tmp_path, monkeypatch, name):
    """``read_positions`` (all-frames steps read the file in a few pieces) gives what ``read``
    gives frame by frame: positions in Angstrom, each frame's cell, Timestep; also across
    piece boundaries, with a step, and for Cartesian frames and CRLF files."""
    if name.startswith("walk"):
        path = _xdatcar_walk(tmp_path / "XDATCAR", cartesian_from=25 if name == "walk-cartesian" else None)
        if name == "walk-crlf":
            path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    else:
        path = vasp_dir / name
    monkeypatch.setattr(XdatcarReader, "BLOCK_BYTES", 600)   # several pieces
    reader = XdatcarReader(path)
    for indices in (range(len(reader)), range(1, len(reader), 3)):
        got = reader.read_positions(indices)
        frames = [reader.read(i) for i in indices]
        np.testing.assert_allclose(got["Position"], [d.positions for d in frames], atol=1e-12)
        np.testing.assert_allclose(got["cells"], [d.cell.matrix for d in frames])
        assert got["Timestep"].tolist() == [d.attributes["Timestep"] for d in frames]


def test_xdatcar_read_positions_declines_what_it_cannot_read(vasp_dir, tmp_path):
    """Lines the compiled parser cannot take (columns run together) or atom counts that change
    give None: the all-frames steps then read frame by frame, which handles them."""
    text = (vasp_dir / "XDATCAR").read_text(encoding="utf-8").splitlines(keepends=True)
    row = [i for i, line in enumerate(text) if "configuration" in line][1] + 1
    a, b, c = (float(v) for v in text[row].split()[:3])
    text[row] = f"  {a:.8f} {b - 1:.8f}{c - 1:.8f}\n"
    path = tmp_path / "XDATCAR"
    path.write_text("".join(text), encoding="utf-8", newline="\n")
    reader = XdatcarReader(path)
    assert reader.read_positions(range(len(reader))) is None
    assert reader.read_positions([0]) is not None and reader.read_positions([2, 1]) is None


def _outcar_walk(path, n=5, steps=30, npt=False, seed=4):
    """A small VASP MD OUTCAR: lattice before every ionic step (changing when ``npt``), then the
    POSITION / TOTAL-FORCE block and the energies, as VASP 6 writes them."""
    rng = np.random.default_rng(seed)
    pos = rng.random((n, 3)) * 4
    head = [" vasp.6.4.2 20Jul23\n", " POTCAR:    PAW_PBE Li_sv 10Sep2004\n", " POTCAR:    PAW_PBE S 06Sep2000\n",
            f"   number of ions     NIONS =      {n}\n", f"   ions per type =               {n - 2}   2\n"]
    lines = list(head)
    for k in range(steps):
        a = 4.0 * (1 + 0.003 * k if npt else 1)
        pos = pos + 0.05 * rng.standard_normal((n, 3))
        lines.append(f"--------------------------------------- Iteration {k + 1:6d}(   1)  ---------------\n")
        lines.append("      direct lattice vectors                 reciprocal lattice vectors\n")
        for r in np.diag([a, a + 0.5, a + 1.0]):
            lines.append("  " + "".join(f"{v:13.9f}" for v in r) + "".join(f"{v:13.9f}" for v in r / a ** 2) + "\n")
        lines.append(" POSITION                                       TOTAL-FORCE (eV/Angst)\n")
        lines.append(" " + "-" * 83 + "\n")
        for r in pos:   # VASP keeps unwrapped Cartesian positions in MD; some leave the cell
            lines.append("     " + "".join(f"{v:12.5f}" for v in r) + "     " + "".join(f"{v:14.6f}" for v in -0.1 * r) + "  \n")
        lines.append(" " + "-" * 83 + "\n")
        lines.append(f"  free  energy   TOTEN  =       {-16.3 - 0.01 * k:.8f} eV\n")
    lines.append(" General timing and accounting informations for this job:\n")
    path.write_text("".join(lines), encoding="utf-8", newline="\n")
    return path


@pytest.mark.parametrize("name", ["md", "walk", "walk-npt", "walk-crlf"])
def test_outcar_read_positions_matches_frame_by_frame(vasp_dir, tmp_path, monkeypatch, name):
    """``read_positions`` of an OUTCAR (lattice and position lines of many steps in one parser
    call) gives what ``read`` gives step by step, across piece boundaries, with a stride, for a
    changing cell and for a CRLF file."""
    from ewald.io.vasp_output import OutcarReader

    if name == "md":
        path = vasp_dir / "md" / "OUTCAR"
    else:
        path = _outcar_walk(tmp_path / "OUTCAR", npt=name == "walk-npt")
        if name == "walk-crlf":
            path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    monkeypatch.setattr(OutcarReader, "BLOCK_BYTES", 900)   # several pieces
    reader = OutcarReader(path)
    for indices in (range(len(reader)), range(1, len(reader), 3)):
        got = reader.read_positions(list(indices))
        frames = [reader.read(i) for i in indices]
        np.testing.assert_allclose(got["Position"], [f.positions for f in frames], atol=1e-12)
        np.testing.assert_allclose(got["cells"], [f.cell.matrix for f in frames], atol=1e-12)
        assert got["Timestep"].tolist() == [f.attributes["Timestep"] for f in frames]
    assert reader.read_positions([2, 1]) is None and reader.read_positions([0, 999]) is None


def test_outcar_read_positions_leaves_run_together_numbers_to_read(tmp_path):
    from ewald.io.vasp_output import OutcarReader

    path = _outcar_walk(tmp_path / "OUTCAR", steps=4)
    text = path.read_text(encoding="utf-8").replace("     -0.", "-0.", 1)   # a force column runs into the one before
    path.write_text(text, encoding="utf-8", newline="\n")
    reader = OutcarReader(path)
    assert reader.read_positions(range(4)) is None or np.allclose(
        reader.read_positions(range(4))["Position"], [reader.read(i).positions for i in range(4)])


@pytest.mark.parametrize("ending", ["\n", "\r\n"])
def test_xdatcar_with_blank_lines_between_configurations(tmp_path, ending):
    """VASP 4 style XDATCAR (pymatgen's XDATCAR_4): one header, then each configuration after a
    blank line instead of 'Direct configuration='; Direct coordinates, frame numbers as steps;
    a half-written last configuration is left out."""
    from ewald.io.xdatcar import XdatcarReader

    frac = np.array([[0.25, 0.25, 0.25], [0.75, 0.75, 0.75], [0.0, 0.0, 0.0]])
    lattice = np.array([[-2.305, -2.305, 0], [-2.305, 0, -2.305], [0, -2.305, -2.305]])
    lines = ["unknown system", "           1"] + ["  " + "  ".join(f"{v:10.6f}" for v in r) for r in lattice]
    lines += ["   Li   O", "   2   1"]
    for k in range(4):
        lines.append("")
        lines += ["  " + "  ".join(f"{v + 0.01 * k:.8f}" for v in r) for r in frac]
    path = tmp_path / "XDATCAR"
    path.write_bytes((ending.join(lines) + ending).encode())
    reader = XdatcarReader(path)
    assert len(reader) == 4 and reader.incomplete is None
    d = reader.read(2)
    assert list(d.types) == ["Li", "Li", "O"] and d.attributes["Timestep"] == 2
    np.testing.assert_allclose(d.positions, (frac + 0.02) @ lattice, atol=1e-9)
    got = reader.read_positions(range(4))
    np.testing.assert_allclose(got["Position"], [reader.read(i).positions for i in range(4)], atol=1e-12)
    path.write_bytes((ending.join(lines[:-1]) + ending).encode())   # the last configuration cut short
    with pytest.warns(Warning):
        assert len(XdatcarReader(path)) == 3
