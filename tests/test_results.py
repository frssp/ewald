"""VASP/LAMMPS results (OUTCAR, vasprun.xml, OSZICAR, log.lammps) and their alignment with frames.

tests/data/lammps/thermo was written by LAMMPS 2025 (generate.in there); tests/data/vasp/md
is hand-written in VASP 6.4 format (MD, ISPIN=2). The native VASP readers are checked
against ASE's parsers on the same files.
"""
import gzip
import shutil

import numpy as np
import pytest

from ewald import import_file
from ewald.io import OutcarReader, VasprunReader, open_reader, read_lammps_log, read_oszicar
from ewald.io.base import grep_lines


@pytest.fixture
def md_dir(vasp_dir):
    return vasp_dir / "md"


@pytest.fixture
def thermo_dir(lammps_dir):
    return lammps_dir / "thermo"


@pytest.mark.parametrize("name", ["OUTCAR", "vasprun.xml", "md/OUTCAR"])
def test_native_vasp_readers_match_ase(vasp_dir, name):
    ase_io = pytest.importorskip("ase.io")
    path = vasp_dir / name
    pipe = import_file(path)
    assert isinstance(pipe.source.readers[0], (OutcarReader, VasprunReader))
    images = ase_io.read(path, index=":")
    assert pipe.num_frames == len(images)
    for i, atoms in enumerate(images):
        d = pipe.compute(i)
        assert list(d.types) == atoms.get_chemical_symbols()
        np.testing.assert_allclose(d.positions, atoms.positions, atol=1e-8)
        np.testing.assert_allclose(d.cell.matrix, atoms.cell[:], atol=1e-8)
        np.testing.assert_allclose(d["Force"], atoms.get_forces(), atol=1e-8)
        np.testing.assert_allclose(d.attributes["Stress"], atoms.get_stress(), atol=1e-10)
        assert d.attributes["Energy"] == pytest.approx(atoms.get_potential_energy())
        assert d.attributes["Free Energy"] == pytest.approx(atoms.get_potential_energy(force_consistent=True))
        assert d.attributes["Timestep"] == i + 1
        if "magmoms" in atoms.calc.results:
            np.testing.assert_allclose(d["Magnetic Moment"], atoms.get_magnetic_moments())


def test_outcar_md_spin_attributes_and_table(md_dir):
    pipe = import_file(md_dir / "OUTCAR")
    d = pipe.compute(1)
    np.testing.assert_allclose(d["Magnetic Moment"], [2.231, 2.198])
    a = d.attributes
    assert (a["Temperature"], a["Kinetic Energy"], a["Total Energy"]) == (233.29, 0.06031, -16.21969)
    assert a["Magnetization"] == 4.429  # converged SCF step, not an earlier one
    assert a["Pressure"] == 11.25  # external pressure (Pulay stress removed)
    table = d.tables["Steps"]
    np.testing.assert_array_equal(table["Step"], [1, 2])
    np.testing.assert_allclose(table["Temperature"], [300.0, 233.29])


def test_xdatcar_picks_up_oszicar(md_dir):
    pipe = import_file(md_dir / "XDATCAR")
    assert pipe.source.thermo.sources[0].endswith("OSZICAR")
    d = pipe.compute(0)
    assert d.attributes["Temperature"] == 300.0
    assert d.attributes["Energy"] == pytest.approx(-16.295)
    assert d.attributes["Free Energy"] == pytest.approx(-16.30)
    assert d.attributes["Magnetization"] == pytest.approx(4.42)
    # the OSZICAR and the OUTCAR of the same run agree
    outcar = import_file(md_dir / "OUTCAR").compute(0).attributes
    for k in ("Energy", "Free Energy", "Total Energy", "Kinetic Energy", "Magnetization"):
        assert d.attributes[k] == pytest.approx(outcar[k]), k
    assert "Steps" in d.tables
    assert import_file(md_dir / "XDATCAR", thermo=None).source.thermo is None


def test_oszicar_relaxation_lines(tmp_path):
    (tmp_path / "OSZICAR").write_text(
        "       N       E                     dE             d eps       ncg     rms          rms(c)\n"
        "DAV:   1    -0.204500000000E+02   -0.20450E+02   -0.12345E+03    48   0.123E+02\n"
        "   1 F= -.20500000E+02 E0= -.20450000E+02  d E =-.205000E+02  mag=     2.0000\n"
        "   2 F= -.20600000E+02 E0= -.20550000E+02  d E =-.100000E+00  mag=     0.1000     0.2000     0.2000\n")
    t = read_oszicar(tmp_path / "OSZICAR")
    np.testing.assert_array_equal(t["Step"], [1, 2])
    np.testing.assert_allclose(t["Energy"], [-20.45, -20.55])
    np.testing.assert_allclose(t["Magnetization"], [2.0, 0.3])  # non-collinear: |m|
    assert set(t) == {"Step", "Free Energy", "Energy", "Magnetization"}


def test_lammps_log_two_runs(thermo_dir):
    t = read_lammps_log(thermo_dir / "log.lammps")
    np.testing.assert_array_equal(t["Step"], np.arange(0, 45, 5))
    assert list(t) == ["Step", "Temp", "PotEng", "KinEng", "TotEng", "Press", "Volume", "c_thermo_press[1]"]
    assert np.isnan(t["Volume"][0]) and np.isnan(t["KinEng"][-1])
    i20 = 4  # last step of run 1 = first of run 2: both rows' columns
    assert t["KinEng"][i20] == pytest.approx(1.0955282) and t["Volume"][i20] == pytest.approx(377.93307)


def test_lammps_log_with_yaml_thermo(tmp_path):
    """``thermo_modify line yaml`` (LAMMPS 2022+): one YAML document per run, read like one-line
    output and joined by Step; a CRLF copy and a cut last row (running job) are read too."""
    log = tmp_path / "log.lammps"
    log.write_text(
        "LAMMPS (2 Aug 2023)\nthermo_style custom step temp pe press\nthermo_modify line yaml\n"
        "Per MPI rank memory allocation (min/avg/max) = 2.6 | 2.6 | 2.6 Mbytes\n"
        "---\nkeywords: ['Step', 'Temp', 'PotEng', 'Press', ]\ndata:\n"
        "  - [0, 3, -6.7733681, -3.7033504, ]\n  - [50, 1.6842865, -4.8082494, 3.4675468, ]\n"
        "  - [100, 1.6619175, -4.7795665, 3.5091735, ]\n...\n"
        "Loop time of 0.1 on 1 procs for 100 steps with 4000 atoms\n\n"
        "---\nkeywords: ['Step', 'Temp', 'Volume', ]\ndata:\n  - [100, 1.66, 4000.5, ]\n"
        "  - [150, 1.65, 4001.25, ]\n  - [200, 1.6", encoding="utf-8", newline="\n")
    for path in (log, tmp_path / "crlf.log"):
        if path.name == "crlf.log":
            path.write_bytes(log.read_bytes().replace(b"\n", b"\r\n"))
        t = read_lammps_log(path)
        np.testing.assert_array_equal(t["Step"], [0, 50, 100, 150])
        assert list(t) == ["Step", "Temp", "PotEng", "Press", "Volume"]
        assert t["Temp"][2] == pytest.approx(1.66) and t["PotEng"][2] == pytest.approx(-4.7795665)
        assert np.isnan(t["Volume"][0]) and t["Volume"][3] == pytest.approx(4001.25) and np.isnan(t["Press"][3])


def test_dump_aligned_with_log(thermo_dir):
    pipe = import_file(thermo_dir / "dump.lammpstrj")
    assert pipe.num_frames == 5
    steps = [pipe.compute(i).attributes["Timestep"] for i in range(5)]
    assert steps == [0, 10, 20, 30, 40]
    d = pipe.compute(1)
    assert d.attributes["Temp"] == pytest.approx(144.84182)
    assert "Volume" not in d.attributes  # run 1 does not print it
    assert pipe.compute(4).attributes["Volume"] == pytest.approx(377.93307)
    assert len(d.tables["Steps"]["Step"]) == 9


def test_log_with_warnings_truncated_line_and_unmatched_frames(thermo_dir, tmp_path):
    text = (thermo_dir / "log.lammps").read_text().splitlines(keepends=True)
    i = next(k for k, line in enumerate(text) if line.split()[:1] == ["5"])
    text.insert(i, "WARNING: Pair style restartinfo set but has no restart support (src/pair.cpp:1234)\n")
    text = text[: next(k for k, line in enumerate(text) if line.split()[:1] == ["35"])] + ["        35   301.85"]
    log = tmp_path / "md.log"
    log.write_text("".join(text))
    t = read_lammps_log(log)
    np.testing.assert_array_equal(t["Step"], [0, 5, 10, 15, 20, 25, 30])
    shutil.copy(thermo_dir / "dump.lammpstrj", tmp_path / "dump.lammpstrj")
    pipe = import_file(tmp_path / "dump.lammpstrj", thermo=log)
    assert pipe.compute(3).attributes["Temp"] == pytest.approx(290.71894)
    assert "Temp" not in pipe.compute(4).attributes  # step 40 is not in the log
    with pytest.raises(ValueError):
        import_file(tmp_path / "dump.lammpstrj", thermo=thermo_dir / "generate.in")


def test_truncated_outcar_and_vasprun(md_dir, vasp_dir, tmp_path):
    text = (md_dir / "OUTCAR").read_text()
    cut = text.rindex("POSITION")
    (tmp_path / "OUTCAR").write_text(text[: cut + 300])  # job killed while writing step 2
    with pytest.warns(UserWarning, match="incomplete"):
        pipe = import_file(tmp_path / "OUTCAR")
    assert pipe.num_frames == 1
    xml = (vasp_dir / "vasprun.xml").read_text()
    cut = xml.index("<varray name=\"positions\"", xml.rindex("<calculation>"))
    (tmp_path / "vasprun.xml").write_text(xml[: cut + 80])  # running job
    with pytest.warns(UserWarning, match="incomplete"):
        pipe = import_file(tmp_path / "vasprun.xml")
    assert pipe.num_frames == 1


def test_noncollinear_magnetic_moments(md_dir, tmp_path):
    text = (md_dir / "OUTCAR").read_text()
    blocks = text.split(" magnetization (x)\n")
    new = blocks[0]
    for b in blocks[1:]:  # repeat each (x) block as (y) and (z)
        body = b[: b.index("\n\n") + 2]
        new += "".join(f" magnetization ({a})\n" + body for a in "xyz") + b[len(body):]
    (tmp_path / "OUTCAR").write_text(new)
    m = import_file(tmp_path / "OUTCAR").compute(0)["Magnetic Moment"]
    assert m.shape == (2, 3)
    np.testing.assert_allclose(m[:, 2], [2.216, 2.204])


def test_detected_by_content_and_gzip(md_dir, vasp_dir, tmp_path):
    shutil.copy(md_dir / "OUTCAR", tmp_path / "run1.out")
    shutil.copy(vasp_dir / "vasprun.xml", tmp_path / "run1.xml")
    assert isinstance(open_reader(tmp_path / "run1.out"), OutcarReader)
    assert isinstance(open_reader(tmp_path / "run1.xml"), VasprunReader)
    gz = tmp_path / "OUTCAR.gz"
    gz.write_bytes(gzip.compress((md_dir / "OUTCAR").read_bytes()))
    np.testing.assert_allclose(import_file(gz).compute(1)["Force"], import_file(md_dir / "OUTCAR").compute(1)["Force"])
    assert import_file(md_dir / "OUTCAR", format="vasp-out").num_frames == 2  # ASE's reader by its own name


def test_grep_lines_across_chunks(md_dir):
    path = md_dir / "OUTCAR"
    raw = path.read_bytes()
    whole = grep_lines(path, "TOTAL-FORCE|^  in kB")
    assert grep_lines(path, "TOTAL-FORCE|^  in kB", chunk_size=97) == whole
    assert [raw[off:off + len(text)] for off, text in whole] == [text for _, text in whole]
    assert len(whole) == 4


@pytest.mark.parametrize("crlf", [False, True])
@pytest.mark.parametrize("name", ["OUTCAR", "vasprun.xml", "OSZICAR"])
def test_grep_lines_compiled_literal_search_finds_the_same_lines(md_dir, vasp_dir, tmp_path, monkeypatch, name, crlf):
    """Big pieces of a file are searched for the literals in a compiled loop: the same lines,
    offsets and texts as the Python search, CRLF files, a last line without newline and a literal
    at the very end included."""
    pytest.importorskip("numba")
    from ewald.io import base, vasp_output

    src = (vasp_dir if name == "vasprun.xml" else md_dir) / name
    last = b" </modeling>" if name == "vasprun.xml" else b" free  energy   TOTEN  =  -1.0 eV"
    raw = src.read_bytes().rstrip(b"\n") + b"\n"
    raw = raw * 3 + last   # no newline at the end
    if crlf:
        raw = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    path = tmp_path / name
    path.write_bytes(raw)
    keys, lits = ((vasp_output._VASPRUN_KEYS, vasp_output._VASPRUN_LITERALS) if name == "vasprun.xml" else
                  (vasp_output._OUTCAR_KEYS, vasp_output._OUTCAR_LITERALS) if name == "OUTCAR" else
                  (r"^ *[0-9]+ +(T|F)=|TOTEN", (b"T=", b"F=", b"TOTEN")))
    monkeypatch.setattr(base, "LITERAL_KERNEL_BYTES", 1 << 60)
    python = grep_lines(path, keys, lits)
    monkeypatch.setattr(base, "LITERAL_KERNEL_BYTES", 0)
    for chunk in (1 << 24, 97, 4096):
        assert grep_lines(path, keys, lits, chunk_size=chunk) == python
    middle = python[len(python) // 2][0]   # a line start, as a growing file's search resumes
    assert grep_lines(path, keys, lits, start=middle) == [h for h in python if h[0] >= middle]
    assert python[-1][1] == last


def test_literal_lines_grows_its_output():
    pytest.importorskip("numba")
    from ewald.io._textparse import literal_lines

    seg = b"x hit\n" * 5000 + b"none\nhit"
    starts, ends = literal_lines(seg, (b"hit", b"zz"))
    assert len(starts) == 5001 and starts[-1] == len(seg) - 3 and ends[-1] == len(seg)
    assert [seg[a:b] for a, b in zip(starts[:2], ends[:2])] == [b"x hit", b"x hit"]


def test_remote_results_read_in_place(server, md_dir, thermo_dir, tmp_path):
    data = tmp_path / "remote_fs" / "data"
    for src in (md_dir / "OUTCAR", md_dir / "OSZICAR", thermo_dir / "dump.lammpstrj", thermo_dir / "log.lammps"):
        shutil.copy(src, data / src.name)
    shutil.copy(md_dir / "XDATCAR", data / "XDATCAR")  # replaces the fixture's Si XDATCAR
    pipe = import_file("hpc:/data/OUTCAR")
    np.testing.assert_allclose(pipe.compute(1)["Magnetic Moment"], [2.231, 2.198])
    assert pipe.compute(1).attributes["Temperature"] == 233.29
    xd = import_file("hpc:/data/XDATCAR")
    assert xd.compute(1).attributes["Temperature"] == 233.0  # OSZICAR found next to it on the host
    dump = import_file("hpc:/data/dump.lammpstrj")
    assert dump.compute(2).attributes["Volume"] == pytest.approx(377.93307)
    assert not (tmp_path / "cache").exists()  # nothing downloaded


def test_session_keeps_explicit_thermo(thermo_dir, md_dir, tmp_path):
    from ewald.session import load_session, save_session

    log = tmp_path / "md.log"
    shutil.copy(thermo_dir / "log.lammps", log)
    save_session(tmp_path / "a.ewald", import_file(thermo_dir / "dump.lammpstrj", thermo=log))
    src = load_session(tmp_path / "a.ewald").pipeline.source
    assert src.thermo.sources == [str(log)]
    save_session(tmp_path / "b.ewald", import_file(md_dir / "XDATCAR", thermo=None))
    assert load_session(tmp_path / "b.ewald").pipeline.source.thermo is None


def test_load_table_reads_files_without_a_structure(thermo_dir, tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    from ewald import load, load_table, show

    monkeypatch.setattr(plt, "show", lambda *a, **k: None)     # an X display would open a window

    t = load_table(thermo_dir / "log.lammps")
    assert t.name == "log.lammps" and t.columns[:3] == ["Time", "Step", "Temp"] and len(t.x) == 9
    hills = tmp_path / "HILLS"
    hills.write_bytes(b"#! FIELDS time phi psi height\r\n#! SET multivariate false\r\n"
                      b"1.0 -1.4 2.8 1.2\r\n2.0 -2.5 2.79 1.2\r\n3.0 -2.4 2.7 1.1\r\n")   # CRLF, as from Windows
    t = load_table(hills)
    assert t.columns == ["time", "phi", "psi", "height"] and t["psi"][1] == pytest.approx(2.79)
    runs = tmp_path / "runs.csv"
    runs.write_text("T,D,D\n500,1e-6,2e-6\n600,3e-6,4e-6\n", encoding="utf-8", newline="\n")
    t = load_table(runs)
    assert t.columns == ["T", "D", "D 3"] and list(t["T"]) == [500, 600]
    bare = tmp_path / "out.dat"
    bare.write_text("# energies\n0 1.5\n1 1.25\nnot a row\n", encoding="utf-8", newline="\n")
    assert load_table(bare).columns == ["column 1", "column 2"]
    assert show(load_table(hills), y="phi").figure is not None
    with pytest.raises(ValueError, match=r"load_table\("):
        load(hills)
    (tmp_path / "words.txt").write_text("no numbers here\n", encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="no rows of numbers"):
        load_table(tmp_path / "words.txt")
