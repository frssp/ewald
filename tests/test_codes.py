"""Simulation codes (ewald.codes): VASP and LAMMPS as built-in entries, plugin codes the same way."""
import importlib.metadata
import json
import ntpath
from pathlib import Path

import pytest

from ewald import codes, plugins, settings
from ewald.codes import SimulationCode
from ewald.runinfo import check_run, run_info
from ewald.settings import Option

EXAMPLE = Path(__file__).parents[1] / "examples" / "plugins" / "qe_code.py"

_INSTALLED = {(ep.name, ep.value) for ep in importlib.metadata.entry_points(group="ewald.codes")}


@pytest.fixture(autouse=True)
def fresh_registry(monkeypatch):
    real = plugins._entry_point_scan

    def scan():
        eps = real()
        return lambda group: [ep for ep in eps(group) if (group != "ewald.codes" or (ep.name, ep.value) not in _INSTALLED)]

    monkeypatch.setattr(plugins, "_entry_point_scan", scan)
    monkeypatch.setattr(plugins, "_registry", plugins._Registry())


@pytest.fixture
def qe_plugin(tmp_path, monkeypatch):
    folder = tmp_path / "config" / "plugins"
    folder.mkdir(parents=True)
    (folder / EXAMPLE.name).write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setenv("EWALD_CONFIG_DIR", str(tmp_path / "config"))
    plugins.load_plugins(force=True)
    return folder


def test_vasp_and_lammps_are_builtin_entries():
    found = codes.codes()
    assert list(found)[:2] == ["vasp", "lammps"]
    assert all(c.origin == "built-in" for c in found.values())
    assert codes.get("VASP") is found["vasp"]
    assert plugins.installed()["lammps"].contributions["codes"] == ["lammps"]
    assert {c["name"] for c in plugins.status()["codes"]} >= {"vasp", "lammps"}
    with pytest.raises(KeyError, match="known: vasp, lammps"):
        codes.get("nwchem")


@pytest.mark.parametrize("path, name", [
    ("run/XDATCAR", "vasp"), ("run/vasprun.xml", "vasp"), ("POSCAR_relaxed", "vasp"), ("outcar", "vasp"),
    ("md/dump.lammpstrj", "lammps"), ("md/DUMP.LAMMPSTRJ", "lammps"), ("log.lammps", "lammps"),
    (r"C:\runs\md\XDATCAR", "vasp"), ("cluster:/scratch/me/md/traj.dump", "lammps"), ("cu.xyz", None)])
def test_code_of_by_file_name_on_every_platform(path, name):
    code = codes.code_of(path)
    assert (code.name if code else None) == name


def test_code_of_reads_a_windows_path_on_any_os():
    assert codes.code_of(ntpath.join("D:\\", "data", "run1", "OSZICAR")).name == "vasp"


def test_lammps_dump_with_any_name_is_found_by_content(tmp_path):
    dump = tmp_path / "trajectory.txt"
    dump.write_text("ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 1\n0 1\n0 1\n"
                    "ITEM: ATOMS id type x y z\n1 1 0 0 0\n", encoding="utf-8", newline="\r\n")
    assert codes.code_of(dump).name == "lammps"


def test_lammps_settings_live_on_the_codes_page_and_old_keys_move(tmp_path):
    assert settings.option("codes.lammps.type_prompt").page == "Codes"
    assert "general.lammps_type_prompt" not in settings.OPTION and settings.option("codes.lammps.type_map") is None
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"general.lammps_type_map": "1=Cu,2=Zr", "general.lammps_type_prompt": "never"}),
                    encoding="utf-8")
    s = settings.load(path)          # the old default map is dropped: it fits almost no run
    assert s["codes.lammps.type_prompt"] == "never"
    s.save()
    assert json.loads(path.read_text(encoding="utf-8")) == {"codes.lammps.type_prompt": "never"}
    with pytest.raises(ValueError):
        s["codes.lammps.type_prompt"] = "sometimes"


def test_lammps_open_options_ask_for_a_type_map(tmp_path):
    dump = tmp_path / "dump.lammpstrj"
    dump.write_text("ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n0\n", encoding="utf-8")
    s = settings.Settings({}, tmp_path / "s.json")
    hook = codes.get("lammps").hook("open_options")
    asked = []
    assert hook(dump, s, lambda *a: asked.append(a) or "1=Cu, 2=Zr") == {"type_map": {"1": "Cu", "2": "Zr"}}
    assert asked[0][2] == ""                            # the prompt starts empty
    assert hook(dump, s, lambda *a: None) == {}         # cancelled
    assert hook(dump, s, lambda *a: "  ") == {}         # left empty: numeric types
    s["codes.lammps.type_prompt"] = "never"
    assert hook(dump, s, lambda *a: pytest.fail("asked")) == {}
    assert hook(tmp_path / "POSCAR", settings.Settings({}, tmp_path / "t.json"), lambda *a: pytest.fail("asked")) == {}
    with pytest.raises(ValueError, match="type=element"):
        codes.parse_type_map("1Cu")


def test_disabling_the_builtin_group_turns_the_code_off():
    plugins.set_enabled("lammps", False)
    try:
        assert "lammps" not in codes.codes() and "vasp" in codes.codes()
        assert codes.code_of("dump.lammpstrj") is None
    finally:
        plugins.set_enabled("lammps", True)
    assert "lammps" in codes.codes()


def test_a_plugin_cannot_take_a_builtin_name_or_misname_options():
    with pytest.raises(ValueError, match="built-in"):
        plugins.register_simulation_code(SimulationCode("vasp"))
    with pytest.raises(ValueError, match="codes.cp2k."):
        SimulationCode("cp2k", options=[Option("codes.other.x", "", "X")])
    with pytest.raises(ValueError, match="one word"):
        SimulationCode("my code")
    with pytest.raises(TypeError):
        plugins.register_simulation_code(lambda: 3)


def test_plugin_code_options_survive_before_and_after_loading(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"codes.cp2k.project": "water", "codes.gone.x": 1}), encoding="utf-8")
    s = settings.load(path)       # cp2k not registered yet: kept, not dropped
    assert s.changed() == {"codes.cp2k.project": "water", "codes.gone.x": 1}
    s.save()
    assert json.loads(path.read_text(encoding="utf-8"))["codes.cp2k.project"] == "water"

    @plugins.simulation_code
    def cp2k():
        return SimulationCode("cp2k", "CP2K", files=("*.ener",),
                              options=[Option("codes.cp2k.project", "", "Project name")])

    assert s["codes.cp2k.project"] == "water"
    assert settings.option("codes.cp2k.project").page == "Codes"
    assert "codes.cp2k.project" in [o.key for o in settings.all_options()]
    assert codes.code_of("run-1.ener").name == "cp2k"
    with pytest.raises(KeyError):
        s["codes.gone.x"]


def test_runinfo_and_checks_dispatch_through_the_registry(tmp_path):
    md = tmp_path / "md"
    md.mkdir()
    (md / "INCAR").write_text("IBRION = 0\nNSW = 100\nPOTIM = 2\nTEBEG = 600\nSMASS = 0\n", encoding="utf-8")
    info = run_info(str(md / "XDATCAR"))
    assert info.code == "vasp" and info.kind == "md" and info.timestep == 2.0
    folder = tmp_path / "lmp"
    folder.mkdir()
    (folder / "log.lammps").write_text("units metal\ntimestep 0.002\nfix 1 all nvt temp 300 300 0.1\nrun 1000\n"
                                       "ERROR: Lost atoms\n", encoding="utf-8")
    info = run_info(str(folder / "whatever.out"))      # known by the log.lammps marker next to it
    assert info.code == "lammps" and info.ensemble == "NVT" and info.timestep == pytest.approx(2.0)


def test_check_run_uses_a_plugin_codes_check(tmp_path, cu_fcc):
    from ewald import load
    from ewald.io import export_file
    from ewald.runinfo import Finding

    def check(chk, info, path):
        chk.findings.append(Finding("warning", "Toy code says no", path))

    plugins.register_simulation_code(SimulationCode("toy", files=("*.toy.xyz",), check=check))
    path = tmp_path / "run.toy.xyz"
    export_file(cu_fcc, str(path), format="extxyz")
    result = check_run(load(str(path), format="extxyz"))
    assert result.info.code == "toy"
    assert any(f.title == "Toy code says no" for f in result.findings)


def test_thermo_siblings_come_from_the_codes(tmp_path):
    from ewald.io.thermo import sibling_files

    (tmp_path / "OSZICAR").write_text("", encoding="utf-8")
    (tmp_path / "log.lammps").write_text("", encoding="utf-8")
    assert sibling_files(tmp_path / "XDATCAR", "xdatcar") == [str(tmp_path / "OSZICAR")]
    assert sibling_files(tmp_path / "dump.lammpstrj", "lammps-dump") == [str(tmp_path / "log.lammps")]
    plugins.register_simulation_code(SimulationCode("toy", thermo={"extxyz": "toy.log"}))
    (tmp_path / "toy.log").write_text("", encoding="utf-8")
    assert sibling_files(tmp_path / "traj.xyz", "extxyz") == [str(tmp_path / "toy.log")]


def test_example_qe_plugin(qe_plugin, tmp_path):
    from ewald.workflow_folder import describe_folder

    qe = codes.get("qe")
    assert qe.title == "Quantum ESPRESSO" and qe.origin.endswith("qe_code.py")
    assert plugins.installed()["qe_code"].contributions == {"codes": ["qe"]}
    run = tmp_path / "study" / "01_md"
    run.mkdir(parents=True)
    (run / "pw.in").write_text("&CONTROL\n  calculation = 'md'\n  dt = 40, nstep = 500\n/\n"
                               "&IONS\n  ion_temperature = 'rescaling', tempw = 800.d0\n/\n", encoding="utf-8")
    (run / "pw.out").write_text("Program PWSCF\n", encoding="utf-8")
    info = run_info(str(run / "pw.out"))
    assert (info.code, info.kind, info.ensemble, info.steps) == ("qe", "md", "NVT", 500)
    assert info.timestep == pytest.approx(40 * 4.8378e-2) and info.temperature == (800.0, 800.0)
    wf = describe_folder(tmp_path / "study")
    assert [s.scalars.get("code") for s in wf.steps] == ["qe"]


# ------------------------------------------------------------------ phonopy, NEB, switches, thermo (2026-12)
def test_phonopy_is_a_builtin_code_tried_before_vasp(tmp_path):
    from ewald.workflow_folder import describe_folder

    ph = codes.get("phonopy")
    assert ph.origin == "built-in" and ph.plugin == "phonons" and ph.priority < codes.get("vasp").priority
    assert codes.code_of("band.yaml").name == "phonopy" and codes.code_of("FORCE_SETS").name == "phonopy"
    folder = tmp_path / "study" / "phonon"
    folder.mkdir(parents=True)
    for name in ("phonopy_disp.yaml", "INCAR", "POSCAR", "OSZICAR"):   # a VASP run sits in it too
        (folder / name).write_text("x\n", encoding="utf-8")
    (folder / "disp-001").mkdir()
    step = describe_folder(tmp_path / "study").steps[0]
    assert step.scalars["code"] == "phonopy" and step.scalars["displacements"] == 1
    plugins.set_enabled("phonons", False)
    try:
        assert "phonopy" not in codes.codes()
        assert describe_folder(tmp_path / "study").steps[0].scalars["code"] == "vasp"
    finally:
        plugins.set_enabled("phonons", True)


def _vasp_neb(folder):
    (folder / "INCAR").write_text("IMAGES = 1\n", encoding="utf-8")
    for i in range(3):
        image = folder / f"{i:02d}"
        image.mkdir(parents=True)
        (image / "POSCAR").write_text("x\n", encoding="utf-8")


def test_neb_folders_come_from_the_vasp_code(tmp_path):
    from ewald.workflow_folder import describe_folder

    (tmp_path / "study" / "neb").mkdir(parents=True)
    _vasp_neb(tmp_path / "study" / "neb")
    step = describe_folder(tmp_path / "study").steps[0]
    assert (step.scalars["code"], step.scalars["kind"], step.scalars["images"]) == ("vasp", "neb", 3)
    codes.set_enabled("vasp", False)
    try:
        with pytest.raises(LookupError, match="phonopy, LAMMPS"):
            describe_folder(tmp_path / "study")
    finally:
        codes.set_enabled("vasp", True)


def test_switching_a_code_off_keeps_its_readers(tmp_path):
    codes.set_enabled("VASP", False)
    try:
        assert codes.switched_off() == {"vasp"}
        assert "vasp" not in codes.codes() and "vasp" in codes.codes(include_off=True)
        assert codes.code_of("XDATCAR") is None and "xdatcar" in plugins.readers()
        assert codes.codes(include_off=True)["vasp"].as_dict()["enabled"] is False
        state = json.loads((tmp_path / "config" / "plugins.json").read_text(encoding="utf-8"))
        assert state["codes_off"] == ["vasp"] and "vasp" not in state.get("disabled", [])
        md = tmp_path / "md"
        md.mkdir()
        (md / "INCAR").write_text("IBRION = 0\nPOTIM = 2\n", encoding="utf-8")
        assert run_info(str(md / "XDATCAR")).code is None
        assert settings.option("codes.lammps.type_prompt") is not None
    finally:
        codes.set_enabled("vasp", True)
    assert codes.code_of("XDATCAR").name == "vasp" and codes.switched_off() == set()


LOG = ("LAMMPS (2 Aug 2023)\nunits metal\nthermo_style custom step temp pe\nrun 2\n"
       "   Step          Temp          PotEng\n         0   300   -10.0\n         1   310   -10.5\n"
       "Loop time of 0.1 on 1 procs for 2 steps\n")


def test_read_thermo_asks_the_codes_and_never_guesses(tmp_path):
    from ewald.io.thermo import read_thermo

    log = tmp_path / "equil.log"          # not named log.lammps: known by its first line
    log.write_bytes(LOG.replace("\n", "\r\n").encode())
    table = read_thermo(log)
    assert list(table["Temp"]) == [300.0, 310.0]
    other = tmp_path / "notes.log"
    other.write_text("Step Temp\n0 300\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no simulation code reads"):
        read_thermo(other)
    with pytest.raises(FileNotFoundError):
        read_thermo(tmp_path / "missing.log")
    codes.set_enabled("lammps", False)
    try:
        with pytest.raises(ValueError, match="no simulation code reads"):
            read_thermo(log)
    finally:
        codes.set_enabled("lammps", True)


def test_thermo_sibling_patterns_ignore_case(tmp_path):
    from ewald.io.thermo import read_thermo, sibling_files

    def read(path):
        return {"Step": [0, 1]}

    plugins.register_simulation_code(SimulationCode("toy", thermo={"extxyz": ("*-1.ener",)}, read_thermo=read))
    (tmp_path / "WATER-1.ENER").write_text("", encoding="utf-8")
    (tmp_path / "water-2.ener").write_text("", encoding="utf-8")
    (tmp_path / "ice-1.ener").write_text("", encoding="utf-8")      # another project in the same folder
    assert sibling_files(tmp_path / "ice-pos-1.xyz", "extxyz") == [str(tmp_path / "ice-1.ener")]
    assert sibling_files(tmp_path / "water-pos-1.xyz", "extxyz") == [str(tmp_path / "WATER-1.ENER")]
    assert read_thermo(tmp_path / "WATER-1.ENER") == {"Step": [0, 1]}


def test_thermo_sibling_patterns_on_an_ssh_host(server, ssh_env):
    from ewald.io.thermo import sibling_files

    plugins.register_simulation_code(SimulationCode("toy", thermo={"extxyz": ("*-1.ener",)}))
    root = Path(server.root) / "data" / "cp2k"
    root.mkdir()
    (root / "h2o-1.ener").write_text("", encoding="utf-8")
    (root / "h2o-pos-1.xyz").write_text("", encoding="utf-8")
    found = sibling_files("hpc:/data/cp2k/h2o-pos-1.xyz", "extxyz")
    assert [f.rsplit("/", 1)[-1] for f in found] == ["h2o-1.ener"]


def test_list_codes_tool():
    from ewald.llm.tools import Toolset

    ts = Toolset()
    out = ts.call("list_codes", {})
    assert not out.is_error
    names = [c["name"] for c in out.content["codes"]]
    assert names[:3] == ["vasp", "lammps", "phonopy"]
    one = ts.call("list_codes", {"name": "LAMMPS"}).content["codes"]
    assert one[0]["name"] == "lammps" and "read_thermo" in one[0]["hooks"] and one[0]["enabled"]
    missing = ts.call("list_codes", {"name": "cp2k"})
    assert missing.is_error and "ewald-cp2k" in missing.content


def test_cp2k_xyz_comment_gives_the_md_step(tmp_path):
    from ewald import load

    path = tmp_path / "h2-pos-1.xyz"
    frame = "2\n i =       {i}, time =        {t:.3f}, E =       -1.1\nH 0 0 0\nH 0 0 0.74\n"
    path.write_text(frame.format(i=5, t=2.5) + frame.format(i=10, t=5.0), encoding="utf-8")
    pipe = load(str(path))
    assert [pipe.compute(k).attributes["Timestep"] for k in range(2)] == [5, 10]
