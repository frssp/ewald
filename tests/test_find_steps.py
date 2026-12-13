"""Ask AI uses the steps ewald has (public PR #211, D132): the numbers models computed by hand after
finding the right step are step outputs now (g(r)'s first shell, bond angle mean and spread),
search_api names plugins that are not installed (from the last catalog read, without network),
and report_missing_step keeps a local list of computations ewald has no step for."""
import json

import numpy as np
import pytest

from ewald import load, plugin_catalog as pc, rdf
from ewald.kernels import first_shell
from ewald.modifiers import BondAngleDistribution, CoordinationAnalysis, CreateBonds


def _crystal(tmp_path, name, *args, repeat=3, rattle=0.05):
    from ase.build import bulk

    atoms = bulk(*args).repeat(repeat)
    atoms.rattle(rattle, seed=1)
    path = tmp_path / f"{name}.vasp"
    atoms.write(str(path), format="vasp")
    return load(str(path))


# ------------------------------------------------------------------ g(r)'s first shell
@pytest.mark.parametrize("args, peak, shell", [
    (("Si", "diamond", 5.43), 2.35, 4), (("Cu", "fcc", 3.61), 2.55, 12), (("NaCl", "rocksalt", 5.64), 2.82, 6)])
def test_first_shell_of_crystals(tmp_path, args, peak, shell):
    a = rdf(_crystal(tmp_path, args[0], *args), cutoff=6.0).attributes
    assert a["CoordinationAnalysis.first_peak"] == pytest.approx(peak, abs=0.06)
    assert a["CoordinationAnalysis.first_peak_height"] > 3
    assert a["CoordinationAnalysis.first_peak"] < a["CoordinationAnalysis.first_minimum"] < 1.5 * peak
    assert a["CoordinationAnalysis.first_shell"] == shell      # counted from distances: exact
    assert "first minimum" in a["CoordinationAnalysis.choices"]


def test_first_shell_per_type_pair_counts_b_around_a(tmp_path):
    pipe = _crystal(tmp_path, "nacl", "NaCl", "rocksalt", 5.64)
    pipe.add(CoordinationAnalysis(cutoff=6.0, partial=True))
    a = pipe.compute().attributes
    assert a["CoordinationAnalysis.first_shell.Na-Cl"] == a["CoordinationAnalysis.first_shell.Cl-Na"] == 6
    assert a["CoordinationAnalysis.first_shell.Na-Na"] == 12
    assert a["CoordinationAnalysis.first_peak.Cl-Na"] == pytest.approx(2.82, abs=0.06)


def test_time_averaged_g_r_has_its_first_shell_too(tmp_path):
    from ewald.modifiers import TimeAveraging

    pipe = _crystal(tmp_path, "nacl", "NaCl", "rocksalt", 5.64)
    pipe.add(CoordinationAnalysis(cutoff=6.0, partial=True))
    pipe.add(TimeAveraging("table:coordination-rdf"))
    a = pipe.compute().attributes
    assert a["TimeAveraging.first_shell"] == pytest.approx(6, abs=0.05)          # integrated, not counted
    assert a["TimeAveraging.first_shell.Na-Cl"] == pytest.approx(6, abs=0.05)
    assert a["TimeAveraging.first_shell.Cl-Cl"] == pytest.approx(12, abs=0.1)
    assert a["TimeAveraging.first_peak.Cl-Na"] == a["CoordinationAnalysis.first_peak.Cl-Na"]   # one frame
    assert "averaged g(r)" in a["TimeAveraging.choices"]


def test_a_fine_histogram_of_one_frame_finds_the_peak_not_a_spike():
    """A liquid frame binned at 0.01 A: the smoothing is in Angstrom, so the first spike on the
    rising edge is not taken for the peak (it was with 3 bins: 3.36 A against 3.7 A)."""
    rng = np.random.default_rng(0)
    r = np.arange(0.005, 8.5, 0.01)
    g = 1 + 2 * np.exp(-((r - 3.7) / 0.35) ** 2) - 0.5 * np.exp(-((r - 5.2) / 0.4) ** 2)
    g = np.where(r < 3.1, 0, g) * (1 + 0.25 * rng.standard_normal(len(r)))
    peak, low, height = first_shell(r, np.clip(g, 0, None))
    assert r[peak] == pytest.approx(3.7, abs=0.1) and r[low] == pytest.approx(5.2, abs=0.2) and height < 3.5


def test_no_first_shell_when_the_cutoff_ends_inside_it(tmp_path):
    pipe = _crystal(tmp_path, "cu", "Cu", "fcc", 3.61)
    pipe.add(CoordinationAnalysis(cutoff=2.6))
    a = pipe.compute().attributes
    assert "CoordinationAnalysis.first_shell" not in a
    assert "raise cutoff" in a["CoordinationAnalysis.choices"]


def test_first_shell_kernel_edge_cases():
    r = np.linspace(0.05, 6, 120)
    assert first_shell(r, np.zeros_like(r)) is None
    assert first_shell(r[:2], [0, 1]) is None
    gas = 1 - np.exp(-((r / 2) ** 6))           # rises to 1 and stays: no peak followed by a minimum
    assert first_shell(r, gas) is None
    liquid = gas + 1.5 * np.exp(-((r - 3.4) / 0.3) ** 2) - 0.4 * np.exp(-((r - 4.6) / 0.4) ** 2)
    peak, low, height = first_shell(r, liquid)
    assert height == pytest.approx(2.5, abs=0.1)
    assert r[peak] == pytest.approx(3.4, abs=0.1) and r[low] == pytest.approx(4.6, abs=0.25)


# ------------------------------------------------------------------ bond angles
def test_bond_angle_mean_and_std_come_from_the_angles(tmp_path):
    pipe = _crystal(tmp_path, "si", "Si", "diamond", 5.43)
    pipe.add(CreateBonds(cutoff=2.9))
    pipe.add(BondAngleDistribution(bins=18, partition="particle_type"))
    data = pipe.compute()
    a = data.attributes
    assert a["BondAngleDistribution.count"] == 6 * data.count     # 4 bonds: 6 angles per atom
    assert a["BondAngleDistribution.mean"] == pytest.approx(109.47, abs=0.5)
    assert 0 < a["BondAngleDistribution.std"] < 5          # 10-degree bins would round it away
    assert a["BondAngleDistribution.mean.Si-Si-Si"] == a["BondAngleDistribution.mean"]


# ------------------------------------------------------------------ plugins that are not installed
INDEX = {"plugins": [
    {"id": "hillsfes", "name": "Hills FES", "summary": "Free energy surfaces of metadynamics HILLS files",
     "description": "FreeEnergySurface sums a HILLS file as plumed sum_hills does.",
     "kinds": ["modifier"], "source": "pip:ewald-hillsfes", "version": "0.1.0", "requires_ewald": ">=0.1"},
    {"id": "future", "name": "Future plugin", "summary": "Metadynamics HILLS for a newer ewald",
     "kinds": ["modifier"], "source": "pip:ewald-future", "version": "0.1.0", "requires_ewald": ">=99"}]}


@pytest.fixture
def index(tmp_path):
    path = tmp_path / "index.json"
    path.write_text(json.dumps(INDEX), encoding="utf-8")
    return str(path)


def test_a_catalog_read_is_kept_for_ask_ai(index):
    assert pc.cached_catalog() == []
    entries, errors = pc.catalog([index])
    assert not errors and pc.cache_path().exists()
    assert [e.id for e in pc.cached_catalog()] == ["hillsfes", "future"]
    assert pc.cached_catalog(max_age=-1) == []                  # too old
    assert pc.refresh_cache([index], max_age=3600) is False      # fresh: no new read
    assert pc.refresh_cache([index], max_age=-1) is True


def test_a_cache_written_with_crlf_or_broken_still_reads(index):
    pc.catalog([index])
    path = pc.cache_path()
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert len(pc.cached_catalog()) == 2
    path.write_text("{not json", encoding="utf-8")
    assert pc.cached_catalog() == []


def test_search_api_names_a_plugin_that_is_not_installed(index, monkeypatch):
    from ewald.llm import Toolset
    from ewald.llm.notebook_prompt import related_part
    from ewald.llm.reference import INSTALLABLE, api_reference

    pc.catalog([index])
    hits = Toolset().call("search_api", {"query": "metadynamics HILLS free energy surface"}).content["results"]
    plugin = [h for h in hits if h["section"] == INSTALLABLE]
    assert len(plugin) == 1 and "'Hills FES' (not installed here" in plugin[0]["text"]   # not the incompatible one
    assert 'pip install "ewald-hillsfes"' in plugin[0]["text"]
    assert "Hills FES" not in api_reference(with_plugins=True)                     # searched, never printed
    assert "- Plugin 'Hills FES' (not installed;" in related_part("HILLS 파일로 free energy surface 그려줘")
    # once installed it is the installed plugin's steps that answer
    monkeypatch.setattr(pc, "is_installed", lambda entry, items=None: True)
    hits = Toolset().call("search_api", {"query": "metadynamics HILLS free energy surface"}).content["results"]
    assert not [h for h in hits if h["section"] == INSTALLABLE]


# ------------------------------------------------------------------ steps ewald does not have
def test_report_missing_step_keeps_a_local_list():
    from ewald.llm import Toolset, missing

    ts = Toolset()
    out = ts.call("report_missing_step", {"goal": "팔면체 tilt 각도\nper frame " + "x" * 400,
                                          "searched": "octahedral tilt"}).content
    assert out["recorded"].startswith("팔면체 tilt 각도 per frame") and len(out["recorded"]) == missing.MAX_TEXT
    with open(missing.path(), "a", encoding="utf-8") as fh:
        fh.write("not json\n")
    entries = missing.read()
    assert [e["searched"] for e in entries] == ["octahedral tilt"]
    assert ts.missing_steps == entries
    assert missing.path().read_bytes().count(b"\r") == 0             # LF on every platform
    assert not ts.notebook.cells or all("tilt" not in c.source for c in ts.notebook.cells)   # nothing in the notebook


def test_the_prompt_says_when_to_report_a_missing_step():
    from ewald.llm.agent import system_prompt
    from ewald.llm.tools import CODING_TOOLS

    assert "report_missing_step" in system_prompt(coding=True) and "report_missing_step" in CODING_TOOLS
    assert "report_missing_step" not in system_prompt(coding=True, reference=False)
    assert "attributes and tables often hold the number" in system_prompt(coding=True)
