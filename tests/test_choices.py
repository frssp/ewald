"""Steps record the analysis choices they make themselves (:mod:`ewald.choices`): the attribute
``"<Step>.choices"`` and ``Table.choices``, so an answer can say how a number was made."""
from __future__ import annotations

import numpy as np
import pytest

from ewald import choices, load, msd, vacf
from ewald.data import Cell, DataCollection
from ewald.modifiers import ExpressionSelection, IonicConductivity, MeanSquaredDisplacement, SiteHopping, StructureFactor


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """A VASP MD run (POTIM 2 fs, NBLOCK 5) of Li hopping in a sulfur host."""
    from ewald.llm.eval_data import write_series

    return write_series("li-series-hot", tmp_path_factory.mktemp("series")) / "T600" / "XDATCAR"


def test_note_amend_of():
    attrs = {}
    choices.note(attrs, "Step", "a", "b", "a")
    choices.note(attrs, "Step", "c")
    assert attrs == {"Step.choices": "a; b; c"}
    choices.amend(attrs, "Step", "b", "b2")
    choices.amend(attrs, "Step", "missing", "d")
    assert attrs["Step.choices"] == "a; b2; c; d"
    attrs["Other.choices"] = "x"
    attrs["Other.value"] = 1.0
    assert choices.of(attrs) == {"Step": "a; b2; c; d", "Other": "x"}
    assert choices.lines(attrs) == ["Step: a; b2; c; d", "Other: x"]


def test_msd_says_its_fit_window_and_where_the_time_came_from(run):
    t = msd(load(str(run)))
    a = t.attributes
    [line] = t.choices
    assert line.startswith(f"MeanSquaredDisplacement: fit window {a['MeanSquaredDisplacement.fit_start']:.3g}-"
                           f"{a['MeanSquaredDisplacement.fit_end']:.3g} ps (lags 20%-80% of the run, fit_range)")
    assert "time per frame 0.01 ps from the run's input files (5 MD step(s) of 2 fs" in line
    # the step alone (no verb) records the same window, given time_per_frame and fit_time
    p = load(str(run))
    p.add(MeanSquaredDisplacement(fit_time=(1, 4)))
    text = p.compute(0).attributes["MeanSquaredDisplacement.choices"]
    assert "(fit_time as given)" in text and "no time_per_frame: times are frame lags" in text


def test_vacf_says_where_the_velocities_came_from(run):
    [line] = vacf(load(str(run))).choices
    assert "velocities from finite differences of unwrapped positions (velocities='auto')" in line
    assert "D averaged over D(t) at " in line and "from the run's input files" in line


def test_site_hopping_and_conductivity_say_their_definitions(run):
    p = load(str(run))
    p.add(ExpressionSelection("ParticleType == 'Li'"))
    p.add(SiteHopping(sites="density", only_selected=True, time_per_frame=0.01, site_radius=0.8, min_stay=0.3))
    p.add(IonicConductivity(temperature=600, time_per_frame=0.01, only_selected=True))
    a = p.compute(0).attributes
    hop = a["SiteHopping.choices"]
    assert hop.startswith(f"{a['SiteHopping.sites']} sites at the maxima of the ions' time-averaged density")
    assert "changes site within 0.8 Å" in hop and "after a stay of 0.3 ps" in hop
    sigma = a["IonicConductivity.choices"]
    assert sigma.startswith("charges Li +1") and "(guessed formal oxidation states)" in sigma
    assert "temperature 600 K (given)" in sigma
    p.modifiers[-1].charges = {"Li": 1, "S": -2}
    assert "(given)" in p.compute(0).attributes["IonicConductivity.choices"].split(";")[0]


def test_structure_factor_says_which_auto_method_ran():
    from ewald import Pipeline, StaticSource

    rng = np.random.default_rng(0)
    periodic = DataCollection(rng.uniform(0, 8, (40, 3)), ["Ar"] * 40, Cell(np.eye(3) * 8))
    pipe = Pipeline(StaticSource(periodic))
    pipe.add(StructureFactor(q_max=4, bins=20))
    assert "direct sum over the reciprocal lattice" in pipe.compute(0).attributes["StructureFactor.choices"]
    pipe = Pipeline(StaticSource(DataCollection(rng.uniform(0, 8, (40, 3)), ["Ar"] * 40)))
    pipe.add(StructureFactor(q_max=4, bins=20))
    assert "Debye equation" in pipe.compute(0).attributes["StructureFactor.choices"]
    pipe.modifiers[-1].method = "debye"                 # asked for: not a choice of the step
    assert "StructureFactor.choices" not in pipe.compute(0).attributes


def test_bonds_voronoi_and_structure_steps_say_their_cutoffs():
    """CreateBonds' cutoffs by mode, Voronoi's tessellation and thresholds, the PTM RMSD cutoff and
    the CNA flavor were not recorded (left from D132)."""
    from ase.build import bulk

    from ewald.modifiers import CommonNeighborAnalysis, CreateBonds, PolyhedralTemplateMatching, VoronoiAnalysis

    pipe = load(bulk("NaCl", "rocksalt", a=5.6, cubic=True).repeat(2))
    pipe.add(CreateBonds(mode="covalent"))
    pipe.add(CreateBonds(cutoff=3.0, lower_cutoff=0.5))
    pipe.add(VoronoiAnalysis(face_threshold=0.1))
    pipe.add(PolyhedralTemplateMatching(rmsd_cutoff=0))
    pipe.add(CommonNeighborAnalysis(mode="fixed", cutoff=3.5, output="cna"))
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)   # two CreateBonds steps: choices gather, no overwrite
        got = choices.of(pipe.compute().attributes)
    assert "covalent radii times 1.15" in got["CreateBonds"] and "Cl-Na 3.08 Å" in got["CreateBonds"]
    assert "closer than 3 Å (mode 'uniform'), none shorter than 0.5 Å" in got["CreateBonds"]
    assert "faces under 0.1 Å$^2$" in got["VoronoiAnalysis"]
    assert "no RMSD cutoff" in got["PolyhedralTemplateMatching"]
    assert "one cutoff of 3.5 Å" in got["CommonNeighborAnalysis"]
    assert "FCC, HCP, BCC, ICO (the default set)" in got["CommonNeighborAnalysis"]
