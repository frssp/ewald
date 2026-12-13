"""Ask AI reuses what ewald has below the level of steps (D133): frame helpers for the code models
kept writing by hand (minimum image, neighbor search, composition, density) are in the reference
and the search; search_api says when no entry matches; a question's parts each bring their step;
and a cell that rewrites a helper or a step output gets a hint with its tool result."""
import numpy as np
import pytest

from ewald import Cell, DataCollection
from ewald.notebook import Notebook
from ewald.llm import reference
from ewald.llm.notebook_prompt import related_part
from ewald.llm.reference import search_reference
from ewald.llm.reinvent import CHECKS, MAX_HINTS, found, hints
from ewald.llm.tools import Toolset


@pytest.fixture
def nacl():
    from ase.build import bulk

    return DataCollection.from_ase(bulk("NaCl", "rocksalt", 5.64).repeat(3))


# ------------------------------------------------------------------ frame helpers
def test_distances_use_the_nearest_image(nacl):
    assert nacl.distances(0, 1) == pytest.approx(2.82)
    far = int(np.argmax(np.linalg.norm(nacl.positions - nacl.positions[0], axis=1)))
    assert nacl.distances(0, far) < np.linalg.norm(nacl.positions[far] - nacl.positions[0])
    matrix = nacl.distances(np.arange(3)[:, None], np.arange(5)[None, :])
    assert matrix.shape == (3, 5) and matrix[0, 0] == 0 and np.allclose(matrix[:3, :3], matrix[:3, :3].T)


def test_distances_in_a_sheared_cell_match_the_neighbor_search():
    rng = np.random.default_rng(0)
    cell = np.array([[8.0, 0, 0], [3.0, 7.0, 0], [1.0, 2.0, 9.0]])
    data = DataCollection(positions=rng.random((40, 3)) @ cell, types=["Si"] * 40, cell=Cell(cell))
    i, j, delta, dist = data.neighbors(3.0)
    assert len(i) and np.allclose(data.distances(i, j), dist)
    assert np.allclose(np.linalg.norm(delta, axis=1), dist)


def test_neighbors_of_one_type_around_another(nacl):
    i, j, delta, dist = nacl.neighbors(3.0, of="Na", to="Cl")
    types = nacl.types
    assert set(types[i]) == {"Na"} and set(types[j]) == {"Cl"}
    assert (np.bincount(i, minlength=nacl.count)[types == "Na"] == 6).all()
    assert np.all(np.diff(i) >= 0) and np.allclose(dist, 2.82)
    mask = types == "Na"
    same = nacl.neighbors(3.0, of=mask, to=np.flatnonzero(~mask))
    assert np.array_equal(same[0], i) and np.array_equal(same[1], j)
    assert len(nacl.neighbors(3.0)[0]) == 2 * len(i)            # every pair from both of its atoms
    with pytest.raises(KeyError, match="this frame has: Na, Cl"):
        nacl.neighbors(3.0, of="K")
    with pytest.raises(ValueError, match="one value per particle"):
        nacl.neighbors(3.0, of=np.ones(3, dtype=bool))


def test_type_counts_and_density(nacl):
    assert nacl.type_counts == {"Na": 27, "Cl": 27} and list(nacl.type_counts) == ["Na", "Cl"]
    assert nacl.density == pytest.approx(2.16, abs=0.01)                       # rock salt: 2.16 g/cm^3
    numbered = DataCollection(positions=nacl.positions, types=["1"] * nacl.count, cell=nacl.cell)
    assert numbered.density is None                                            # LAMMPS type numbers: no masses
    assert DataCollection(positions=[[0, 0, 0]], types=["H"]).density is None   # no cell


# ------------------------------------------------------------------ the reference and the search
def first(query, n=1):
    return [reference._entry(h["text"]) for h in search_reference(query, n)]


def test_helpers_are_in_the_reference_with_their_signatures():
    text = reference.api_reference()
    assert f"## {reference.HELPERS_SECTION}" in text
    for spelling, where in reference.HELPERS:
        assert f"- `{spelling}" in text, spelling
        assert reference._helper(where).__doc__ if not isinstance(reference._helper(where), property) \
            else reference._helper(where).fget.__doc__
    assert "- `data.neighbors(cutoff: float, of=None, to=None)`" in text      # no "self"
    assert "- `data.type_counts`: " in text


@pytest.mark.parametrize("query, entry", [
    ("minimum image vector under periodic boundary", "data.cell.minimum_image"),
    ("minimum image distance between atoms", "data.distances"),
    ("distance between two atoms over time", "data.distances"),
    ("neighbors of an atom within cutoff", "data.neighbors"),
    ("nearest S atoms around each P", "data.neighbors"),
    ("how many atoms of each type", "data.type_counts"),
    ("density of the system g/cm3", "data.density"),
    ("FCC fraction as a function of time", "TimeSeries"),
    ("attribute versus frame over the trajectory", "TimeSeries"),
    ("load several runs and compare diffusion coefficient with error bars", "load_runs"),
])
def test_helpers_and_per_frame_series_are_found(query, entry):
    assert first(query) == [entry]


@pytest.mark.parametrize("query, entry", [
    ("FCC fraction per frame PTM structure type counts", "TimeSeries"),      # a Sonnet query of 2026-12-13
    ("두 원자 사이 거리 시간 변화", "data.distances"), ("프레임별 FCC 비율", "TimeSeries")])
def test_found_among_the_first_three(query, entry):
    assert entry in first(query, 3)


@pytest.mark.parametrize("query, entry", [
    ("show periodic images of the structure", "Replicate"), ("charge density isosurface", "CreateIsosurface"),
    ("coordination number", "CoordinationAnalysis"), ("wrap atoms into the cell", "WrapAtoms")])
def test_helpers_do_not_take_a_steps_question(query, entry):
    assert first(query) == [entry]


def test_search_api_says_when_nothing_matches_well():
    ts = Toolset()
    weak = ts.call("search_api", {"query": "primitive cell"}).content       # ewald has no step for it
    assert "no entry matches this well" in weak["note"] and "report_missing_step" in weak["note"]
    assert weak["results"] and ts.weak_searches == ["primitive cell"]
    good = ts.call("search_api", {"query": "ring statistics"}).content
    assert "note" not in good and ts.weak_searches == ["primitive cell"]
    assert "nothing matched" in ts.call("search_api", {"query": "안녕하세요"}).content["note"]


def test_python_api_no_longer_asks_to_be_read_before_every_cell():
    ts = Toolset()
    assert "Read it before writing" not in ts.tools["python_api"].description
    assert "search_api" in ts.tools["python_api"].description
    assert "sub-problem" in ts.tools["search_api"].description


# ------------------------------------------------------------------ what a question carries
def names(part: str) -> list[str]:
    return [line[3:].split("(")[0].split("`")[0] for line in part.splitlines()[1:]]


def test_each_part_of_a_question_brings_its_step():
    """The a-Si request of 2026-12-13 carried FindRings alone: its words outweighed the rest."""
    got = names(related_part("a-Si 512 atoms야. bond angle distribution의 평균과 표준편차, shortest-path ring "
                             "statistics(ring size 분포)를 구해서 문헌 값과 비교해줘."))
    assert {"FindRings", "BondAngleDistribution"} <= set(got)
    got = names(related_part("Cu를 가열한 run이야. 온도에 따라 FCC 원자 비율, Lindemann index를 plot해서 melting "
                             "온도를 추정해줘."))
    assert {"LindemannIndex", "TimeSeries"} <= set(got)


def test_a_verb_and_its_step_count_once_and_the_list_stays_short():
    got = names(related_part("self-diffusion coefficient를 MSD(Einstein)와 VACF(Green-Kubo) 두 방법으로 구하고, "
                             "non-Gaussian parameter alpha2, g(r) 첫 coordination shell의 원자 수도."))
    assert not ({"msd", "MeanSquaredDisplacement"} <= set(got)) and not ({"vacf", "VelocityAutocorrelation"} <= set(got))
    assert {"NonGaussianParameter", "CoordinationAnalysis"} <= set(got) and len(got) <= 8
    assert related_part("안녕하세요") == "" and related_part("그리고 다시 한 번") == ""
    assert len(names(related_part("RDF 그려줘"))) <= 4


def test_a_helper_is_carried_as_its_first_sentence():
    part = related_part("각 P 주변의 nearest S atoms around each P를 찾아줘")
    line = next(line for line in part.splitlines() if line.startswith("- `data.neighbors("))
    assert line.endswith(".") and len(line) < 320 and "frame helpers" in part.splitlines()[0]


# ------------------------------------------------------------------ hints on cells that rewrite ewald
MIC = "d = pos[j] - pos[i]\nd -= L * np.round(d / L)\nr = np.linalg.norm(d, axis=1)\n"
CASES = {
    "minimum-image": [MIC, "f = (a - b) @ inv\nv = (f - np.rint(f)) @ cell\n",
                      "mic = lambda v: (lambda f: (f - np.round(f)) @ cell)(v @ inv)\n"],
    "neighbors": ["from scipy.spatial import cKDTree\ntree = cKDTree(w, boxsize=1.0)\np = tree.query_pairs(0.2)\n"],
    "frame-loop": ["T = np.array([f.attributes['Temp'] for f in frames])\n",
                   "t = np.array([raw.compute(f).attributes['Time'] for f in range(n)])\n",
                   "out = []\nfor k in range(pipe.num_frames):\n    out.append(pipe.compute(k).attributes['Volume'])\n"],
    "rdf-peak": ["g = rdf(pipe)\nr, y = np.array(g['r']), np.array(g['g(r)'])\ni = np.argmax(y)\n"],
    "angle-stats": ["t = data.tables['bond-angle-distr']\nmu = (t['Angle'] * t['Count']).sum() / t['Count'].sum()\n"],
    "own-plot": ["import matplotlib.pyplot as plt\nfig, ax = plt.subplots()\nax.plot(x, y)\n"],
    "run-loop": ["import glob\nruns = {}\nfor f in sorted(glob.glob('runs/*.gz')):\n    runs[f] = load(f)\n"],
    "type-count": ["t, c = np.unique(data.particles['Particle Type'], return_counts=True)\n"],
    "density": ["rho = 512 * 28.0855 / 6.02214076e23 / d.cell.volume / 1e-24\n"],
    "probing": ["print(d.cell.matrix if hasattr(d.cell, 'matrix') else d.cell)\nprint(hasattr(d, 'types'))\n"],
}


def test_every_check_has_a_case():
    assert set(CASES) == {kind for kind, _, _ in CHECKS}


@pytest.mark.parametrize("kind, source", [(k, s) for k, sources in CASES.items() for s in sources])
def test_a_rewritten_helper_is_recognised(kind, source):
    assert kind in [k for k, _ in found(source)]


@pytest.mark.parametrize("source", [
    "pipe.add(CreateBonds(cutoff=2.9))\npipe.add(BondAngleDistribution())\n",
    "d = pipe.compute(0)\nprint(round(d.attributes['CoordinationAnalysis.first_peak'], 3))\n",
    "print(np.round(x, 3) - 1)\n",                                    # rounding a number to print it
    "for k in range(pipe.num_frames):\n    p = pipe.compute(k).positions\n    V[k] = p[nbr] - p[iP][:, None]\n",
    "show(pipe, table='time-series')\n",
    "i, j, delta, dist = data.neighbors(2.6, of='P', to='S')\nv = data.cell.minimum_image(delta)\n",
    "runs = load_runs('runs/*.gz')\n",
    "%timeit pipe.compute(0)\n",                                      # no Python: no hints, no error
    "i = np.argmax(vdos)\n",
])
def test_code_that_uses_ewald_draws_no_hint(source):
    assert found(source) == []


def test_hints_are_said_once_and_at_most_three_at_a_time():
    given = set()
    everything = "".join(s[0] for s in CASES.values())
    one = hints(everything, given)
    assert len(one) == MAX_HINTS and len(given) == MAX_HINTS
    two = hints(everything, given)
    assert two and not set(one) & set(two)
    assert hints(MIC, set()) and hints(MIC, {"minimum-image"}) == []
    assert "data.cell.minimum_image" in hints(MIC)[0]


def test_every_hint_names_something_that_exists(nacl):
    """A hint that points to a name ewald does not have would send the model in circles."""
    import re

    import ewald
    from ewald import modifiers

    for _kind, _check, hint in CHECKS:
        for name in re.findall(r"data\.(\w+(?:\.\w+)?)", hint):
            obj = nacl
            for part in name.split("."):
                assert hasattr(obj, part), (hint, name)
                obj = getattr(obj, part)
        for name in re.findall(r"\b([A-Z][a-z]+[A-Z]\w+)\b", hint):
            assert name.split(".")[0] in modifiers.__all__, (hint, name)
        for name in re.findall(r"\b(load_runs|show|search_api)\(", hint):
            assert name == "search_api" or hasattr(ewald, name) or name == "show"


def _coding_toolset(tmp_path):
    from ase.build import bulk

    path = tmp_path / "cu.vasp"
    bulk("Cu", "fcc", 3.61, cubic=True).repeat(3).write(str(path), format="vasp")
    nb = Notebook.from_py(f"# %%\nimport numpy as np\nfrom ewald import load\n\n# %%\npipe = load({str(path)!r})\n")
    assert nb.run_all()
    return Toolset(notebook=nb, allow_code=True)


def test_insert_and_edit_cell_carry_the_hint_once(tmp_path):
    ts = _coding_toolset(tmp_path)
    cell = ("d = pipe.compute(0)\npos = d.positions; L = d.cell.matrix[0, 0]\n"
            "v = pos[1:] - pos[0]\nv -= L * np.round(v / L)\nprint(np.linalg.norm(v, axis=1).min())\n")
    out = ts.call("insert_cell", {"source": cell}).content
    assert out["run"]["ok"] and len(out["hints"]) == 1 and "data.distances" in out["hints"][0]
    again = ts.call("insert_cell", {"source": cell.replace("pos[0]", "pos[2]")}).content
    assert "hints" not in again                                        # said once per conversation
    index = again["inserted"]["index"]
    edited = ts.call("edit_cell", {"index": index, "source": "c = [pipe.compute(k).attributes.get('Time') "
                                                             "for k in range(pipe.num_frames)]\nprint(c)\n"}).content
    assert len(edited["hints"]) == 1 and "TimeSeries" in edited["hints"][0]
    assert ts.hints_given == {"minimum-image", "frame-loop"}
    plain = ts.call("insert_cell", {"source": "print(pipe.compute(0).density)"}).content
    assert "hints" not in plain and "8.9" in str(plain["run"])
    note = ts.call("insert_cell", {"source": "text only", "kind": "markdown"}).content
    assert "hints" not in note


def test_a_new_conversation_hears_the_hints_again(tmp_path):
    from ewald.llm.agent import Agent

    ts = _coding_toolset(tmp_path)
    ts.hints_given.add("minimum-image")
    Agent(ts, client=object()).reset()
    assert ts.hints_given == set()


def test_the_eval_counts_cells_that_rewrite_ewald():
    from ewald.llm.evals import CODE_ANALYSERS, reinvented_cells

    nb = Notebook.from_py("# %%\n" + MIC + "\n# %%\nimport matplotlib.pyplot as plt\nplt.plot([1])\n"
                          "\n# %%\npipe.add(TimeSeries())\n")
    assert reinvented_cells(nb) == 1 and CODE_ANALYSERS["reinvented"] is reinvented_cells


def test_crlf_cells_get_the_same_hints():
    assert [k for k, _ in found(MIC.replace("\n", "\r\n"))] == ["minimum-image"]
