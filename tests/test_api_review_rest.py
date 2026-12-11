"""The rest of the 2026-11 library API audit (docs/todo.md): frame selection when loading,
the color rule kept out of ``data.attributes``, and tables read as ``verbs.Table``."""
import pickle
import warnings

import numpy as np
import pytest

import ewald
from ewald import DataCollection, color_rule
from ewald.io import FileSource, frame_selection, select_frames
from ewald.verbs import Table

XDATCAR = "tests/data/vasp/XDATCAR"


@pytest.mark.parametrize("given, kept", [
    (None, None), (":", None), ("::", None), (slice(None), None), ("::10", "::10"), (" 2 : ", "2:"),
    (slice(1, None, 2), "1::2"), (-1, "-1"), (np.int64(3), "3"), ([0, 2], [0, 2]), (range(2), [0, 1]),
])
def test_frame_selection_spellings(given, kept):
    assert frame_selection(given) == kept


@pytest.mark.parametrize("bad", ["a:b", "1:2:3:4", "::0", "", True, [], {"x": 1}])
def test_frame_selection_rejects(bad):
    with pytest.raises((TypeError, ValueError)):
        frame_selection(bad)


def test_select_frames_as_ase_index():
    items = list(range(10))
    assert select_frames(items, "::3") == [0, 3, 6, 9]
    assert select_frames(items, "-1") == [9]
    assert select_frames(items, "5:") == [5, 6, 7, 8, 9]
    assert select_frames(items, [1, -1]) == [1, 9]
    with pytest.raises(IndexError, match="out of range"):
        select_frames(items, [10])
    with pytest.raises(IndexError, match="out of range"):
        select_frames(items, "12")


def test_load_frames_keeps_some_frames(tmp_path):
    full = ewald.load(XDATCAR)
    steps = [full.compute(f).attributes.get("Timestep") for f in range(full.num_frames)]
    every = ewald.load(XDATCAR, frames="::2")
    assert every.num_frames == len(steps[::2])
    assert [every.compute(f).attributes.get("Timestep") for f in range(every.num_frames)] == steps[::2]
    last = ewald.import_file(XDATCAR, frames=-1)
    assert last.num_frames == 1
    np.testing.assert_allclose(last.compute(0).positions, full.compute(full.num_frames - 1).positions)
    picked = ewald.load(XDATCAR, frames=[2, 0])
    assert picked.compute(0).attributes["SourceFrame"] == 0   # counted in the selection
    np.testing.assert_allclose(picked.compute(0).positions, full.compute(2).positions)


def test_load_frames_in_memory():
    frames = [DataCollection([[i, 0, 0]], ["H"]) for i in range(5)]
    pipe = ewald.load(frames, frames="1::2")
    assert pipe.num_frames == 2
    assert pipe.compute(1).positions[0, 0] == 3
    with pytest.raises(TypeError):
        ewald.load(frames, format="xyz")


def test_frames_survive_session_and_notebook_code(tmp_path):
    from ewald import session
    from ewald.notebook import load_code

    pipe = ewald.load(XDATCAR, frames="::2")
    assert "frames='::2'" in load_code(pipe)
    entry = session.source_to_dict(pipe.source, str(tmp_path))
    assert entry["frames"] == "::2"
    back = session.source_from_dict(entry, str(tmp_path))
    assert isinstance(back, FileSource) and back.frames == "::2" and back.num_frames == pipe.num_frames


def test_frames_are_part_of_the_content_key():
    a = FileSource(XDATCAR).content_key()
    b = FileSource(XDATCAR, frames="::2").content_key()
    assert a is not None and b is not None and a != b


def test_load_signature_is_import_files():
    import inspect

    params = inspect.signature(ewald.load).parameters
    assert list(params)[:3] == ["path", "format", "frames"]
    assert "frames" in inspect.signature(ewald.import_file).parameters


def _colored():
    from ewald import Pipeline
    from ewald.modifiers import AssignColor

    pipe = Pipeline(ewald.io.StaticSource(DataCollection(np.zeros((3, 3)), ["Cu", "Cu", "Zr"])))
    pipe.add(AssignColor(color="red"))
    return pipe.compute(0)


def test_color_rule_is_not_an_attribute():
    d = _colored()
    assert color_rule.KEY not in d.attributes
    assert d.color_rule["kind"] == "custom"
    assert color_rule.rule(d)["kind"] == "custom"
    assert d.copy().color_rule is d.color_rule
    view = color_rule.apply(d, "type")
    assert view.color_rule is None and d.color_rule is not None


def test_color_rule_from_old_frames_still_reads():
    d = _colored()
    rule, d.color_rule = d.color_rule, None
    d.attributes[color_rule.KEY] = rule          # a plugin that wrote the attribute itself
    assert color_rule.rule(d)["kind"] == "custom"
    state = dict(d.__dict__)
    state.pop("color_rule")                     # pickled before data.color_rule existed
    old = DataCollection.__new__(DataCollection)
    old.__setstate__(state)
    assert old.color_rule == rule and color_rule.KEY not in old.attributes
    d.attributes[color_rule.KEY] = rule
    assert pickle.loads(pickle.dumps(d)).color_rule == rule


def test_color_rule_travels_with_kernel_frames(tmp_path):
    from ewald.kernel_bridge import load_frame, save_frame

    d = _colored()
    save_frame(d, tmp_path / "f.npz")
    back = load_frame(tmp_path / "f.npz")
    assert back.color_rule == d.color_rule and color_rule.KEY not in back.attributes


def test_plain_dict_tables_read_as_table():
    d = DataCollection(np.zeros((1, 3)), ["H"])
    d.tables["curve"] = {"r": np.arange(3.0), "g": np.ones(3)}
    t = d.tables["curve"]
    assert isinstance(t, Table) and t.name == "curve" and t.columns == ["r", "g"]
    with pytest.raises(KeyError, match="no column 'gr' in table 'curve'.*this table has: r, g"):
        t["gr"]
    assert isinstance(d.tables.get("curve"), Table) and d.tables.get("nope") is None
    with pytest.raises(KeyError, match="no table 'curv'"):
        d.tables["curv"]
    d.tables["odd"] = {"a": [1, 2], "b": [[1], [2, 3]]}     # no array: stays the dict the step wrote
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        odd = d.tables["odd"]
    assert type(odd) is dict


def test_tables_from_steps_read_as_table():
    from ewald.modifiers import PythonModifier

    def step(frame, data):
        data.tables["mine"] = {"x": np.arange(4), "y": np.arange(4) ** 2}

    pipe = ewald.load(XDATCAR)
    pipe.add(PythonModifier(step))
    t = pipe.compute(0).tables["mine"]
    assert isinstance(t, Table) and list(t.x) == [0, 1, 2, 3]


def test_a_step_that_reads_a_table_did_not_write_it():
    from ewald.modifiers import PythonModifier

    def writer(frame, data):
        data.tables["mine"] = {"x": np.arange(3), "y": np.ones(3)}

    def reader(frame, data):
        data.attributes["sum"] = float(data.tables["mine"]["y"].sum())

    pipe = ewald.load(XDATCAR)
    pipe.add(PythonModifier(writer))
    pipe.add(PythonModifier(reader, output="r"))
    data = pipe.compute(0)
    assert "mine" in data.tables and "mine (r)" not in data.tables
    assert data.attributes["sum (r)"] == 3.0
