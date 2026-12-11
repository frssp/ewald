import json
import shutil
import zipfile

import pytest

from ewald import notebook_io
from ewald.notebook import Notebook

NOTEBOOK = '''# %% [markdown]
# # Cu test

# %%
from ewald import load
from ewald.modifiers import *
from ewald.views import show
pipe = load({path!r})

# %% coordination
pipe.add(CoordinationAnalysis(cutoff=3.0))

# %% CN histogram
show(pipe, histogram="Coordination", xlim=(0, 14), panel=True)

# %%
print("atoms", pipe.compute(0).count)
'''


@pytest.fixture
def cu_file(tmp_path):
    from ase.build import bulk
    from ase.io import write

    atoms = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((3, 3, 3))
    del atoms[[0]]
    path = tmp_path / "data" / "cu.extxyz"
    path.parent.mkdir()
    write(path, atoms)
    return str(path)


@pytest.fixture
def nb(cu_file, tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    nb = Notebook.from_py(NOTEBOOK.format(path="data/cu.extxyz"), path=str(tmp_path / "cu.py"))
    assert nb.run_all(), [c.outputs for c in nb.cells]
    return nb


def test_ipynb_round_trip_keeps_code_titles_outputs_and_metadata(nb, tmp_path):
    path = tmp_path / "cu.ipynb"
    nb.metadata["custom"] = {"kept": True}       # e.g. a Jupyter extension's metadata
    nb.state = {"frame": 0, "camera": {"position": (1.0, 2.0, 3.0)}}
    nb.save(str(path))
    doc = json.loads(path.read_text())
    nbformat = pytest.importorskip("nbformat")
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no missing cell ids or other nbformat complaints
        nbformat.validate(nbformat.reads(path.read_text(), as_version=4))
    assert doc["metadata"]["ewald"]["state"]["camera"]["position"] == [1.0, 2.0, 3.0]
    back = Notebook.load(str(path))
    assert [c.source for c in back.cells] == [c.source for c in nb.cells]
    assert [c.title for c in back.cells] == [c.title for c in nb.cells]
    assert [c.id for c in back.cells] == [c.id for c in nb.cells]
    assert [[o.kind for o in c.outputs] for c in back.cells] == [[o.kind for o in c.outputs] for c in nb.cells]
    assert any(o.kind == "image" for o in back.cells[3].outputs)        # the view's figure
    assert back.cells[4].outputs[0].data == "atoms 107\n"
    assert back.metadata["custom"] == {"kept": True} and back.state["frame"] == 0
    assert back.to_py() == nb.to_py()                                      # .py <-> .ipynb


def test_ipynb_from_jupyter_shows_steps_and_runs(cu_file, tmp_path):
    """A notebook written by Jupyter (list sources, no ewald metadata) opens with step cells."""
    doc = {"nbformat": 4, "nbformat_minor": 5, "metadata": {},
           "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": ["from ewald import load\n", "from ewald.modifiers import *\n",
                                 f"pipe = load({cu_file!r})"]},
                     {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": ["pipe.add(CoordinationAnalysis(cutoff=3.0))"]},
                     {"cell_type": "raw", "metadata": {}, "source": ["ignored"]}]}
    nb = notebook_io.from_ipynb(json.dumps(doc))
    assert len(nb.cells) == 2 and nb.cells[1].is_step
    assert nb.run_all() and "Coordination" in nb.pipeline.compute(0).particles


def test_ewd_bundles_figures_data_and_opens_restricted(nb, cu_file, tmp_path):
    path = tmp_path / "cu.ewd"
    nb.state = {"frame": 0}
    nb.save(str(path))
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        manifest = json.loads(z.read("manifest.json"))
    assert {"notebook.ipynb", "manifest.json", "data/data/cu.extxyz",
            "figures/cn-histogram.svg", "figures/cn-histogram.png", "figures/cn-histogram.csv"} <= names
    assert manifest["data"][0]["path"] == "data/cu.extxyz" and manifest["data"][0]["bundled"]
    assert manifest["figures"][0]["cell"] == 3 and manifest["state"] == {"frame": 0}

    assert not Notebook.load(str(path)).restricted           # saved here: opens trusted
    opened = Notebook.load(str(path), trusted=False)         # as a received file opens
    assert opened.restricted and opened.warnings == [] and opened.name == "cu"
    assert any(o.kind == "image" for o in opened.cells[3].outputs)          # readable without running
    with pytest.raises(PermissionError):
        opened.run_all()
    opened.trust()
    assert opened.run_all() and opened.pipeline.compute(0).count == 107


def test_ewd_finds_its_bundled_data_after_moving(nb, tmp_path):
    path = tmp_path / "cu.ewd"
    nb.save(str(path))
    elsewhere = tmp_path / "sent"
    elsewhere.mkdir()
    shutil.copy(path, elsewhere / "cu.ewd")      # sent without the data folder
    opened = Notebook.load(str(elsewhere / "cu.ewd"))
    assert opened.warnings == ["data/cu.extxyz not found next to the notebook: using the copy saved in it"]
    opened.trust()
    assert opened.run_all() and opened.pipeline.compute(0).count == 107


def test_ewd_links_large_files_and_warns_when_they_change(nb, cu_file, tmp_path):
    path = tmp_path / "cu.ewd"
    nb.save(str(path), data_limit_mb=0, figures=False)
    with zipfile.ZipFile(path) as z:
        assert not any(n.startswith(("data/", "figures/")) for n in z.namelist())
    with open(cu_file, "a") as fh:
        fh.write("\n")
    assert Notebook.load(str(path)).warnings == ["data/cu.extxyz changed since the notebook was saved"]
    shutil.rmtree(tmp_path / "data")
    assert "not saved in the notebook" in Notebook.load(str(path)).warnings[0]


def test_fingerprint_reads_only_the_ends(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"x" * (3 << 20))
    b.write_bytes(b"x" * (1 << 20) + b"y" + b"x" * ((2 << 20) - 1))   # differs only in the middle
    assert notebook_io.fingerprint(a) == notebook_io.fingerprint(b)
    b.write_bytes(b"x" * (3 << 20) + b"z")
    assert notebook_io.fingerprint(a) != notebook_io.fingerprint(b)


def test_ewd_carries_the_plugins_its_steps_use(cu_file, tmp_path):
    from ewald import plugins

    folder = plugins.plugin_dir()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ewd_shift.py").write_text(
        "from ewald.pipeline import Modifier\nfrom ewald.plugins import modifier\n\n"
        "__ewald__ = {'version': '0.3'}\n\n"
        "@modifier(category='Test')\nclass EwdShift(Modifier):\n    def __init__(self, dz: float = 1.0):\n"
        "        self.dz = dz\n\n    def modify(self, data, ctx):\n        return None\n")
    plugins.load_plugin_file(folder / "ewd_shift.py")
    nb = Notebook.from_py(f"# %%\nfrom ewald import load\npipe = load({cu_file!r})\n\n"
                          "# %%\nfrom ewald.modifiers import EwdShift\npipe.add(EwdShift(dz=2.0))\n")
    assert nb.run_all()
    manifest = notebook_io.save_ewd(nb, tmp_path / "p.ewd", figures=False)
    assert manifest["plugins"] == [{"id": "ewd_shift", "name": "ewd_shift", "version": "0.3", "kind": "folder",
                                    "modifiers": ["EwdShift"], "file": "plugins/ewd_shift.py"}]
    with zipfile.ZipFile(tmp_path / "p.ewd") as z:
        assert "class EwdShift" in z.read("plugins/ewd_shift.py").decode()


def add_package_plugin(path, requirement="ewald-cp2k==0.2", modifiers=("Cp2kCharges",)):
    """Rewrite an .ewd so its manifest names a plugin from a pip package (as one saved where it was installed)."""
    with zipfile.ZipFile(path) as z:
        items = {n: z.read(n) for n in z.namelist()}
    manifest = json.loads(items["manifest.json"])
    manifest["plugins"] = manifest.get("plugins", []) + [
        {"id": requirement.split("==")[0], "name": requirement.split("==")[0], "version": "0.2", "kind": "package",
         "modifiers": list(modifiers), "file": None, "requirement": requirement}]
    items["manifest.json"] = json.dumps(manifest).encode()
    with zipfile.ZipFile(path, "w") as z:
        for n, b in items.items():
            z.writestr(n, b)


def test_ewd_lists_the_pip_packages_it_needs(cu_file, tmp_path, monkeypatch):
    nb = Notebook.from_py(f"# %%\nfrom ewald import load\npipe = load({cu_file!r})\n")
    notebook_io.save_ewd(nb, tmp_path / "p.ewd", figures=False)
    add_package_plugin(tmp_path / "p.ewd")
    sent = Notebook.load(tmp_path / "p.ewd")
    assert [e["requirement"] for e in notebook_io.missing_packages(sent.manifest)] == ["ewald-cp2k==0.2"]
    assert any("pip install ewald-cp2k==0.2" in w and "Cp2kCharges" in w for w in sent.warnings)
    # a package whose modifiers are registered (installed under another id) is not missing
    from ewald import plugins

    monkeypatch.setattr(plugins, "modifiers", lambda: {"Cp2kCharges": object()})
    assert notebook_io.missing_packages(sent.manifest) == []


def test_folded_cells_round_trip_as_jupyter_hidden_cells():
    nb = Notebook.from_py("# %%\nx = 1\n\n# %%\ny = 2\n")
    nb.cells[1].collapsed = True
    doc = notebook_io.to_ipynb(nb)
    assert doc["cells"][1]["metadata"]["jupyter"] == {"source_hidden": True, "outputs_hidden": True}
    assert "jupyter" not in doc["cells"][0]["metadata"]
    back = notebook_io.from_ipynb(doc)
    assert [c.collapsed for c in back.cells] == [False, True]
    assert not any(c.outputs_hidden for c in back.cells)   # a folded cell hides its outputs as part of it


def test_scrolled_and_hidden_outputs_round_trip_as_jupyter_metadata():
    nb = Notebook.from_py("# %%\nx = 1\n\n# %%\ny = 2\n\n# %%\nz = 3\n")
    nb.cells[0].scrolled, nb.cells[1].scrolled = True, False
    nb.cells[2].outputs_hidden = True
    doc = notebook_io.to_ipynb(nb)
    meta = [c["metadata"] for c in doc["cells"]]
    assert meta[0] == {"scrolled": True} and meta[1] == {"scrolled": False}
    assert meta[2] == {"collapsed": True, "jupyter": {"outputs_hidden": True}}
    back = notebook_io.from_ipynb(notebook_io.to_ipynb_text(nb))
    assert [c.scrolled for c in back.cells] == [True, False, None]
    assert [c.outputs_hidden for c in back.cells] == [False, False, True]


def test_cell_metadata_from_jupyter_is_kept():
    """What Jupyter or other tools keep in a cell's metadata survives a save here; "auto"
    scrolling (Jupyter's default) is the length rule."""
    doc = {"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": [
        {"id": "a1", "cell_type": "code", "source": "x = 1", "outputs": [], "execution_count": None,
         "metadata": {"tags": ["parameters"], "scrolled": "auto", "jupyter": {"outputs_hidden": True},
                      "ewald": {"frames": "each", "other": 1}, "ExecuteTime": {"end_time": "x"}}},
        {"id": "b2", "cell_type": "markdown", "source": "# T", "metadata": {"slideshow": {"slide_type": "slide"}}}]}
    nb = notebook_io.from_ipynb(doc)
    code, text = nb.cells
    assert code.scrolled is None and code.outputs_hidden and code.frames == "each"
    assert code.metadata == {"tags": ["parameters"], "ewald": {"other": 1}, "ExecuteTime": {"end_time": "x"}}
    meta = notebook_io.to_ipynb(nb)["cells"]
    assert meta[0]["metadata"] == {"tags": ["parameters"], "ewald": {"other": 1, "frames": "each"},
                                   "ExecuteTime": {"end_time": "x"}, "collapsed": True,
                                   "jupyter": {"outputs_hidden": True}}
    assert meta[1]["metadata"] == {"slideshow": {"slide_type": "slide"}}
    code.outputs_hidden = False
    assert "jupyter" not in notebook_io.to_ipynb(nb)["cells"][0]["metadata"]


def test_rich_outputs_round_trip_through_ipynb(tmp_path):
    """HTML, LaTeX, SVG, JSON and progress bars are saved as nbformat display_data, so Jupyter
    shows them, and they come back as the same outputs."""
    nbformat = pytest.importorskip("nbformat")
    from ewald.notebook import Cell, Notebook
    from ewald.shell import PROGRESS_MIME

    nb = Notebook([Cell("from IPython.display import HTML, Math, SVG, JSON, display\n"
                        "from ewald.progress import progress\n"
                        "display(HTML('<i>h</i>'), Math('x^2'), JSON({'a': [1, 2]}))\n"
                        "display(SVG('<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"2\" height=\"2\"/>'))\n"
                        "for _ in progress(range(2)):\n    pass\n")])
    assert nb.run_all(), nb.cells[0].outputs
    path = tmp_path / "rich.ipynb"
    nb.save(str(path))
    nbformat.validate(nbformat.reads(path.read_text(encoding="utf-8"), as_version=4))
    back = Notebook.load(str(path)).cells[0].outputs
    assert [o.kind for o in back] == ["rich"] * 5
    assert [sorted(o.mime) for o in back] == [sorted(o.mime) for o in nb.cells[0].outputs]
    assert back[2].mime["application/json"] == {"a": [1, 2]} and back[4].mime[PROGRESS_MIME]["n"] == 2


def test_ewd_keeps_the_ai_chat(tmp_path):
    """The AI chat beside a notebook is saved in its .ewd (chat.json) and comes back on opening;
    a .py or .ipynb file does not carry it."""
    nb = Notebook.from_py("# %%\nx = 1\n")
    chat = [{"role": "user", "text": "Add coordination", "meta": "frame 0"},
            {"role": "assistant", "text": "Done:\n```python\npipe.add(CoordinationAnalysis(cutoff=3.0))\n```",
             "author": "Claude", "tools": ["add_modifier"]},
            {"role": "assistant", "text": "**Error.** `timeout`", "author": "Claude", "error": True}]
    nb.chat = [dict(m) for m in chat]
    notebook_io.save_ewd(nb, tmp_path / "a.ewd", figures=False)
    with zipfile.ZipFile(tmp_path / "a.ewd") as z:
        assert json.loads(z.read("chat.json"))["messages"] == chat
    again = Notebook.load(tmp_path / "a.ewd", trusted=True)
    assert again.chat == chat and not again.warnings and again.chats == []
    earlier = [{"title": "Space group", "saved": "2026-11-03T05:00:00", "messages": chat[:1]},
               {"title": "x", "messages": []}, "junk", {"messages": [{"role": "system", "text": "x"}]}]
    nb.chats = earlier                                             # earlier chats (New chat keeps them)
    notebook_io.save_ewd(nb, tmp_path / "h.ewd", figures=False)
    assert Notebook.load(tmp_path / "h.ewd", trusted=True).chats == earlier[:1]
    nb.chat = []
    assert notebook_io.save_ewd(nb, tmp_path / "h2.ewd", figures=False) is not None
    assert Notebook.load(tmp_path / "h2.ewd", trusted=True).chats == earlier[:1]   # history alone is kept
    nb.chats = []
    notebook_io.save_ewd(nb, tmp_path / "b.ewd", figures=False)   # no chat: no chat.json
    with zipfile.ZipFile(tmp_path / "b.ewd") as z:
        assert "chat.json" not in z.namelist()
    assert Notebook.load(tmp_path / "b.ewd", trusted=True).chat == []
    nb.chat = chat
    assert "chat" not in json.dumps(notebook_io.to_ipynb(nb)) and "Add coordination" not in nb.to_py()
