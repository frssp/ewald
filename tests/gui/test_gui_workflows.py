"""GUI tests: the workflow side bars and opening folders of calculations. Shared fixtures are in ``tests/gui/conftest.py``."""
import os

import numpy as np
import pytest

pytest.importorskip("PySide6")
# the main-window test needs a real X server (OpenGL widgets); everything else runs offscreen
os.environ.setdefault("QT_QPA_PLATFORM", "xcb" if os.environ.get("DISPLAY") else "offscreen")
from PySide6 import QtCore, QtWidgets  # noqa: E402


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_main_window_follows_a_growing_dump(app, lammps_dir, tmp_path):
    from ewald import import_file
    from ewald.gui.app import MainWindow

    blob = (lammps_dir / "dump.custom.lammpstrj").read_bytes()
    offsets = import_file(lammps_dir / "dump.custom.lammpstrj").source.readers[0]._offsets
    path = tmp_path / "dump.lammpstrj"
    path.write_bytes(blob[:offsets[2]])
    w = MainWindow(import_file(path))
    assert w.live_reload.timer.isActive() and w.live_reload_action.isChecked()
    assert w.timeline.slider.maximum() == 1
    w.live_reload.timer.stop()  # only the explicit polls below look at the file (a timer look
    # racing the writes made this test fail under load)
    w.timeline._set(1)  # on the last frame: follow the newest one
    w.timeline.set_selection([0, 1])
    path.write_bytes(blob)
    w.live_reload.poll(wait=True)
    n = len(offsets)
    assert w.timeline.slider.maximum() == n - 1 and w.frame == n - 1
    assert w.timeline.selection == [0, 1]  # kept while the file grows
    assert f"frame {n - 1}/{n - 1}" in w.status.text()
    w.timeline._set(0)  # looking at an early frame: stay there
    last = blob[offsets[-1]:]   # one more frame, at a later step (the same step again is a restart)
    head, _, rest = last.partition(b"ITEM: TIMESTEP\n")
    step, _, rest = rest.partition(b"\n")
    path.write_bytes(blob + head + b"ITEM: TIMESTEP\n" + str(int(step) + 1000).encode() + b"\n" + rest)
    w.live_reload.poll(wait=True)
    assert w.timeline.slider.maximum() == n and w.frame == 0
    w.live_reload.timer.start()
    w.live_reload_action.trigger()  # File › Live reload off
    assert not w.live_reload.timer.isActive()
    w.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_main_window_reports_an_unfinished_calculation(app, vasp_dir, tmp_path):
    import warnings

    from ewald import import_file
    from ewald.gui.app import MainWindow

    xml = (vasp_dir / "vasprun.xml").read_text()
    path = tmp_path / "vasprun.xml"
    path.write_text(xml[: xml.rindex("<calculation>") + 20])  # VASP running step 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w = MainWindow(import_file(path))
    w.live_reload.timer.stop()
    log = w.log.toPlainText()
    assert "WARNING Calculation incomplete: vasprun.xml: 1 ionic step(s) read" in log
    assert "DOS and bands not written yet" in w.statusBar().currentMessage()
    path.write_text(xml)
    w.live_reload.poll(wait=True)
    assert w.timeline.slider.maximum() == 1
    assert "Calculation finished" in w.log.toPlainText()
    w.close()

def test_opened_md_run_gets_a_run_check_and_runs_get_a_picker(app, lammps_dir, tmp_path):
    """Opening an MD run whose log says so adds a run check cell (run at once); a notebook that
    loads several runs shows a run picker that binds pipe, and with it the 3D view, to one run."""
    from ewald import import_file
    from ewald.gui.app import MainWindow

    w = MainWindow(import_file(lammps_dir / "thermo" / "dump.lammpstrj"))
    view = w.panel.view
    check = view.notebook.cells[-1]
    assert check.source.endswith("check = check_run(pipe)\ncheck") and check.state == "ok"
    assert "Run check: LAMMPS md NVE" in check.outputs[-1].data
    assert not view.run_bar.isVisible() and view._runs is None
    labels = [a.text() for a in w.analysis_menu.actions()]
    assert labels[0] == "Run check (convergence, equilibration)"
    for k in (1, 2):
        d = tmp_path / f"run{k}"
        d.mkdir()
        (d / "dump.lammpstrj").write_text((lammps_dir / "thermo" / "dump.lammpstrj").read_text())
    cell = view.add_cell("code", f"from ewald import load_runs\nruns = load_runs({str(tmp_path / 'run*' / 'dump.lammpstrj')!r})\n"
                                 "pipe = runs.pipe")
    view.run(cell)
    view.wait()
    assert not view.run_bar.isHidden() and view.run_combo.count() == 2
    runs = view.notebook.namespace["runs"]
    assert w.pipeline is runs[0].pipe and view.run_combo.currentText() == "run1"
    view._pick_run(1)
    assert w.pipeline is runs[1].pipe and view.notebook.namespace["pipe"] is runs[1].pipe and runs.current == 1
    view.restart()
    assert view.run_bar.isHidden()
    w.close()

def test_workflow_side_bar_lists_expands_and_opens_a_workflow_as_one_notebook(app, pipe, monkeypatch):
    """A workflow source plus workflow_panel(): the side bar follows an empty search page, expands
    a workflow into its nested steps and outputs, and a double click opens it as one notebook
    with a variable per step and pipe on the main result."""
    from ase.build import bulk

    from ewald import plugins, workflow
    from ewald.data import DataCollection
    from ewald.gui.app import MainWindow
    from ewald.workflow import Workflow, WorkflowOutput, WorkflowPage, WorkflowStep

    monkeypatch.setattr(plugins, "_registry", plugins._Registry())
    monkeypatch.setattr(plugins._registry, "loaded", True)

    def full():
        return Workflow("relax", id="7", path="demo:7/relax", kind="vasp_relax", formula="Si2", state="finished",
                        label="Si relax", complete=True,
                        steps=[WorkflowStep("relax", path="demo:7/relax", state="finished", runs=2,
                                            outputs=[WorkflowOutput("vasprun.xml", "demo:7/relax/vasprun.xml")]),
                               WorkflowStep("bands", steps=[WorkflowStep("scf", path="demo:7/bands/scf",
                                                                         state="finished")])])

    class Demo:
        schemes = ("demo",)

        def account(self):
            return "me at demo"

        def list(self, query=None, cursor=None):
            if cursor is None:
                return WorkflowPage([], next="1")
            return WorkflowPage([Workflow("relax", id="7", path="demo:7/relax", kind="vasp_relax",
                                          state="finished", group="Si study")],
                                next="2" if cursor == "1" and query is None else None)

        def describe(self, ref):
            return full()

    plugins.register_reader("demo", lambda path, **kw: [DataCollection.from_ase(bulk("Si"))], schemes=("demo",))
    plugins.register_workflow_source("demo", Demo, title="Demo")
    plugins.register_panel("demo", workflow.workflow_panel("demo", title="Demo"))
    w = MainWindow(pipe)
    w.show_plugin_panel("demo")
    side = w.plugin_panels["demo"]["dock"].widget()
    side.wait()
    assert side.who.text() == "me at demo" and side.login_button.isHidden()
    top = side.tree.topLevelItem(0)
    assert side.tree.topLevelItemCount() == 1 and top.text(0) == "vasp_relax  <7>  ✓" and not side.more.isHidden()
    top.setExpanded(True)
    side.wait()
    assert [top.child(i).text(0) for i in range(top.childCount())] == ["relax  (2 runs)  ✓", "bands"]
    # the group is drawn under the title (a two-line row), not put into the item text
    from ewald.gui.workflow_panel import GROUP

    assert top.data(0, GROUP) == "Si study" and top.toolTip(0).startswith("Si study")
    assert side.tree.visualItemRect(top).height() > side.tree.visualItemRect(top.child(0)).height()
    assert top.child(1).child(0).text(0) == "scf  ✓" and top.child(0).child(0).text(0) == "vasprun.xml"
    side.tree.setCurrentItem(top.child(1).child(0))
    assert side.path.text() == "demo:7/bands/scf" and side.buttons["Open"].isEnabled()
    tabs = w.panel.tabs.count()
    side.tree.setCurrentItem(top)
    view = side.open(top)
    assert w.panel.tabs.count() == tabs + 1 and view.notebook.name == "Si relax"   # the pipe's notebook stays
    ns = view.notebook.namespace
    assert ns["pipe"] is ns["relax"] and ns["scf"].num_frames == 1 and w.pipeline is ns["relax"]
    side.search.setText("Si")
    side.refresh()
    side.wait()
    assert side.tree.topLevelItemCount() == 1 and side.more.isHidden()

def test_workflow_side_bar_switches_the_shown_step_and_plots_a_step_table(app, pipe, monkeypatch):
    """In a workflow notebook the side bar marks the step that is pipe (●) and the other loaded
    ones (○); a click on ○ rewrites the pipe = ... cell, and a "Plot Bands" row adds a view cell
    show(bands, table="Bands", panel=True) that plots the bands step, not pipe."""
    from ase.build import bulk

    from ewald import plugins, workflow
    from ewald.data import DataCollection
    from ewald.gui import workflow_panel as wp
    from ewald.gui.app import MainWindow
    from ewald.workflow import Workflow, WorkflowStep

    monkeypatch.setattr(plugins, "_registry", plugins._Registry())
    monkeypatch.setattr(plugins._registry, "loaded", True)

    def read(path, **kw):
        d = DataCollection.from_ase(bulk("Si"))
        if path.endswith("bands"):
            d.tables["Bands"] = {"k": np.arange(3.0), "E": np.array([1.0, 2.0, 3.0])}
        else:
            d.tables["Steps"] = {"Step": np.arange(2.0), "Energy": np.array([-5.0, -5.4])}
        return [d]

    wf = Workflow("bands", id="8", path="demo:8", kind="vasp_bands", state="finished", complete=True,
                  steps=[WorkflowStep("relax", path="demo:8/relax", state="finished"),
                         WorkflowStep("bands", path="demo:8/bands", state="finished")])

    class Demo:
        schemes = ("demo",)

        def account(self):
            return "me"

        def list(self, query=None, cursor=None):
            return workflow.WorkflowPage([wf])

        def describe(self, ref):
            return wf

    plugins.register_reader("demo", read, schemes=("demo",))
    plugins.register_workflow_source("demo", Demo, title="Demo")
    plugins.register_panel("demo", workflow.workflow_panel("demo", title="Demo"))
    w = MainWindow(pipe)
    w.show_plugin_panel("demo")
    side = w.plugin_panels["demo"]["dock"].widget()
    side.wait()
    top = side.tree.topLevelItem(0)
    assert top.child(0).text(1) == ""                     # no workflow notebook on screen yet
    view = side.open(top)
    side.refresh_marks()
    side.wait()
    steps = [top.child(i) for i in range(top.childCount()) if not top.child(i).data(0, wp.TABLE)]
    relax, bands = steps
    assert [x.data(0, wp.VAR) for x in (top, relax, bands)] == ["result", "relax", "bands"]
    assert [x.text(1) for x in (top, relax, bands)] == [wp.ACTIVE, wp.OTHER, wp.OTHER]  # pipe = result
    rows = lambda item: [item.child(i).text(0) for i in range(item.childCount()) if item.child(i).data(0, wp.TABLE)]
    assert rows(relax) == ["Plot Steps"] and rows(bands) == ["Plot Bands"]

    cell = side.activate(bands)                            # ○ -> pipe = bands
    side.wait()
    assert cell.source == "pipe = bands" and view.notebook.pipeline is view.notebook.namespace["bands"]
    assert sum("pipe = " in c.source for c in view.notebook.cells) == 1
    assert [x.text(1) for x in (top, relax, bands)] == [wp.OTHER, wp.OTHER, wp.ACTIVE]
    side.activate(top)                                     # back to the workflow's own result
    side.wait()
    assert view.notebook.pipeline is view.notebook.namespace["result"] and top.text(1) == wp.ACTIVE

    row = next(bands.child(i) for i in range(bands.childCount()) if bands.child(i).data(0, wp.TABLE) == "Bands")
    cells = len(view.notebook.cells)
    vc = side.plot_table(row)
    assert vc.source == "show(bands, table='Bands', panel=True)" and len(view.notebook.cells) == cells + 1
    widget = next(x for x in view.widgets if x.cell is vc)
    assert widget.plot_panel.data is not None and "Bands" in widget.plot_panel.data.tables  # bands, not pipe
    assert side.plot_table(row) is vc and len(view.notebook.cells) == cells + 1           # once
    # a table name is a string literal in the cell, never code
    vc2 = view.notebook.add_view(source="bands", table="x')\nimport os\n#", panel=True)
    import ast
    assert [type(n).__name__ for n in ast.parse(vc2.source).body] == ["Expr"]

def test_dropping_a_folder_of_calculations_opens_it_as_a_workflow(app, tmp_path, vasp_dir):
    """A folder of calculations (here a relax and an MD restarted twice) dropped on the window
    opens as one notebook, a load() per step; the built-in Workflows side bar lists it after."""
    import shutil

    from ewald.gui.app import MainWindow

    study = tmp_path / "study"
    shutil.copytree(vasp_dir / "md", study / "1_relax")
    for run in ("run1", "run2"):
        shutil.copytree(vasp_dir / "md", study / "2_md" / run)
    w = MainWindow()
    tabs = w.panel.tabs.count()
    w.open_dropped([str(study)])
    assert w.panel.tabs.count() == tabs + 1
    assert w.pipeline.num_frames == 4                       # pipe = md: run1 + run2 joined
    w.show_plugin_panel("workflows")
    side = w.plugin_panels["workflows"]["dock"].widget()
    side.wait()
    assert not side.browse.isHidden() and side.tree.topLevelItemCount() == 1
    assert side.tree.topLevelItem(0).data(0, QtCore.Qt.UserRole).path == str(study)
    w.close()

def test_workflows_side_bar_compares_selected_workflows_in_a_table(app, tmp_path, vasp_dir):
    """Two folder workflows selected in the Workflows side bar: the right-click action adds and
    runs one cell workflow_table('<folder>', '<folder>') whose output is the side-by-side table."""
    import ast
    import shutil

    from ewald.gui.app import MainWindow
    from ewald.workflow_folder import add_recent_folder

    for name in ("pbe", "hse"):
        for step in ("1_relax", "2_md"):
            shutil.copytree(vasp_dir / "md", tmp_path / name / step)
        add_recent_folder(tmp_path / name)
    w = MainWindow()
    w.show_plugin_panel("workflows")
    side = w.plugin_panels["workflows"]["dock"].widget()
    side.wait()
    assert side.tree.topLevelItemCount() == 2
    for i in range(2):
        side.tree.topLevelItem(i).setSelected(True)
    chosen = side.selected_workflows()
    assert [wf.id for wf in chosen] == [str(tmp_path / "hse"), str(tmp_path / "pbe")]   # newest first
    cell = side.compare()
    assert w.panel.view.wait()
    code = ast.parse(cell.source)
    call = code.body[-1].value
    assert [a.value for a in call.args] == [str(tmp_path / "hse"), str(tmp_path / "pbe")]   # literals only
    html = next(o for o in cell.outputs if o.kind == "rich").mime["text/html"]
    assert "<th>hse</th>" in html and "<th>pbe</th>" in html and "1_relax" in html
    widget = next(x for x in w.panel.view.widgets if x.cell is cell)
    area = widget.findChild(QtWidgets.QScrollArea, "cellRichScroll")   # a wide table scrolls sideways
    assert area is not None and area.widget().text() == html
    w.close()
