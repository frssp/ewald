"""GUI tests: a workflow source's side bar on its own (no main window): set-up states, lookups by
id, failures from the source, and the actions on a selected row. Shared fixtures are in
``tests/gui/conftest.py``; the side bar inside the window is in ``test_gui_workflows.py``."""
import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "xcb" if os.environ.get("DISPLAY") else "offscreen")
from gui_helpers import _dispose  # noqa: E402
from PySide6 import QtCore, QtWidgets  # noqa: E402


class _Context:
    """What WorkflowPanel uses of a PanelContext, recorded."""

    def __init__(self):
        self.window = None
        self.calls = []

    def on(self, event, fn):
        pass

    def message(self, text, error=False):
        self.calls.append(("message", text))

    def insert_cell(self, code):
        self.calls.append(("insert_cell", code))

    def open(self, path):
        self.calls.append(("open", path))

    def open_workflow(self, wf):
        self.calls.append(("open_workflow", wf.name))
        return wf

    def open_preferences(self, title):
        self.calls.append(("preferences", title))


@pytest.fixture
def demo(monkeypatch):
    """A workflow source "demo" whose answers a test changes through ``demo.state``."""
    from ewald import plugins
    from ewald.workflow import Workflow, WorkflowOutput, WorkflowPage, WorkflowStep

    monkeypatch.setattr(plugins, "_registry", plugins._Registry())
    monkeypatch.setattr(plugins._registry, "loaded", True)
    state = {"account": "me at demo", "describe": None, "asked": []}

    def full(ref):
        return Workflow("relax", id="7", path="demo:7/relax", kind="vasp_relax", state="finished", complete=True,
                        steps=[WorkflowStep("relax", path="demo:7/relax", state="finished",
                                            outputs=[WorkflowOutput("vasprun.xml", "demo:7/relax/vasprun.xml")])])

    class Demo:
        schemes = ("demo",)

        def account(self):
            if isinstance(state["account"], Exception):
                raise state["account"]
            return state["account"]

        def list(self, query=None, cursor=None):
            return WorkflowPage([Workflow("relax", id="7", path="demo:7/relax", kind="vasp_relax", state="finished",
                                          group="Si study")])

        def describe(self, ref):
            state["asked"].append(ref)
            if isinstance(state["describe"], Exception):
                raise state["describe"]
            return full(ref)

    plugins.register_workflow_source("demo", Demo, title="Demo", settings_page="demo-login")
    return state


def _panel(source="demo"):
    from ewald.gui.workflow_panel import WorkflowPanel

    ctx = _Context()
    panel = WorkflowPanel(ctx, source)
    panel.wait()
    return panel, ctx


def test_workflow_side_bar_set_up_states(app, demo):
    """Not installed, not set up (Log in… opens its settings), a source whose account check fails,
    and set up: each says so instead of listing nothing."""
    panel, ctx = _panel("ghost")
    assert panel.who.text() == "ghost is not installed." and panel.login_button.isHidden()
    _dispose(panel)

    demo["account"] = ""
    panel, ctx = _panel()
    assert panel.who.text() == "Demo is not set up." and panel.login_button.text() == "Log in…"
    assert not panel.login_button.isHidden() and "Log in" in panel.note.text()
    panel.login_button.click()                         # no window: the Preferences page by its title
    assert ctx.calls == [("preferences", "Demo")]

    demo["account"] = RuntimeError("token expired")
    panel.refresh()
    assert panel.note.text() == "RuntimeError: token expired" and panel.tree.topLevelItemCount() == 0
    demo["account"] = "me at demo"
    panel.refresh()
    panel.wait()
    assert panel.login_button.text() == "Settings…" and panel.tree.topLevelItemCount() == 1
    panel.resize(300, 400)
    panel.show()
    assert not panel.tree.viewport().grab().isNull()   # the two-line row (title, group dimmed) paints
    _dispose(panel)


def test_workflow_side_bar_lookup_failures_and_actions(app, demo, monkeypatch):
    """An id in the search box asks the source for that workflow; a source error shows in the side bar
    (a LookupError as its text, anything else with its type). Open, Insert cell, Copy path and the
    right-click menu act on the selected row."""
    panel, ctx = _panel()
    panel.search.setText("42")
    demo["describe"] = LookupError("no workflow 42")
    panel.refresh()
    panel.wait()
    assert demo["asked"] == ["42"] and panel.note.text() == "no workflow 42"

    panel.search.setText("")
    panel.refresh()
    panel.wait()
    top = panel.tree.topLevelItem(0)
    demo["describe"] = TypeError("bad reply")
    top.setExpanded(True)                              # the source fails to describe it
    panel.wait()
    assert top.child(0).text(0) == "TypeError: bad reply"
    demo["describe"] = None
    panel.tree.setCurrentItem(top)
    assert panel.path.text() == "demo:7/relax" and "notebook" in panel.buttons["Open"].toolTip()
    panel.buttons["Open"].click()                      # not described yet: describe, then open
    panel.wait()
    assert ctx.calls[-1] == ("open_workflow", "relax") and top.child(0).text(0).startswith("relax")

    panel.buttons["Insert cell"].click()
    panel.buttons["Copy path"].click()
    assert ("insert_cell", "pipe = load('demo:7/relax')") in ctx.calls
    assert QtWidgets.QApplication.clipboard().text() == "demo:7/relax" and ("message", "copied demo:7/relax") in ctx.calls
    output = top.child(0).child(0)
    assert output.text(0) == "vasprun.xml"
    panel.open(output)
    assert ctx.calls[-1] == ("open", "demo:7/relax/vasprun.xml")

    shown = []

    def close_menu():                                  # read the popup's entries, then close it
        menu = QtWidgets.QApplication.activePopupWidget()
        shown.append([a.text() for a in menu.actions() if not a.isSeparator()])
        menu.close()

    top.setSelected(True)
    QtCore.QTimer.singleShot(0, close_menu)
    panel._menu(panel.tree.visualItemRect(top).center())
    assert shown == [["Open as notebook", "Insert load() cell", "Table of the steps' numbers", "Copy path"]]
    panel._menu(panel.tree.viewport().rect().bottomRight())    # below the rows: no menu
    assert len(shown) == 1
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: ""))
    assert panel.open_folder() is None

    demo["describe"] = OSError("server down")
    panel.search.setText("")
    panel.refresh()
    panel.wait()
    fresh = panel.tree.topLevelItem(0)
    panel.open(fresh)                                  # describing it for the open fails
    panel.wait()
    assert panel.note.text() == "server down"
    _dispose(panel)
