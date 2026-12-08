"""GUI tests: the AI chat side bar (Ask AI), its preferences and the agent the GUI builds. Shared fixtures are in ``tests/gui/conftest.py``."""
import os
import time

import pytest

pytest.importorskip("PySide6")
# the main-window test needs a real X server (OpenGL widgets); everything else runs offscreen
os.environ.setdefault("QT_QPA_PLATFORM", "xcb" if os.environ.get("DISPLAY") else "offscreen")
from PySide6 import QtCore, QtGui  # noqa: E402

from ewald import modifiers as mods  # noqa: E402


def test_preferences_ai_page_saves_key_outside_settings(app, monkeypatch):
    from ewald import settings
    from ewald.gui.preferences import PreferencesDialog
    from ewald.llm import credentials

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(credentials, "_keyring", lambda: None)   # file fallback, like a headless box
    checked = []
    monkeypatch.setattr(credentials, "check",
                        lambda key, model, **kw: checked.append((key, model, kw["provider"].name)) or (True, "Connected"))
    s = settings.load()
    dlg = PreferencesDialog(s)
    assert "Not set" in dlg.key_status.text()
    assert dlg.key_edit.echoMode() == dlg.key_edit.EchoMode.Password
    dlg.key_edit.setText("sk-ant-gui-key-0123456789")
    dlg.set_value("llm.model", "claude-sonnet-5-5")
    dlg.test_api_key(wait=True)
    assert checked == [("sk-ant-gui-key-0123456789", "claude-sonnet-5-5", "anthropic")]
    assert dlg.key_result.text() == "Connected"
    assert credentials.get_api_key() == (None, None)          # nothing saved before Apply
    dlg.apply()
    assert credentials.get_api_key() == ("sk-ant-gui-key-0123456789", "file")
    assert dlg.key_edit.text() == "" and "sk-ant-…6789" in dlg.key_status.text()
    assert "sk-ant" not in s.path.read_text() and settings.load()["llm.model"] == "claude-sonnet-5-5"
    dlg._search("api key")
    visible = {dlg.pages.item(i).text() for i in range(dlg.pages.count()) if not dlg.pages.item(i).isHidden()}
    assert visible == {"AI"}
    dlg._search("")
    dlg.remove_api_key()
    assert credentials.get_api_key()[0] is not None            # removal waits for Apply too
    dlg.apply()
    assert credentials.get_api_key() == (None, None)
    # another provider: its own key field, model suggestions and server address
    model = dlg.editors["llm.model"][0]
    assert "Anthropic" in dlg.key_label.text() and model.itemText(0) == "claude-opus-5-5"
    dlg.set_value("llm.provider", "openai-compatible")
    assert dlg.work["llm.provider"] == "openai-compatible" and dlg.work["llm.model"] == ""
    assert "OpenAI-compatible" in dlg.key_label.text() and "optional" in dlg.key_label.text()
    assert model.itemText(0) == "llama3.1" and "llama3.1" in model.lineEdit().placeholderText()
    assert "11434" in dlg.editors["llm.base_url"][0].placeholderText()
    dlg.set_value("llm.model", "qwen3:8b")                     # any id the server knows
    dlg.apply()
    saved = settings.load()
    assert saved["llm.provider"] == "openai-compatible" and saved["llm.model"] == "qwen3:8b"
    dlg.close()

def test_preferences_ai_connection_rows_and_saved_connections(app, monkeypatch):
    from ewald import settings
    from ewald.gui.preferences import PreferencesDialog
    from ewald.llm import credentials

    monkeypatch.setattr(credentials, "_keyring", lambda: None)
    s = settings.load()
    dlg = PreferencesDialog(s)
    rows = {k: dlg.editors[k][2] for k in ("llm.route_prefix", "llm.key_header", "llm.headers", "llm.effort")}
    assert rows["llm.route_prefix"].isHidden() and rows["llm.key_header"].isHidden()   # Claude: neither row
    assert not rows["llm.effort"].isHidden()
    assert "llm.user_id" not in dlg.editors and "llm.system_name" not in dlg.editors
    dlg.set_value("llm.provider", "openai-compatible")
    assert not rows["llm.route_prefix"].isHidden() and not rows["llm.headers"].isHidden()
    assert not rows["llm.key_header"].isHidden() and rows["llm.effort"].isHidden()
    dlg.set_value("llm.model", "gpt-oss-120b")
    dlg.set_value("llm.key_header", "x-ticket")
    dlg.set_value("llm.base_url", "http://gw.example/v1")
    dlg.set_value("llm.route_prefix", "openai/")
    dlg.set_value("llm.headers", "X-Team: md")
    dlg.save_profile("hub")
    dlg.set_value("llm.base_url", "")
    dlg.set_value("llm.model", "qwen3:8b")
    dlg.set_value("llm.route_prefix", "")
    dlg.save_profile("local")
    dlg.load_profile("hub")
    assert (dlg.work["llm.provider"], dlg.work["llm.model"], dlg.work["llm.headers"]) == ("openai-compatible",
                                                                                          "gpt-oss-120b", "X-Team: md")
    dlg.apply()
    saved = settings.load()
    assert set(saved["llm.profiles"]) == {"hub", "local"} and saved["llm.provider"] == "openai-compatible"
    assert saved["llm.profiles"]["hub"]["key_header"] == "x-ticket"
    box = dlg.editors["llm.profiles"][0]
    box.remove("local")
    assert set(dlg.work["llm.profiles"]) == {"hub"}
    dlg.close()

@pytest.mark.skipif(os.name == "nt", reason="the fake agent is a #! program, POSIX only")
def test_preferences_ai_opencode_rows_and_models_from_test_connection(app, monkeypatch, tmp_path):
    from helpers.acp_agent import write_agent

    from ewald import settings
    from ewald.gui.preferences import PreferencesDialog
    from ewald.llm import acp, credentials

    monkeypatch.setattr(credentials, "_keyring", lambda: None)
    monkeypatch.setattr(acp, "KNOWN_MODELS", {})
    dlg = PreferencesDialog(settings.load())
    rows = {k: dlg.editors[k][2] for k in ("llm.command", "llm.base_url", "llm.headers", "llm.route_prefix",
                                            "llm.key_header")}
    assert rows["llm.command"].isHidden() and not rows["llm.base_url"].isHidden()   # Claude: no agent program
    dlg.set_value("llm.provider", "opencode")
    assert not rows["llm.command"].isHidden()
    assert all(rows[k].isHidden() for k in ("llm.base_url", "llm.headers", "llm.route_prefix", "llm.key_header"))
    assert dlg.editors["llm.model"][0].count() == 0          # the agent lists its models when asked
    dlg.set_value("llm.command", write_agent(tmp_path, "opencode", program=True))
    dlg.test_api_key(wait=True)
    assert dlg._key_ok and "FakeAgent" in dlg.key_result.text()
    combo = dlg.editors["llm.model"][0]
    assert [combo.itemText(i) for i in range(combo.count())] == ["fake/a", "fake/b"]
    dlg.set_value("llm.provider", "openai-compatible")
    assert rows["llm.command"].isHidden() and not rows["llm.base_url"].isHidden()
    dlg.close()

def test_ask_panel_agent_uses_ai_preferences(app, monkeypatch):
    from ewald import settings
    from ewald.gui import ask_panel

    made = []
    monkeypatch.setattr(ask_panel, "_default_agent", lambda p, ev, **kw: made.append(kw))
    s = settings.load()
    s["llm.model"], s["llm.effort"] = "claude-haiku-5-5", "low"
    ask_panel.agent_from_settings(lambda: s)(None, None)
    kw = made[-1]
    assert (kw["provider"].name, kw["model"], kw["effort"]) == ("anthropic", "claude-haiku-5-5", "low")
    s["llm.provider"], s["llm.model"], s["llm.base_url"] = "openai-compatible", "", "http://localhost:1234/v1"
    s["llm.headers"] = "X-Team: md"
    factory = ask_panel.agent_from_settings(lambda: s)
    factory(None, None)
    kw = made[-1]
    assert (kw["provider"].name, kw["model"], kw["provider"].base_url) == ("openai-compatible", None,
                                                                          "http://localhost:1234/v1")
    assert kw["provider"].client_options["default_headers"] == {"X-Team": "md"}
    assert factory.assistant() == "AI"
    s["llm.provider"] = "gemini"
    assert factory.assistant() == "Gemini"

def test_ask_panel_new_agent_when_ai_preferences_change(app, pipe, monkeypatch):
    """Changing the headers, key, address or model in Preferences › AI applies to the next question,
    without restarting: the agent holds a client made from the old ones, so a new one is made and
    gets the conversation so far."""
    from ewald import settings
    from ewald.gui import ask_panel
    from ewald.llm import credentials

    s = settings.load()
    s["llm.provider"], s["llm.base_url"] = "openai-compatible", "https://gateway.example.org/v1"
    s["llm.key_header"], s["llm.headers"] = "x-ticket", "X-Team: md"
    made = []
    monkeypatch.setattr(ask_panel, "_default_agent", lambda p, ev, **kw: made.append(kw) or _FakeAgent(p, ev))
    factory = ask_panel.agent_from_settings(lambda: s)
    panel = ask_panel.AskPanel(lambda: (pipe, 0, []), agent_factory=factory)
    seen = factory.connection()
    assert factory.connection() == seen

    panel.ask("first")
    _wait(app, panel)
    panel.ask("same connection")
    _wait(app, panel)
    assert len(made) == 1
    assert made[0]["provider"].client_options["default_headers"] == {"X-Team": "md"}

    s["llm.headers"] = "X-Team: md; X-Site: lab"               # Preferences › AI › Apply
    panel.ask("after the header change")
    _wait(app, panel)
    assert len(made) == 2
    assert made[1]["provider"].client_options["default_headers"] == {"X-Team": "md", "X-Site": "lab"}
    assert len([m for m in panel.messages if m.role == "user"]) == 3
    assert "first" in panel._conv().agent.calls[0][1]          # the new agent got the conversation

    for key, value in [("llm.key_header", "api-key"), ("llm.base_url", "https://other.example.org/v1"),
                       ("llm.model", "local-model"), ("llm.timeout", 30.0), ("llm.stream", False)]:
        before = factory.connection()
        s[key] = value
        assert factory.connection() != before, key
    before = factory.connection()
    monkeypatch.setattr(credentials.keychain, "set_secret", lambda *a, **k: "keychain")
    credentials.save_api_key("sk-test-new-key-0000000000", provider="openai-compatible")
    assert factory.connection() != before                      # a new key needs a new client too
    panel.ask("after the key change")
    _wait(app, panel)
    assert len(made) == 3

def test_ai_chat_reads_only_allowed_folders_and_asks_for_hosts(app, monkeypatch, tmp_path):
    import types

    from ewald import settings
    from ewald.gui import ask_panel

    monkeypatch.setattr(ask_panel, "_default_agent", lambda p, ev, **kw: types.SimpleNamespace(toolset=types.SimpleNamespace()))
    s = settings.load()
    s["llm.read_folders"] = str(tmp_path)
    asked = []
    agent = ask_panel.agent_from_settings(lambda: s, confirm_host=lambda h: asked.append(h) or False)(None, None)
    access = agent.toolset.read_access
    assert access.folders == [os.path.realpath(str(tmp_path))]
    with pytest.raises(PermissionError):
        access.check("cluster:/scratch/XDATCAR")
    assert asked == ["cluster"]
    s["llm.confirm_hosts"] = False
    agent = ask_panel.agent_from_settings(lambda: s, confirm_host=lambda h: False)(None, None)
    agent.toolset.read_access.check("cluster:/scratch/XDATCAR")

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_window_asks_before_the_ai_connects_to_a_host(app, monkeypatch):
    from PySide6 import QtWidgets

    from ewald.gui.app import MainWindow

    w = MainWindow()
    try:
        answers = iter([QtWidgets.QMessageBox.Yes, QtWidgets.QMessageBox.No])
        monkeypatch.setattr(QtWidgets.QMessageBox, "exec", lambda self: next(answers))
        bridge = w.ask_panel.notebook_access(w.panel.notebook)   # each tab's chat has its own bridge
        assert bridge.confirm_host("cluster") is True
        assert bridge.confirm_host("other") is False
    finally:
        w.close()

class _FakeAgent:
    def __init__(self, pipeline, on_event):
        self.toolset = type("TS", (), {"pipeline": pipeline, "frame": 0, "selection": None})()
        self.on_event = on_event
        self.calls = []

    def ask_about_selection(self, question, indices, frame=None):
        self.calls.append(("selection", question, list(indices), frame))
        self.on_event("tool_call", {"name": "describe_selection", "input": {}})
        self.toolset.pipeline.modifiers.append(mods.CommonNeighborAnalysis())
        return f"{len(indices)} atoms: **fcc** neighbors"

    def ask(self, question):
        self.calls.append(("frame", question))
        return "the whole frame"

def _wait(app, panel):
    import time

    t = time.time()
    while panel.busy() and time.time() - t < 10:
        app.processEvents()
    app.processEvents()

def test_ask_panel_selection_and_frame(app, pipe):
    from ewald.gui.ask_panel import AskPanel

    ctx = {"indices": [3, 1]}
    agents = []
    panel = AskPanel(lambda: (pipe, 1, ctx["indices"]),
                     agent_factory=lambda p, ev: agents.append(_FakeAgent(p, ev)) or agents[-1])
    panel.update_selection()
    assert panel.selection_label.text() == "2 atoms selected"
    changed = []
    panel.pipelineChanged.connect(lambda: changed.append(1))
    panel.input.setPlainText("What are these?")
    panel.ask()
    _wait(app, panel)
    assert agents[0].calls == [("selection", "What are these?", [3, 1], 1)]
    text = panel.text()
    assert "What are these?" in text and "2 atoms: **fcc** neighbors" in text
    user, claude = panel.messages
    assert user.role == "user" and claude.role == "assistant"
    assert [chip.text() for chip in claude._chips] == ["✓ Used describe_selection"]
    assert changed == [1] and panel.ask_button.isEnabled() and panel.input.toPlainText() == ""

    ctx["indices"] = []
    panel.ask("And the frame?")
    _wait(app, panel)
    assert agents[0].calls[-1] == ("frame", "And the frame?") and len(agents) == 1   # same conversation
    panel.reset()
    assert panel.text() == "" and not panel.welcome.isHidden()

def test_ask_panel_sends_the_color_rule(app, pipe):
    """What the 3D view shows (how the atoms are colored) goes with a question when it changed."""
    from ewald.gui.ask_panel import AskPanel

    shown = {"text": "Atoms are colored by 'Structure Type' (from the CNA step): 1 FCC = #66ff66."}
    panel = AskPanel(lambda: (pipe, 0, []), agent_factory=lambda p, ev: _FakeAgent(p, ev),
                     view=lambda: shown["text"])
    first = panel._notebook_prompt("What do the colors mean?")
    assert first.startswith("The 3D view now shows: Atoms are colored by 'Structure Type'")
    assert panel._notebook_prompt("again") == "again"            # unchanged: not sent twice
    shown["text"] = "Atoms have their particle type colors: Cu #c88033."
    assert "particle type colors" in panel._notebook_prompt("and now?")
    # with Show the AI related steps on, each question also carries the steps matching its words
    panel.related = lambda: True
    asked = panel._notebook_prompt("count the Li hops between sites")
    assert "- `SiteHopping(" in asked and asked.endswith("count the Li hops between sites")

def test_ask_panel_without_claude(app, pipe):
    from ewald.gui.ask_panel import AskPanel

    def missing(p, ev):
        raise ModuleNotFoundError("No module named 'anthropic'")

    panel = AskPanel(lambda: (pipe, 0, []), agent_factory=missing)
    panel.ask("hello")
    assert "not available" in panel.text() and "Preferences › AI" in panel.text()
    assert not panel.busy()

def test_main_window_ask_uses_picks_and_selection(app, pipe):
    from ewald.gui.app import MainWindow

    w = MainWindow(pipe)
    w.viewport.set_tool("pick")
    w.viewport.add_pick(5)
    w.viewport.add_pick(7, extend=True)
    w.viewport.add_pick(9, extend=True)
    w.viewport.add_pick(7, extend=True)           # Shift+click again removes it
    assert w._ask_context() == (pipe, 0, [5, 9])
    assert "2 atoms picked" in w.pick_label.text() and w.ask_panel.selection_label.text() == "2 atoms selected"
    w.viewport.clear_picks()
    pipe.modifiers.append(mods.ExpressionSelection("Position.Z < 1"))
    w.recompute()
    assert len(w._ask_context()[2]) == int((w.data.positions[:, 2] < 1).sum()) > 0
    w.show()
    app.processEvents()
    shown = lambda wid: not wid.visibleRegion().isEmpty()  # noqa: E731
    assert shown(w.panel) and not shown(w.ask_dock)      # the AI chat side bar starts hidden
    w.ask_claude()
    app.processEvents()
    assert shown(w.ask_dock) and shown(w.panel)           # left of the notebook, not over it
    assert w.dockWidgetArea(w.ask_dock) == QtCore.Qt.LeftDockWidgetArea
    app.processEvents()
    a, n = w.ask_dock.geometry(), w.notebook_dock.geometry()
    assert a.center().x() < n.center().x() and a.top() == n.top()   # left of it, not stacked
    w.close()

def test_ai_chat_side_bar_sends_notebook_and_inserts_cells(app, pipe):
    from ewald.gui import ask_panel
    from ewald.gui.app import MainWindow

    agents = []

    class NotebookAgent(_FakeAgent):
        def ask(self, question):
            self.calls.append(("frame", question))
            return "Try this:\n\n```python\npipe.add(CoordinationAnalysis(cutoff=3.0))\n```\n\nand ```x``` inline."

    w = MainWindow(pipe)
    w.settings["llm.code_cells"] = "button"                # Preferences › AI › Code in answers
    w.ask_panel.agent_factory = lambda p, ev: agents.append(NotebookAgent(p, ev)) or agents[-1]
    act = w.activity_buttons["AI chat"]
    assert w.ask_dock.isHidden()
    act.trigger()                                          # the AI button in the activity bar
    assert not w.ask_dock.isHidden()
    w.ask_panel.ask("Add coordination")
    _wait(app, w.ask_panel)
    first = agents[0].calls[0][1]
    assert first.startswith("The notebook now reads:") and "pipe" in first and first.endswith("Add coordination")
    assert w.ask_panel.snippets == ["pipe.add(CoordinationAnalysis(cutoff=3.0))\n"]
    answer = w.ask_panel.messages[1]
    assert [b.insert_button is not None for b in answer.code_blocks] == [True]
    w.ask_panel.ask("Again")                               # unchanged notebook: not sent twice
    _wait(app, w.ask_panel)
    assert agents[0].calls[1][1] == "Again"

    view = w.panel.view
    n = len(view.notebook.cells)
    answer.code_blocks[0].insert_button.click()            # + Insert as cell under the code block
    assert len(view.notebook.cells) == n + 1
    assert any(c.source.strip() == "pipe.add(CoordinationAnalysis(cutoff=3.0))" for c in view.notebook.cells)
    assert not w.notebook_dock.isHidden()
    w.ask_panel.ask("And now?")                            # the notebook changed: sent again
    _wait(app, w.ask_panel)
    assert agents[0].calls[2][1].startswith("The notebook now reads:") and "cutoff=3.0" in agents[0].calls[2][1]
    assert ask_panel.code_blocks("a\n```py\nx = 1\n```\n```bash\nls\n```") == ["x = 1\n"]
    assert ask_panel.split_answer("a\n```bash\nls\n```\nb") == [("text", "", "a"), ("code", "bash", "ls\n"),
                                                                ("text", "", "b")]
    w.ask_panel.reset()
    w.ask_panel.starters[0].click()                        # a starter sends its question
    _wait(app, w.ask_panel)
    assert w.ask_panel.messages[0].text == ask_panel.STARTERS[0]

    w.settings["llm.code_cells"] = "insert"                # the default: code goes into the notebook at once
    assert view.undo() == "Insert cell"                    # (the button's cell would take the answer's code)
    n = len(view.notebook.cells)
    w.ask_panel.ask("Plot sin(x)")
    _wait(app, w.ask_panel)
    assert len(view.notebook.cells) == n + 1 and view.notebook.cells[-1].state == "new"   # inserted, not run
    assert view.notebook.cells[-1].source.strip() == "pipe.add(CoordinationAnalysis(cutoff=3.0))"
    assert w.ask_panel.messages[-1].code_blocks[0].insert_button.text() == "✓ Inserted"
    assert view.undo() == "Insert cell" and len(view.notebook.cells) == n
    w.settings["llm.run_cells"] = True                     # Let the AI run cells: the inserted code runs too
    w.ask_panel.ask("Plot sin(x)")
    _wait(app, w.ask_panel)
    for _ in range(400):
        app.processEvents()
        if view.notebook.cells[-1].state not in ("new", "running") and not view.running:
            break
        time.sleep(0.01)
    assert len(view.notebook.cells) == n + 1 and view.notebook.cells[-1].state == "ok"
    w.ask_panel.ask("Plot sin(x)")                         # the same step again: it goes into that cell
    _wait(app, w.ask_panel)
    for _ in range(400):
        app.processEvents()
        if not view.running:
            break
        time.sleep(0.01)
    assert len(view.notebook.cells) == n + 1 and view.notebook.cells[-1].state == "ok"
    w.close()

def test_ai_chat_edits_notebook_cells_from_its_thread(app, pipe):
    from ewald.gui.app import MainWindow
    from ewald.llm import Toolset

    results = {}

    class CellAgent:
        def __init__(self, pipeline, on_event):
            self.toolset = Toolset(pipeline)
            self.on_event = on_event

        def ask(self, question):   # runs on the chat's worker thread, like the real agent loop
            for name, args in self.script:
                results.setdefault(name, []).append(self.toolset.call(name, args))
            return "done"

    w = MainWindow(pipe)
    view = w.panel.view
    agent = CellAgent(pipe, None)
    w.ask_panel.agent_factory = lambda p, ev: agent
    agent.script = [("insert_cell", {"source": "x = 41 + 1"}), ("list_cells", {}), ("run_cell", {"index": -1})]
    w.ask_panel.ask("Add a cell")
    _wait(app, w.ask_panel)
    cell = view.notebook.cells[-1]
    assert cell.source == "x = 41 + 1" and cell.state == "new" and view.widget_for(cell) is not None
    assert not results["insert_cell"][0].is_error
    assert [c["first_line"] for c in results["list_cells"][0].content["cells"]][-1] == "x = 41 + 1"
    assert results["run_cell"][0].is_error and "not offered" in results["run_cell"][0].content
    assert "run_cell" not in [d["name"] for d in agent.toolset.definitions()]
    assert view.history.undo_label == "AI: insert cell"

    w.settings["llm.run_cells"] = True                    # Preferences › AI › Let the AI run cells
    agent.script = [("edit_cell", {"index": -1, "old_text": "41", "new_text": "40"}), ("run_cell", {"index": -1})]
    w.ask_panel.ask("Fix and run it")
    _wait(app, w.ask_panel)
    run = results["run_cell"][-1]
    assert not run.is_error and run.content["state"] == "ok" and view.notebook.namespace["x"] == 41
    assert view.notebook.cells[-1].source == "x = 40 + 1"
    assert view.undo() == "AI: edit cell"                   # each AI edit is one undo step (Ctrl+Z)
    assert view.notebook.cells[-1].source == "x = 41 + 1"
    w.close()

def test_ai_chat_tells_claude_about_the_notebook(app, monkeypatch):
    from ewald import settings
    from ewald.gui import ask_panel

    made = []
    monkeypatch.setattr(ask_panel, "_default_agent", lambda p, ev, **kw: made.append(kw))
    s = settings.Settings()
    ask_panel.agent_from_settings(lambda: s, notebook=True)(None, None)
    ask_panel.agent_from_settings(lambda: s)(None, None)
    assert "in place of the one cell that does the same job" in made[0]["system"] and "system" not in made[1]
    s["llm.code_cells"] = "button"
    ask_panel.agent_from_settings(lambda: s, notebook=True)(None, None)
    assert "Insert as notebook cell" in made[2]["system"]
    assert ask_panel.RUN_CELLS_NOTE[False] in made[0]["system"] and "(not run)" in made[0]["system"]
    s["llm.code_cells"] = "insert"
    s["llm.run_cells"] = True                              # Preferences › AI › Let the AI run cells
    factory = ask_panel.agent_from_settings(lambda: s, notebook=True)
    factory(None, None)
    assert ask_panel.RUN_CELLS_NOTE[True] in made[3]["system"] and "(and run)" in made[3]["system"]
    s["llm.run_cells"] = False                             # read again before every question
    assert ask_panel.RUN_CELLS_NOTE[False] in factory.system()

def test_ai_chat_does_not_insert_twice_when_the_model_wrote_cells(app, pipe):
    from ewald.gui.app import MainWindow

    class ToolAgent(_FakeAgent):
        def ask(self, question):
            self.on_event("tool_call", {"name": "insert_cell", "input": {}})
            return "I added this cell:\n\n```python\nx = 1\n```"

    w = MainWindow(pipe)
    w.ask_panel.agent_factory = lambda p, ev: ToolAgent(p, ev)
    n = len(w.panel.view.notebook.cells)
    w.ask_panel.ask("Add x")
    _wait(app, w.ask_panel)
    assert len(w.panel.view.notebook.cells) == n           # the tool call wrote it; the block only shows it
    w.close()

def test_ai_chat_links_the_cells_its_tools_wrote(app, pipe):
    """A tool that wrote a cell gets a link next to its chip ("Edited cell 2"): clicking it shows that
    notebook's tab and the cell (current, lit up), the link is saved with the chat (.ewd) and comes
    back, and a deleted cell's link is only a label."""
    from PySide6 import QtWidgets

    from ewald.gui.app import MainWindow
    from ewald.gui.ask_panel import Message
    from ewald.llm.notebook_tools import cell_summary
    from ewald.notebook_io import chat_messages

    w = MainWindow(pipe)
    view = w.panel.view
    target = view.add_cell("code", "x = 1")
    k = view.notebook.cells.index(target)
    summary = cell_summary(view.notebook, k)

    class ToolAgent(_FakeAgent):
        def ask(self, question):
            self.on_event("tool_call", {"name": "edit_cell", "input": {"index": k}})
            self.on_event("tool_result", {"name": "edit_cell", "result": {"edited": summary}})
            self.on_event("tool_call", {"name": "delete_cell", "input": {"index": 0}})
            self.on_event("tool_result", {"name": "delete_cell",
                                          "result": {"deleted": {"index": 0, "id": "gone"}, "cells": 3}})
            return "Done."

    w.ask_panel.agent_factory = lambda p, ev: ToolAgent(p, ev)
    w.ask_panel.ask("Change x")
    _wait(app, w.ask_panel)
    answer = w.ask_panel.messages[-1]
    links = answer.findChildren(QtWidgets.QToolButton, "chatCellLink")
    assert [b.text() for b in links] == [f"Edited cell {k + 1}", "Deleted cell 1"]
    assert links[0].isEnabled() and not links[1].isEnabled()
    saved = answer.to_dict()["cells"]
    assert saved[0] == {"step": 0, "id": target.id, "index": k, "verb": "Edited"} and saved[1]["step"] == 1

    other = w.panel.new_notebook()                      # the link leads back to the first tab
    w.ask_panel.sync()
    assert w.panel.view is other
    answer.cell_links[0].click()
    app.processEvents()
    assert w.panel.view is view and view.current is target
    assert view.widget_for(target).property("flash")

    entry = chat_messages([answer.to_dict(), {"role": "assistant", "text": "x",
                                              "cells": [{"step": -1, "index": 0, "verb": "Ran"}, "junk"]}])
    assert entry[0]["cells"] == saved and "cells" not in entry[1]
    again = Message.from_dict(entry[0])
    assert [b.text() for b in again.cell_links] == [f"Edited cell {k + 1}", "Deleted cell 1"]
    view.notebook.cells.remove(target)                  # gone since: a message instead of a jump
    w._show_ai_cell(view.notebook, target.id)
    w.close()

def test_ai_chat_stop_button_and_failed_cells_in_the_question(app, pipe):
    import threading

    from PySide6 import QtCore, QtGui

    from ewald.gui.app import MainWindow
    from ewald.llm.agent import Cancelled

    started, prompts = threading.Event(), []

    class SlowAgent(_FakeAgent):
        def ask(self, question, cancel=None):
            prompts.append(question)
            if question.endswith("slow"):
                started.set()
                cancel.wait(10)                       # the request on the wire, until Stop
                raise Cancelled("stopped")
            return "fast"

    w = MainWindow(pipe)
    w.settings["llm.code_cells"] = "button"
    panel = w.ask_panel
    panel.agent_factory = lambda p, ev: SlowAgent(p, ev)
    view = w.panel.view
    cell = view.add_cell("code", "1 / 0")
    view.run(cell)
    view.wait()
    panel.ask("slow")
    assert started.wait(5) and panel.busy() and panel.ask_button.toolTip() == "Stop (Esc)"
    assert "These notebook cells failed" in prompts[0] and "ZeroDivisionError" in prompts[0]
    esc = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Escape, QtCore.Qt.NoModifier)
    app.sendEvent(panel.input, esc)                    # Esc stops, like the Stop button
    assert not panel.busy() and panel.ask_button.toolTip() == "Send (Enter)"
    assert panel.messages[-1].text == "*Stopped.*"
    assert panel._conv().access._stopped               # a cell its run_cell waited for is interrupted
    panel.ask("again")                                 # the chat is free at once
    _wait(app, panel)
    assert panel.messages[-1].text == "fast"
    assert not panel._conv().access._stopped           # and the next answer may run cells
    assert "ZeroDivisionError" in prompts[1]           # the stopped question's context is sent again
    view.notebook.cells.remove(cell)
    panel.ask("and now")
    _wait(app, panel)
    assert "no longer show errors" in prompts[2]
    for worker in panel._stopped:
        worker.wait(5000)
    w.close()

def test_ai_chat_is_busy_until_its_answer_is_shown(app, pipe):
    """The worker thread ends before its answer reaches the GUI thread: the chat stays busy until
    the answer is shown, so a question sent in between does not get that answer in its bubble;
    a closed notebook's chat ignores an answer still on its way."""
    from ewald.gui.app import MainWindow

    w = MainWindow(pipe)
    panel = w.ask_panel
    panel.agent_factory = lambda p, ev: _FakeAgent(p, ev)
    panel.ask("first")
    conv = panel._conv()
    conv.worker.wait(5000)                     # the thread is done, its answer not delivered yet
    assert panel.busy()
    n = len(panel.messages)
    panel.ask("second")                        # refused, as while the answer is on its way
    assert len(panel.messages) == n
    _wait(app, panel)
    assert not panel.busy() and panel.messages[-1].text == "the whole frame"
    panel.ask("third")
    conv.worker.wait(5000)
    panel.stop()                               # Stop after the thread ended: the chat is free again
    assert not panel.busy() and panel.messages[-1].text == "*Stopped.*"
    app.processEvents()                        # the third answer, still queued, is dropped
    assert panel.messages[-1].text == "*Stopped.*"
    panel.ask("fourth")
    conv.worker.wait(5000)
    panel._drop(conv)                          # its notebook closed before the answer arrived
    app.processEvents()
    assert conv.pending is None and conv.dropped
    w.close()

def test_ai_chat_streams_the_answer(app, pipe):
    """A streaming agent's text shows while it arrives; the text of a round that went on with a tool
    stays above the tool's chip, and the final answer replaces the streamed one."""
    import threading
    import time

    from PySide6 import QtWidgets

    from ewald.gui.ask_panel import AskPanel

    go = threading.Event()

    class StreamingAgent(_FakeAgent):
        def ask(self, question):
            for piece in ("Let me ", "look."):
                self.on_event("text", piece)
            self.on_event("tool_call", {"name": "describe_frame", "input": {}})
            self.on_event("text", "It is ")
            go.wait(5)                                 # the rest of the answer is still on its way
            self.on_event("text", "fcc.")
            return "It is fcc."

    panel = AskPanel(lambda: (pipe, 0, []), agent_factory=lambda p, ev: StreamingAgent(p, ev))
    panel.ask("What is it?")
    answer = panel.messages[-1]
    t = time.time()
    while (answer.live is None or answer.live.text() != "It is ") and time.time() - t < 5:
        app.processEvents()
    assert answer.live.text() == "It is " and panel.busy()   # streamed so far, drawn as it came
    narration = answer.findChildren(QtWidgets.QLabel, "chatNarration")
    assert [n.text() for n in narration] == ["Let me look."]
    go.set()
    _wait(app, panel)
    assert answer.live is None and answer.text == "It is fcc." and answer.tools == ["describe_frame"]
    texts = [lb.text() for lb in answer.findChildren(QtWidgets.QLabel, "chatText")]
    assert texts == ["It is fcc."] and answer.to_dict()["tools"] == ["describe_frame"]

def test_ai_chat_shows_a_long_answer_whole(app):
    """A long Markdown answer (lists, a table, inline code) is as tall as its text: a live model's
    answer was cut off after a few paragraphs, with blank space below."""
    from PySide6 import QtWidgets

    from ewald.gui.ask_panel import Message

    rows = "\n".join(f"| {k} | {k * 0.37:.2f} | {k * 1.1:.2f} |" for k in range(15))
    text = ("**Barrier: 0.325 eV.** " + "The atom that moves is Fe id 8. " * 8 + "\n\n**Steps**\n"
            + "".join(f"- **Cell {k}:** `ExpressionSelection(\"(ParticleIdentifier == 8)\")` and more words\n"
                      for k in range(8))
            + "\n| id | a | b |\n|---|---|---|\n" + rows + "\n\n**Last line.**")
    area = QtWidgets.QScrollArea(widgetResizable=True)
    inner = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(inner)
    area.setWidget(inner)
    m = Message("assistant")
    lay.addWidget(m)
    lay.addStretch()
    area.resize(300, 600)
    area.show()
    m.set_answer(text)
    for _ in range(50):
        app.processEvents()
    label = next(lb for lb in m.findChildren(QtWidgets.QLabel, "chatText") if "Last line" in lb.text())
    assert label.height() >= label.heightForWidth(label.width()) > 0
    area.close()

def test_ai_chat_per_notebook_tab(app, pipe):
    """Each notebook tab has its own chat: switching tabs shows that tab's messages, an answer still
    on its way lands in its own tab's chat, the messages are kept on the notebook (saved in .ewd), and
    a notebook opened with a saved chat shows it and sends it with the next question, unless the
    notebook is not trusted."""
    import threading
    import time

    from ewald.gui.app import MainWindow
    from ewald.notebook import Notebook

    release, asked = threading.Event(), []

    class TabAgent(_FakeAgent):
        def ask(self, question):
            asked.append(question)
            if question.endswith("slow"):
                release.wait(5)
            return f"answer to {question.splitlines()[-1]}"

    w = MainWindow(pipe)
    w.settings["llm.code_cells"] = "button"
    panel = w.ask_panel
    panel.agent_factory = lambda p, ev: TabAgent(p, ev)
    first = w.panel.view
    panel.ask("about the first")
    _wait(app, panel)
    assert [m.text for m in panel.messages] == ["about the first", "answer to about the first"]
    assert [m["role"] for m in first.notebook.chat] == ["user", "assistant"]

    second = w.panel.new_notebook()
    app.processEvents()
    assert panel.conversation.key is second.notebook and panel.messages == [] and not panel.welcome.isHidden()
    panel.ask("slow")
    assert panel.busy()
    w.panel.tabs.setCurrentWidget(first)               # the answer keeps coming in the background
    app.processEvents()
    assert [m.text for m in panel.messages][-1] == "answer to about the first" and not panel.busy()
    assert panel.ask_button.toolTip() == "Send (Enter)"
    release.set()
    t = time.time()
    while second.notebook.chat[-1:] != [{"role": "assistant", "text": "answer to slow", "author": "AI"}] \
            and time.time() - t < 5:
        app.processEvents()
    assert second.notebook.chat[-1]["text"] == "answer to slow" and len(first.notebook.chat) == 2
    w.panel.tabs.setCurrentWidget(second)
    app.processEvents()
    assert [m.text for m in panel.messages] == ["slow", "answer to slow"]
    panel.reset()                                      # New chat empties this tab's chat only
    assert second.notebook.chat == [] and len(first.notebook.chat) == 2

    saved = [{"role": "user", "text": "What is the CN?"},
             {"role": "assistant", "text": "**12** for all atoms.", "author": "Claude", "tools": ["describe_frame"]}]
    for restricted in (True, False):
        nb = Notebook.from_py("# %%\nx = 1\n", name=f"saved {restricted}")
        nb.chat, nb.restricted = [dict(m) for m in saved], restricted
        view = w.panel.add_notebook(nb)
        w.panel.tabs.setCurrentWidget(view)
        app.processEvents()
        msgs = panel.messages
        assert [m.text for m in msgs[:2]] == ["What is the CN?", "**12** for all atoms."]
        assert msgs[1].tools == ["describe_frame"] and msgs[2].role == "note"
        assert ("once the notebook is trusted" in msgs[2].text) == restricted
        panel.ask("And the bonds?")
        _wait(app, panel)
        assert ("<earlier_chat>" in asked[-1]) == (not restricted)
        if not restricted:
            assert "User: What is the CN?" in asked[-1] and "You (after running describe_frame): **12**" in asked[-1]
            panel.ask("More")                          # the agent has it now: not sent twice
            _wait(app, panel)
            assert "<earlier_chat>" not in asked[-1]
        assert nb.chat[:2] == saved and nb.chat[-1]["role"] == "assistant"
    n = len(panel._conversations)
    w.panel.close_tab(w.panel.tabs.indexOf(view))     # a closed tab's chat is forgotten
    app.processEvents()
    assert len(panel._conversations) == n - 1 and panel.conversation.key is not nb
    w.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_ai_chat_tabs_follow_the_notebook_tabs(app, pipe):
    """The AI chat side bar's title bar is a tab row with the notebook tabs (D94): the same names
    and order, the same current tab from either row, a dot where a notebook has a chat (another
    while an answer is on its way, which also marks the notebook tab), renames, moves and closes
    followed."""
    import threading

    from ewald.gui.app import MainWindow

    release = threading.Event()

    class SlowAgent(_FakeAgent):
        def ask(self, question):
            release.wait(5)
            return "done"

    w = MainWindow(pipe)
    w.settings["llm.code_cells"] = "button"
    panel, tabs = w.ask_panel, w.panel.tabs
    panel.agent_factory = lambda p, ev: SlowAgent(p, ev)
    assert w.ask_dock.titleBarWidget().embedded is panel.tabs
    first = w.panel.view
    second = w.panel.new_notebook()
    third = w.panel.new_notebook()
    app.processEvents()
    bar = panel.tabs.bar
    names = lambda: [bar.tabText(i) for i in range(bar.count())]  # noqa: E731
    assert names() == [v.notebook.name for v in (first, second, third)] and bar.currentIndex() == 2
    assert panel.tabs.title.isHidden()

    bar.setCurrentIndex(0)                       # a chat tab shows its notebook, and its chat
    app.processEvents()
    assert w.panel.view is first and panel.conversation.key is first.notebook
    tabs.setCurrentWidget(second)                # a notebook tab moves the chat tab
    app.processEvents()
    assert bar.currentIndex() == 1 and panel.conversation.key is second.notebook

    assert [panel.chat_mark(v.notebook) for v in (first, second, third)] == [None, None, None]
    panel.ask("slow")
    app.processEvents()
    assert panel.chat_mark(second.notebook) == "answering" and not bar.tabIcon(1).isNull()
    assert tabs.tabBar().tabData(1) == "ai" and not tabs.tabBar().tabIcon(1).isNull()
    assert bar.tabIcon(0).isNull()
    release.set()
    _wait(app, panel)
    assert panel.chat_mark(second.notebook) == "chat" and not bar.tabIcon(1).isNull()
    assert tabs.tabBar().tabData(1) is None and tabs.tabBar().tabIcon(1).isNull()

    third.notebook.name = "renamed"              # renames (the unsaved mark stays off the chat tab)
    third.notebook.dirty = True
    w.panel._retitle(third)
    app.processEvents()
    assert names()[2] == "renamed"
    tabs.tabBar().moveTab(0, 2)                  # moves
    app.processEvents()
    assert names() == [v.notebook.name for v in w.panel.views()]
    assert bar.currentIndex() == tabs.currentIndex()
    for _ in range(3):                           # closes; with none left the row shows the panel name
        w.panel.close_tab(0)
        app.processEvents()
    assert names() == [] and not panel.tabs.title.isHidden()
    w.close()

@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="main window needs an X display with OpenGL (xvfb-run)")
def test_ai_chat_new_chat_keeps_the_old_one_in_history(app, pipe):
    """New chat puts the chat into the notebook's earlier chats (``Notebook.chats``, saved in .ewd);
    History opens one again (the current one takes its place), Delete this chat throws the current
    one away; History and New chat sit in the chat tab row, the pick line above the input (D95)."""
    from ewald.gui.app import MainWindow

    asked = []

    class Agent(_FakeAgent):
        def ask(self, question):
            asked.append(question)
            return f"answer to {question.splitlines()[-1]}"

    w = MainWindow(pipe)
    w.settings["llm.code_cells"] = "button"
    panel = w.ask_panel
    panel.agent_factory = lambda p, ev: Agent(p, ev)
    nb = w.panel.view.notebook
    row = panel.tabs.layout()
    assert {row.itemAt(i).widget() for i in range(row.count())} >= {panel.history_button, panel.new_button}
    panel.reset()                                      # nothing to keep
    assert nb.chats == []
    panel.ask("first question")
    _wait(app, panel)
    panel.new_button.click()
    assert panel.messages == [] and nb.chat == []
    assert [c["title"] for c in nb.chats] == ["first question"] and len(nb.chats[0]["messages"]) == 2
    panel.ask("second question")
    _wait(app, panel)
    menu = panel.history_menu()
    texts = [a.text() for a in menu.actions() if a.text() and not a.isSeparator()]
    assert texts[0] == "second question" and texts[1].startswith("first question\t")
    assert texts[-1] == "Delete this chat"

    panel.open_chat(0)                                 # back to the first; the second is kept
    assert [m.text for m in panel.messages] == ["first question", "answer to first question"]
    assert nb.chat[0]["text"] == "first question" and [c["title"] for c in nb.chats] == ["second question"]
    panel.ask("more")                                  # a new agent: it gets the chat as a transcript
    _wait(app, panel)
    assert "<earlier_chat>" in asked[-1] and "User: first question" in asked[-1]
    panel.delete_chat()                                # gone, not into the history
    assert panel.messages == [] and nb.chat == [] and [c["title"] for c in nb.chats] == ["second question"]
    w.close()

def test_notebook_follows_the_ai_cells_without_jumping(app, pipe):
    """While the AI chat works on cells the notebook does not hop: reading never scrolls, a
    rewritten cell keeps the focus where it was (it used to pass from cell to cell, scrolling to
    each), a written cell off screen is scrolled to until you scroll yourself, then a pill points
    at it; Preferences › AI › Follow the AI's cells: end scrolls once at the end, never not at all."""
    from PySide6 import QtWidgets

    from ewald.gui.app import MainWindow
    from ewald.llm.tools import Toolset

    def settle():
        for _ in range(5):
            app.processEvents()

    w = MainWindow(pipe)
    w.resize(1200, 700)
    w.show()
    view = w.panel.view
    for i in range(25):
        view.add_cell("code", f"x{i} = {i}")
    settle()
    nb, bar, follow = view.notebook, view.scroll.verticalScrollBar(), view.ai_follow
    assert bar.maximum() > 0
    ts = Toolset(None, notebook=w.ask_panel.notebook_access(nb))
    first = nb.cells[1]
    w.activateWindow()
    view.reveal(first)                                     # the keyboard is on a cell
    bar.setValue(0)
    settle()
    moves = []
    bar.valueChanged.connect(moves.append)

    def edit(k):
        moves.append("edit")    # every edit writes new source
        ts.call("edit_cell", {"index": k, "source": f"y = {len(moves)}", "run": False})
        settle()
        return nb.cells[k]

    w._ai_answer(nb, True)
    ts.call("list_cells", {})
    ts.call("read_cell", {"index": len(nb.cells) - 1})
    edit(2)                                                # on screen: nothing moves
    assert moves == ["edit"] and not follow.pill.isVisible()
    focused = QtWidgets.QApplication.focusWidget()
    if focused is not None:                                # the window has the keyboard (an X server)
        assert view.widget_for(first) in (focused, focused.parentWidget())
    far = edit(len(nb.cells) - 3)                          # off screen: shown
    assert bar.value() > 0 and follow.visible(far) and not follow.pill.isVisible()
    bar.triggerAction(QtWidgets.QAbstractSlider.SliderToMinimum)   # you scroll back up
    settle()
    last = edit(len(nb.cells) - 2)
    assert bar.value() == 0 and follow.pill.isVisible()
    assert follow.pill.text() == f"AI is on cell {len(nb.cells) - 1}"
    w._ai_answer(nb, False)
    assert follow.pill.text() == f"AI edited cell {len(nb.cells) - 1}"
    follow.pill.click()
    settle()
    assert follow.visible(last) and not follow.pill.isVisible() and view.current is last

    w.settings["llm.follow_cells"] = "end"
    bar.setValue(0)
    w._ai_answer(nb, True)
    cell = edit(len(nb.cells) - 1)
    assert bar.value() == 0
    w._ai_answer(nb, False)
    settle()
    assert follow.visible(cell) and bar.value() > 0

    w.settings["llm.follow_cells"] = "never"
    bar.setValue(0)
    w._ai_answer(nb, True)
    edit(len(nb.cells) - 1)
    w._ai_answer(nb, False)
    settle()
    assert bar.value() == 0 and follow.pill.isVisible()
    w.close()


class _FailingAgent(_FakeAgent):
    def ask(self, question):
        from ewald.llm.tools import ToolResult

        self.on_event("tool_call", {"name": "insert_cell", "input": {}})
        self.on_event("tool_result", {"name": "insert_cell", "result": ToolResult(
            {"inserted": {"index": 2, "id": "c1"}, "run": {"ok": False, "outputs": [
                {"kind": "error", "text": "----> 1 t = data.tables['msd']\nKeyError: 'msd'"}]}}, is_error=True)})
        self.on_event("tool_call", {"name": "run_cell", "input": {}})
        self.on_event("tool_result", {"name": "run_cell", "result": ToolResult({"ok": True, "index": 2, "id": "c1"})})
        return "fixed it"


def test_ask_panel_marks_failed_tools(app, pipe):
    """A tool that failed says so in the chat (its error in the tooltip), next to the cell it wrote;
    the tools after it still read as used."""
    from ewald.gui.ask_panel import AskPanel, tool_error_summary

    panel = AskPanel(lambda: (pipe, 0, []), agent_factory=lambda p, ev: _FailingAgent(p, ev))
    panel.ask("Plot the MSD")
    _wait(app, panel)
    answer = panel.messages[-1]
    failed, ran = answer._chips
    assert failed.text() == "✗ Cell 3 failed: KeyError" and failed.toolTip() == "KeyError: 'msd'"   # the reader's words
    assert not failed.isHidden() and ran.isHidden()      # the failed chip stays beside its cell's link
    assert failed.property("failed") is True and not ran.property("failed")   # red text in the theme (D115)
    from ewald.gui import theme

    assert 'QLabel#chatStep[failed="true"]' in theme.stylesheet()
    assert [link.text() for link in answer.cell_links] == ["Inserted and ran cell 3", "Ran cell 3"]
    assert answer.failed_tools == [{"tool": "insert_cell", "error": "KeyError: 'msd'"}]
    assert tool_error_summary("unknown tool 'show'; available: a") == "unknown tool 'show'; available: a"
    assert tool_error_summary("x" * 400).endswith("…") and len(tool_error_summary("x" * 400)) == 300
    from ewald.gui.ask_panel import failed_chip_text

    assert failed_chip_text("show", "unknown tool 'show'", []) == "✗ show failed"       # no cell: the tool's name
    assert failed_chip_text("run_cell", "something odd", [{"index": 0}]) == "✗ Cell 1 failed"
    assert failed_chip_text("run_cell", "numpy.linalg.LinAlgError: Singular", [{"index": 4}]) == "✗ Cell 5 failed: LinAlgError"


def test_ask_panel_chips_wrap_and_lists_are_indented_16_px(app, pipe):
    """In a narrow chat the chips of one tool go onto further lines instead of being cut off, and
    a list in an answer is indented by 16 px, not Qt's 40."""
    from ewald.gui import ask_panel
    from ewald.gui.ask_panel import AskPanel

    panel = AskPanel(lambda: (pipe, 0, []), agent_factory=lambda p, ev: _FailingAgent(p, ev))
    panel.resize(260, 600)
    panel.show()
    panel.ask("Plot the MSD")
    _wait(app, panel)
    for _ in range(5):
        app.processEvents()
    answer = panel.messages[-1]
    failed, link = answer._chips[0], answer.cell_links[0]
    row = answer._rows[0]
    assert failed.parentWidget() is row and link.parentWidget() is row
    assert failed.width() >= failed.sizeHint().width() or failed.width() >= row.width() - 1     # not cut
    assert link.geometry().top() >= failed.geometry().bottom()                                  # wrapped below
    label = ask_panel._markdown_label("- one\n- two")
    docs = label.findChildren(QtGui.QTextDocument)
    assert docs and all(d.indentWidth() == ask_panel.LIST_INDENT == 16 for d in docs)
    panel.close()
