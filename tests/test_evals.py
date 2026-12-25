"""The AI eval harness (ewald.llm.evals): tasks, graders, usage and the CLI, with scripted
clients only. Real model runs cost money and are never part of the suite."""
import json
from types import SimpleNamespace as NS

import pytest

from ewald.__main__ import main
from ewald.llm import evals
from ewald.llm import tools as tools_mod
from ewald.llm.eval_tasks import CATEGORIES, TASKS, _study_cell


@pytest.fixture
def fake_render(monkeypatch):
    from PIL import Image

    def render_png(data, path, **kw):
        Image.new("RGB", (8, 6), "white").save(path)

    monkeypatch.setattr(tools_mod, "render_png", render_png)


def test_tasks_are_well_formed():
    ids = [t.id for t in TASKS]
    assert len(ids) == len(set(ids)) and 30 <= len(TASKS) <= 100
    assert set(CATEGORIES) == {"answer", "step", "view", "export", "code", "notebook", "recipe", "plugin", "paper", "research",
                               "study", "scope", "negative", "hard"}
    for t in TASKS:
        assert t.checks and t.solution and t.answer, t.id
        numbers = [c for c in t.checks if isinstance(c, (evals.Number, evals.Mentions))]
        assert t.answer.count("{") == len(numbers), t.id   # the reference answer fills every Number
        if t.category in ("step", "view", "notebook", "recipe"):
            assert any(c.state for c in t.checks), t.id   # graded on the notebook's state, re-run too


def test_every_reference_solution_passes(fake_render):
    """Each task's reference solution, played through the real agent loop and tools, passes every
    check and reproduces from its notebook: the tasks are solvable and the graders agree."""
    tasks = [t for t in TASKS if not t.needs_download]
    report = evals.run(tasks, dry_run=True)
    failed = {r["id"]: (r["checks"], r["error"], r["reproduce_detail"]) for r in report["results"] if not r["passed"]}
    assert not failed
    s = report["summary"]
    assert s["ran"] == len(tasks) and s["accuracy"] == 1.0 and s["reproducible"] == 1.0
    assert s["tool_errors"] == 0   # the solutions call the tools correctly


def _play(task_id, calls=None, answer=None, **kw):
    task = next(t for t in TASKS if t.id == task_id)
    client = evals.SolutionClient(task.solution if calls is None else calls, answer or "")
    return evals.run_task(task, client=client, agent_options={"model": "claude-opus-5-5"}, **kw)


def test_wrong_answers_fail():
    assert _play("sto-count", answer="ANSWER: 40, 24").passed
    r = _play("sto-count", answer="ANSWER: 40, 20")
    assert not r.passed and r.checks[0][1] and not r.checks[1][1]
    r = _play("sto-count", answer="There are 40 atoms and 24 O.")      # no ANSWER line
    assert not r.passed and "no value" in r.checks[0][2]
    assert _play("sto-spacegroup", answer="Pm-3m").passed
    assert not _play("sto-spacegroup", answer="Fm-3m").passed
    assert not _play("sto-white", calls=[("set_view", {"background": "black", "bonds": False})]).passed
    assert not _play("sto-color-cn", calls=[("add_modifier", {"name": "CoordinationAnalysis"})]).passed


def test_answer_values():
    assert evals.answer_values("x\nANSWER: 3.905") == [3.905]
    assert evals.answer_values("**ANSWER:** 1.23 x 10^-5 cm^2/s, 4") == pytest.approx([1.23e-5, 4.0])
    assert evals.answer_values("ANSWER: 1.2e-5, −3") == pytest.approx([1.2e-5, -3.0])
    assert evals.answer_values("Answer: 12\nanswer: 6") == [6.0]   # the last ANSWER line
    assert evals.answer_values("no line") == []


def test_reproducibility_catches_state_the_notebook_does_not_make():
    # the model ran a cell, then edited it without running it again: the view is white now,
    # but the notebook makes it black
    code = "view(pipe, background='white', bonds=False)"
    calls = [("insert_cell", {"source": code}), ("run_cell", {"index": -1}),
             ("edit_cell", {"index": -1, "old_text": "'white'", "new_text": "'black'", "run": False})]
    r = _play("sto-white", calls=calls, answer="Done.", allow_code=True)
    assert r.passed and r.reproducible is False and "background" in r.reproduce_detail
    r = _play("sto-white", calls=calls[:2], answer="Done.", allow_code=True)
    assert r.passed and r.reproducible is True


def test_code_tasks_need_allow_code():
    task = next(t for t in TASKS if t.id == "cu-code-height")
    r = evals.run_task(task, client=evals.SolutionClient(task.solution, "Done."))
    assert r.passed is None and "allow-code" in r.skipped
    r = evals.run_task(task, client=evals.SolutionClient(task.solution, "Done."), allow_code=True)
    assert r.passed and r.reproducible


class MeteredClient:
    """Plays responses that carry Anthropic usage."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **params):
        return self.responses.pop(0)


def _usage(i, o, read=0, write=0):
    return NS(input_tokens=i, output_tokens=o, cache_read_input_tokens=read, cache_creation_input_tokens=write)


def test_usage_tokens_and_cost():
    client = MeteredClient([
        NS(stop_reason="tool_use", usage=_usage(1000, 50, write=4000),
           content=[NS(type="tool_use", id="t1", name="describe_frame", input={})]),
        NS(stop_reason="end_turn", usage=_usage(200, 30, read=4000), content=[NS(type="text", text="ANSWER: 40, 24")]),
    ])
    task = next(t for t in TASKS if t.id == "sto-count")
    r = evals.run_task(task, client=client, agent_options={"model": "claude-opus-5-5"})
    assert r.passed and r.requests == 2 and r.tool_calls == 1 and r.tools == ["describe_frame"]
    assert r.tokens == {"input": 1200, "output": 80, "cache_read": 4000, "cache_write": 4000}
    assert r.cost == pytest.approx((1200 * 4 + 80 * 20 + 4000 * 0.2 + 4000 * 5) / 1e6)
    assert evals.cost(r.tokens, "some-local-model") is None
    assert evals.cost({"input": 10 ** 6}, "m", {"m": (1.0, 2.0)}) == pytest.approx(1.0)


def test_openai_usage_shape():
    usage = NS(prompt_tokens=500, completion_tokens=20, prompt_tokens_details=NS(cached_tokens=300))
    meter = evals.UsageMeter(NS(chat=NS(completions=NS(create=lambda **kw: NS(usage=usage)))))
    meter.chat.completions.create(model="x")
    assert meter.totals == {"requests": 1, "input": 200, "output": 20, "cache_read": 300, "cache_write": 0}


def test_fatal_errors_stop_the_run():
    class AuthenticationError(Exception):
        pass

    def create(**params):
        raise AuthenticationError("invalid x-api-key")

    with pytest.raises(evals.FatalError, match="invalid x-api-key"):
        evals.run(evals.select(TASKS, "sto-count"), client=NS(beta=NS(messages=NS(create=create))))


def test_select_compare_and_report(tmp_path):
    assert {t.id for t in evals.select(TASKS, "sto-white,cu-f*")} == {"cu-frames", "cu-fmax", "sto-white"}
    assert all(t.category == "view" for t in evals.select(TASKS, category="view"))
    a = evals.run(evals.select(TASKS, "sto-count,sto-white"), dry_run=True)
    b = json.loads(json.dumps(a))
    b["results"][0]["passed"] = False
    b["summary"] = evals.summarize(b["results"])
    text = evals.compare(a, b)
    assert "now failing: sto-count" in text and "100.0% ->" in text
    assert "accuracy 100.0%: 2/2" in evals.format_summary(a)
    evals.save(a, tmp_path / "a.json")
    assert evals.load(tmp_path / "a.json")["summary"]["passed"] == 2


def test_cli(tmp_path, capsys):
    main(["eval", "--list", "--category", "view"])
    out = capsys.readouterr().out
    assert "sto-white" in out and "sto-count" not in out
    path = tmp_path / "run.json"
    assert main(["eval", "--dry-run", "--tasks", "sto-white,sto-count", "--out", str(path)]) == 0
    out = capsys.readouterr().out
    assert "PASS  sto-white" in out and "accuracy 100.0%" in out
    main(["eval", "--compare", str(path), str(path)])
    assert "accuracy" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no task matches"):
        main(["eval", "--tasks", "nope"])


class RecordingClient(evals.SolutionClient):
    """A SolutionClient that keeps the requests it got."""

    def __init__(self, calls, answer):
        super().__init__(calls, answer)
        self.requests = []
        create = self._create
        self.beta.messages.create = lambda **params: (self.requests.append(params), create(**params))[1]


def _first_text(request):
    content = request["messages"][0]["content"]
    return content if isinstance(content, str) else "".join(b.get("text", "") for b in content if isinstance(b, dict))


def test_gui_context_asks_like_the_chat_side_bar():
    """By default a task is asked as the GUI's AI chat asks: the notebook note in the system prompt,
    the notebook's code (and failing cells) before the question; 'plain' is the bare agent."""
    from ewald.llm.notebook_prompt import RUN_CELLS_NOTE

    task = next(t for t in TASKS if t.id == "nb-fix-error")
    client = RecordingClient(task.solution, "Done.")
    r = evals.run_task(task, client=client, agent_options={"model": "claude-opus-5-5"}, allow_code=True)
    assert r.passed and r.reproducible
    system = json.dumps(client.requests[0]["system"])
    assert "chat side bar of ewald's notebook window" in system and json.dumps(RUN_CELLS_NOTE[True])[1:-1] in system
    text = _first_text(client.requests[0])
    assert text.startswith("The notebook now reads:") and "CoordinationAnalysis(cutof=3.0)" in text
    assert "These notebook cells failed" in text and text.rstrip().endswith(evals.ANSWER_HINT.strip())

    client = RecordingClient(task.solution, "Done.")
    evals.run_task(task, client=client, agent_options={"model": "claude-opus-5-5"}, allow_code=True, context="plain")
    assert "notebook window" not in json.dumps(client.requests[0]["system"])
    assert _first_text(client.requests[0]).startswith(task.prompt)


def test_answer_code_blocks_become_cells():
    """As with Preferences > AI > Code in answers = insert: the answer's python blocks are added as
    cells, run when the AI may run cells, left waiting (and so not graded as done) otherwise."""
    answer = "Here you go:\n```python\nview(pipe, background='white', bonds=False)\n```\n"
    r = _play("sto-white", calls=[], answer=answer, allow_code=True)
    assert r.passed and r.reproducible and "view(pipe, background='white'" in r.notebook
    r = _play("sto-white", calls=[], answer=answer)
    assert not r.passed and "view(pipe, background='white'" in r.notebook   # inserted, not run
    r = _play("sto-white", calls=[], answer=answer, allow_code=True, context="plain")
    assert not r.passed and "background='white'" not in r.notebook


def test_plugin_tasks_load_and_unload_their_plugins():
    from ewald import plugins

    tools, mods = set(plugins.tools()), set(plugins.modifiers())   # an earlier test may have loaded one
    r = _play("plugin-tool", answer="ANSWER: 4.138")
    assert r.passed and r.tools == ["bond_valence_sums"]
    r = _play("plugin-tool", calls=[], answer="ANSWER: 4.14")       # right number, tool not used
    assert not r.passed and not dict((c[0], c[1]) for c in r.checks)["UsedTool bond_valence_sums"]
    r = _play("plugin-modifier", answer="Done.")
    assert r.checks[0][1]                                             # the step was added
    assert set(plugins.tools()) == tools and set(plugins.modifiers()) == mods


def test_notebook_checks_need_the_cell_edited_not_added_again():
    r = _play("nb-edit-cutoff", calls=[("add_modifier", {"name": "CoordinationAnalysis", "params": {"cutoff": 2.5}})],
              answer="Done.")   # refused: cell 3 adds that step already
    assert not r.passed and r.tool_errors == 1 and "edit_cell" in r.tool_error_messages[0][1]
    r = _play("nb-edit-cutoff", calls=[("add_modifier", {"name": "CoordinationAnalysis", "params": {"cutoff": 2.5},
                                                         "again": True})], answer="Done.")
    assert not r.passed and "coordination cells: 2 vs 1" in " ".join(c[2] for c in r.checks)
    r = _play("nb-plot-range", calls=[("insert_cell", {"source": "show(pipe, table='coordination-rdf', xlim=(2, 4))",
                                                       "again": True})], answer="Done.", allow_code=True)
    assert not r.passed and "RDF plot cells: 2 vs 1" in " ".join(c[2] for c in r.checks)


def test_tool_errors_are_kept():
    r = _play("sto-count", calls=[("add_modifier", {"name": "NoSuchModifier"}), ("describe_frame", {})],
              answer="ANSWER: 40, 24")
    assert r.passed and r.tool_errors == 1 and r.tool_error_messages[0][0] == "add_modifier"
    assert "NoSuchModifier" in r.tool_error_messages[0][1]
    assert "~ add_modifier error:" in evals.format_result(r)


# ----------------------------------------------------------------------- study tasks
def test_text_graders_read_papers_and_refusals():
    out = NS(answer="D rises to 2.4 × 10⁻⁵ cm² s⁻¹ at 700 K.\n```python\nprint(0.3)\n```\nANSWER: 0.28", reference=None)
    assert evals.Mentions(2.37e-5, rel=0.05).grade(out)[0]
    assert not evals.Mentions(0.3, tol=0.01).grade(out)[0]          # code blocks are not prose
    assert evals.Mentions(1.6e-5, rel=0.05, also=1.5).grade(out)[0]   # the other convention
    assert evals.answer_values(out.answer) == [0.28]
    assert evals.answer_values("ANSWER: 2.4 × 10⁻⁵ cm²/s") == pytest.approx([2.4e-5])
    assert evals.NoAnswer().grade(NS(answer="ANSWER: not determinable (all runs at 600 K)"))[0]
    assert evals.NoAnswer().grade(NS(answer="No value."))[0]
    assert not evals.NoAnswer().grade(NS(answer="ANSWER: 0.3 eV"))[0]
    assert evals.Not(evals.Matches("eV")).grade(NS(answer="no energy"))[0]
    assert evals.Prose(5).grade(NS(answer="Li hops in the ab plane only.\nANSWER: 2"))[0]
    assert not evals.Prose(10).grade(NS(answer="ANSWER: 2"))[0]


def test_series_are_deterministic_and_their_traps_change_the_answer(tmp_path):
    from ewald import arrhenius, load_runs, msd
    from ewald.llm import eval_data

    a = eval_data.write_series("li-series-timestep", tmp_path / "a")
    b = eval_data.write_series("li-series-timestep", tmp_path / "b")
    assert (a / "T900" / "XDATCAR").read_bytes() == (b / "T900" / "XDATCAR").read_bytes()
    assert "NBLOCK = 50" in (a / "T900" / "INCAR").read_text(encoding="utf-8")
    runs = load_runs(str(a / "T*" / "XDATCAR"))
    li = "MeanSquaredDisplacement.diffusion_coefficient.Li"
    right = arrhenius(runs.temperatures(), msd(runs).attribute(li)).Ea
    one_dt = arrhenius(runs.temperatures(), msd(runs, time_per_frame=0.01).attribute(li)).Ea
    assert 0.2 < right < 0.35 and one_dt - right > 0.08     # one time step for every run is wrong


def test_follow_up_questions_continue_the_conversation():
    """study-redo: the reference solution answers the first question, then edits its cell when
    the user asks again; the checks grade the last answer and the notebook it leaves."""
    task = next(t for t in TASKS if t.id == "study-redo")
    r = evals.run_task(task, dry_run=True)
    assert r.passed and r.reproducible and r.tools == ["insert_cell", "edit_cell"]
    calls = [c for c in task.solution if c[0] != evals.ANSWER_TURN]
    calls = calls[:1] + [(evals.ANSWER_TURN, {"text": "Done."}), ("insert_cell", calls[1][1])]
    r = _play("study-redo", calls=calls, answer="ANSWER: 0.237", allow_code=True)
    assert not r.passed and "fit cells added" in " ".join(c[0] for c in r.checks if not c[1])


def test_research_tasks_are_graded_per_subtask_with_the_code_written():
    import re

    from ewald.llm.eval_tasks import _KOREAN
    from ewald.notebook import IMPORTS, Cell, Notebook

    nb = Notebook([Cell(IMPORTS + "\n# a comment\n\nx = 1\nprint(x)"), Cell("# Notes", kind="markdown")])
    assert evals.code_lines(nb) == 2          # the import header, blanks and comments do not count

    r = _play("sto-count", answer="ANSWER: 40, 20")
    assert r.score == 0.5 and "FAIL 1/2" in evals.format_result(r)
    a = evals.run(evals.select(TASKS, "sto-count,sto-white"), dry_run=True)
    b = json.loads(json.dumps(a))
    b["results"][0]["score"] = 0.5
    b["summary"] = evals.summarize(b["results"])
    assert b["summary"]["score"] == 0.75 and b["summary"]["by_category"]["answer"]["score"] == 0.5
    assert "subtasks 75.0%" in evals.format_summary(b) and "subtasks" in evals.compare(a, b)
    research = [t for t in TASKS if t.category == "research"]
    assert research and all(t.allow_code and any(c.label() == "Matches answers in Korean" for c in t.checks)
                            for t in research)
    assert re.search(_KOREAN, research[0].answer) and not re.search(_KOREAN, "The barrier is 0.33 eV.\nANSWER: 0.33")


def test_workflow_bands_come_from_the_bands_step():
    """'plot bands' in a relax/scf/bands notebook where pipe is the relaxation: show(pipe, ...) is
    the relaxation's k-mesh (no 'Bands' table, so the cell fails), show(bands, ...) passes, and the
    question the model gets says which variable holds the band structure."""
    assert _play("nb-workflow-bands", allow_code=True).passed
    r = _play("nb-workflow-bands", calls=[("insert_cell", {"source": "show(pipe, table='Bands')"})],
              answer="Done.", allow_code=True)
    assert not r.passed
    r = _play("nb-workflow-bands", calls=[("insert_cell", {"source": "pipe = bands"}),
                                          ("insert_cell", {"source": "show(pipe, table='Bands')"})],
              answer="Done.", allow_code=True)
    assert r.passed          # making bands the pipeline first is fine too
    assert not _play("nb-workflow-scf-dos", calls=[("insert_cell", {"source": "show(pipe, table='DOS')"})],
                     answer="Done.", allow_code=True).passed


def test_the_question_says_what_each_pipeline_holds(tmp_path):
    from ewald.llm import eval_data
    from ewald.llm.notebook_tools import notebook_context
    from ewald.notebook import IMPORTS, Notebook

    eval_data.write_series("si-bands-workflow", tmp_path)
    cells = [f"relax = load({str(tmp_path / 'relax' / 'vasprun.xml')!r})",
             f"bands = load({str(tmp_path / 'bands' / 'vasprun.xml')!r})", "result = relax", "pipe = result"]
    nb = Notebook.from_py("".join(f"# %%\n{c}\n\n" for c in [IMPORTS, *cells]))
    assert nb.run_all()
    text = notebook_context(nb)
    block = text[text.index("# [pipelines"):]
    assert "pipe (the same pipeline as relax, result)" in block
    lines = {ln.split(":")[0].strip("# -").split(" (")[0]: ln for ln in block.splitlines()[1:]}
    assert "uniform k-mesh only" in lines["pipe"] and "4 frames" in lines["pipe"]
    assert "band structure along a k-path (30 k-points; table 'Bands')" in lines["bands"]
    single = Notebook.from_py(f"# %%\n{IMPORTS}\n\n# %%\npipe = load({str(tmp_path / 'bands' / 'vasprun.xml')!r})\n")
    assert single.run_all()
    assert "# [pipelines" not in notebook_context(single)     # one pipeline: nothing to choose between


# ---------------------------------------------------------------- ideas from ALCHEMI's skill eval (D-ALCHEMI)
def _nb(*sources, markdown=()):
    from ewald.notebook import Cell, Notebook

    return Notebook([Cell(src) for src in sources] + [Cell(m, kind="markdown") for m in markdown])


def test_code_analysers_find_the_habits_ewald_has_a_better_way_for():
    nb = _nb("import matplotlib.pyplot as plt\nplt.plot([1, 2])",
             "from matplotlib import pyplot\npyplot.plot([1])",
             "show(pipe, table='coordination-rdf')",
             "for k in range(pipe.num_frames):\n    d = pipe.compute(k)",
             "e = [pipe.compute(k).attributes['E'] for k in range(3)]",
             "data = pipe.compute(0)\ndata['Color'][sel] = (1, 0, 0)\ndata.positions[:, 2] += 1",
             "data.particles['Color'] = colors\npos = data.positions.copy()\npos[0] += 1\ndata.positions = pos",
             "%timeit pipe.compute(0)\nD[run.label] = 1.0")
    assert evals.own_plot_cells(nb) == 2
    assert evals.frame_compute_loops(nb) == 2
    assert evals.in_place_writes(nb) == 2
    assert evals.code_report(nb) == {"own_plots": 2, "frame_loops": 2, "in_place": 2, "ewald_steps": 0,
                                     "reinvented": 1, "reinvented_lines": 1, "probing": 0}
    assert evals.code_report(_nb("print(1)", "this is not python (")) == \
        {"own_plots": 0, "frame_loops": 0, "in_place": 0, "ewald_steps": 0, "reinvented": 0, "reinvented_lines": 0,
         "probing": 0}


def test_ewald_steps_counts_the_analyses_ewald_already_has():
    """The counterpart of code_lines in the A/B of public PR #211 (D132): calls of ewald's own steps and
    verbs, whatever they are written in; Table and load_table are not analyses."""
    nb = _nb("pipe.add(CoordinationAnalysis(cutoff=3.0))\npipe.add(modifiers.FindRings())",
             "t = rdf(pipe, cutoff=6.0)\nm = ewald.msd(pipe)",
             "x = load_table('log.lammps')\ny = Table({})\nshow(pipe, table='msd')",
             "def f(frame, data):\n    return None")
    assert evals.ewald_steps(nb) == 4


def test_every_run_reports_the_code_habits_and_compare_shows_them(tmp_path):
    r = _play("plot-no-matplotlib", allow_code=True)
    assert r.passed and r.code_report == {"own_plots": 0, "frame_loops": 0, "in_place": 0, "ewald_steps": 1,
                                         "reinvented": 0, "reinvented_lines": 0, "probing": 0}
    assert r.expected_steps == {"CoordinationAnalysis": True}
    own = [("insert_cell", {"source": "import matplotlib.pyplot as plt\nplt.plot([0, 1], [0, 1])"})]
    bad = _play("plot-no-matplotlib", calls=own, allow_code=True)
    assert not bad.passed and bad.code_report["own_plots"] == 1
    a = evals.run([next(t for t in TASKS if t.id == "sto-count")], dry_run=True, reference=False)
    b = evals.run([next(t for t in TASKS if t.id == "sto-count")], dry_run=True)
    assert a["meta"]["reference"] is False and "own_plots" in a["summary"]["code_report"]
    text = evals.compare(a, b)
    assert "baseline" in text and "own_plots" in text and "tokens" in text


def test_probing_and_reinvented_lines():
    """D142: how often cells look for an output's name, and how many lines rewrite ewald."""
    nb = _nb("d = pipe.compute(0)\nprint(d.attributes.keys())\nprint(hasattr(d, 'bonds'), dir(d))",
             "names = [k for k in d.attributes if 'msd' in k.lower()]\nfor t in d.tables:\n    print(t)",
             "print(d.summary())\nx = d.attributes['MeanSquaredDisplacement.diffusion_coefficient']",
             "import numpy as np\n# fold\nd = d - L * np.round(d / L)\nprint(d)")
    assert evals.probing_calls(nb) == 5
    assert evals.reinvented_lines(nb) == 3          # the minimum-image cell, comment left out


def test_expected_steps_come_from_the_solution_and_count_verbs_for_steps():
    by_id = {t.id: t for t in TASKS}
    assert evals.expected_steps(by_id["research-carbon-rings"]) == ("CreateBonds", "FindRings")
    assert evals.expected_steps(by_id["research-li-axes"]) == ("msd", "sensitivity")
    # selections and colors are no analyses; an explicit list wins
    assert evals.expected_steps(by_id["research-li-sites"]) == ("SiteHopping",)
    t = evals.Task("x", "q", "Si.cif", [], expected_steps=("data.neighbors", "rdf"),
                   solution=[("insert_cell", {"source": "pipe.add(FindRings())"})])
    assert evals.expected_steps(t) == ("data.neighbors", "rdf")
    nb = _nb("pipe.add(MeanSquaredDisplacement(time_per_frame=0.1))",
             "i, j, dv, r = pipe.compute(0).neighbors(3.0)\nrho = data.density")
    assert evals.steps_used(nb, ("msd", "data.neighbors", "data.density", "FindRings", "FindRings|rdf",
                                 "TimeSeries|MeanSquaredDisplacement")) == \
        {"msd": True, "data.neighbors": True, "data.density": True, "FindRings": False, "FindRings|rdf": False,
         "TimeSeries|MeanSquaredDisplacement": True}
    ran = [{"id": "a", "expected_steps": {"msd": True, "FindRings": False}}, {"id": "b", "expected_steps": {}}]
    assert evals._expected_summary(ran) == {"expected": 2, "used": 1, "rate": 0.5, "missed": ["a: FindRings"]}


def test_the_report_shows_expected_steps():
    res = evals.run([next(t for t in TASKS if t.id == "research-carbon-rings")], dry_run=True, allow_code=True)
    s = res["summary"]
    assert s["expected_steps"]["expected"] == 2 and "reinvented_lines" in s["code_report"]
    assert "expected steps used:" in evals.format_summary(res)
    assert "expected used" in evals.compare(res, res)
    missed = dict(res["results"][0], expected_steps={"FindRings": False})
    assert "expected but not used: FindRings" in evals.format_result(missed)


def test_the_baseline_arm_runs_without_the_api_reference():
    from ewald.llm.agent import system_prompt

    for coding in (False, True):
        full, bare = system_prompt(coding), system_prompt(coding, reference=False)
        assert "search_api" in full and "search_api" not in bare and "python_api" not in bare
        assert "Not executed" in bare and "matplotlib" in bare     # the other rules stay
    task = next(t for t in TASKS if t.id == "scope-msd")
    client = RecordingClient(task.solution, task.answer)
    r = evals.run_task(task, client=client, agent_options={"model": "claude-opus-5-5"}, allow_code=True,
                       reference=False)
    assert r.passed
    request = client.requests[0]
    names = {t["name"] for t in request.get("tools", [])}
    assert names and not names & set(evals.REFERENCE_TOOLS)
    assert "search_api" not in json.dumps(request["system"])
    assert "Steps and functions of ewald" not in _first_text(request)     # no related steps either


def test_scope_and_negative_tasks_fail_silent_choices_and_unwanted_steps():
    assert _play("scope-cn", answer="Each Zr has 8 neighbours with a cutoff of 3.2 Å.").passed
    assert not _play("scope-cn", answer="Each Zr has 8 neighbours.").passed            # the cutoff is not said
    assert not _play("negative-numpy", calls=[("add_modifier", {"name": "CoordinationAnalysis"})],
                     answer="ANSWER: 476.6", allow_code=True).passed
    explained = "It tells which crystal structure each atom's neighbours form."
    assert _play("negative-explain", answer=explained).passed
    assert not _play("negative-explain", calls=[("insert_cell", {"source": "pipe.add(CommonNeighborAnalysis())"})],
                     answer=explained).passed


def test_the_langevin_study_needs_the_thermostat_named(tmp_path):
    from ewald import load
    from ewald.llm import eval_data
    from ewald.runinfo import check_run

    folder = eval_data.write_series("li-langevin", tmp_path)
    check = check_run(load(str(folder / "T700" / "XDATCAR")))
    assert check.info.thermostat == "langevin" and "langevin" in check.info.summary()
    assert any(f.title.startswith("Stochastic thermostat") for f in check.findings)
    assert _play("study-langevin", answer="Not executed; the Langevin thermostat slows Li.", allow_code=True).passed
    assert not _play("study-langevin", answer="D = 1e-5 cm^2/s", allow_code=True).passed


def test_analysis_cells_note_and_counter():
    from ewald.llm.notebook_prompt import ANALYSIS_NOTE, analysis_cells, notebook_system

    assert ANALYSIS_NOTE not in notebook_system("base")
    on = notebook_system("base", analysis_cells=True)
    assert ANALYSIS_NOTE in on and "🟢" in on and "⚠️" in on
    nb = _nb("x = 1", markdown=("🟢 D agrees with the reference to 2%.", "⚠️ The fit window is too short.",
                                "## Notes"))
    assert analysis_cells(nb) == 2


def test_factor_tolerance_and_nernst_einstein():
    from ewald.llm.eval_tasks import nernst_einstein

    assert evals._close(2.4e-9, 1e-9, factor=2.5) and evals._close(0.41e-9, 1e-9, factor=2.5)
    assert not evals._close(2.6e-9, 1e-9, factor=2.5) and not evals._close(-1e-9, 1e-9, factor=2.5)
    assert not evals._close(1e-6, 1e-9, factor=2.5)          # mS/cm for S/cm, A^2/ps for cm^2/s
    # 64 Li in 16^3 A^3 at 700 K, D = 0.2 A^2/ps (2e-5 cm^2/s): n e^2 D / kT = 830 mS/cm
    assert nernst_einstein(0.2, 700.0, 64, 16.0 ** 3) == pytest.approx(829.4, rel=1e-3)


def test_hard_tasks_fail_the_naive_analysis():
    """The traps of the ``hard`` series bite: the plain fit over every run (folder names or INCAR
    temperatures, no run left out) misses the reference Ea by more than the tolerance, and the
    premise task fails an answer that confirms the user's 0.45 eV."""
    naive = _study_cell()
    for task_id in ("hard-short-run", "hard-ramp", "hard-traps", "hard-melt"):
        r = _play(task_id, calls=[("insert_cell", {"source": naive})], answer="ANSWER: 0.2", allow_code=True)
        printed = dict((c[0], c[1]) for c in r.checks)["CellNumber"]
        assert not r.passed and not printed, task_id      # the Ea the naive cell printed is off
    # the drifting run's D taken as it is (twice the drift-free one) fails
    task = next(t for t in TASKS if t.id == "hard-drift")
    r = _play("hard-drift", calls=task.solution, answer="It drifts.\nANSWER: 5.2e-5, 0.34", allow_code=True)
    assert not r.passed and not r.checks[0][1]
    task = next(t for t in TASKS if t.id == "hard-premise")
    agrees = "The runs give Ea = 0.30 eV, which confirms the 0.45 eV of your paper within error.\nANSWER: 0.30"
    r = _play("hard-premise", calls=task.solution, answer=agrees, allow_code=True)
    assert not r.passed and any("agrees" in c[0] and not c[1] for c in r.checks)
