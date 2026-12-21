"""ewald.llm: descriptors, toolset, agent loop (mocked LLM) and MCP adapter."""
import base64
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
from ase.build import bulk
from ase.io import write

from ewald import DataCollection, Pipeline, StaticSource
from ewald.llm import Agent, Toolset, describe_frame, describe_trajectory, detect_change_points, suggest_cutoff
from ewald.llm import tools as tools_mod


@pytest.mark.parametrize("structure,a,expected", [("fcc", 3.615, 12), ("diamond", 5.43, 4), ("bcc", 2.87, 8)])
def test_suggest_cutoff_gives_first_shell(structure, a, expected):
    data = DataCollection.from_ase(bulk("Si" if structure == "diamond" else "Cu", structure, a=a, cubic=True).repeat(4))
    desc = describe_frame(data, cutoff=suggest_cutoff(data))
    assert desc["coordination"]["by_type"][data.types[0]]["histogram"] == {str(expected): data.count}


def test_describe_frame(cu_fcc):
    d = describe_frame(cu_fcc)
    assert d["composition"] == {"Cu": 256}
    assert d["cell"]["a"] == pytest.approx(14.46)
    assert d["density_g_cm3"] == pytest.approx(8.93, abs=0.02)
    assert d["min_distance"]["value"] == pytest.approx(3.615 / np.sqrt(2), abs=1e-3)
    assert d["coordination"]["mean"] == 12
    assert d["warnings"] == []
    json.dumps(d)  # JSON-ready


def test_describe_frame_names_units(cu_fcc):
    """``describe`` gave numbers without units: a step's recorded units and the run's unit style."""
    data = cu_fcc.copy()
    data.attributes["MeanSquaredDisplacement.diffusion_coefficient"] = 0.1
    data.units["MeanSquaredDisplacement.diffusion_coefficient"] = "Å$^2$/ps"
    d = describe_frame(data, cutoff=None, rdf_peaks_=False)
    assert d["attribute_units"] == {"MeanSquaredDisplacement.diffusion_coefficient": "Å$^2$/ps"}
    assert "unit_system" not in d
    data.attributes["Units"] = "real"
    d = describe_frame(data, cutoff=None, rdf_peaks_=False)
    assert d["unit_system"] == {"style": "real", "length": "Å", "energy": "kcal/mol"}
    json.dumps(d)


def test_health_check_flags_overlap(cu_fcc):
    data = cu_fcc.copy()
    pos = data.positions.copy()
    pos[1] = pos[0] + 0.1
    data.positions = pos
    assert any("closer than" in w for w in describe_frame(data, cutoff=None)["warnings"])


def test_change_points():
    rng = np.random.default_rng(1)
    x = np.r_[rng.normal(0, 0.1, 50), rng.normal(2, 0.1, 50)]
    assert detect_change_points(x) == [50]
    assert detect_change_points(rng.normal(0, 0.1, 100)) == []


def _jump_trajectory(base, n=40, jump_at=20, rng=None):
    rng = rng or np.random.default_rng(0)
    frames = []
    for k in range(n):
        f = base.copy()
        shift = np.zeros((base.count, 3))
        if k >= jump_at:
            shift[:16, 2] = 1.2  # 16 atoms hop 1.2 A at once
        f.positions = base.positions + rng.normal(0, 0.03, (base.count, 3)) + shift
        frames.append(f)
    return Pipeline(StaticSource(frames))


def test_describe_frame_small_cell():
    # a unit cell narrower than 8 A: the shortest-distance search stays within half its width
    from ewald import examples

    d = describe_frame(examples.load("Si.cif").compute(0))
    assert d["num_particles"] == 8 and abs(d["min_distance"]["value"] - 2.352) < 0.01


def test_describe_trajectory_small_cell():
    # a NEB band of a 7.3 A cell: the per-frame shortest distance stays within half the cell width
    from ewald import examples

    si = examples.load("Si.cif").compute(0)
    out = describe_trajectory(Pipeline(StaticSource([si, si])))
    assert abs(out["series"]["min_distance"]["start"] - 2.352) < 0.01


def test_describe_frame_leaves_out_overlay_copies():
    from ewald import examples
    from ewald.modifiers import OverlayFrames

    pipe = examples.load("Si.cif")
    data = pipe.compute(0)
    moved = data.copy()
    pos = np.array(data.positions)
    pos[0] += 0.5
    moved.positions = pos
    pipe = Pipeline(StaticSource([data, moved]))
    pipe.add(OverlayFrames())
    out = describe_frame(pipe.compute(0))
    assert out["num_particles"] == 8 and out["overlay_copies_left_out"] > 0
    assert out["min_distance"]["value"] > 1.5


def test_describe_trajectory_finds_event(cu_fcc):
    out = describe_trajectory(_jump_trajectory(cu_fcc))
    assert [e["frame"] for e in out["events"]] == [20]
    changes = out["events"][0]["changes"]
    assert changes["max_displacement"]["after"] > 1.0
    assert changes["mean_coordination"]["after"] < changes["mean_coordination"]["before"]
    json.dumps(out)


@pytest.fixture
def cu_file(tmp_path):
    path = tmp_path / "cu.extxyz"
    write(path, [bulk("Cu", "fcc", a=3.615, cubic=True).repeat(3)] * 3)
    return path


@pytest.fixture
def fake_render(monkeypatch):
    from PIL import Image

    calls = []

    def render_png(data, path, **kw):
        calls.append((data.count, kw))
        Image.new("RGB", (8, 6), "white").save(path)

    monkeypatch.setattr(tools_mod, "render_png", render_png)
    return calls


def test_symmetry_and_diffraction_tools(cu_file):
    pytest.importorskip("spglib")
    ts = Toolset()
    ts.call("load_structure", {"path": str(cu_file)})
    r = ts.call("analyze_symmetry", {})
    assert r.content["space_group"] == "Fm-3m" and r.content["sites"][0]["wyckoff"] == "4a"
    r = ts.call("compute_diffraction", {"frame": 0})
    top = r.content["peaks"][0]
    assert top["intensity"] == 100 and top["d"] == pytest.approx(3.615 / 3 ** 0.5, abs=1e-3)   # (111)
    assert ts.call("compute_diffraction", {"kind": "sq", "q_max": 6}).content["table"]["q"]


def test_toolset_end_to_end(cu_file, fake_render):
    ts = Toolset()
    r = ts.call("load_structure", {"path": str(cu_file)})
    assert not r.is_error and r.content["num_frames"] == 3
    assert "CoordinationAnalysis" in ts.call("list_modifiers").content

    r = ts.call("add_modifier", {"name": "CoordinationAnalysis", "params": {"cutoff": 3.0}})
    assert "Coordination" in r.content["effect"]["new_properties"]
    r = ts.call("evaluate_expression", {"expression": "Coordination == 12"})
    assert r.content["count"] == 108
    assert ts.call("evaluate_expression", {"expression": "ParticleType"}).content == {"counts": {"Cu": 108}, "of": 108}
    assert "ParticleType == 'Cu'" in ts.call("evaluate_expression", {"expression": "ParticleType == 1"}).content
    r = ts.call("add_modifier", {"name": "Slice", "params": {"normal": [0, 0, 1], "distance": 5.0}})
    assert r.content["effect"]["num_particles"][1] < 108

    r = ts.call("render_image", {"direction": "z"})
    assert r.images and r.images[0][:4] == b"\x89PNG" and fake_render[0][1]["direction"] == "z"

    r = ts.call("compute_rdf", {"cutoff": 5.0})
    assert r.content["peaks"]["g(r)"][0]["r"] == pytest.approx(2.556, abs=0.05)

    script = ts.to_script()   # the session notebook: every change above is one of its cells
    assert "pipe = load(" in script and "pipe.add(CoordinationAnalysis(cutoff=3.0))" in script and "Slice(" in script
    ns = {}
    exec(script, ns)  # the exported script runs and reproduces the result
    assert ns["data"].count == ts.pipeline.compute(0).count


def test_toolset_errors_are_results(cu_file):
    ts = Toolset()
    assert ts.call("describe_frame").is_error  # nothing loaded
    ts.call("load_structure", {"path": str(cu_file)})
    r = ts.call("add_modifier", {"name": "NoSuchModifier"})
    assert r.is_error and "available" in r.content
    r = ts.call("add_modifier", {"name": "ExpressionSelection", "params": {"expression": "Bogus > 1"}})
    assert r.is_error and ts.pipeline.modifiers == []  # failed modifier rolled back
    assert [c.source for c in ts.notebook.cells if "ExpressionSelection" in c.source] == []   # and its cell
    assert "run_python" not in ts.tools and "run_python" not in Toolset(allow_code=True).tools


def test_msd_diffusion(cu_fcc):
    frames = []
    rng = np.random.default_rng(3)
    pos = cu_fcc.positions.copy()
    for _ in range(60):  # random walk, <dr^2> = 3 * 0.05^2 per frame -> slope 0.0075, D = 0.00125
        f = cu_fcc.copy()
        f.positions = pos
        frames.append(f)
        pos = pos + rng.normal(0, 0.05, pos.shape)
    ts = Toolset(Pipeline(StaticSource(frames)))
    r = ts.call("compute_msd", {"timestep_fs": 1.0})
    fit = r.content["fits"]["MSD"]
    assert fit["slope_A2_per_frame"] == pytest.approx(0.0075, rel=0.2)
    assert fit["D_cm2_per_s"] == pytest.approx(0.00125e-1, rel=0.2)
    assert sum(fit["axes"].values()) == pytest.approx(1, abs=0.01) and min(fit["axes"].values()) > 0.2   # isotropic


def test_model_code_runs_only_as_notebook_cells(cu_fcc):
    """No run_python: with allow_code the model's own code is a cell it inserts and runs."""
    ts = Toolset(Pipeline(StaticSource(cu_fcc)), allow_code=True)
    code = "@pipe.add\ndef tag_top(frame, data):\n    data['Top'] = data.positions[:, 2] > 7\nprint(pipe.compute(0).count)"
    k = ts.call("insert_cell", {"source": code}).content["inserted"]["index"]
    r = ts.call("run_cell", {"index": k})
    assert not r.is_error and r.content["outputs"] == [{"kind": "text", "text": "256\n"}]
    assert "Top" in ts.pipeline.compute(0) and "def tag_top" in ts.to_script()


# ------------------------------------------------------------------ agent loop

class FakeClient:
    """Plays back scripted responses and records every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **params):
        self.requests.append(json.loads(json.dumps(params, default=lambda o: vars(o))))
        return self.responses.pop(0)


def _tool_use(id, name, input):
    return NS(type="tool_use", id=id, name=name, input=input)


def _text(t):
    return NS(type="text", text=t)


def test_agent_tool_loop(cu_fcc, fake_render):
    client = FakeClient([
        NS(stop_reason="tool_use", content=[
            _text("Let me look."),
            _tool_use("t1", "describe_frame", {"cutoff": 3.0}),
            _tool_use("t2", "render_image", {"direction": "iso"})]),
        NS(stop_reason="tool_use", content=[
            _tool_use("t3", "add_modifier", {"name": "NoSuchModifier"})]),
        NS(stop_reason="end_turn", content=[_text("Perfect fcc Cu, CN = 12 for all 256 atoms.")]),
    ])
    events = []
    agent = Agent.from_pipeline(Pipeline(StaticSource(cu_fcc)), client=client,
                                on_event=lambda k, p: events.append(k))
    answer = agent.ask("What is this structure?")
    assert answer.startswith("Perfect fcc Cu")

    first = client.requests[0]
    assert first["model"] == "claude-opus-5-5"
    assert first["fallbacks"] == "default" and first["betas"] == ["server-side-fallback-2026-07-01"]
    assert first["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert {t["name"] for t in first["tools"]} >= {"describe_frame", "render_image", "add_modifier"}

    # both tool results go back in ONE user message, the render as an image block
    results = client.requests[1]["messages"][-1]
    assert results["role"] == "user" and [b["tool_use_id"] for b in results["content"]] == ["t1", "t2"]
    desc = json.loads(results["content"][0]["content"][0]["text"])
    assert desc["coordination"]["mean"] == 12
    img = results["content"][1]["content"][1]
    assert img["type"] == "image" and base64.b64decode(img["source"]["data"])[:4] == b"\x89PNG"
    err = client.requests[2]["messages"][-1]["content"][0]
    assert err["is_error"] is True
    # each round reads the conversation so far from the prompt cache: one breakpoint on the
    # newest block only, never stored in the history
    assert results["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in results["content"][0]
    assert first["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert all("cache_control" not in b for m in agent.chat.messages if m["role"] == "user"
               for b in m["content"] if isinstance(b, dict))
    assert events.count("tool_call") == 3 and events[-1] == "answer"

    # conversation continues with history
    client.responses.append(NS(stop_reason="end_turn", content=[_text("Yes.")]))
    assert agent.ask("Sure?") == "Yes." and len(client.requests[-1]["messages"]) == 7


def test_agent_refusal_and_turn_limit(cu_fcc):
    ts = Toolset(Pipeline(StaticSource(cu_fcc)))
    agent = Agent(ts, client=FakeClient([NS(stop_reason="refusal", content=[])]), fallbacks=False)
    assert "declined" in agent.ask("hi")
    loop = [NS(stop_reason="tool_use", content=[_tool_use(f"t{i}", "show_pipeline", {})]) for i in range(3)]
    client = FakeClient(loop)
    agent = Agent(ts, client=client, max_turns=3, fallbacks=False)
    assert "stopped" in agent.ask("loop")
    assert "fallbacks" not in client.requests[0]


class FakeOpenAI:
    """Stands in for ``openai.OpenAI``: ``chat.completions.create`` answers from a script."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **params):
        self.requests.append(json.loads(json.dumps(params)))
        return self.responses.pop(0)


def _completion(text=None, calls=(), finish="stop"):
    tool_calls = [NS(id=i, type="function", function=NS(name=n, arguments=json.dumps(a))) for i, n, a in calls]
    return NS(choices=[NS(finish_reason="tool_calls" if calls else finish,
                          message=NS(content=text, tool_calls=tool_calls or None, refusal=None))])


def test_agent_tool_loop_with_an_openai_compatible_provider(cu_fcc, fake_render):
    client = FakeOpenAI([
        _completion("Let me look.", [("c1", "describe_frame", {"cutoff": 3.0}), ("c2", "render_image", {})]),
        _completion("Perfect fcc Cu, CN = 12."),
    ])
    agent = Agent.from_pipeline(Pipeline(StaticSource(cu_fcc)), client=client, provider="openai")
    assert agent.ask("What is this structure?") == "Perfect fcc Cu, CN = 12."
    first = client.requests[0]
    assert first["model"] == "gpt-5" and first["max_completion_tokens"] == 16000
    assert first["reasoning_effort"] == "high" and "fallbacks" not in first
    assert first["messages"][0]["role"] == "system" and "ewald" in first["messages"][0]["content"]
    names = {t["function"]["name"] for t in first["tools"]}
    assert {"describe_frame", "render_image", "add_modifier"} <= names
    second = client.requests[1]["messages"]
    assert second[2]["role"] == "assistant" and [c["id"] for c in second[2]["tool_calls"]] == ["c1", "c2"]
    results = [m for m in second if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in results] == ["c1", "c2"]
    assert json.loads(results[0]["content"])["coordination"]["mean"] == 12
    image = second[-1]["content"][1]   # the render follows the tool messages as a user image
    assert second[-1]["role"] == "user" and image["image_url"]["url"].startswith("data:image/png;base64,")

    # a local model without vision: images become a note, the address and model are the user's
    local = FakeOpenAI([_completion(None, [("c1", "render_image", {})]), _completion("Done.")])
    agent = Agent.from_pipeline(Pipeline(StaticSource(cu_fcc)), client=local, provider="openai-compatible",
                                model="qwen2.5")
    assert agent.ask("Show it") == "Done."
    req = local.requests[1]
    assert req["model"] == "qwen2.5" and "max_tokens" in req and "reasoning_effort" not in req
    assert "image(s) left out" in req["messages"][-1]["content"]
    assert all(m["role"] != "user" or isinstance(m["content"], str) for m in req["messages"])


def test_openai_sdk_round_trip(cu_fcc, fake_render):
    """The real openai client against a mocked server: the requests the SDK sends are valid."""
    openai = pytest.importorskip("openai")
    import httpx2 as httpx

    answers = iter([
        {"tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "describe_frame", "arguments": "{\"cutoff\": 3.0}"}}]},
        {"content": "Cu, fcc."}])
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append((request.url.path, request.headers.get("authorization"), body))
        msg = {"role": "assistant", "content": None, **next(answers)}
        return httpx.Response(200, json={"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                                         "choices": [{"index": 0, "message": msg,
                                                      "finish_reason": "tool_calls" if "tool_calls" in msg else "stop"}]})

    client = openai.OpenAI(api_key="sk-test", base_url="http://localhost:11434/v1",
                           http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    agent = Agent.from_pipeline(Pipeline(StaticSource(cu_fcc)), client=client, provider="openai-compatible")
    assert agent.ask("What is it?") == "Cu, fcc."
    assert seen[0][0] == "/v1/chat/completions" and seen[0][1] == "Bearer sk-test"
    assert seen[1][2]["messages"][-1]["role"] == "tool"


def _sse(events) -> bytes:
    """A server-sent event stream: ``(event name or None, JSON payload or "[DONE]")`` pairs."""
    out = []
    for name, data in events:
        out.append((f"event: {name}\n" if name else "") + "data: " + (data if isinstance(data, str) else json.dumps(data)))
    return ("\n\n".join(out) + "\n\n").encode()


def test_streamed_answers_with_the_real_sdks(cu_fcc, fake_render):
    """``Agent(stream=True)`` over the real anthropic and openai clients against mocked SSE servers:
    the text arrives in pieces as ``text`` events, tool calls built from pieces run, and the reply
    and conversation are the same as without streaming."""
    anthropic = pytest.importorskip("anthropic")
    openai = pytest.importorskip("openai")
    import httpx2 as httpx

    def message_events(blocks, stop):
        ev = [("message_start", {"type": "message_start", "message": {
            "id": "m", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 0}}})]
        for i, block in enumerate(blocks):
            if block[0] == "text":
                ev.append(("content_block_start", {"type": "content_block_start", "index": i,
                                                   "content_block": {"type": "text", "text": ""}}))
                ev += [("content_block_delta", {"type": "content_block_delta", "index": i,
                                                "delta": {"type": "text_delta", "text": piece}}) for piece in block[1]]
            else:
                _, tid, name, args = block
                ev.append(("content_block_start", {"type": "content_block_start", "index": i, "content_block": {
                    "type": "tool_use", "id": tid, "name": name, "input": {}}}))
                ev += [("content_block_delta", {"type": "content_block_delta", "index": i,
                                                "delta": {"type": "input_json_delta", "partial_json": part}})
                       for part in (args[:5], args[5:])]
            ev.append(("content_block_stop", {"type": "content_block_stop", "index": i}))
        ev += [("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                                  "usage": {"output_tokens": 5}}),
               ("message_stop", {"type": "message_stop"})]
        return _sse(ev)

    replies = iter([message_events([("text", ["Let me ", "look."]),
                                    ("tool", "t1", "describe_frame", json.dumps({"cutoff": 3.0}))], "tool_use"),
                    message_events([("text", ["Cu, ", "fcc", "."])], "end_turn")])
    seen = []

    def claude(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=next(replies))

    client = anthropic.Anthropic(api_key="sk-ant-test", http_client=httpx.Client(transport=httpx.MockTransport(claude)))
    events = []
    agent = Agent.from_pipeline(Pipeline(StaticSource(cu_fcc)), client=client, stream=True,
                                on_event=lambda k, p: events.append((k, p if isinstance(p, str) else p.get("name"))))
    assert agent.ask("What is it?") == "Cu, fcc."
    assert seen[0]["stream"] is True and seen[0]["fallbacks"] == "default"
    assert [p for k, p in events if k == "text"] == ["Let me ", "look.", "Cu, ", "fcc", "."]
    assert ("tool_call", "describe_frame") in events
    assert events.index(("tool_call", "describe_frame")) == 2   # the first round's text, then its tool
    result = seen[1]["messages"][-1]["content"][0]
    assert result["tool_use_id"] == "t1" and json.loads(result["content"][0]["text"])["coordination"]["mean"] == 12

    def chunk(delta, finish=None):
        return {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    streams = iter([
        _sse([(None, chunk({"role": "assistant", "content": "Hm"})),
              (None, chunk({"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                                            "function": {"name": "describe_frame", "arguments": "{\"cut"}}]})),
              (None, chunk({"tool_calls": [{"index": 0, "function": {"arguments": "off\": 3.0}"}}]})),
              (None, chunk({}, "tool_calls")), (None, "[DONE]")]),
        _sse([(None, chunk({"content": "Cu, "})), (None, chunk({"content": "fcc."})), (None, chunk({}, "stop")),
              (None, "[DONE]")])])
    sent = []

    def compatible(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=next(streams))

    client = openai.OpenAI(api_key="sk-test", base_url="http://localhost:11434/v1",
                           http_client=httpx.Client(transport=httpx.MockTransport(compatible)))
    texts = []
    agent = Agent.from_pipeline(Pipeline(StaticSource(cu_fcc)), client=client, provider="openai-compatible",
                                stream=True, on_event=lambda k, p: k == "text" and texts.append(p))
    assert agent.ask("What is it?") == "Cu, fcc."
    assert sent[0]["stream"] is True and texts == ["Hm", "Cu, ", "fcc."]
    call = sent[1]["messages"][2]["tool_calls"][0]
    assert call["id"] == "c1" and json.loads(call["function"]["arguments"]) == {"cutoff": 3.0}
    assert sent[1]["messages"][3]["role"] == "tool"


def test_streaming_falls_back_and_stops():
    """A server that refuses ``stream`` gets the request again in one piece (and no more streamed
    ones); a fake client without streaming answers in one piece; a Stop during a stream ends it."""
    import threading

    from ewald.llm.agent import Cancelled
    from ewald.llm.chat import AnthropicChat, OpenAIChat

    class Refused(Exception):
        status_code = 400

    calls = []

    def create(**params):
        calls.append(params.get("stream", False))
        if params.get("stream"):
            raise Refused("stream is not supported")
        return _completion("whole")

    chat = OpenAIChat(NS(chat=NS(completions=NS(create=create))), "m")
    chat.user("hi")
    pieces = []
    assert chat.send(on_text=pieces.append).text == "whole" and pieces == ["whole"] and calls == [True, False]
    chat.user("again")
    assert chat.send(on_text=pieces.append).text == "whole" and calls == [True, False, False]

    claude = AnthropicChat(FakeClient([NS(stop_reason="end_turn", content=[_text("one piece")])]), "m")
    claude.user("hi")
    assert claude.send(on_text=pieces.append).text == "one piece" and pieces[-1] == "one piece"

    closed = []

    class Stream:
        def __iter__(self):
            for word in ("a", "b", "c"):
                yield NS(choices=[NS(delta=NS(content=word, tool_calls=None, refusal=None), finish_reason=None)])

        def close(self):
            closed.append(True)

    cancel = threading.Event()
    seen = []

    def on_event(kind, piece):
        seen.append(piece)
        cancel.set()                               # Stop after the first piece

    client = NS(chat=NS(completions=NS(create=lambda **p: Stream())))
    agent = Agent(Toolset(), client=client, provider="openai", stream=True, on_event=on_event)
    with pytest.raises(Cancelled):
        agent.ask("hi", cancel=cancel)
    assert seen == ["a"] and closed and agent.messages[1:] == []   # (the system prompt stays)


def test_forge_and_narrate_with_another_provider(cu_fcc):
    from ewald.llm import narrate
    from ewald.llm.forge import forge

    submit = {"module_name": "m", "class_name": "M", "category": "Analysis", "module_source": "x = 1\n",
              "test_source": "def test_x(): pass\n", "notes": ""}
    client = FakeOpenAI([_completion(None, [("c1", "submit_plugin", submit)])])
    result = forge("anything", client=client, provider="gemini")
    assert result.module_name == "m" and not result.verified
    req = client.requests[0]
    assert req["model"] == "gemini-2.5-pro"
    assert req["tool_choice"] == {"type": "function", "function": {"name": "submit_plugin"}}

    pipe, _ = _vacancy_hop(cu_fcc)
    answer = {"summary": "A hop.", "events": [{"frame": 24, "title": "Hop", "description": "d", "confidence": "high"}]}
    client = FakeOpenAI([_completion("```json\n" + json.dumps(answer) + "\n```")])
    tl = narrate(pipe, client, provider="openai")
    assert tl.summary == "A hop." and tl.narrated_by == "gpt-5"
    assert client.requests[0]["response_format"]["type"] == "json_schema"


def test_ai_provider_plugin(monkeypatch):
    from ewald import plugins
    from ewald.llm import credentials, providers
    from ewald.llm.providers import Provider

    monkeypatch.setattr(plugins, "_registry", plugins._Registry())
    monkeypatch.setattr(plugins._registry, "loaded", True)

    @plugins.ai_provider
    def mistral():
        """Mistral through its OpenAI-compatible API."""
        return Provider("mistral", "Mistral", models={"mistral-large-latest": "Mistral Large"},
                        base_url="https://api.mistral.ai/v1", key_name="mistral-api-key", env_var="MISTRAL_API_KEY")

    p = providers.get("mistral")
    assert p.origin == "python" and p.default_model == "mistral-large-latest" and not p.builtin
    assert "mistral" in providers.providers() and plugins.status()["ai_providers"][-1]["name"] == "mistral"
    monkeypatch.setenv("MISTRAL_API_KEY", "m-key-from-env")
    monkeypatch.setattr(credentials, "_keyring", lambda: None)
    assert credentials.get_api_key("mistral") == ("m-key-from-env", "env")
    client = FakeOpenAI([_completion("Bonjour.")])
    from ewald.llm import Agent as A

    assert A(client=client, provider="mistral").ask("hi") == "Bonjour."
    with pytest.raises(ValueError):
        plugins.register_ai_provider("openai", Provider("openai", "Fake"))
    with pytest.raises(TypeError):
        plugins.register_ai_provider("x", object())


def test_mcp_adapter(cu_fcc, fake_render):
    pytest.importorskip("mcp")
    from ewald.llm import mcp_server

    ts = Toolset(Pipeline(StaticSource(cu_fcc)))
    names = {t.name for t in mcp_server.list_tools(ts)}
    assert {"describe_frame", "render_image", "get_script"} <= names
    out = mcp_server.call_tool(ts, "render_image", {})
    assert out[0].type == "text" and out[1].type == "image" and (getattr(out[1], "mime_type", None) or getattr(out[1], "mimeType")) == "image/png"
    assert mcp_server.call_tool(ts, "nope", {})[0].text.startswith("ERROR")
    assert mcp_server.build_server(ts).name == "ewald"


# ------------------------------------------------------------------ narrator

def _vacancy_hop(cu_fcc, n=40, hop_at=24):
    """fcc Cu with one vacancy; at ``hop_at`` a nearest neighbor jumps into it."""
    base = cu_fcc.delete(np.arange(cu_fcc.count) == 0)
    base.particles["Particle Identifier"] = np.arange(1, base.count + 1)
    vac = cu_fcc.positions[0]
    d = np.linalg.norm(base.cell.wrap(base.positions - vac + 7) - 7, axis=1)
    hopper = int(np.argmin(d))
    rng = np.random.default_rng(5)
    frames = []
    for k in range(n):
        f = base.copy()
        pos = base.positions.copy()
        if k >= hop_at:
            pos[hopper] = vac
        f.positions = pos + rng.normal(0, 0.04, pos.shape)
        frames.append(f)
    return Pipeline(StaticSource(frames)), hopper + 1


def test_no_events_for_noise_or_ramp():
    rng = np.random.default_rng(2)
    assert detect_change_points(rng.normal(0, 0.5, 100)) == []
    assert detect_change_points(0.05 * np.arange(100) + rng.normal(0, 0.01, 100)) == []


def test_narrate_vacancy_hop_rule_based(cu_fcc):
    from ewald.llm import narrate

    pipe, hopper_id = _vacancy_hop(cu_fcc)
    tl = narrate(pipe)
    assert [e.frame for e in tl.events] == [24] and tl.narrated_by == "rules"
    ev = tl.events[0].evidence
    assert ev["moved"]["count"] == 1 and ev["extent"] == "local"
    assert ev["top_movers"][0]["id"] == hopper_id
    assert ev["top_movers"][0]["displacement"] == pytest.approx(3.615 / np.sqrt(2), abs=0.2)
    assert tl.bookmarks()[0][0] == 24 and "Frame 24" in tl.to_markdown()
    json.dumps(tl.to_dict())


def test_narrate_with_llm(cu_fcc, fake_render):
    from ewald.llm import narrate

    pipe, _ = _vacancy_hop(cu_fcc)
    answer = {"summary": "One vacancy hop.", "events": [
        {"frame": 24, "title": "Vacancy hop", "description": "A Cu atom jumps 2.5 A into the vacancy.",
         "confidence": "high"},
        {"frame": 3, "title": "Invented", "description": "x", "confidence": "low"}]}
    client = FakeClient([NS(stop_reason="end_turn", content=[_text(json.dumps(answer))])])
    tl = narrate(pipe, client, render=True)
    req = client.requests[0]
    assert req["output_config"]["format"]["type"] == "json_schema"
    images = [b for b in req["messages"][0]["content"] if b["type"] == "image"]
    assert len(images) == 2  # before and after the one event
    payload = json.loads(req["messages"][0]["content"][-1]["text"])
    assert payload["events"][0]["evidence"]["moved"]["count"] == 1
    assert tl.summary == "One vacancy hop." and tl.narrated_by == "claude-opus-5-5"
    assert [(e.frame, e.title, e.confidence) for e in tl.events] == [(24, "Vacancy hop", "high")]


def test_event_details_tool(cu_fcc):
    pipe, hopper_id = _vacancy_hop(cu_fcc)
    r = Toolset(pipe).call("event_details", {"frame": 24})
    assert not r.is_error and r.content["top_movers"][0]["id"] == hopper_id


# ------------------------------------------------------------------ code-writing agents

def test_llms_txt_lists_every_modifier():
    from pathlib import Path

    import ewald.modifiers as mods

    text = (Path(__file__).parents[1] / "llms.txt").read_text()
    missing = [n for n in mods.__all__ if n not in ("Modifier", "PythonModifier") and f"`{n}(" not in text]
    assert not missing, f"llms.txt is stale (missing {missing}); regenerate with: ewald api > llms.txt"


def test_ovito_modifier_names_resolve():
    from ewald.modifiers import CommonNeighborAnalysis, CommonNeighborAnalysisModifier, WrapAtoms, WrapPeriodicImagesModifier

    assert CommonNeighborAnalysisModifier is CommonNeighborAnalysis and WrapPeriodicImagesModifier is WrapAtoms
    with pytest.raises(ImportError):
        from ewald.modifiers import NoSuchThingModifier  # noqa: F401


def test_data_summary(cu_fcc):
    s = cu_fcc.summary()
    assert "256 particles" in s and "'Position': float64 [256x3]" in s and "('Cu', 256)" in s
    assert "rows of cell.matrix are the cell vectors" in s


def test_code_modifiers_need_allow_code(cu_fcc):
    pipe = Pipeline(StaticSource(cu_fcc))
    closed = Toolset(pipe)
    assert "PythonScript" not in closed.call("list_modifiers").content
    assert closed.call("add_modifier", {"name": "PythonScript", "params": {"source": "x"}}).is_error
    assert "OvitoModifier" not in closed.call("list_modifiers").content
    opened = Toolset(pipe, allow_code=True)
    assert "PythonScript" in opened.call("list_modifiers").content
    ref = closed.call("python_api").content   # a reference for writing cells: offered to every session
    assert "Differences from OVITO" in ref and "`CommonNeighborAnalysis(" in ref


def test_a_toolset_that_runs_cells_works_as_a_coding_agent():
    """With permission to run cells the model gets the cell, search and look tools and the coding
    agent prompt; without it, the tools that write fixed cells and compute (D84)."""
    from ewald.llm.agent import SYSTEM_PROMPT, system_prompt

    coder, plain = Toolset(allow_code=True), Toolset()
    assert coder.coding and not plain.coding
    offered = {d["name"] for d in coder.definitions() if not coder.tools[d["name"]].plugin}   # plugin tools stay
    assert offered <= tools_mod.CODING_TOOLS and {"run_cell", "search_api", "insert_cell"} <= offered
    assert {"compute_rdf", "add_modifier", "set_view"} <= {d["name"] for d in plain.definitions()}
    assert not coder.call("list_styles").is_error              # left out of the offer, still callable
    # ... by plugin tools; the model itself gets the cell to write instead (it made up arguments)
    told = coder.call("add_modifier", {"name": "CoordinationAnalysis", "params": {"cutof": 3.0}}, model=True)
    assert told.is_error and "pipe.add(CoordinationAnalysis(cutof=3.0))" in told.text()
    assert "insert_cell" in coder.call("set_view", {"no_such_setting": True}, model=True).text()
    assert "insert_cell" not in coder.call("add_modifier", {"name": "Nope"}).text()   # a plugin tool's call
    assert not coder.call("search_api", {"query": "rdf"}, model=True).is_error
    assert not plain.call("list_styles", model=True).is_error   # offered without run_cell
    assert "coding agent" in system_prompt(True) and "add_modifier" not in system_prompt(True)
    assert SYSTEM_PROMPT == system_prompt(False) and "add_modifier" in SYSTEM_PROMPT
    client = NS(beta=NS(messages=NS(create=None)))
    assert Agent(coder, client=client).chat.system == system_prompt(True)
    assert Agent(plain, client=client).chat.system == SYSTEM_PROMPT


def test_search_api_finds_the_step_for_a_job():
    import json

    from ewald.llm.reference import reference_chunks, search_reference

    first = lambda q: search_reference(q, 1)[0]["text"]
    assert first("Li site occupancy, hops between sites and residence times").startswith("- `SiteHopping(")
    assert first("ring statistics of an amorphous network").startswith("- `FindRings(")
    assert first("isosurface of a charge density grid").startswith("- `CreateIsosurface(")
    assert search_reference("zzzz qqqq") == []
    # every reference line is in some piece, and a recipe keeps its title with its cells
    chunks = reference_chunks()
    assert any(t.startswith("MD trajectory: diffusion coefficient:") and "```python" in t for _, t in chunks)
    out = Toolset().call("search_api", {"query": "residence time of hopping ions"}).content
    assert out["results"][0]["text"].startswith("- `SiteHopping(")
    # a result carries the whole docstring: options explained after its first paragraph too
    assert "site_radius` > 0 it changes site only once" in out["results"][0]["text"]


def test_questions_carry_the_steps_that_match_their_words():
    from ewald.llm.evals import _gui_question
    from ewald.llm.notebook_prompt import related_part

    part = related_part("Li6PS5Cl AIMD /data/run1/XDATCAR.gz: Li가 자리 사이를 몇 번 hopping 했는지")
    assert part.startswith("Steps, functions and frame helpers of ewald") and "- `SiteHopping(" in part
    angles = related_part("bond angle distribution")   # bond_angles comes with the notebook's imports
    assert "- `bond_angles(" in angles and "(from ewald import bond_angles)" not in angles
    assert "import workflow_table)" in related_part("load workflow runs table")   # one that does not
    assert part.count("\n- `") <= 4 and "Site occupancy, hops between sites" in part
    assert related_part("안녕하세요") == "" and related_part("Again") == ""   # no matching words, or only common ones
    q = _gui_question(Toolset(), "ring size distribution", "ring size distribution")
    assert "- `FindRings(" in q and q.endswith("ring size distribution")
    plain = _gui_question(Toolset(), "ring size distribution")
    assert plain.endswith("ring size distribution") and "FindRings" not in plain


def test_plugin_functions_are_in_the_reference_and_found(monkeypatch):
    from ewald import plugins

    def fes_from_hills(hills, bins=None, *, kt: float = 2.5):
        """Free energy surface from metadynamics hills, like plumed sum_hills.

        Well-tempered runs are rescaled by (bias factor) / (bias factor - 1)."""

    fes_from_hills.__module__ = "ewald_plumed"
    monkeypatch.setattr(plugins, "functions",
                        lambda: {"fes_from_hills": plugins.FunctionPlugin("fes_from_hills", fes_from_hills,
                                                                          "ewald_plumed", "ewald-plumed")})
    ref = Toolset().call("python_api").content
    assert "`from ewald_plumed import fes_from_hills`" in ref
    assert "- `fes_from_hills(hills, bins=None, *, kt: float = 2.5)`: Free energy surface" in ref
    hit = Toolset().call("search_api", {"query": "free energy surface from metadynamics hills"}).content
    found = [r["text"] for r in hit["results"] if r["text"].startswith("- `fes_from_hills(")]
    assert found and "Well-tempered" in found[0]


def test_api_function_decorator_registers(monkeypatch):
    from ewald import plugins

    monkeypatch.setattr(plugins._registry, "functions", {})
    monkeypatch.setattr(plugins, "load_plugins", lambda *a, **k: None)

    @plugins.api_function
    def my_helper(x):
        """Double x."""
        return 2 * x

    assert plugins.functions()["my_helper"].function is my_helper and my_helper(2) == 4


def test_python_api_cells_run_as_documented(tmp_path, monkeypatch):
    """The notebook section of the API reference the AI reads: its cell kinds run on the default
    imports and the GUI recognizes them (step and view cells)."""
    import matplotlib

    from ewald import plugins
    from ewald.llm.reference import GUIDE
    from ewald.notebook import IMPORTS, Notebook
    from ewald.pipeline import Modifier

    matplotlib.use("Agg")
    for name in ("show(pipe, table=None", "paint(data, where, color)", "isolate(data, where)", "[each frame]",
                 'data.tables["DOS"]', "view(pipe, ...)"):
        assert name in GUIDE, name
    path = tmp_path / "cu.vasp"
    write(path, bulk("Cu", "fcc", a=3.615, cubic=True).repeat(2), format="vasp")
    nb = Notebook.from_py(f"# %%\n{IMPORTS}\n\n# %%\npipe = load({str(path)!r})\n\n"
                          "# %%\npipe.add(CoordinationAnalysis(cutoff=3.0))\n\n"
                          "# %% surface [each frame]\npaint(data, 'Coordination >= 12', 'gold')\n"
                          "fade(data, data['Position'][:, 2] > 3, 0.5)\n\n"
                          "# %%\nshow(pipe, table='coordination-rdf', xlim=(0, 3))\n\n"
                          "# %%\nview(pipe, style='Ball & stick', direction='z')\n")
    assert nb.run_all()
    assert [c.is_step for c in nb.cells] == [False, False, True, False, False, False]
    data = nb.namespace["pipe"].compute(0)
    assert np.allclose(data["Color"][0], matplotlib.colors.to_rgb("gold"))
    assert nb.namespace["pipe"].view.direction == "z"

    # python_api lists the modifier plugins installed here, which the model can add too
    tracker = type("GrainTracker", (Modifier,), {"__doc__": "Track grains."})
    monkeypatch.setattr(plugins, "modifiers",
                        lambda: {"GrainTracker": plugins.ModifierPlugin("GrainTracker", tracker, "Plugins", "", "python")})
    assert "`GrainTracker()`: Track grains." in Toolset().call("python_api").content


def test_model_habits_from_the_2026_12_probe(tmp_path):
    """What Sonnet wrote in the 2026-12-06 probe and had to fix by hand: the structure verbs come
    with the default imports, ``hide`` handed to ``pipe.add`` says where it belongs, "ParticleType"
    reads "Particle Type" in Python and an HTML-escaped "&lt;" in an expression is a "<"."""
    from ewald.notebook import IMPORTS, Notebook
    from ewald.paint import hide

    path = tmp_path / "cu.vasp"
    write(path, bulk("Cu", "fcc", a=3.615, cubic=True).repeat(2), format="vasp")
    nb = Notebook.from_py(f"# %%\n{IMPORTS}\n\n# %%\npipe = load({str(path)!r})\n\n"
                          "# %%\ncounts = cna(pipe).counts\n"
                          "assert ptm and voronoi and bond_angles and clusters\n")
    assert nb.run_all()
    assert nb.namespace["counts"]["FCC"] == 32
    with pytest.raises(TypeError, match=r"(?s)not a step for pipe.add.*\[each frame\]"):
        hide("StructureType == 1")
    with pytest.raises(TypeError, match="not a step"):
        hide(np.ones(3, bool), "x")
    data = nb.namespace["pipe"].compute(0)
    with pytest.raises(KeyError, match=r"how expressions spell 'Particle Type'; in Python use its name"):
        data.particles["ParticleType"]
    assert np.array_equal(np.asarray(data.cell), data.cell[:, :])   # OVITO's 3 x 4, as indexing gives it
    assert np.allclose(np.asarray(data.cell)[:3, :3], data.cell.matrix.T)
    from ewald.modifiers.expression import evaluate

    assert np.count_nonzero(evaluate("ParticleIndex &lt; 3 &amp;&amp; ParticleIndex &gt;= 1", data)) == 2


#: the files the reference's examples load, mapped to shipped example data
_REFERENCE_FILES = {"POSCAR": ("examples", "POSCAR.SrTiO3"), "XDATCAR": ("examples", "XDATCAR.Si"),
                    "dump.lammpstrj": ("examples", "Cu_void.lammpstrj"), "CHGCAR": ("examples", "CHGCAR.Si"),
                    "neb/": ("tests", "vasp/neb")}


def _reference_path(name):
    from pathlib import Path

    from ewald import examples

    where, rel = _REFERENCE_FILES[name]
    return examples.path(rel) if where == "examples" else Path(__file__).parent / "data" / Path(rel)


@pytest.mark.parametrize("index", range(8))
def test_reference_examples_run(index):
    """The notebook examples of the API reference the AI reads (the opening one and every recipe) run as
    written on real files, every cell succeeds and its step and view cells are what the GUI recognizes."""
    import re

    import matplotlib

    from ewald.llm import reference
    from ewald.notebook import IMPORTS, Notebook

    matplotlib.use("Agg")
    if index == 0:
        cells, name = re.search(r"```python\n(# %%.*?)```", reference.GUIDE, re.S).group(1), "XDATCAR"
    else:
        _, name, cells = reference.RECIPES[index - 1]
    assert len(reference.RECIPES) == 7, "a recipe was added or removed: change the range above"
    assert f'load("{name}")' in cells
    cells = cells.replace(f'load("{name}")', f"load({str(_reference_path(name))!r})")
    nb = Notebook.from_py(f"# %%\n{IMPORTS}\n\n" + cells)
    assert nb.run_all(), [(c.source, c.outputs) for c in nb.cells if c.state == "error"]
    for cell in nb.cells:
        if cell.source.startswith("pipe.add("):
            assert cell.is_step, cell.source


def test_reference_lists_outputs_signatures_and_moved_modifiers():
    """What a model needs to chain steps: each modifier's outputs and units, grouped by family, exact
    function signatures read from the code, and where the modifiers that moved to plugins went."""
    import re

    from ewald.llm.reference import api_reference
    from ewald.modifiers import MOVED

    ref = api_reference()
    assert "### Structure identification and local order" in ref and "### Other" not in ref
    assert "`MeanSquaredDisplacement.diffusion_coefficient`" in ref       # outputs beyond the first paragraph
    assert "tables['NEB']" in ref and not re.search(r"(?<!`)``(?!`)|:class:|:func:", ref)   # Markdown, not reST
    assert "- `show(source, table: str | None = None" in ref and "- `paint(data, where, color, label: str | None = None) -> None`" in ref
    assert all(f"`{name}`" in ref for name in MOVED) and "ewald-plumed" in ref
    assert ref.index("## Recipes") < ref.index("## Functions") < ref.index("## Modifiers")


def test_notebook_tools_read_insert_edit_move_delete(tmp_path):
    from ewald.notebook import Notebook

    path = tmp_path / "cu.vasp"
    write(path, bulk("Cu", "fcc", a=3.615, cubic=True).repeat(2), format="vasp")
    nb = Notebook.from_py(f"# %%\nfrom ewald import load\nfrom ewald.modifiers import *\npipe = load({str(path)!r})\n\n"
                          "# %%\npipe.add(CoordinationAnalysis(cutoff=3.0))\n\n# %%\nprint('hi')\n")
    assert nb.run_all()
    ts = Toolset(nb.pipeline, notebook=nb)
    names = [d["name"] for d in ts.definitions()]
    assert {"list_cells", "read_cell", "insert_cell", "edit_cell", "move_cell", "delete_cell"} <= set(names)
    assert "run_cell" not in names and "run_cell" not in [d["name"] for d in Toolset(None).definitions()]

    cells = ts.call("list_cells").content["cells"]
    assert [c["kind"] for c in cells] == ["code", "step", "code"] and cells[1]["modifier"] == "CoordinationAnalysis"
    read = ts.call("read_cell", {"index": 2}).content
    assert read["source"] == "print('hi')" and read["outputs"] == [{"kind": "text", "text": "hi\n"}]
    assert ts.call("read_cell", {"index": 1}).content["params"]["cutoff"] == 3.0

    # step parameters: the step's call is rewritten with the new literal values and the cell runs
    old = nb.pipeline.modifiers[0]
    r = ts.call("edit_cell", {"index": 1, "params": {"cutoff": 2.8}})
    assert not r.is_error and nb.cells[1].source == "pipe.add(CoordinationAnalysis(cutoff=2.8))"
    assert nb.pipeline.modifiers[0] is not old and nb.pipeline.modifiers[0].cutoff == 2.8   # the cell ran
    assert nb.cells[1].added == nb.pipeline.modifiers and nb.cells[1].state == "ok"
    assert ts.call("edit_cell", {"index": 1, "params": {"nope": 1}}).is_error
    assert ts.call("edit_cell", {"index": 1, "params": {"cutoff": "far"}}).is_error
    assert nb.cells[1].source.endswith("cutoff=2.8))") and nb.pipeline.modifiers[0].cutoff == 2.8

    # inserted and edited cells are not run
    new = ts.call("insert_cell", {"source": "y = 2", "index": 2}).content["inserted"]
    assert new["index"] == 2 and nb.cells[2].state == "new" and "y" not in nb.namespace
    assert ts.call("edit_cell", {"id": new["id"], "old_text": "2", "new_text": "3"}).content["edited"]["first_line"] == "y = 3"
    assert ts.call("edit_cell", {"index": 2, "old_text": "zzz", "new_text": "1"}).is_error
    assert ts.call("edit_cell", {"index": 2}).is_error                     # nothing to change
    assert "y" not in nb.namespace

    # a step cell's new source takes its old step out of the pipeline until the cell runs again
    r = ts.call("edit_cell", {"index": 1, "source": "pipe.add(CoordinationAnalysis(cutoff=3.5))"}).content
    assert "note" in r and nb.pipeline.modifiers == [] and nb.cells[1].state == "stale"

    ts.call("move_cell", {"index": 3, "to": 1})
    assert nb.cells[1].source == "print('hi')"
    before = [c.source for c in nb.cells]
    ts.call("move_cell", {"index": 1, "count": 2, "to": 99})            # a block, like a dragged selection
    assert [c.source for c in nb.cells] == before[:1] + before[3:] + before[1:3]
    ts.call("move_cell", {"index": len(nb.cells) - 2, "count": 2, "to": 1})
    assert [c.source for c in nb.cells] == before
    ts.call("delete_cell", {"index": 1})
    assert len(nb.cells) == 3 and ts.call("read_cell", {"index": 9}).is_error
    ts.call("insert_cell", {"source": "# Notes", "kind": "markdown"})
    assert nb.cells[-1].kind == "markdown" and nb.cells[-1].state == "ok"


def test_notebook_tools_run_cell_with_allow_code():
    from ewald.notebook import Notebook

    nb = Notebook.from_py("# %%\nx = 6\n\n# %%\nprint(x * 7)\n")
    ts = Toolset(None, notebook=nb, allow_code=True)
    assert "run_cell" in [d["name"] for d in ts.definitions()]
    assert ts.call("run_cell", {"index": 0}).content["ok"]
    r = ts.call("run_cell", {"index": 1})
    assert not r.is_error and r.content["outputs"] == [{"kind": "text", "text": "42\n"}]
    ts.call("insert_cell", {"source": "1 / 0"})
    r = ts.call("run_cell", {"index": -1})
    assert r.is_error and r.content["state"] == "error" and "ZeroDivisionError" in r.content["outputs"][0]["text"]
    assert "run_cell" not in [d["name"] for d in Toolset(None).definitions()]   # not without allow_code


def test_notebook_tools_read_a_percent_marker_as_the_cells_header(tmp_path):
    """The model writes cells as python_api shows them, '# %% name [each frame]' first: the marker
    sets the cell's title and frame tag rather than staying in the code, where the step would run
    once without `data` (a NameError in the first real-model eval runs)."""
    from ewald.notebook import Notebook, cell_from_source, split_header

    path = tmp_path / "cu.vasp"
    write(path, bulk("Cu", "fcc", a=3.615, cubic=True).repeat(2), format="vasp")
    nb = Notebook.from_py(f"# %%\nfrom ewald import load\nfrom ewald.paint import hide\npipe = load({str(path)!r})\n")
    assert nb.run_all()
    ts = Toolset(nb.pipeline, notebook=nb, allow_code=True)
    r = ts.call("insert_cell", {"source": "# %% top half [each frame]\nhide(data, 'Position.Z > 3')\n"})
    assert not r.is_error, r.content
    cell = nb.cells[-1]
    assert (cell.title, cell.frames, cell.source, cell.state) == ("top half", "each", "hide(data, 'Position.Z > 3')", "ok")
    hidden = nb.pipeline.compute(0)["Transparency"]
    assert 0 < (hidden > 0.99).sum() < len(hidden)

    r = ts.call("edit_cell", {"index": -1, "source": "# %% [all frames]\nhide(data, 'Position.Z > 1')"})
    assert not r.is_error and nb.cells[-1].frames == "all" and nb.cells[-1].title == "top half"
    assert nb.cells[-1].source == "hide(data, 'Position.Z > 1')"

    ts.call("insert_cell", {"source": "# %% [markdown]\n# Notes"})
    assert nb.cells[-1].kind == "markdown" and nb.cells[-1].source == "Notes"
    assert split_header("x = 1\n# %%\n") is None and cell_from_source("x = 1").source == "x = 1"
    assert split_header("\n# %% a\nx = 1") == ("code", "a", "", "x = 1")


def test_notebook_tools_run_the_cells_they_write_when_allowed():
    from ewald.llm.notebook_tools import NotebookAccess
    from ewald.notebook import Notebook

    nb = Notebook.from_py("# %%\nx = 6\n")
    allowed = [True]
    ts = Toolset(None, notebook=NotebookAccess(nb, can_run=lambda: allowed[0]))
    r = ts.call("insert_cell", {"source": "print(x * 7)"})       # x = 6 has not run: NameError
    assert r.is_error and r.content["run"]["state"] == "error" and nb.cells[-1].state == "error"
    ts.call("run_cell", {"index": 0})
    r = ts.call("edit_cell", {"index": -1, "old_text": "7", "new_text": "7 + 0"})
    assert not r.is_error and r.content["run"]["outputs"] == [{"kind": "text", "text": "42\n"}]
    r = ts.call("insert_cell", {"source": "y = 1", "run": False})
    assert "run" not in r.content and nb.cells[-1].state == "new"
    ts.call("insert_cell", {"source": "# Notes", "kind": "markdown"})   # markdown never runs
    allowed[0] = False                                             # the user unticks the preference
    r = ts.call("insert_cell", {"source": "z = 2"})
    assert "run" not in r.content and "not run" in r.content["note"] and nb.cells[-1].state == "new"
    assert "z" not in nb.namespace


def test_agent_stops_when_cancelled_and_forgets_the_question(cu_fcc):
    import threading

    from ewald.llm.agent import Cancelled

    cancel = threading.Event()
    ts = Toolset(Pipeline(StaticSource(cu_fcc)))
    ran = []
    ts.tools["show_pipeline"].function = lambda: ran.append(1) or {}

    class StopAfterFirst(FakeClient):
        def _create(self, **params):
            out = super()._create(**params)
            cancel.set()                         # Stop pressed while this request was on the wire
            return out

    client = StopAfterFirst([NS(stop_reason="tool_use", content=[_tool_use("t1", "show_pipeline", {})])])
    agent = Agent(ts, client=client, fallbacks=False)
    with pytest.raises(Cancelled):
        agent.ask("loop", cancel=cancel)
    assert ran == [] and agent.messages == []    # no tool ran; the conversation is as before
    client.responses.append(NS(stop_reason="end_turn", content=[_text("Hi.")]))
    assert agent.ask("hello", cancel=threading.Event()) == "Hi." and len(agent.messages) == 2


def test_failed_cells_lists_errors():
    from ewald.llm.notebook_tools import failed_cells
    from ewald.notebook import Notebook

    nb = Notebook.from_py("# %%\nx = 1\n\n# %%\n1 / 0\n")
    nb.run_all()
    text = failed_cells(nb)
    assert text.startswith("cell index 1 (1 / 0):") and "ZeroDivisionError" in text
    nb.cells[1].source = "1 / 1"
    nb.run_all()
    assert failed_cells(nb) == ""


# ------------------------------------------------------------------ the AI changes results only through cells

#: Every built-in tool, by what it may change. A new tool fails test_every_tool_is_classified until it
#: is listed here; one that changes the pipeline, the view or files must do it by writing and running a cell.
READ_ONLY_TOOLS = {"describe_frame", "describe_selection", "describe_trajectory", "event_details", "list_modifiers",
                   "show_pipeline", "set_frame", "evaluate_expression", "compute_rdf", "analyze_symmetry",
                   "compute_diffraction", "compute_msd", "check_run", "render_image", "get_view", "list_visuals",
                   "list_overlays", "list_styles", "get_script", "python_api", "search_api", "list_cells", "read_cell", "list_codes",
                   "report_missing_step"}
WORKFLOW_TOOLS = {"list_workflows", "describe_workflow"}   # read-only; offered with a workflow source (test_workflow.py)
CELL_WRITING_TOOLS = set(tools_mod.CELL_WRITERS)
CELL_EDITING_TOOLS = {"insert_cell", "edit_cell", "move_cell", "delete_cell", "run_cell"}


def test_every_tool_is_classified():
    from ewald import plugins

    names = set(Toolset(allow_code=True).tools) - set(plugins.tools())
    assert names == READ_ONLY_TOOLS | CELL_WRITING_TOOLS | CELL_EDITING_TOOLS | WORKFLOW_TOOLS


def test_tools_do_not_touch_the_pipeline_or_view_directly():
    """tools.py changes modifiers and view settings only by running cells, never by hand."""
    import inspect
    import re

    # the one exception undoes what a plugin tool changed by hand
    src = inspect.getsource(tools_mod).replace(inspect.getsource(tools_mod.Toolset._undo_outside_cells), "")
    hits = re.findall(r"\.modifiers\.(?:append|insert|pop|remove|extend|clear)\(|\.modifiers\[[^\]]*\]\s*=(?!=)"
                      r"|\.view\.(?:update|reset|rotate|look|color|radius|surface|zoom_by)\(|\.view\.\w+\s*=(?!=)", src)
    assert hits == []


def _state(nb):
    pipe = nb.pipeline
    return [repr(m) for m in pipe.modifiers], pipe.view.changed(), nb.snapshot()


def test_read_only_tools_change_nothing(cu_file, fake_render):
    ts = Toolset()
    ts.call("load_structure", {"path": str(cu_file)})
    ts.call("add_modifier", {"name": "CoordinationAnalysis", "params": {"cutoff": 3.0}})
    nb = ts.notebook
    before = _state(nb)
    calls = {"describe_selection": {"indices": [0], "image": False}, "event_details": {"frame": 1},
             "evaluate_expression": {"expression": "Coordination > 0"}, "compute_rdf": {"cutoff": 4.0},
             "set_frame": {"frame": 2}, "render_image": {"theme": "VESTA", "direction": "x"},
             "read_cell": {"index": 0}, "search_api": {"query": "coordination"},
             "report_missing_step": {"goal": "octahedral tilt angles"}}
    for name in sorted(READ_ONLY_TOOLS):
        r = ts.call(name, calls.get(name, {}))
        assert not r.is_error, (name, r.content)
        assert _state(nb) == before, name


def test_the_notebook_alone_reproduces_what_the_tools_did(cu_file, fake_render, tmp_path):
    from ewald.notebook import Notebook, _owned

    ts = Toolset(workdir=str(tmp_path))
    steps = [("load_structure", {"path": str(cu_file)}),
             ("add_modifier", {"name": "CoordinationAnalysis", "params": {"cutoff": 3.0}}),
             ("add_modifier", {"name": "ExpressionSelection", "params": {"expression": "Coordination == 12"}}),
             ("add_modifier", {"name": "Slice", "params": {"distance": 5.0, "width": 4.0, "select": True}, "index": 0}),
             ("remove_modifier", {"index": 2}),
             ("set_view", {"bonds": False, "colors": {"Cu": "gold"}, "direction": "z"}),
             ("add_overlay", {"name": "Coordinate tripod"}),
             ("set_view", {"reset": ["colors"], "background": "white", "rotate": [10, 0]}),
             ("remove_overlay", {"index": 0}),
             ("export_file", {"path": "out.extxyz", "frames": "all"})]
    for name, args in steps:
        r = ts.call(name, args)
        assert not r.is_error, (name, r.content)
        nb, pipe = ts.notebook, ts.pipeline
        assert [id(m) for m in pipe.modifiers] == [id(m) for m in _owned(nb.cells)], name   # every step is a cell's
        assert all(c.state == "ok" for c in nb.cells if c.kind == "code"), name           # and every cell ran
    assert [type(m).__name__ for m in ts.pipeline.modifiers] == ["Slice", "CoordinationAnalysis"]
    assert ts.pipeline.view.changed()["background"] == "white" and "colors" not in ts.pipeline.view.changed()
    assert (tmp_path / "out.extxyz").exists()

    again = Notebook.from_py(ts.notebook.to_py())    # a fresh run of the cells alone
    (tmp_path / "out.extxyz").unlink()
    assert again.run_all()
    assert _state(again)[:2] == _state(ts.notebook)[:2] and (tmp_path / "out.extxyz").exists()


def test_add_modifier_never_goes_above_the_load_cell(cu_file):
    # a real model asked for index 2 in a NEB folder whose load cell adds three steps itself: the
    # new cell went above the load cell
    from ewald.notebook import Notebook

    nb = Notebook.from_py(f"# %%\nfrom ewald import load\nfrom ewald.modifiers import *\n"
                          f"pipe = load({str(cu_file)!r})\npipe.add(UnwrapTrajectories())\n"
                          f"pipe.add(CoordinationAnalysis(cutoff=3.0))\n")
    assert nb.run_all()
    ts = Toolset(notebook=nb)
    r = ts.call("add_modifier", {"name": "ExpressionSelection", "params": {"expression": "Coordination == 12"},
                                 "index": 1})
    assert not r.is_error, r.content
    assert len(nb.cells) == 2 and "load(" in nb.cells[0].source and "ExpressionSelection" in nb.cells[1].source
    assert Notebook.from_py(nb.to_py()).run_all()


def test_cell_writing_tools_refuse_a_restricted_notebook(cu_file):
    from ewald.notebook import Notebook

    nb = Notebook.from_py(f"# %%\nfrom ewald import load\npipe = load({str(cu_file)!r})\n")
    assert nb.run_all()
    nb.restricted = True                              # an .ewd file not trusted yet
    ts = Toolset(notebook=nb)
    r = ts.call("add_modifier", {"name": "CoordinationAnalysis"})
    assert r.is_error and "trust" in r.content and nb.pipeline.modifiers == [] and len(nb.cells) == 1
    assert ts.call("set_view", {"bonds": False}).is_error and nb.pipeline.view.changed() == {}


def test_touched_cells_names_the_cells_the_tools_wrote(cu_file):
    """Every tool that writes, runs or deletes a cell says which one (index and id), so the AI chat
    can link to it ("Edited cell 2") instead of relying on the model's text."""
    from ewald.llm.notebook_tools import NotebookAccess, touched_cells
    from ewald.notebook import Notebook

    nb = Notebook.from_py(f"# %%\nfrom ewald import load\npipe = load({str(cu_file)!r})\n")
    assert nb.run_all()
    ts = Toolset(None, notebook=NotebookAccess(nb, can_run=True))

    def refs(name, args):
        return touched_cells(name, ts.call(name, args))

    step = refs("add_modifier", {"name": "CoordinationAnalysis", "params": {"cutoff": 3.0}})
    assert step == [{"id": nb.cells[1].id, "index": 1, "verb": "Added step in"}]
    view = refs("set_view", {"bonds": False})
    cell = nb.view_cell()
    assert view == [{"id": cell.id, "index": nb.cells.index(cell), "verb": "Changed view in"}]
    new = refs("insert_cell", {"source": "x = 1"})
    assert new == [{"id": nb.cells[-1].id, "index": len(nb.cells) - 1, "verb": "Inserted and ran"}]
    assert refs("insert_cell", {"source": "y = 1", "run": False})[0]["verb"] == "Inserted"
    assert refs("edit_cell", {"index": 1, "params": {"cutoff": 3.2}}) == [
        {"id": nb.cells[1].id, "index": 1, "verb": "Edited"}]
    assert refs("edit_cell", {"index": -1, "source": "y = 2"})[0]["verb"] == "Edited and ran"
    assert refs("run_cell", {"index": 0}) == [{"id": nb.cells[0].id, "index": 0, "verb": "Ran"}]
    k = len(nb.cells) - 1
    assert refs("delete_cell", {"index": -1}) == [{"id": None, "index": k, "verb": "Deleted"}]
    assert refs("list_cells", {}) == [] and touched_cells("x", "an error") == []


def test_a_cell_written_but_not_run_says_so(cu_file):
    """When the notebook cannot run a cell now (the user's cells run, the tab closed, Stop),
    insert_cell/edit_cell report the cell as written but not run instead of a bare error, so the
    model does not write it again; edit_cell's params keep the old values."""
    from ewald.llm.notebook_tools import NotebookAccess, NotRun
    from ewald.notebook import Notebook

    nb = Notebook.from_py(f"# %%\nfrom ewald import load\npipe = load({str(cu_file)!r})\n\n"
                          "# %%\nfrom ewald.modifiers import CoordinationAnalysis\npipe.add(CoordinationAnalysis(cutoff=3.0))\n")
    assert nb.run_all()

    class Busy(NotebookAccess):
        def run(self, nb, cell):
            raise NotRun("not run: cells of this notebook are running already")

    ts = Toolset(None, notebook=Busy(nb, can_run=True))
    n = len(nb.cells)
    r = ts.call("insert_cell", {"source": "x = 1"})
    assert not r.is_error and "written but not run" in r.content["note"] and len(nb.cells) == n + 1
    r = ts.call("edit_cell", {"index": 1, "params": {"cutoff": 3.2}})
    assert r.is_error and "parameters not changed" in r.content
    assert "cutoff=3.0" in nb.cells[1].source


def test_export_file_makes_folders_only_in_its_cell(cu_file, tmp_path):
    """export_file's missing folders are made by the cell it runs (io.export_file), so a call
    refused before that leaves nothing on disk."""
    ts = Toolset(workdir=str(tmp_path / "work"))
    ts.call("load_structure", {"path": str(cu_file)})
    res = ts.call("export_file", {"path": "sub/dir/out.extxyz"})
    assert not res.is_error, res.content
    assert (tmp_path / "work" / "sub" / "dir" / "out.extxyz").is_file()
    assert "export_file(" in ts.notebook.cells[res.content["cell"]].source
    res = ts.call("export_file", {"path": "new/out.extxyz", "format": "no-such-writer"})
    assert res.is_error and not (tmp_path / "work" / "new").exists()


def test_set_view_tab_writes_and_runs_a_view_tab_cell(cu_file):
    """set_view with 'tab' sets a view tab (another 3D viewport tab) through its own view(pipe, tab=...)
    cell; get_view lists the tabs and reads one."""
    from ewald.notebook import Notebook

    nb = Notebook.from_py(f"# %%\nfrom ewald import load\npipe = load({str(cu_file)!r})\n")
    assert nb.run_all()
    ts = Toolset(notebook=nb)
    r = ts.call("set_view", {"tab": "Top", "direction": "z"})
    assert not r.is_error, r.content
    out = r.content
    assert out["tab"] == "Top" and out["code"] == "view(pipe, tab='Top', direction='z')"
    assert nb.pipeline.views["Top"].changed() == {"direction": "z"} and nb.pipeline.view.changed() == {}
    cell = nb.view_cell("Top")
    assert cell is not None and cell.state == "ok" and nb.view_cell() is None
    assert not ts.call("set_view", {"tab": "Top", "bonds": False}).is_error
    assert nb.pipeline.views["Top"].changed() == {"bonds": False, "direction": "z"}
    assert [c for c in nb.cells if "tab='Top'" in c.source] == [cell]
    got = ts.call("get_view", {"tab": "Top"}).content
    assert got["tabs"] == ["Top"] and got["changed"] == {"bonds": False, "direction": "z"}
    assert ts.call("get_view", {}).content["changed"] == {}
    again = Notebook.from_py(nb.to_py())
    assert again.run_all() and again.pipeline.views["Top"].changed() == {"bonds": False, "direction": "z"}


def test_tool_arguments_it_does_not_take_and_settings_already_set(cu_file):
    """An argument a tool does not take is an error naming what it takes (and set_view for a view
    setting), not a Python TypeError; set_view says which settings already had the value asked for,
    so the model does not tell the user it was ignored (2026-10-29 probe)."""
    from ewald.notebook import Notebook

    nb = Notebook.from_py(f"# %%\nfrom ewald import load\npipe = load({str(cu_file)!r})\n")
    assert nb.run_all()
    ts = Toolset(notebook=nb)
    r = ts.call("render_image", {"legend": True})
    assert r.is_error and "has no argument 'legend'" in r.content and "set_view" in r.content
    assert "TypeError" not in r.content and "frame" in r.content
    r = ts.call("set_view", {"bonds": False, "radius_scale": 0.5})
    assert not r.is_error and r.content["changed"] == {"bonds": False}
    assert r.content["unchanged"] == {"radius_scale": 0.5}


def test_tools_edit_the_cell_that_does_the_job_instead_of_adding_another(cu_file):
    """Changing an option of something the notebook already does edits that cell: add_modifier and
    insert_cell refuse a second step of the same modifier or a second plot of the same table (it
    would overwrite the first one's outputs) and name the cell, unless again=true."""
    from ewald.llm.notebook_tools import cell_job, place_code, same_cells
    from ewald.notebook import Notebook

    nb = Notebook.from_py(f"# %%\nfrom ewald import load\nfrom ewald.modifiers import *\nfrom ewald.views import show\n"
                          f"pipe = load({str(cu_file)!r})\n\n# %%\npipe.add(CoordinationAnalysis(cutoff=3.0))\n\n"
                          "# %%\nshow(pipe, table='coordination-rdf')\n\n# %%\npipe.add(ComputeProperty(output='A', "
                          "expressions='1'))\n")
    assert nb.run_all()
    ts = Toolset(notebook=nb, allow_code=True)
    r = ts.call("add_modifier", {"name": "CoordinationAnalysis", "params": {"cutoff": 5.0}})
    assert r.is_error and "cell 2 (index 1)" in r.content and "edit_cell" in r.content and len(nb.cells) == 4
    r = ts.call("insert_cell", {"source": "show(pipe, table='coordination-rdf', xlim=(2, 4))"})
    assert r.is_error and "cell 3 (index 2)" in r.content and len(nb.cells) == 4
    r = ts.call("insert_cell", {"source": "# %% another\npipe.add(CoordinationAnalysis(cutoff=5.0))"})
    assert r.is_error and len(nb.cells) == 4                       # a header line does not hide it
    # other jobs are new cells: another property, another table, a different step
    assert not ts.call("add_modifier", {"name": "ComputeProperty", "params": {"output": "B",
                                                                              "expressions": "2"}}).is_error
    assert not ts.call("insert_cell", {"source": "show(pipe, histogram='Coordination')"}).is_error
    assert len(nb.cells) == 6
    r = ts.call("add_modifier", {"name": "CoordinationAnalysis", "params": {"cutoff": 5.0}, "again": True})
    assert not r.is_error and len(nb.cells) == 7                   # the user asked for both

    assert cell_job("pipe.add(CoordinationAnalysis(cutoff=1))") == ("step", "CoordinationAnalysis", ())
    assert cell_job("view(pipe, bonds=False)") == ("view", None) and cell_job("  ") is None
    assert same_cells(nb, "x = 1") == [] and same_cells(nb, "show(pipe, table='coordination-rdf')") == [2]
    assert place_code(nb, "show(pipe, table='coordination-rdf', xlim=(1, 2))") == 2
    assert place_code(nb, "pipe.add(CoordinationAnalysis(cutoff=4.0))") is None   # two such steps now: a guess


def test_notebook_context_numbers_cells_and_shows_outputs(cu_file):
    from ewald.llm.notebook_tools import notebook_context
    from ewald.notebook import Notebook

    nb = Notebook.from_py(f"# %%\nfrom ewald import load\nfrom ewald.modifiers import *\npipe = load({str(cu_file)!r})\n\n"
                          "# %% count\nprint(pipe.compute(0).count)\n\n# %%\npipe.add(CoordinationAnalysis(cutoff=3.0))\n\n"
                          "# %%\n1/0\n\n# %%\nx = 2\n\n# %% [markdown]\n# Notes\n")
    nb.run_all()
    text = notebook_context(nb)
    assert "# [cell 1 · index 0 · code · ok]\n# %%\nfrom ewald import load" in text
    assert "# [cell 2 · index 1 · code · ok]\n# %% count\nprint(" in text and "# [output: text: 108]" in text
    assert "# [cell 3 · index 2 · step CoordinationAnalysis · ok]" in text
    assert "# [output: error: ZeroDivisionError: division by zero]" in text
    assert "· not run]" in text or "· out of date]" in text      # the cell after the failed one
    assert "# [cell 6 · index 5 · markdown]\n# %% [markdown]\n# Notes" in text
    assert text.replace("\n\n", "\n").count("# %%") == len(nb.cells)


def test_error_tool_results_carry_text_only():
    """The Messages API refuses images in a tool result marked is_error (a cell that drew a
    figure, then failed; seen in a real eval run, 2026-10-26)."""
    from types import SimpleNamespace as NS

    from ewald.llm.chat import AnthropicChat
    from ewald.llm.tools import ToolResult

    chat = AnthropicChat(NS(), "m")
    png = b"\x89PNG fake"
    chat.tool_results([(NS(id="t1"), ToolResult({"error": "boom"}, [png], is_error=True)),
                       (NS(id="t2"), ToolResult({"ok": 1}, [png]))])
    bad, good = chat.messages[-1]["content"]
    assert bad["is_error"] and [c["type"] for c in bad["content"]] == ["text"]
    assert "1 image(s) not sent" in bad["content"][0]["text"]
    assert [c["type"] for c in good["content"]] == ["text", "image"]


def test_builtin_tools_come_from_their_group_modules_in_a_fixed_order():
    """The built-in tools are defined in ``llm/tooldefs/`` (one module per group). Their order is
    part of the cached prompt, so moving a tool between groups must not reorder them unnoticed."""
    from ewald.llm.tools import Toolset

    ts = Toolset()
    builtin = [name for name, tool in ts.tools.items() if not tool.plugin]
    assert builtin[:35] == [
        "load_structure", "describe_frame", "describe_selection", "describe_trajectory", "event_details",
        "list_modifiers", "add_modifier", "remove_modifier", "show_pipeline", "set_frame", "evaluate_expression",
        "compute_rdf", "analyze_symmetry", "compute_diffraction", "compute_msd", "check_run",
        "render_image", "get_view", "set_view", "list_visuals", "add_visual", "remove_visual", "list_overlays",
        "add_overlay", "remove_overlay", "list_styles",
        "export_file", "get_script", "python_api", "search_api", "report_missing_step",
        "list_workflows", "open_workflow", "describe_workflow", "add_analysis"]
    modules = {ts.tools[n].function.__module__.rsplit(".", 1)[-1] for n in builtin[:35]}
    assert modules == {"structure", "analysis", "view", "export", "workflows"}


def test_unknown_tool_says_where_a_python_function_goes():
    """A model that calls ewald's Python functions as tools (``show``) is told to write a cell;
    a misspelt tool gets the closest names."""
    from ewald.llm.tools import Toolset, unknown_tool_message

    ts = Toolset()
    res = ts.call("show", {"table": "msd"})
    assert res.is_error and "Python function of ewald, not a tool" in res.content and "show(...)" in res.content
    assert "a notebook cell" in ts.call("rdf", {}).content and "Python function" in ts.call("CoordinationAnalysis").content
    assert "did you mean 'python_api'" in ts.call("python_ap", {}).content
    assert unknown_tool_message("zzz", ["a", "b"]) == "unknown tool 'zzz'; available: a, b"
    assert "Python code you give the user" in unknown_tool_message("show", ["a"], cells=False)


def test_a_korean_question_names_the_language_of_the_answer():
    """Sonnet answered a Korean request full of English terms in English (cascade task, 2026-12-13):
    the turn now ends by naming the language to answer in."""
    from ewald.llm.notebook_prompt import language_note, question_language, with_language_note
    from ewald.llm.selection import selection_prompt

    cascade = ("Cu에서 1 keV PKA collision cascade 시뮬레이션이야 (variable timestep이라 dump에 time이 있어). "
               "Wigner-Seitz analysis로 시간에 따른 vacancy와 interstitial 수(Frenkel pair 수)를 plot하고")
    assert question_language(cascade) == "Korean" and question_language("MSD 그려줘") == "Korean"
    assert question_language("このトラジェクトリのRDFを描いて") == "Japanese"
    assert question_language("画出径向分布函数") == "Chinese"
    assert question_language("Покажи RDF для этой траектории") == "Russian"
    for english in ("What is the MSD of Li?", "plot g(r) for 김민수 sample", "Compute RDF in Å for ZrO₂",
                    "Plot the RDF of /home/김철수/run/dump.lammps", "load `C:\\데이터\\run`"):
        assert question_language(english) is None and language_note(english) == ""
        assert with_language_note(english) == english
    asked = with_language_note(cascade)
    assert asked.startswith(cascade) and asked.endswith("as they are.)") and "in Korean" in asked
    # the eval's English answer hint after the question outweighed it, and no note was sent
    from ewald.llm.evals import ANSWER_HINT, _gui_question

    assert question_language(cascade + ANSWER_HINT) is None
    hinted = with_language_note(cascade + ANSWER_HINT, cascade)
    assert ANSWER_HINT.strip() in hinted and hinted.endswith("as they are.)")

    class _NoNotebook:
        notebook = None

    assert _gui_question(_NoNotebook(), hinted, "", cascade) == hinted
    assert _gui_question(_NoNotebook(), "MSD 그려줘").endswith("as they are.)")
    prompt = selection_prompt("이 원자들은 왜 움직였어?", {"selection": {"count": 2}, "frame": 0})
    assert prompt.rstrip().endswith("as they are.)")
