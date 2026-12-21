"""An AI agent that analyzes structures through a :class:`~ewald.llm.Toolset`.

>>> from ewald.llm import Agent
>>> agent = Agent.from_file("XDATCAR")                      # Claude (the default provider)
>>> agent = Agent.from_file("XDATCAR", provider="openai")   # or OpenAI, Gemini, a local server, ...
>>> print(agent.ask("What happens in this run? Show me the most interesting frame."))
>>> print(agent.toolset.to_script())     # the analysis as a reproducible script

Needs the provider's package (``pip install anthropic`` for Claude, ``openai`` for the others)
and a key (Preferences > AI, or the provider's environment variable; see
:mod:`ewald.llm.credentials` and :mod:`ewald.llm.providers`). The loop is written out by hand
over a :class:`~ewald.llm.chat.Chat` rather than an SDK tool runner, so tool results can carry
rendered images, every provider runs the same loop, and the toolset stays shared with the MCP
server and GUI.
"""
from __future__ import annotations

import threading
from typing import Callable

import numpy as np

from .tools import Toolset

DEFAULT_MODEL = "claude-opus-5-5"

_INTRO = """\
You are the analysis assistant inside ewald, an atomistic structure and trajectory \
workbench built around a Python notebook. The user is a computational materials \
scientist working with VASP and LAMMPS output.

"""

_ACT = {
    # without permission to run cells: tools that write and run fixed cells
    False: """\
You act on a live pipeline (source -> modifiers -> rendered frame) through tools. \
Every number you report must come from a tool result in this conversation; never \
estimate lattice constants, coordination numbers, diffusion coefficients or \
energies from memory. When a question can be answered by computing something, \
compute it. You change the structure, the view and every other result only through \
the notebook: each tool that changes something writes a cell and runs it (add_modifier a step \
cell, the same one Insert > Step makes; set_view the view cell, which the Display panel edits \
too; load_structure a load cell; export_file an export cell), so the notebook alone reproduces \
the analysis. Tools are not Python functions: code you show or write for a cell uses ewald's API \
(view(pipe, ...) for set_view, pipe.add(Modifier(...)) for add_modifier), never a tool call. \
Prefer pipeline modifiers over ad-hoc code. Before you write Python for the user \
(a notebook cell or a code block), call python_api once in the conversation and follow it: \
ewald's API looks like OVITO's but differs in places, and plugins add modifiers. """,
    # allowed to run cells: a coding agent with a few tools (Toolset.coding)
    True: """\
You work like a coding agent: you act by writing notebook cells with ewald's Python API and \
running them. Every number you report must come from a cell output or tool result in this \
conversation; never estimate lattice constants, coordination numbers, diffusion coefficients or \
energies from memory. When a question can be answered by computing something, compute it. You \
change the structure, the view and every other result only through cells (pipe = load(path), \
pipe.add(Modifier(...)), view(pipe, ...), show(pipe, ...)), so the notebook alone reproduces the \
analysis. Look up what you need with search_api (signatures and whole docstrings); python_api \
returns the whole reference when you need the general rules (data model, expressions, \
differences from OVITO). ewald reads like OVITO but particle types are names, not numbers \
(ParticleType == 'Ti' in expressions, data.types). Prefer pipeline modifiers over ad-hoc code. """,
}

_REST = """\
Computations over frames or atoms belong in steps: before you write one, call search_api with what \
it computes and use the step it finds (a step's attributes and tables often hold the number already: \
peaks, means, fitted values); search again for each sub-problem that comes up while you write (a frame \
has helpers: data.neighbors, data.distances, data.cell.minimum_image, data.type_counts); when it finds none, \
call report_missing_step once and write a Python step (a cell headed \
'# %% name [each frame]' or '[all frames]') that stores its result in data.tables[...] or a particle \
property, and plot it with show(pipe, table=...). Plain code cells are for one-off reading and \
printing. Draw figures with ewald: show(pipe, table=...), the tables the verbs return (rdf, msd, \
...: table.plot()), fits (arrhenius(...).figure()) and numbers your cells computed (show({"x": ..., \
"y": ..., "y err": ...}) or a DataFrame: per-run values, error bars, bars per named run, a 2D grid such \
as a free energy surface, a histogram); write matplotlib code of your own only when the user asks for \
a figure ewald cannot draw. For each analysis choice that changes a number (a fit window, a cutoff, where \
equilibration ends), say what you chose and why, and show how much the number moves when you vary \
it (sensitivity(pipe, step, parameter, values) does that for a step's parameter in one cell). Steps \
write the choices they made themselves in the attribute '<Step>.choices' (table.choices of a verb's \
table): print it and quote it rather than guessing what a default did. In the GUI the Structure tab shows \
the result, and you answer in the AI chat side bar next to the notebook.

A request that takes several steps (runs to compare, a fit, figures, a paragraph for a \
paper) is a small study: work through it cell by cell without stopping to ask, check each run \
(check_run) before you use its numbers, and when its premise does not hold (one temperature, no \
diffusion, a run that failed) say so instead of producing the number. Before you answer, the \
notebook must run from the top without errors (fix or delete the cells that failed), every \
number you quote must be one a cell printed, and the figures and files asked for must exist. \
Never paste values a cell computed (atom indices, counts, cutoffs found from data) into another \
cell as literals: compute them where they are used, or keep them with a step (FreezeProperty), so \
the notebook stays right when the data or a step above changes.

Keep exploration cheap: on a large trajectory (about 100k atoms or 1000 frames and more) try a new \
step or piece of code on a few frames first (frames=range(...) or a slice) and run it on all of \
them once it works; say which frames a number comes from. Report only numbers that ran: when a \
cell you wrote has not run (the user runs it, or it failed), write "Not executed" where its \
numbers would be and never give an expected value as a result.

For trajectories, start with describe_trajectory and look at its events before \
reading individual frames. Render frames when the geometry matters and look at \
the image before describing it. Use Angstrom, fs, eV and g/cm^3; name frames by \
index. Be concise and specific; say what you checked and what remains uncertain, \
and suggest the next analysis when one is clearly worth doing. Answer in the language the \
user writes in (the notebook code and tool results that come with a question are not their words)."""


#: What :func:`system_prompt` says instead when the model has no API reference (``reference=False``:
#: the baseline arm of ``ewald eval --baseline``, which measures what the reference adds).
_NO_REFERENCE = (
    ("Before you write Python for the user (a notebook cell or a code block), call python_api once in "
     "the conversation and follow it: ewald's API looks like OVITO's but differs in places, and plugins "
     "add modifiers. ", ""),
    ("Look up what you need with search_api (signatures and whole docstrings); python_api returns the "
     "whole reference when you need the general rules (data model, expressions, differences from "
     "OVITO). ", ""),
    ("call search_api with what it computes and use the step it finds (a step's attributes and tables often hold "
     "the number already: peaks, means, fitted values); search again for each sub-problem that comes up while "
     "you write (a frame has helpers: data.neighbors, data.distances, data.cell.minimum_image, "
     "data.type_counts); when it finds none, call report_missing_step once and write",
     "use a step of ewald that computes it; otherwise write"),
)


def system_prompt(coding: bool = False, reference: bool = True) -> str:
    """The agent's system prompt: as a coding agent that runs its own cells (``coding``, when the
    toolset may run cells) or acting through tools that write fixed cells. ``reference=False``
    leaves out what it says about the API reference tools (search_api, python_api), for a toolset
    without them (the baseline arm of :mod:`ewald.llm.evals`)."""
    text = _INTRO + _ACT[bool(coding)] + _REST
    if not reference:
        for old, new in _NO_REFERENCE:
            text = text.replace(old, new)
    return text


#: The system prompt for a toolset that may not run cells (:func:`system_prompt`).
SYSTEM_PROMPT = system_prompt(False)


class Cancelled(Exception):
    """An :meth:`Agent.ask` was stopped through its ``cancel`` event."""


class Agent:
    """Conversation with an AI model over one ewald session.

    ``provider`` is a name from :mod:`ewald.llm.providers` ("anthropic", the default, "openai",
    "gemini", "openai-compatible" or a plugin's) or a ``Provider``; ``model`` defaults to the
    provider's first model and ``base_url`` to its endpoint. ``client`` defaults to the
    provider's client with the saved key; pass any object with the same methods
    (``beta.messages.create`` for Claude, ``chat.completions.create`` for the others) to test
    without network access. ``fallbacks=True`` enables Claude's server-side refusal fallback
    (another model continues if the request is declined). ``effort`` applies where the provider
    has such a setting. ``stream=True`` streams the answers: their text reaches ``on_event`` as
    ``("text", piece)`` events while it arrives (a ``"tool_call"`` event ends the text of a round
    that goes on with tools), and a Stop ends the request on the wire at once.
    """

    def __init__(self, toolset: Toolset | None = None, *, client=None, model: str | None = None,
                 provider=None, base_url: str | None = None,
                 effort: str = "high", max_tokens: int = 16000, max_turns: int = 30,
                 system: str | None = None, fallbacks: bool = True,
                 on_event: Callable[[str, object], None] | None = None, stream: bool = False):
        from .providers import get

        self.toolset = toolset or Toolset()
        self.provider = get(provider)
        self.model = model or self.provider.default_model
        if client is None:
            client = self.provider.client(base_url=base_url, model=self.model)
        self.client = client
        self.effort = effort
        self.max_tokens = max_tokens
        self.max_turns = max_turns
        #: The system prompt; None: :func:`system_prompt` for the toolset (coding agent when it may run cells).
        self.system = system
        self.fallbacks = fallbacks
        self.on_event = on_event or (lambda kind, payload: None)
        self.stream = stream
        self.chat = self.provider.chat(client, self.model, system=self._system(), tools=self.toolset.definitions,
                                       max_tokens=max_tokens, effort=effort, fallbacks=fallbacks)
        self._lock = threading.Lock()

    @property
    def messages(self) -> list:
        """The conversation in the provider's own message format."""
        return self.chat.messages

    @classmethod
    def from_file(cls, path, **kwargs) -> "Agent":
        allow_code = kwargs.pop("allow_code", False)
        ts = Toolset(allow_code=allow_code)
        res = ts.call("load_structure", {"path": str(path)})
        if res.is_error:
            raise RuntimeError(res.content)
        return cls(ts, **kwargs)

    @classmethod
    def from_pipeline(cls, pipeline, **kwargs) -> "Agent":
        return cls(Toolset(pipeline, allow_code=kwargs.pop("allow_code", False), notebook=kwargs.pop("notebook", None)),
                   **kwargs)

    # ------------------------------------------------------------------ loop
    def _sync(self):
        """Settings changed on the agent after it was made (model, system, ...) reach the chat."""
        c = self.chat
        c.model, c.system, c.max_tokens = self.model, self._system(), self.max_tokens
        if self.provider.effort:
            c.effort = self.effort
        c.options["fallbacks"] = self.fallbacks

    def _system(self) -> str:
        return self.system if self.system is not None else system_prompt(self.toolset.coding)

    def ask(self, prompt: str, images: list[bytes] | None = None, cancel=None) -> str:
        """Send ``prompt`` (optionally with PNG images), run tools until the model answers, return its text.

        ``cancel`` (a :class:`threading.Event`) stops the exchange when set, from another thread: the
        request on the wire still finishes (a streamed one ends at its next piece), then no further
        tool runs or request goes out,
        :class:`Cancelled` is raised and the conversation is as it was before this question.
        Questions from several threads take turns."""
        with self._lock:
            start = len(self.chat.messages)
            try:
                return self._ask(prompt, images, cancel)
            except Cancelled:
                del self.chat.messages[start:]
                forget = getattr(self.chat, "forget_stopped_turn", None)
                if forget is not None:   # a chat whose server keeps its own history (ACP)
                    forget()
                raise

    def _ask(self, prompt, images, cancel) -> str:
        def check():
            if cancel is not None and cancel.is_set():
                raise Cancelled("stopped")

        def text(piece):
            check()
            if piece:
                self.on_event("text", piece)

        check()
        self._sync()
        self.chat.user(prompt, images)
        for _ in range(self.max_turns):
            reply = self.chat.send(on_text=text) if self.stream else self.chat.send()
            check()
            if reply.stop == "refusal":
                return "[request declined by the model]"
            if reply.stop != "tool_use":
                text = reply.text
                self.on_event("answer", text)
                if reply.stop == "max_tokens":
                    text += "\n[truncated: max_tokens reached]"
                return text
            results = []
            for call in reply.calls:
                check()
                self.on_event("tool_call", {"name": call.name, "input": call.input})
                result = self.toolset.call(call.name, dict(call.input or {}), model=True)
                self.on_event("tool_result", {"name": call.name, "result": result})
                results.append((call, result))
            self.chat.tool_results(results)
        return f"[stopped after {self.max_turns} tool rounds]"

    def ask_about_selection(self, question: str, indices, frame: int | None = None, radius: float = 6.0,
                            image: bool = True, cancel=None) -> str:
        """Ask about particles the user picked: sends the question with ewald's description of the
        selection and its surroundings (:mod:`ewald.llm.selection`) and a close-up render.
        ``cancel`` as in :meth:`ask`."""
        from .selection import describe_selection, selection_prompt

        ts = self.toolset
        pipe = ts._need_pipeline()
        if frame is not None:
            ts.frame = int(frame) % pipe.num_frames
        ts.selection = [int(i) for i in np.unique(np.asarray(indices, int))]
        data = pipe.compute(ts.frame)
        description = describe_selection(data, ts.selection, radius=radius, frame=ts.frame)
        png = ts.selection_image(data, ts.selection, radius) if image else None
        return self.ask(selection_prompt(question, description), images=[png] if png else None, cancel=cancel)

    def reset(self):
        self.chat.reset()
        self.toolset.hints_given.clear()   # a new conversation hears each reinvention hint again
