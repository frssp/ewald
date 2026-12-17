"""What the AI chat side bar tells the model about the notebook beside it (Qt-free).

The GUI's chat (:mod:`ewald.gui.ask_panel`) appends :data:`NOTEBOOK_NOTE` to the agent's system
prompt and starts each question with the notebook (code, cell numbers and outputs), the errors of
its failed cells and what the 3D view shows; the Python blocks of an answer become cells, or
replace the cell doing the same job (:func:`code_blocks`, :func:`ewald.llm.notebook_tools.place_code`).
The AI eval suite (:mod:`ewald.llm.evals`) builds the same prompts, so a score measures what the
GUI user gets.
"""
from __future__ import annotations

import re

NOTEBOOK_NOTE = """

You are the chat side bar of ewald's notebook window. The user's notebook is a percent-format \
Python file (`# %%` cells, one namespace) where `pipe` is the pipeline: step cells are one \
`pipe.add(Modifier(...))` (every modifier of `ewald.modifiers` is imported by name), \
view cells are one `show(pipe, ...)` (a plot) or one `view(pipe, ...)` (the 3D view), and `pipe = load(path)` \
opens a file; python_api describes these cells, show, view and paint. When the user's message \
starts with the notebook, that is its current state: each cell comes after a `# [cell N · index k · \
kind · state]` line (N as the user counts, k for the cell tools) and before a `# [output: ...]` line \
with what it printed or drew; these lines are not part of the cells. A last `# [pipelines: ...]` \
block, when there is one, says what each pipeline variable holds (its file or workflow step, frames, \
DOS, band structure). `pipe` is only what the 3D view shows: when the user names a step, a variable \
or a calculation (\"plot the bands\", \"the scf energy\", \"relax\"), use the variable that holds it \
(`show(bands, table=\"Bands\")`), not `pipe`, unless `pipe` is that one; a relaxation or SCF on a k-point \
mesh has no band structure. Work on the notebook as a whole: \
before you write a cell, look for one that already does the job. When the user wants to change \
something the notebook already does (a step's option, a plot's table or range, the view, a fix to \
code), edit that cell and run it again; do not add a new cell that repeats it with other options, \
since the old cell would stay and a second step of the same modifier overwrites the first one's \
results. Add a cell only for something the notebook does not do yet, or when the user asks to keep \
both (then pass again=true). {code_cells} Write each ```python \
block as one complete cell that runs in that namespace; prefer `pipe.add(...)` steps over ad-hoc \
loops. When the user asks you to \
change the notebook itself, use the cell tools: list_cells and read_cell (sources and outputs), \
insert_cell, edit_cell (step parameters through params), move_cell and delete_cell. {run_cells} \
Tool names are not Python: never put a tool call in a ```python block or a cell; write the cell's own \
code (view(pipe, ...), pipe.add(Modifier(...)), pipe = load(path)). Say which \
cells you changed, and when something is already drawn, say which cell does it; call a cell "cell N" \
with N counted from 1 as the user sees them (index + 1), never by its index (the chat also links the \
cells your tools wrote).{analysis}"""

#: What the note above adds when Preferences › AI › Write analysis cells is on: the AI's reading of a
#: result goes into the notebook next to it, marked as ALCHEMI's tutorial notebooks mark it.
ANALYSIS_NOTE = (" When you interpret a result (a number, a figure, a check), also write your reading of it into "
                 "the notebook as a markdown cell right under the cell that made it (insert_cell with "
                 "kind='markdown'; edit your earlier analysis cell of the same result instead of adding another): "
                 "start it with 🟢 when the result checks out, or ⚠️ when a value, shape or trend is wrong or "
                 "cannot be judged, or the cell failed, and say in at most four sentences what matters, with the "
                 "numbers compared (the value, what it is compared with, how closely they agree). Use no other "
                 "mark; a cell that has not run yet is not a warning.")

#: The marks an analysis cell starts with (:data:`ANALYSIS_NOTE`).
ANALYSIS_MARKS = ("🟢", "⚠️")

#: What the note above says about running cells (Preferences › AI › Let the AI run cells).
RUN_CELLS_NOTE = {
    True: "The user lets you run cells: insert_cell and edit_cell run the code cell they write at once "
          "and return its outputs, and run_cell runs any cell, so run the cells you write, read their "
          "outputs and fix errors yourself instead of asking the user to run them.",
    False: "The user has not let you run cells: cells you write wait, marked not run, until the user "
           "runs them, so tell the user which cells to run. add_modifier, set_view, load_structure and "
           "export_file write their own cell and run it, and the compute and describe tools read results "
           "without a cell.",
}

#: How the note above describes the ```python blocks of an answer (Preferences › AI › Code in answers).
CODE_CELLS_NOTE = {
    "insert": "Every ```python block of your answer is added to the notebook ({run}), in order: as a new "
              "cell, or in place of the one cell that does the same job (the same modifier's step, a plot "
              "of the same table, the same view tab). So put only code meant for the notebook in ```python "
              "blocks (other code, such as a one-line illustration, in a ```text block), do not also "
              "insert_cell the same code, and change existing cells with edit_cell rather than with a block.",
    "button": "Every ```python block of your answer gets an \"Insert as notebook cell\" button.",
}

MAX_NOTEBOOK = 24000  # characters of the notebook sent with a question
_CODE_BLOCK = re.compile(r"```(?:python|py|python3)?[ \t]*\n(.*?)```", re.S)


def notebook_system(base: str, run_cells: bool = False, code_cells: str = "insert",
                    analysis_cells: bool = False) -> str:
    """``base`` (the agent's system prompt) plus the notebook note for these Preferences › AI
    settings: ``run_cells`` (Let the AI run cells), ``code_cells`` ('insert' or 'button') and
    ``analysis_cells`` (Write analysis cells: :data:`ANALYSIS_NOTE`)."""
    mode = code_cells if code_cells in CODE_CELLS_NOTE else "insert"
    code = CODE_CELLS_NOTE[mode].format(run="and run" if run_cells else "not run")
    return base + NOTEBOOK_NOTE.format(code_cells=code, run_cells=RUN_CELLS_NOTE[bool(run_cells)],
                                       analysis=ANALYSIS_NOTE if analysis_cells else "")


def analysis_cells(nb) -> int:
    """How many markdown cells of ``nb`` are AI analysis cells (start with one of :data:`ANALYSIS_MARKS`)."""
    return sum(1 for c in nb.cells if c.kind == "markdown" and c.source.lstrip().startswith(ANALYSIS_MARKS))


#: Scripts that name the language of a question, as (name, first, last code point). Latin script is
#: left out: models answer English, German or French questions in kind, and a Latin question
#: cannot be told from the English of the field it borrows.
_SCRIPTS = (("Korean", 0xAC00, 0xD7A3), ("Korean", 0x1100, 0x11FF), ("Korean", 0x3130, 0x318F),
            ("Japanese", 0x3040, 0x30FF), ("Chinese", 0x4E00, 0x9FFF), ("Russian", 0x0400, 0x04FF),
            ("Greek", 0x0370, 0x03FF), ("Arabic", 0x0600, 0x06FF), ("Hebrew", 0x0590, 0x05FF),
            ("Thai", 0x0E00, 0x0E7F), ("Hindi", 0x0900, 0x097F))


def question_language(question: str) -> str | None:
    """The language a question is written in, when its script says so: Korean for Hangul (also
    with English terms of the field in between, as researchers write), Japanese for kana (with
    or without kanji), Chinese for Han characters alone, Russian, Greek, ...; None for Latin
    script, or when the other script is only a word or two (a name, a unit). Code blocks, paths
    and inline code are left out."""
    text = re.sub(r"```.*?```|`[^`]*`|\S*[/\\]\S*", " ", question, flags=re.S)
    counts: dict[str, int] = {}
    latin = 0
    for ch in text:
        if not ch.isalpha():
            continue
        code = ord(ch)
        if code < 0x0250:
            latin += 1
            continue
        for name, first, last in _SCRIPTS:
            if first <= code <= last:
                counts[name] = counts.get(name, 0) + 1
                break
    if counts.get("Japanese"):   # kana: Japanese, its kanji counted with it
        counts["Japanese"] += counts.pop("Chinese", 0)
    if not counts:
        return None
    name, n = max(counts.items(), key=lambda kv: kv[1])
    # Hangul, kana and Han carry a syllable or word per character: a few of them are a sentence
    enough = 2 if name in ("Korean", "Japanese", "Chinese") else 8
    return name if n >= enough and n >= 0.25 * latin else None


def language_note(question: str) -> str:
    """A line put after the user's question that names the language to answer in (''
    for Latin script, :func:`question_language`). The system prompt already says to answer in
    the user's language, but a question full of English terms (Wigner-Seitz, Frenkel pair),
    sent after the notebook's code and followed by tens of English tool results, still got
    English answers (Sonnet, 2026-12-13); naming the language at the end of the turn keeps it."""
    name = question_language(question)
    if name is None:
        return ""
    return (f"(The question above is in {name}: write your answer in {name}, as the user does, keeping "
            "the field's English terms, names and code as they are.)")


def with_language_note(question: str, words: str | None = None) -> str:
    """``question`` followed by the :func:`language_note` of the user's ``words`` (default the
    question itself; give them when the question carries text of ewald's own, such as the AI
    eval's English answer hint, which would outweigh a short question)."""
    note = language_note(question if words is None else words)
    return f"{question}\n\n{note}" if note else question


def notebook_part(code: str) -> str:
    """The notebook as a question carries it (:func:`ewald.llm.notebook_tools.notebook_context`: its
    code with cell numbers and outputs), cut after :data:`MAX_NOTEBOOK` characters."""
    if len(code) > MAX_NOTEBOOK:
        code = code[:MAX_NOTEBOOK] + "\n# … (notebook truncated)\n"
    return f"The notebook now reads:\n```python\n{code}```"


def errors_part(errors: str) -> str:
    """The failed cells' errors as a question carries them ('' when they are gone)."""
    return (f"These notebook cells failed when they last ran:\n```text\n{errors}```" if errors
            else "The notebook's cells no longer show errors.")


def view_part(view: str) -> str:
    return f"The 3D view now shows: {view}"


_PATHISH = re.compile(r"\S*[/\\]\S*|\S+\.(?:gz|xyz|extxyz|cif|dat|yaml|csv|lammpstrj|h5)\b", re.I)


#: Where a question's parts end: punctuation, brackets and the words that join two asks.
_CLAUSE = re.compile(r"[,.;:?!()\n]+|\s+(?:and|then|also|그리고|및|또)\s+")


def related_part(question: str, limit: int = 4, per_part: int = 4) -> str:
    """The steps, functions and frame helpers of the API reference that match ``question``'s words
    (paths and file names left out), one line each, as a question carries them ('' when nothing
    matches): up to ``limit`` for the question as a whole, then the best entry of each of its
    parts (split at punctuation and "and"), up to ``per_part`` more, so that a request for three
    analyses names a step for each and not only for the one whose words weigh most (a part adds
    no verb whose step is listed, and no step whose verb is)."""
    from .reference import (FUNCTIONS, HELPERS_SECTION, INSTALLABLE, VERB_STEPS, _doc, _documented, _entry,
                            _first_sentence, _signature, search_reference)

    from .. import modifiers
    from ..notebook import IMPORTS

    imported = set(re.findall(r"\w+", IMPORTS)) | set(modifiers.__all__)
    home = {name: module for module, names in FUNCTIONS for name in names}
    verb_of = {step: verb for verb, step in VERB_STEPS.items()}
    lines, seen = [], set()

    def add(hit, once: bool = False) -> bool:
        """Add the line of ``hit`` unless it is there (``once``: or its verb or step is); True
        when added."""
        text = hit["text"]
        if hit["section"] == INSTALLABLE:
            key = text.split(": ", 1)[0]
            line = ("- " + key.replace(" here;", ";") + f": {text.split(': ', 1)[-1].split('. ', 1)[0]}. "
                    "The user installs it in the Plugins side bar.")
        elif hit["section"] == HELPERS_SECTION and _entry(text):
            key = _entry(text)
            line = _first_sentence(text.replace("\n", " "))
        else:
            m = re.match(r"- `(\w+)\(", text)
            obj = _documented(m.group(1)) if m else None
            if obj is None:
                return False
            key = m.group(1)
            doc = _first_sentence(_doc(obj))
            where = "" if key in imported else f" (from {home.get(key, obj.__module__)} import {key})"
            line = f"- `{key}{_signature(obj)}`{where}" + (f": {doc}" if doc else "")
        if key in seen or (once and seen & {VERB_STEPS.get(key), verb_of.get(key)}):
            return False
        seen.add(key)
        lines.append(line)
        return True

    text = _PATHISH.sub(" ", question)
    hits = search_reference(text, 3 * limit, with_plugins=True)
    for hit in hits:
        if hit["score"] < max(6.0, 0.5 * hits[0]["score"]) or len(lines) == limit:   # weak matches are noise ("again")
            break
        add(hit)
    parts = [p.strip() for p in _CLAUSE.split(text) if len(p.strip()) > 3]
    if len(parts) > 1:
        whole = len(lines)
        for part in parts[:12]:
            if len(lines) == whole + per_part:
                break
            for hit in search_reference(part, 3, with_plugins=True):
                if hit["score"] < 10.0:     # a part has few words: only an entry it names
                    break
                if add(hit, once=True):
                    break
    if not lines:
        return ""
    return ("Steps, functions and frame helpers of ewald that may do this (search_api returns their whole "
            "docstrings; use them rather than your own code where they fit):\n" + "\n".join(lines))


def code_blocks(text: str) -> list[str]:
    """The Python code blocks of a Markdown answer (fenced as python, py or untagged)."""
    return [m.group(1).rstrip() + "\n" for m in _CODE_BLOCK.finditer(text) if m.group(1).strip()]


__all__ = ["ANALYSIS_MARKS", "ANALYSIS_NOTE", "CODE_CELLS_NOTE", "MAX_NOTEBOOK", "NOTEBOOK_NOTE", "RUN_CELLS_NOTE", "analysis_cells", "code_blocks", "errors_part",
           "notebook_part", "notebook_system", "related_part", "view_part"]
