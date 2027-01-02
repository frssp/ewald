# What the AI may do and what it sees

This page lists, for Ask AI (the AI chat side bar, `ewald ask`, `ewald mcp` and
`ewald.llm.Agent`), every tool the model can call, what each tool may change, the settings that
widen or narrow that, and everything ewald sends to the AI provider with a question. It is
written from the code in `src/ewald/llm/` and `src/ewald/gui/ask_panel.py`;
`tests/test_docs.py` fails when a built-in tool or an `llm.*` setting is missing here. How to set
up a provider and a key is in [AI integration](claude.md).

In short: the model chooses what to compute and reads compact results; ewald computes every
number. It changes the structure, the view and every other result only by writing notebook
cells, so the notebook is the full record of what it did. It cannot run Python of its own unless
you allow it, it never sees your API key, and the built-in tools never hand it raw coordinate
arrays.

## Two ways of working

When you let the AI run cells (Preferences › AI › **Let the AI run cells**, `llm.run_cells`;
`allow_code=True` in Python), it works as a coding agent: it computes and changes everything by
writing cells with ewald's Python API and running them, and looks up the API with `search_api`.
It is then offered only the cell tools, `search_api`, `python_api`, `render_image`, `get_view`,
`describe_trajectory`, `describe_selection`, `check_run` and plugin tools (`CODING_TOOLS` in
`llm/tools.py`), and its system prompt says so. Without that permission it cannot run code, so it
gets every tool below: tools such as `compute_rdf` read results without a cell, and tools such as
`add_modifier` and `set_view` write a fixed cell and run it. In an A/B run on 15 research
analyses (Sonnet 5.5, 2026-10-29) the coding agent passed 15 against 13 at about the same cost.

## Through the notebook or not

Everything the AI can do falls on one side of this line. What changes the structure, the
pipeline, the view or a file you keep goes through a notebook cell (written, and run, in the
notebook the AI works on), so the notebook replays it. What only looks, or only changes how
ewald itself shows the chat, does not write a cell.

**Through notebook cells** (each leaves a cell; Ctrl+Z undoes it in the GUI):

| What the AI controls | How | Cell |
| --- | --- | --- |
| The loaded structure or workflow | `load_structure`, `open_workflow` | `pipe = load(...)` |
| Pipeline steps | `add_modifier`, `remove_modifier`, `edit_cell` with `params` | step cell `pipe.add(...)`, deleted or rewritten |
| Everything the 3D view and pictures show: style, colors, radii, bonds, cell, camera, frame, labels, measurements, visuals, overlays, renderer | `set_view`, `add_visual`, `remove_visual`, `add_overlay`, `remove_overlay` | the view cell `view(pipe, ...)` |
| More Structure tabs (view tabs) and their settings | `set_view` with `tab` | the tab's view cell `view(pipe, tab=..., ...)` |
| Files written for you | `export_file` | `export_file(pipe, ...)` |
| A workflow's analysis | `add_analysis` | the plugin's cells |
| Its own code (plots, tables, anything the API does) | `insert_cell`, `edit_cell`, then `run_cell` or the run permission; ```python blocks of an answer (`llm.code_cells`), which replace the one cell that does the same job | the cell it wrote or replaced |
| Notebook order and contents | `move_cell`, `delete_cell` | moves or deletes the cell |
| Plugin tools that change results, e.g. `compute_plumed_cvs` | the plugin calls `add_modifier` | step cell |

**Not through cells** (nothing is written to the notebook):

| What | Effect outside the notebook |
| --- | --- |
| The read-only tools (table above, `python_api`, `search_api`, `report_missing_step`, `check_run`, `list_codes`, `describe_workflow`, `list_workflows`, `read_plumed_output`, `compute_plumed_cvs` with `keep=false`) | none on your data; they compute on the pipeline or on a copy and return text, tables or images |
| `set_frame` | sets the frame the next tools look at, kept in the toolset only; the view's frame is `set_view frame` (a cell) |
| `render_image`, `read_plumed_output`, the selection close-up | write PNGs into the AI's work dir, a temporary `ewald-llm-*` folder |
| Remote paths the AI opens (`host:/path`) | connect over SSH (after you agree, `llm.confirm_hosts`) and may download into ewald's remote cache |
| The chat itself | kept per notebook tab and saved in the `.ewd` (`Notebook.chat`), not as cells |
| GUI behavior around an answer | scrolls to the cells it writes (`llm.follow_cells`), links them from the answer, redraws the viewport after cells ran; none of it changes a result |
| `ewald narrate` | no tools; reads descriptors and renders, returns text |
| Modifier Forge (`ewald forge`) | saves a new modifier plugin into the plugin folder after you confirm, switched off until you enable it; using it in an analysis is a step cell like any other |

In Python, `Agent.from_pipeline(pipe)` wraps your `pipe` in a session notebook, so steps the AI
adds appear on `pipe` itself and `agent.toolset.to_script()` holds the cells that put them
there. `ewald ask` and `ewald mcp` keep their session notebook in memory; it is not written to
disk.

### Gaps in the rule

The rule is enforced for the built-in tools (`test_tools_do_not_touch_the_pipeline_or_view_directly`
and `test_read_only_tools_change_nothing` in `tests/test_llm.py`) and checked after every plugin
tool: when a plugin tool (`@ai_tool`) adds a step that no cell added, takes out a step whose
cell is still there, changes view settings while no view cell changed, or changes a step's
settings (its parameters, or turns it on or off) while no cell ran, ewald undoes that
change and the call fails with an error that tells the model to use `add_modifier` or
`set_view` (`Toolset.call`; `tests/test_plugins.py`). `export_file` leaves making missing
folders to the cell it runs (`io.export_file` makes them, and removes them again when writing
fails).

These places still act outside cells, by design, since none of them changes a result:

- `render_image` with `filename` replaces a file of that name in the AI's temporary work dir;
  your files are never reached.
- `set_frame` is not recorded, so an answer about frame 120 has no cell that says which frame
  the AI looked at unless it also moved the view.
- The Forge's plugin is a file in the plugin folder, not a cell: a notebook that uses it runs
  only where that plugin is installed.

## Tools and what they may change

Every tool belongs to one of four groups. `tests/test_llm.py::test_every_tool_is_classified`
fails when a new built-in tool is not put into one of them, and
`test_read_only_tools_change_nothing` checks that the read-only ones leave the notebook, the
pipeline and the view as they were.

**Read only.** These compute and describe, and change nothing (`set_frame` only picks the frame
the next tools look at).

| Tool | What it returns |
| --- | --- |
| `describe_frame` | composition, cell, density, minimum distance, coordination histograms, g(r) peaks, property ranges, sanity warnings, `atom_colors` |
| `describe_selection` | the picked atoms and their surroundings (see [Selection](#a-question-about-picked-atoms)) |
| `describe_trajectory` | descriptor time series over sampled frames and the frames where one jumps (events) |
| `event_details` | the descriptors before and after one event |
| `list_modifiers` | every modifier the model may add, with parameters and defaults |
| `show_pipeline` | source, step list, current frame |
| `set_frame` | picks the frame later tools use |
| `evaluate_expression` | count and summary of a selection expression (arithmetic, comparisons and NumPy functions only) |
| `compute_rdf`, `compute_msd`, `compute_diffraction` | curves, downsampled to at most 60 rows at 4 significant digits |
| `analyze_symmetry` | space group and symmetry data |
| `check_run` | what the run is and whether it converged, from its input and log files ([Runs](runs.md)) |
| `render_image` | a PNG drawn with the current view settings |
| `get_view` | every view setting and `atom_colors` |
| `list_visuals`, `list_overlays`, `list_styles` | what can be drawn, and the themes and color maps |
| `get_script` | the notebook as a script |
| `python_api` | the API reference: `llms.txt` plus the modifier plugins installed here |
| `search_api` | the entries of that reference that match a few words (a step for a job, before code is written), and plugins of the last catalog read that are not installed here (read from a file the Plugins side bar and Ask AI keep, no network) |
| `report_missing_step` | changes no data: adds a line (what the model needed, what it searched) to `missing-steps.jsonl` in the `ai` folder of the settings folder, the list of steps ewald may get next; nothing is sent anywhere |
| `list_cells`, `read_cell` | cell summaries (which cell runs now and which wait, during a run); one cell's source and outputs (plots as images) |
| `list_codes` | the simulation codes known here (built in and from plugins): files, formats, what each adds, its settings, on or off ([Runs](runs.md)) |
| `list_workflows`, `describe_workflow` | workflows of a workflow source; offered only when one is installed ([Workflows](workflows.md)) |

**Cell writers** (`CELL_WRITERS` in `llm/tools.py`). Each writes one cell from a name the tool
checked and JSON values, never from code the model wrote, and runs it. That is why they work
without permission to run code. A cell that fails is removed again and its error goes back to
the model.

| Tool | Cell it writes |
| --- | --- |
| `load_structure` | `pipe = load('XDATCAR')` |
| `open_workflow` | `pipe = load('simagent:lab/3f9c2e1a/bands')`: a workflow, a step or an output of it, by name; offered only with a workflow source |
| `add_modifier` | a step cell `pipe.add(CoordinationAnalysis(cutoff=3.0))` |
| `remove_modifier` | deletes that step cell |
| `set_view`, `add_visual`, `remove_visual`, `add_overlay`, `remove_overlay` | the view cell `view(pipe, ...)` (`set_view` with `tab`: that view tab's cell `view(pipe, tab=..., ...)`) |
| `export_file` | `export_file(pipe, 'out.extxyz', frames=[0])` |
| `add_analysis` | the cells of a workflow analysis (from `describe_workflow`), written by the workflow's plugin, not by the model; offered only with a workflow source |

`add_modifier` offers every modifier in `ewald.modifiers` and the modifier plugins, except
`PythonScript` (only with `allow_code`) and `OvitoModifier` (never; it takes a Python object).
`export_file` replaces files only inside its work dir and never writes into hidden folders such
as `~/.ssh`, into folders that hold settings, plugins or programs that start by themselves
(ewald's config folder, `%APPDATA%`, `%LOCALAPPDATA%`, `~/Library/LaunchAgents`,
`~/Library/Application Support`), or onto Windows network shares (`\\server\share`).

**Cell editors** (`llm/notebook_tools.py`). These change the notebook's cells directly:
`insert_cell`, `edit_cell`, `move_cell`, `delete_cell` and `run_cell`. A cell the model inserts
or edits holds code the model wrote, so it is marked not run (or out of date) until it is run;
when you let the AI run cells (below), `insert_cell` and `edit_cell` run the code cell they wrote
at once and return its outputs (`run=false` only writes it).
`edit_cell` with `params` is the exception: it rewrites a step's literal call with new values
and runs it like a cell writer, and refuses code steps (`PythonScript`, Python steps). In the GUI
each edit is one undo step ("AI: insert cell", Ctrl+Z).

Every tool that writes, runs or deletes a cell (the cell writers above and the cell editors)
returns that cell's position and id (`cell` and `cell_id`, or the `id` in `inserted`/`edited`/
`run_cell`'s result), so the AI chat links each answer to the cells it changed
(`notebook_tools.touched_cells`); the model is also told to name cells as you count them
("cell 3", from 1), not by their 0-based index.

**`run_cell`** runs any cell, so it is offered only when you allow it: in the GUI with
Preferences › AI › **Let the AI run cells** (`llm.run_cells`, off by default; read again before
every question), in Python and on the command line with `allow_code=True` / `--allow-code`.
While it is not offered, a call to it is refused with "the user has not allowed it". The same
permission makes `insert_cell` and `edit_cell` run what they wrote, tells the model in its
system prompt that it may run cells, and runs the ```python blocks of an answer that go into
the notebook. One run goes at a time: while your own cells run, `run_cell` returns an error
("cells of this notebook are running already") instead of running, so the model never mistakes a
cell's earlier result for its own. **Stop** in the chat interrupts the cell `run_cell` is waiting
for, and no further cell runs for that answer.

**Database search.** `optimade_search` (built in, from the OPTIMADE group; it was the ewald-optimade
plugin's) only lists structures: it sends the query to one of the databases you set up (the
built-in table plus Preferences › OPTIMADE), never to an address the model names, and the model
opens a hit by writing a `load("optimade:...")` cell. `ewald plugins --disable optimade` takes it away.

**Plugin tools.** Installed plugins add tools with `@ai_tool` ([AI tool plugins](../plugins/tools.md));
ewald-plumed adds `compute_plumed_cvs` and `read_plumed_output`. ewald-mp adds `mp_search` (read-only, with
your Materials Project key, which the model never sees; it opens a material with a
`load("mp:...")` cell). A plugin tool cannot replace a
built-in one of the same name. Plugins run in-process with your rights, like any other Python
package you install, so only install plugins you trust; the rules above ask them to change
results through `toolset.call("add_modifier", ...)` and to call `toolset.check_read(path)`
before opening a path the model gave them.

There is no tool that runs Python, shell commands or arbitrary file writes (the old `run_python`
was removed when the AI was limited to notebook cells).

## Untrusted notebooks

An `.ewd` file opens restricted until you trust it (the **Trust** button on the notebook's banner). In a restricted notebook
no tool writes, edits or runs a cell: cell writers, cell editors and `run_cell` all refuse, and
`list_cells` says the notebook is not trusted. The chat saved in that `.ewd` is shown but not
sent to the model until the notebook is trusted, since its text came from someone else.

A model can act on text inside the files it reads (a comment line or an atom type name can carry
instructions). That is why the always-on tools are limited to what such text cannot abuse:
expressions accept only arithmetic, comparisons and NumPy array functions, `export_file` stays in
its work dir, and `compute_plumed_cvs` refuses `LOAD` (native code) and absolute or `..` paths.

## Files and hosts the AI may open

The files the model opens itself (`load_structure`, `describe_workflow`, `open_workflow`, `add_analysis`, plugin tools such as
`read_plumed_output`) pass `ReadAccess` (`llm/access.py`):

| Setting | Default | Effect |
| --- | --- | --- |
| `llm.read_folders` (Folders the AI may read) | empty | folders separated by `;`; local paths must lie inside one of them after `~`, `..`, links and wildcards are resolved (case-insensitive on Windows). Empty allows any folder. |
| `llm.confirm_hosts` (Ask before the AI connects to a host) | on | before the first connection to an SSH host or a Windows network share (`\\server\share\...`, which sends your Windows sign-in to that machine) the model named, the GUI asks you; the answer holds for that window, new chats included. Off: `~/.ssh/config` and known_hosts alone decide for SSH hosts, and network shares open only inside `llm.read_folders`. |

Paths with a plugin scheme (`aiida:1234`) are not files and go to their plugin. Cells you run
yourself are not limited, and neither is a cell the model wrote once it runs (with run permission
it is ordinary Python), so `llm.run_cells` is the setting that matters most. In Python:
`toolset.read_access = ReadAccess(folders, confirm_host)`. On the command line `ewald ask` and
`ewald mcp` take `--read-folder DIR` (repeatable) for the folders and `--allow-host HOST`
(repeatable, `none` for no host) for the only SSH hosts the tools may reach; `ewald ask
--ask-hosts` asks on the terminal before any other host. Without these flags they read any
path and host, as before.

## What is sent with a question

Everything below goes to the provider chosen in Preferences › AI (Anthropic by default, or
OpenAI, Gemini, an OpenAI-compatible server, OpenCode or a plugin's). With a local server (Ollama, LM
Studio) nothing leaves your machine.

With OpenCode (`opencode`, over ACP) the questions go to the OpenCode program, which sends them
to whichever model OpenCode is set up for. It gets no ewald tools: the system prompt and notebook
note go with the first question of a session as text, followed by `ACP_NOTE` in `llm/acp.py`,
and OpenCode reads `ewald-api.md` (the API reference) from its own temporary working folder. Its
tools that change something (`edit`, `bash`, `webfetch`, `external_directory`) are set to deny
through `OPENCODE_CONFIG_CONTENT`, and every permission request it sends is refused; it can still
read and search that working folder. Changes reach the notebook only as the ```python blocks of
its answers.

**Once per conversation (every request):**

- The system prompt: `SYSTEM_PROMPT` in `llm/agent.py` (what ewald is, that numbers must come
  from tools, that changes go through cells, to read `python_api` before writing code). In the
  GUI it is followed by the notebook note in `llm/notebook_prompt.py` (`NOTEBOOK_NOTE`: the cell kinds,
  the cell tools, and how ```python blocks in answers are handled, `llm.code_cells`).
- The tool definitions: name, description and JSON schema of every offered tool. The
  `load_structure` description names the installed readers.
- The conversation so far: questions, answers, tool calls and tool results.

**With each question, in the GUI** (`AskPanel._notebook_prompt`), each part only when it changed
since the last question of that chat:

- The current notebook (`notebook_context`): its code in percent format, each cell labeled with
  its number, index, kind (step, view, code, markdown) and state, and a short line about its
  outputs (the start of printed text, the last line of an error, "plot/image"), cut at 24,000
  characters. It includes file paths, anything typed into the cells and the start of what they
  printed; images are not sent with it (`read_cell` returns them). When the cells made more than
  one pipeline variable, it ends with what each holds (`pipeline_variables`: its path, what a
  workflow path opened, the frames, whether it has a DOS, a band path or only a k-mesh, and which
  names are the same pipeline), read from the open files without computing a frame, so "plot the
  bands" goes to `bands` rather than to whatever `pipe` is.
- The errors of cells whose last run failed (`failed_cells`: the last 25 lines of each, at most
  6,000 characters), or a note that there are none any more.
- How the 3D view colors the atoms (the color rule: which step or setting, which property,
  the colors or color map and range).
- With Preferences › AI › Show the AI related steps (`llm.related_steps`, on by default), every
  question: up to four steps or functions of ewald's API reference whose names and docstrings
  match the question's words (`related_part`: name, signature, first sentence). This comes from
  ewald's own reference, not from your data.
- Once, after the agent was made again (a new `pipe`) or for a chat saved in the notebook: the
  earlier transcript of that tab's chat (questions and answers as text, at most 20,000
  characters), marked as a record, not instructions. Each notebook tab has its own chat, saved in
  its `.ewd` (`Notebook.chat`).

**Only when the model asks**, as tool results: the descriptors and tables listed above, rendered
images (`render_image`, `read_cell` plots, the selection close-up), the API reference
(`python_api`), cell sources and outputs (`read_cell`, outputs cut in the middle when long). A
provider that does not take images (the OpenAI-compatible one) gets no images.

### A question about picked atoms

With atoms picked in the viewport, the question also carries `describe_selection` for them (each
atom's neighbors with distances, coordination, structure type and property values next to the
frame averages, distances and angles between up to six picked atoms, the nearest atom of another
structure type) and a close-up render with the picked atoms in yellow
(`llm/selection.py`).

### What is never sent

- API keys. Each provider's key lives in the system keychain (or a `credentials.json` readable
  only by you where no keychain works), is handed to the client object only, and never goes into
  `settings.json`, the environment, session files, logs or a prompt. The Modifier Forge test
  subprocess cannot read it (null keyring backend). Extra headers (`llm.headers`) are stored in
  `settings.json` and sent to the server with every request, so do not put secrets there.
- Raw coordinate or property arrays from the built-in tools: they return summaries, histograms,
  peaks and downsampled tables. The model can still read whatever a cell prints (`read_cell`) and
  the source of every cell, so a cell that prints positions shows them to the model.
- Files the model did not open through a tool, your settings, other notebooks' code (only the
  current tab's), and other tabs' chats.

## Settings

Every AI setting lives in Edit › Preferences › AI; the key is not a setting (it is in the
keychain).

| Setting | Controls |
| --- | --- |
| `llm.provider`, `llm.model`, `llm.base_url`, `llm.route_prefix`, `llm.key_header`, `llm.headers`, `llm.timeout`, `llm.profiles` | who answers and how ewald connects ([Providers](claude.md#providers)) |
| `llm.effort`, `llm.stream` | how hard the model thinks; answers streamed as they arrive |
| `llm.code_cells` | ```python blocks in answers: inserted as cells (`insert`, default) or offered with a button (`button`); run only with `llm.run_cells` |
| `llm.run_cells` | whether the AI runs cells: `run_cell` offered, cells written by `insert_cell`/`edit_cell` and inserted code blocks run at once (off) |
| `llm.command` | the OpenCode program the OpenCode (ACP) provider starts; OpenCode's own edit, bash and web tools are switched off and its permission requests refused |
| `llm.read_folders`, `llm.confirm_hosts` | which folders and hosts the AI may open |
| `llm.follow_cells` | how the notebook scrolls while the AI writes and runs cells: `follow` (default), `end`, `never`; no effect on what the AI may do |
| `llm.analysis_cells` | whether the AI also writes its reading of a result as a markdown cell under the cell that made it, marked 🟢 or ⚠️ (on); a markdown cell through `insert_cell`, so nothing runs |

## Other AI features

- `ewald mcp` serves the same tools to Claude Code or another MCP client, with the same rules;
  `--allow-code` offers `run_cell` and `PythonScript`, `--read-folder` and `--allow-host` limit
  the files and SSH hosts its tools open.
- `ewald setup` copies ewald's agent skill (`SKILL.md`, text only) into a coding agent's skills
  folder. It gives that agent no tool and no permission: what the agent may run is decided by
  the agent's own settings, outside ewald.
- `ewald narrate` sends `describe_trajectory`'s events (and renders of the event frames) to the
  model and asks for a timeline; it has no tools.
- The Modifier Forge (`ewald forge`) asks the model to write a modifier plugin and its tests. The
  code runs only in a subprocess with an allow-listed environment and a scratch home to test it,
  and is saved to the plugin folder only after you confirm, switched off until you enable it
  (`ewald plugins --enable <id>`), so nothing the model wrote is imported at start on its own.
- `ewald eval` runs the normal loop on fresh notebooks, asking as the GUI chat does (notebook note, notebook
  code); tasks where the model runs cells need `--allow-code`, and plugin tasks load an example plugin
  from `examples/plugins` for their run only.
