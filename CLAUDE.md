# CLAUDE.md

EWALD (Extensible Workbench for Atomic Lattices & Dynamics; package and import name `ewald`) is an
atomistic structure/trajectory viewer and analysis library at OVITO Pro level, for VASP and LAMMPS
first: `load`/`import_file` -> `pipe.add(...)` -> `pipe.compute(frame, device=...)` -> `show`/`pipe.render(...)`.
Its identity is not "OVITO clone" but a Jupyter-like notebook (scripts plus Python visualization)
AI-native (Ask AI over any provider, Claude by default; D29) with plugins built in: the GUI is notebooks as top tabs, step and view cells, a VS Code
style plugin side bar and an AI chat side bar. User-facing docs: the manual in docs/ (MkDocs,
`mkdocs.yml`; user/ with tutorials/, plugins/, developer/, reference/) and README.md, both
notebook-first; tutorial notebooks in examples/notebooks/ (run by tests/test_tutorials.py); what exists:
docs/features.md (generated); open work: docs/todo.md; milestones: docs/ROADMAP.md. Current GUI
design specs live outside the repo (project files `design/`); `docs/design/` is an older snapshot
kept for history.

## Judgment first (owner's rule, 2027-01-01)

You are trusted with judgment; this file gives reasons, not a script. The reason behind a rule is
the rule: when its letter would defeat its reason, or it has gone stale, say so in one line, do
what serves the reason, and fix the rule in the same PR (a wrong line here is a bug).

- Decide alone, report after: how to implement; the refactor it takes, neighbouring code
  included; removing dead code and stale tests or docs met on the way; adjacent bugs you find
  (name each); which tests to run; how to split commits and PRs. Take the likeliest reading of an
  ambiguous ask, say which, and go.
- Bring to the owner only what is theirs: visual choices (below), a feature's intent or a change
  in what users see (state it with your recommendation and keep building on it), scientific
  choices (a default, a threshold, what an analysis should mean), and anything irreversible.
- Hard lines, not defaults: the public-repository and scrub rules, security and trust gates, "AI
  only through notebook cells", portability, OVITO/VMD licensing, and no Actions or tags.

## How we work (decisions from the project, 2026-10-18/19)

- The owner (Sunghyun) writes Korean with English technical terms; answer the same way. Ask the
  few real decisions up front, then work autonomously. Code, commits, PRs and docs stay in English.
- Record the owner's choices in docs/developer/decisions.md, in the PR that implements them:
  only where the owner picked between alternatives, set a rule or rejected an approach (D150),
  not for choices a thread made alone (those go in the PR body). An entry has the date, the
  decision, the owner's reason quoted where possible, the alternatives and the PR; never invent a
  reason. Take the highest D-number plus one and write "public PR #N" (open the PR first); after
  merging `main` take max+1 again and run `tests/test_docs.py` before merging (parallel threads
  collide on numbers).
- docs/todo.md holds open items only, one or two lines each (D150): delete what a PR finishes,
  put measurements and history in the PR, CHANGELOG.md or a developer page.
- Merging: a thread merges its own PR once it has merged the latest `main` and the relevant local
  tests pass (full suite under `xvfb-run` when GUI or rendering is touched, `tests/test_visual.py`
  for renderer files). No need to wait for an explicit "merge". When PRs must land in order, the
  thread that merges tells the next one.
- The repository was recreated from a scrubbed history on 2026-10-23 (D32): PR numbers up to #242
  live in the private pre-publication repository. Never push a branch from a clone or branch made
  before that, and never write the owner's institutional gateway identifiers (header names, model
  names, user ids) into code, tests, docs or commit messages.
- The repository is public (since 2026-10-23): nothing pushed may hold secrets, private paths
  (project-file mounts, home directories), model identifiers (public PR #10) or session links.
  Commits end with the `Co-Authored-By` line only, no `Claude-Session` trailer (D32 scrub).
- Visual choices (icons, colors, layouts, panels, figures) are the owner's: render the options
  as images, put them in the project files and let the owner pick before merging. For open
  design questions show many rough concepts first, then polish the one picked (D33). A thread
  told "아직 머지 말고" waits for the owner's word. Name presets and styles by what they do,
  never after a journal or publisher ("저널이름 쓰지마. 특징으로 아니면 적당한 이름으로").
- GitHub Actions minutes are exhausted, so every workflow is `workflow_dispatch` only (PR #62) and
  CI does not run on PRs; local runs are the gate. Do not watch, re-run or re-enable Actions, and do
  not push tags (v0.1.0 is prepared but untagged; docs/developer/release.md, testing.md say how to
  restore triggers when minutes return).
- Quality vs speed (owner's rule): file and render output put quality first (render presets
  Draft/Standard/Publication, default Publication); the interactive viewport puts speed first (LOD,
  target FPS, cache budget under `viewport.*`/`performance.*`). Both stay adjustable in settings.
- Core vs plugins: VASP and LAMMPS (and the other core formats) are built in, registered as
  "built-in" plugin groups that can be disabled. Domain extras live as first-party packages in
  frssp/ewald-plugins: `ewald-phonopy` (what needs phonopy; VASP/yaml phonons are core, D27), `ewald-plumed` (all PLUMED), `ewald-aiida`; the
  core keeps only stubs and `modifiers.MOVED` hints. The plugin index pins commits, so merge plugin
  PRs with a merge commit, not squash. Plugins declare themselves in `ewald-plugin.toml` (no import
  needed to list them) and run in-process.
- Deferred until the owner asks: structure editing (supercell, slab, defects); the remaining
  folder/renaming steps 2-4 of the layout review (gui renames, internal renames, splitting the
  package root); a separate DXA implementation (use the optional `ovito` package).
- Reuse first: OVITO's public source is GPLv3-or-MIT, so ports are taken under MIT with the notice
  kept (`tests/test_licenses.py`); freud, VIAMD/mdlib and tomviz are fine references, VMD code is not.
- AI only through notebook cells (D4, D40): the AI changes structures, views or results only
  by writing and running cells. A tool that changes something goes into `CELL_WRITERS` in
  `llm/tools.py`; plugin `@ai_tool`s call `toolset.call(...)`, and `Toolset.call` undoes what
  they change outside a cell. docs/user/ai-permissions.md lists every channel; keep it current.
- Opening a notebook never runs it (D9, `python.run_notebooks` = "never"); new open paths go
  through `MainWindow.open_notebook`.
- Security: a session, notebook, `.ewd` or text inside a structure file (prompt injection to Claude)
  must not run code unless trusted (`allow_code`, `Notebook.trust()`). Code that evaluates strings,
  imports by name, or writes files for Claude needs the same checks and a case in
  `tests/test_security.py` (every exec/eval/import-by-name site is listed in its `EXEC_SITES`;
  `ewald/trust.py` describes the gates). AI API keys (one per provider) live in the keychain (`ewald/keychain.py`,
  `llm/credentials.py`); never put them in `os.environ` or settings.json.
- GUI: PySide6 only (`QT_API=pyside6`). Over `ssh -X` the legacy OpenGL 1.x viewport is chosen
  automatically (`viewport.backend` / `EWALD_VIEWPORT`); this is still unverified on a real ssh -X
  host, as are macOS, real HPC SSH and remote AiiDA. Restyle through QSS object names in
  `gui/theme.py`, not inline `setStyleSheet`. New window menu, file or pick code goes into the
  matching `window_*.py` mixin, not `app.py`.

## Windows, macOS and Linux (owner's rule, 2026-10-21)

EWALD must behave nearly identically on all three; the owner runs it on Windows, the container
and CI are Linux. `docs/developer/portability.md` has the rules and the open items;
`tests/test_portability.py` enforces what it can:

- Local paths only through `os.path`/`pathlib` (remote ones through `posixpath`/`RemotePath`),
  never `split("/")`, `"/".join` or `+ "/" +`; reviewed non-path sites go into `SEP_SITES`.
  Paths that may come from another OS are read with `PureWindowsPath`; `C:` is a drive, never a
  scheme or SSH host; `relpath` raises across Windows drives.
- Text I/O names `encoding="utf-8"`, text writes also `newline="\n"` (ASE writes via
  `io._ase_write`), text subprocesses an `encoding`. Readers must read CRLF files like LF.
- Name matching ignores case on every platform (`fnmatchcase` on lower-cased names, never
  `fnmatch.fnmatch`); names from elsewhere pass `remote.local_name` before they are created.
- No fork, `shell=True`, `multiprocessing`, POSIX-only modules; frozen apps have no Python at
  `sys.executable`. Close files before replacing or deleting them (Windows locks open files).
- Tests simulate the other platform where they can (`ntpath`/`PureWindowsPath`, CRLF copies,
  the `windows_text_mode` fixture, a patched locale). What needs a real Windows or Mac goes into
  "Verify outside the cloud container" in docs/todo.md.

## Commands

```bash
pip install -e ".[dev]"          # builds the C++ extension ewald._native (needs a C++17 compiler)
pip install -e ".[dev,gui]"      # + PySide6/pyvistaqt/qtconsole for tests/gui/
xvfb-run -a python -m pytest -q  # full suite; rendering and GUI tests need an X display with OpenGL
python -m pytest -q --ignore=tests/test_render.py --ignore=tests/gui --ignore=tests/test_visual.py   # no display
xvfb-run -a python -m pytest tests/test_visual.py [--update-references]   # visual regression (reference images)
python -m ewald api > llms.txt   # regenerate the LLM API reference (see below)
xvfb-run -a python -m ewald inventory -o docs/features.md --gui   # regenerate the feature inventory
python benchmarks/neighbors.py   # neighbor-list timings
python benchmarks/large_files.py # open/frame-switch/memory on generated multi-million-atom files
xvfb-run -a python benchmarks/notebook_cells.py   # notebook GUI: rebuild, lazy cells, selection
python benchmarks/trajectory_steps.py   # all-frames steps (MSD, averaged RDF, ...) on generated trajectories
python benchmarks/readers.py     # native readers vs ASE/OVITO/MDAnalysis/chemfiles (docs/developer/readers.md)
python examples/demo.py          # sample trajectories + figures into demo_out/
mkdocs build --strict            # the manual (pip install -r docs/requirements.txt); CI runs it
xvfb-run -a -s "-screen 0 1920x1200x24" python docs/images/make_screenshots.py   # manual screenshots from examples/notebooks
xvfb-run -a -s "-screen 0 1920x1200x24" python docs/images/make_ai_demo.py      # README Ask AI GIF (scripted model)
```

Without a display, VTK rendering aborts the whole pytest process (fatal error, not a test failure),
so use `xvfb-run` or the `--ignore` form. Re-run `pip install -e .` after editing anything in
`src/ewald/_csrc/`; the extension is not rebuilt automatically. CI (`.github/workflows/ci.yml`)
runs `pytest -ra` on Linux py3.10/3.12/3.13, macOS and Windows (GUI extras only on Linux), but only
when dispatched by hand for now (see "How we work").

Visual regression: `tests/test_visual.py` compares fixed scenes (OpenGL, ray tracer, vector; atoms,
bonds, polyhedra, isosurface, overlays, radius and quality presets) with `tests/data/visual/*.png`.
Run it before merging any change to `render.py`, `raytrace.py`, `vector.py`, `overlays.py`,
`bonds.py`, `mesh.py` or `radii.py`, since CI may not run. A failure writes expected/actual/diff
images to `visual-diffs/`; look at them. If the change is intended, rerun with
`--update-references` (optionally `-k <scene>`), view the new PNGs and commit them with the change;
never edit references by hand. OpenGL references are made with Mesa llvmpipe (`xvfb-run`) and skip
on other drivers. Keep scenes at 200x150 so the references stay small.

## Layout

The module map is in docs/developer/architecture.md ("Module notes"); read it before adding a
module. The rules it carries:

- The core never imports `ewald.gui` (`tests/test_architecture.py`). New window menu, file or pick
  code goes into the matching `gui/window_*.py` mixin, not `app.py`.
- Every renderer draws a `scene.Scene`: new geometry goes into a `VisualElement`, not into one
  renderer. Boundary ghosts and `replicate=` are display only.
- New per-code behaviour goes into that code's `codes.py` entry, not `if code == "vasp"`.
- New reader, writer, modifier, visual, overlay, color map or theme kinds are rows of
  `PLUGIN_KINDS`; plugin modifiers stay out of `__all__` and `llms.txt`. `plugin_api.py` is what
  plugins import; an incompatible change there raises `PLUGIN_API`.
- Write a native reader only where an index plus `_textparse` beats ASE by a wide margin
  (docs/developer/readers.md); delegate everything else.
- Generated tables and assets are regenerated by their scripts, never by hand:
  `tables/radii.json` (`make_radii.py`), `tables/colors.json` (`make_colors.py`), the app icons
  (`assets/icon/make_icons.py`).
- Use `colormaps.get_colormap`, not `matplotlib.colormaps[...]`; colors go through `ewald.colors`.
- Notebooks: the GUI is built on `notebook.py`; the OVITO-style classic layout (pipeline list +
  properties panel) was removed on 2026-10-20 and must not come back. Change cells only inside
  `NotebookSession.edit(label)`; a setting changed outside a step cell is written back through
  `step_edit.py`. Cells run through `shell.py` (`NotebookShell`); never swap stdout, stderr or
  the display hooks for a cell, and use it rather than hand-written exec/capture code.
- GUI threads: every QThread goes through `gui/workers.detach`, pool threads emit through
  `workers.relay`, `workers.start`/`Job` runs a function off the GUI thread.
- AI: every client comes from `llm/credentials.client(provider=...)`; the agent loop, Forge and
  narrator talk only through `llm/chat.py`. `ewald eval` costs tokens and never runs in pytest.

## Conventions

- Never mutate arrays of a `DataCollection` in place; they are shared with cached source frames.
  Build a new array and assign it. Modifiers return `None` (keep data) or a new collection.
- Compute code is written once against `ctx.xp` / a `Backend`, so the numpy run in CI exercises the
  CUDA path. No GPU in CI or in the cloud container; `tests/test_cuda_kernel.py` compiles the CUDA C
  source with g++ behind a shim. Keep backends pluggable (Apple Metal may come later).
- Follow OVITO for property names ("Position", "Particle Type", "Structure Type", ...), structure
  type ids and colors. Attributes a step writes are named "<StepName>.<output>" after the step's
  class (D140; `tests/test_attribute_names.py`); renamed ones keep their old name as an alias in
  `data.RENAMED_ATTRIBUTE_PREFIXES` until 0.4. Ported analyses are tested against OVITO results stored in
  `tests/data/ovito_reference.npz` and `ovito_cluster_reference.npz`; regenerate them with
  `tests/data/make_ovito_reference.py` (needs `pip install ovito`), never by hand. Statistics,
  bond-network and Steinhardt references (OVITO + freud) are in `analysis_reference.npz`, from
  `tests/data/make_analysis_reference.py` (needs `pip install ovito freud-analysis`).
- `Modifier.parameters()` comes from the constructor signature, and the GUI parameter form
  (`gui/params.py`) is generated from it, so store every constructor argument as an attribute of the
  same name. New modifiers that construct with no arguments appear in the GUI menu automatically;
  otherwise add an entry with a sensible default to `MODIFIER_MENU` in `gui/pipeline_panel.py`.
- Extras are only for heavy or platform-specific packages (`gui`, `gpu`, `ovito`, `formats` = MDAnalysis,
  `movie` = imageio-ffmpeg, `mcp`; `all` = all but gpu, D98); small pure wheels (spglib, h5py, anthropic/openai,
  jupyter_client/ipykernel) are core dependencies, and old extra names stay as empty aliases. Heavy or
  optional packages are still imported lazily; tests use `pytest.importorskip` for extras. Headless `render()`/`compute()` never read `settings` implicitly.
- Python first; numba or C++ only for measured hot spots. Ported OVITO code is used under its MIT
  option and keeps the notice. EWALD itself is MIT (`LICENSE`).

## When you change the API

- Every PR that adds or changes a feature (modifier, reader/writer, renderer option, CLI command,
  Claude tool, preference, GUI menu entry) regenerates docs/features.md with
  `xvfb-run -a python -m ewald inventory -o docs/features.md --gui` and updates docs/todo.md: drop
  finished items, add what is left open, keep "In progress" current. features.md is generated,
  never hand-edited; `tests/test_docs.py` and `tests/gui/test_gui_window.py` fail when it is stale. todo.md
  is the only TODO list; docs/ROADMAP.md keeps milestones and decisions.
- The public API (names in `ewald.__all__`, modifier constructors, `ewald.plugin_api`, `render()`
  keywords, view settings) is pinned by `tests/data/api/current.txt`: after changing a signature or
  adding a public name run `python -m ewald api --signatures > tests/data/api/current.txt`. What
  breaks code written for the last release (`released.txt`: a removed name or parameter, a changed
  default, a moved positional parameter) must be named in CHANGELOG.md `[Unreleased]`, function
  and parameter, or `tests/test_api_stability.py` fails; prefer keeping the old spelling working
  (new parameters last). docs/developer/api-stability.md has the rules (D104).
- `llms.txt` is a snapshot of `ewald api` (`llm/reference.py`: the `GUIDE` text plus every modifier
  signature and docstring from `ewald.modifiers.__all__`). After adding, renaming or changing the
  signature/docstring of a modifier, or editing `GUIDE`, run `python -m ewald api > llms.txt` and
  commit it. `tests/test_llm.py::test_llms_txt_lists_every_modifier` fails when a modifier is missing.
- Add new modifiers to `__all__` in `modifiers/__init__.py`, to the modifier list in README.md and
  to docs/user/modifiers.md (`tests/test_docs.py` checks); update docs/ROADMAP.md when a roadmap
  item lands.
- User-visible changes update the matching manual page (docs/developer/docs.md says which); new
  pages go into `nav` in mkdocs.yml. Pages are plain Markdown that also reads on GitHub.
