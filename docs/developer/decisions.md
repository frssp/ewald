# Design decisions

The decisions that shaped EWALD, who made them and why. Most of EWALD's code is written by an AI
coding assistant (Claude Code) working from these decisions; the decisions themselves, the
scope and the acceptance of each change are the maintainer's (Sunghyun Kim, "the owner" below).
This page is the record of that human design work, newest last within each section.

Each entry gives the date, the decision, why, what else was considered and where it landed.
Quotes are the owner's own words (often Korean) from the project discussion. Where the owner's
reason was not written down, "Why" is left out rather than guessed. How to add an entry is at
the end.

Pull request numbers up to #242 refer to the pre-publication repository, which is kept private; the public repository's numbering starts again at #1 (decision D32), so its pull requests are written "public PR #N" here.

## Product

### D1. Target users and scope (2026-10-18, 2026-10-19)

- **Decision:** a structure and trajectory workbench for computational materials researchers
  who run VASP and LAMMPS (often on a cluster), at the analysis and figure level of OVITO Pro.
  Not a biomolecular viewer, not a workflow engine, not a web service.
- **Why:** the owner's own workflow: raw output, analysis and a paper figure today need three
  tools and leave no record of what was clicked.
- **Landed:** README "The idea" (PR #100).

### D2. The notebook is the identity (2026-10-19)

- **Decision:** the working unit is a Jupyter-like notebook ("scripts + Python visualization is
  our identity"): cells of Python next to a live 3D view, saved as a percent-format `.py` that
  also runs as a script; several notebooks as top tabs instead of modes; plugins loaded from
  cells.
- **Why:** the first GUI looked and worked like OVITO; a notebook makes every analysis
  reproducible and readable, and gives the GUI, scripts and the AI one shared API.
- **Considered:** five layout proposals (Stage, Notebook, Workbench and two hybrids); the owner
  picked Notebook + Workbench, then made the notebook the identity.
- **Landed:** PR #63 (notebook layout), `.ewd` bundle format (owner's spec: notebook, manifest,
  figures, data, plugins; Jupyter round trip).

### D3. No OVITO-style interface (2026-10-20)

- **Decision:** remove the "classic" layout (pipeline list + properties panel) and never bring
  it back ("classic 지우고 배제하자"). Display settings live in the View tab, source details in
  the Data inspector.
- **Landed:** PR #115.

### D4. AI first, and only through notebook cells (2026-10-19, 2026-10-20)

- **Decision:** an assistant is built in and drives the same notebook API as the GUI and
  scripts. It may change structures, views or results only by inserting, editing and running
  notebook cells; read-only tools are fine ("셀로 바꾸기").
- **Why:** the notebook stays the single, reproducible record of what the AI did, and the user
  can read and undo every change.
- **Considered:** direct pipeline/view edits by tools, and a free `run_python` tool (both
  rejected for the reason above).
- **Landed:** PR #161 (`CELL_WRITERS`, enforced by `tests/test_llm.py`).

### D40. Plugin tools that change results outside cells are undone (2026-10-24)

- **Decision:** after every AI plugin tool, ewald undoes steps and view settings it changed
  without a cell and fails the call; `export_file` makes missing folders inside the cell it
  runs. The other places that act outside cells (`render_image` files in the AI's work dir,
  `set_frame`, Forge plugins) stay, documented in docs/user/ai-permissions.md.
- **Why:** after the list of what the AI does outside cells, the owner asked what had to be
  blocked ("뭘 막아야하지? 위험?") and, of the five, approved fixing the plugin tools and
  `export_file` ("진행하고 문서 정리").
- **Considered:** only documenting the gaps; a warning without undoing the change.
- **Landed:** public PR #21.

### D31. The AI's API reference is complete in one read (2026-10-23)

- **Decision:** `python_api` (and `llms.txt`, the same text) gives the whole reference in one
  call, about 60 KB: notebook cells first, tested recipes, generated function signatures, and
  every modifier with the outputs and units from its docstring, grouped by family.
- **Why:** the owner asked for a better llms.txt ("llm.txt 를 잘 써야겠네") and, offered three
  sizes, picked the full reference in one read.
- **Considered:** splitting it by topic (`python_api(topic=...)`), cheaper per call but the
  model may skip the part it needs; keeping the old size (about 36 KB) with only a reordering.
- **Landed:** PR #242.
- **Changed by D85 (2026-10-29):** when the AI may run cells it searches the reference
  (`search_api`) instead of reading it first; `python_api` still returns all of it.

### D5. Any AI provider, named "Ask AI" (2026-10-20)

- **Decision:** not Claude-only: Anthropic by default, OpenAI, Gemini, OpenAI-compatible local
  servers, and plugin providers for API gateways; keys in the OS keychain, never in settings or
  the environment.
- **Why:** the owner needed to reach models through an institutional API gateway, not only
  public services.
- **Landed:** PR #116.

### D21. AI answers link the cells they changed (2026-10-23)

- **Decision:** when the AI writes, edits or runs a cell, its answer in the chat links to that
  cell (a click shows the notebook tab and lights the cell up). The links come from the tools'
  results, not from the model's wording, and cells are named as the user counts them (from 1).
- **Why:** the owner saw an answer saying it changed "the view cell (index 5)" and noted
  "어느 셀을 수정했는지 링크가 없다" (there is no link to which cell was changed).
- **Landed:** PR #228 (`notebook_tools.touched_cells`, the chat's cell links).

### D35. The notebook follows the AI's cells until you scroll (2026-10-23)

- **Decision:** while the AI chat works, reading cells never scrolls the notebook; a cell it
  writes or runs is scrolled to only when it is off screen, and once the user scrolls the
  notebook during that answer it stops following and a pill at the notebook's edge ("AI is on
  cell 7") jumps there instead. Scrolling once to the last cell at the end, or never, are
  Preferences › AI › Follow the AI's cells (`llm.follow_cells`).
- **Why:** the owner found the notebook "너무 왔다갔다" while the AI read and wrote cells and
  asked to weigh not moving at all, moving less, or going to the last edited cell at the end
  ("또는 다른 방식일지 고민해줘"); from these options the owner picked following while
  respecting the user's scroll. (The jumping itself was a bug: rebuilt cells passed the
  keyboard focus from cell to cell and the scroll area followed each.)
- **Considered:** never scrolling (cell links and the pill only); scrolling once to the last
  edited cell when the answer is done. Both stay as settings.
- **Landed:** public PR #5.

### D6. Structure editing is deferred (2026-10-19)

- **Decision:** no supercell, slab or defect builder until the owner asks.

### D36. Activity bar: work on top, management at the bottom (2026-10-24)

- **Decision:** the activity bar lists the side bars you work in on top (Notebook, AI chat,
  plugin side bars such as Workflows, Remotes) and Plugins plus a new Preferences button at the
  bottom; the Window menu follows the same order and every tooltip names its shortcut. New
  line icons: a notebook page with a `>_` cell, a chat bubble with a sparkle for AI (it looked
  like a loading spinner and like the settings icon), a server for Remotes (a monitor read as
  "display"), a flow chart for Workflows (instead of the layers icon of Replicate cell),
  blocks for Plugins and a gear for Preferences.
- **Why:** the owner asked to review the bar's icons ("왼쪽 바에 아이콘들 재검토"); from a sheet
  of options in both themes the owner picked the regrouped set B with the notebook-cells icon
  ("B + notebook cells") and the blocks icon for Plugins ("Plugin도 blocks").
- **Considered:** fixing only the misread icons and keeping the order (A); a sparkle-only AI
  icon (C); keeping the page-with-lines notebook icon and the puzzle piece.
- **Landed:** public PR #11.

### D38. A full activity bar ends in a "More side bars" menu (2026-10-24)

- **Decision:** when the activity bar's top group does not fit the window's height, its last
  slot becomes a "More side bars" (…) button listing the rest; an open side bar keeps its
  button, and Plugins and Preferences at the bottom always stay. A right-click on the bar hides
  or shows buttons (saved as `general.activity_hidden`); hidden side bars stay in the Window
  menu and the command palette.
- **Why:** the owner asked what happens when side bar icons become many or the window is short
  ("사이드바 아이콘이 아주 많아지면 어쩌지? 창이 작아서 밑으로 밀려내려가면?"); Qt cut the bottom
  group first and hid the rest behind a nearly invisible arrow. From three options the owner
  picked the VS Code-style overflow with a fixed bottom group and hiding.
- **Considered:** the overflow menu and fixed bottom group without hiding; scrolling the bar.
- **Landed:** public PR #15.

### D44. One icon set for the whole GUI (2026-10-24)

- **Decision:** the Preferences page list draws its icons from the same set as the activity
  bar, toolbars and menus (`gui/icons.PATHS`); the dialog's own icon table is gone, so Notebooks,
  AI and Plugins look the same in the bar and in Preferences.
- **Why:** the owner asked "왼쪽 바 아이콘과 설정 안에 있는 아이콘 동일하게. 같은 이미지 사용하나?";
  they did not (Preferences had its own book, sparkle and plug icons).
- **Landed:** public PR #29.

### D47. A notebook cell's output sits beside a rule, under the code box (2026-10-24)

- **Decision:** what a cell prints, returns or raises is set off from the code by a 2 px rule on
  its left, on the cell's own background, in the monospaced font of the code; the code keeps its
  box.
- **Why:** the owner reported "노트북에 코드 입력부분과 stdout 출력부분이 겹친다. 영역 구분도
  안된다" (Windows, 200 % scaling) and picked option A (left rule) on the decision card from
  rendered Graphite and Paper shots.
- **Considered:** B, the output in a box of its own color under the code box; C, no mark at all,
  only the contrast between the code box and the cell.
- **Landed:** public PR #38.

### D60. Structure databases as two plugins: OPTIMADE and Materials Project (2026-10-25)

- **Decision:** outside structure databases come as first-party plugins in frssp/ewald-plugins
  over the reader `schemes` hook: `ewald-optimade` (every OPTIMADE database, no key:
  `load("optimade:mp/mp-149")`, `search()`, a search side bar, a read-only AI search tool) and
  `ewald-mp` (Materials Project through mp-api with the user's key in the keychain, for what
  OPTIMADE does not give: DOS, bands, charge densities, relaxation trajectories; `mp:`).
- **Why:** the owner asked "Pymatgen mp api plugin? 외부 리포 프러그인 optimade 등" and picked
  "OPTIMADE + MP 둘 다 (2 plugins)" on the decision card, noting "Mp 같은 건 api key가 필요래".
- **Considered:** OPTIMADE only (Materials Project structures through its OPTIMADE endpoint);
  Materials Project only through mp-api.
- **Landed:** public PR #65 and #66; ewald-optimade 0.1.0 (frssp/ewald-plugins PR #22) and
  ewald-mp 0.1.0 (PR #23).

## Quality and platforms

### D7. Quality for files, speed for the screen (2026-10-19)

- **Decision:** rendered images, vector figures and movies put quality first (Draft, Standard,
  Publication presets; Publication by default); the interactive viewport puts speed first (level
  of detail, target frame rate, cache budget). Both are settings.

### D8. Windows, macOS and Linux behave the same (2026-10-21)

- **Decision:** EWALD must behave nearly identically on all three; tests simulate the other
  platforms where they can.
- **Why:** the owner runs EWALD on Windows while development containers are Linux; a Windows-only
  path bug (NEB reader splitting on "/") reached the owner.
- **Landed:** `docs/developer/portability.md`, `tests/test_portability.py`.

### D9. Notebooks do not run when opened (2026-10-21)

- **Decision:** opening a notebook shows its cells and saved outputs without running them
  ("노트북 열 때 무조건 바로 실행하지 말기"); running on open is an opt-in setting.
- **Landed:** PR #190 (`python.run_notebooks`, default "never").

### D10. Plots inline, linked plots in a panel (2026-10-20)

- **Decision:** plots appear under their cell like Jupyter; plots that follow the frame or are
  linked to the 3D view (histograms, g(r), time series, NEB, DOS/bands, phonons) open as Plots
  panel tabs with a thumbnail under the cell.
- **Landed:** PRs #183, #184.

### D25. Menus grouped by role, one word for one thing (2026-10-23)

- **Decision:** the menu bar follows roles: File opens (Open recent, Open example, Open from ›
  Remote file, Location, NEB folder, Workflow folder) and exports (Export › Image, Data, Movie,
  Session); Edit edits cells; View is the camera and what is drawn (Look along, Show, Structure
  theme, Layout, Full screen); Insert adds cells (Step with its Plugins, Plot, Quick analysis);
  Notebook runs them; Tools are the structure view's tools and the command palette; Window ticks
  the side bars (plugin side bars with the built-in ones) and lists the tabs; Help adds Tutorials
  and Keyboard shortcuts. Names say one thing each: plot cells are "Plot" (not "View"), layout
  moves act on a "tab", the structure color preset is "Structure theme" (the UI theme stays in
  Preferences), and the 3D view is the "structure view". Preferences pages become General, 3D view,
  Atoms & bonds, Rendering, Plots, Notebooks, Compute, Python, AI and Plugins, with plugin pages after
  Plugins and Edit › Plugin settings removed. Shortcuts in menus and tooltips are written the
  platform's way (⌘ on macOS), every menu entry has a mnemonic, Ctrl+N joins Ctrl+T for a new
  notebook. Existing shortcuts stay, except Ctrl+Shift+O of the legacy session file.
- **Why:** asked for a review of every menu "UX/UI디자이너의 관점으로" (from a UX/UI designer's
  point of view); from the review's options the owner picked applying all of them (A–F) over only
  the menu bar and naming, only platform conventions and labels, or only the small fixes.
- **Considered:** keeping the menu structure and fixing labels only; leaving the reorganization
  in the TODO list. The View tab keeps its name (the owner chose it in PR #127).
- **Landed:** PR #227 (small fixes found by the review), PR #235 (the reorganization); review
  report with screenshots in the project files (`ewald-menu-review/`).

## Architecture

### D11. A small core, everything else a plugin (2026-10-19, 2026-10-20)

- **Decision:** VASP, LAMMPS and the common formats are built in but registered as plugins that
  can be switched off; domain packages (phonopy, PLUMED, AiiDA) live in frssp/ewald-plugins;
  plugins declare themselves in a manifest (`ewald-plugin.toml`), as in VS Code.
- **Landed:** PRs #14, #22 and later; plugin index in frssp/ewald-plugins.

### D26. Recommend a restart when a plugin change needs one (2026-10-23)

- **Decision:** when installing, updating, switching on or removing a plugin only takes effect
  after a restart, ewald says so and offers *Restart now* (which reopens the saved notebooks);
  everything that can take effect at once does (removing a single-file plugin no longer waits
  for a restart).
- **Why:** "플러그인 중 재시작이 필요한 것이 있으면 재시작을 추천해줘" (if a plugin needs a
  restart, recommend restarting).
- **Landed:** PR #229 (Plugins side bar restart bar, `plugin_catalog.restart_reason`).

### D27. VASP phonons back in the core (2026-10-23)

- **Decision:** the part of phonon support that needs no phonopy (VASP OUTCAR of IBRION=5-8,
  phonopy band.yaml/mesh.yaml/qpoints.yaml, the `PhononMode` animation) moves back into the
  core as the built-in plugin group "Phonons"; the ewald-phonopy plugin keeps what needs the
  phonopy package (phonopy.yaml with forces or force constants, `from_phonopy`). This partly
  reverses D11 for phonons.
- **Why:** the owner picked "VASP 부분만 core로" (only the VASP part into the core) from a
  review of the plugins; the recommendation it answered: VASP is a core format, and this part is
  about 500 lines with no dependency beyond numpy, so VASP users should not need a plugin for it.
- **Considered:** keeping all phonon support in the plugin (as decided on 2026-10-19).
- **Landed:** PR #233; ewald-phonopy 0.3.0 in frssp/ewald-plugins.

### D12. Reuse before writing (2026-10-18)

- **Decision:** port verified analyses (CNA, PTM, Voronoi, Wigner-Seitz, grain segmentation) from
  OVITO's source under its MIT option and test them against OVITO and freud results; use
  OVITO's property names so OVITO users feel at home; DXA through the optional `ovito` package
  instead of a new implementation. VMD code is not reused (license).

### D13. One compute code for CPU and GPU (2026-10-18)

- **Decision:** kernels are written once against NumPy/CuPy; NVIDIA CUDA first, the backend
  pluggable for Apple Metal later; CPU fallback on macOS.
- **Why:** tests without a GPU still cover the GPU code path.

### D14. Nothing runs until trusted (2026-10-19)

- **Decision:** a notebook, `.ewd` bundle, session or text inside a structure file (prompt
  injection) cannot run code or steer the AI into running code until the user trusts it.
- **Landed:** PR #46 and later; `src/ewald/trust.py`, `tests/test_security.py`.

### D17. Cells run in IPython, not a hand-written engine (2026-10-22)

- **Decision:** notebook cells run through IPython's shell (one per notebook), so magics,
  `!commands`, `display()` and rich outputs (HTML, Markdown, LaTeX, SVG) work as in Jupyter, and
  the console shares the notebook's namespace; the percent-format `.py` reader and writer stay
  ewald's own (jupytext-compatible, tested against jupytext) and cells keep running in the app's
  Python by default. A running cell shows its output while it runs, and long work (downloads of
  example data) shows a progress bar under the cell (tqdm-based `ewald.progress`).
- **Why:** "주피터를 의존성으로 안가지면 바퀴 재발명 아니야?" (isn't it reinventing the wheel
  without Jupyter as a dependency?); for downloads, "언제 끝날지 몰라 멈춘 것 처럼 보여" (you
  can't tell when it ends, so it looks frozen).
- **Considered:** adding only rich outputs on the existing engine; leaving it as it was. Running
  every notebook in a separate Jupyter kernel process by default was not proposed, since the 3D
  view shares the pipeline's arrays with the cells.
- **Landed:** PR #205 (`src/ewald/shell.py`, `src/ewald/progress.py`).

### D18. Analyses of a workflow are notebook cells from its plugin (2026-10-23)

- **Decision:** a workflow source can offer analyses (`Analysis`: notebook cells plus the
  variable they leave); the opened notebook includes them and the AI adds them with
  `add_analysis`. The first is the potential lineup of sim-agent's band-offset workflow, computed
  in EWALD from the retrieved `locpot_planar_avg.json` and `vasprun.xml` of the interface and the
  two bulk references (bulk VBM/CBM moved by the plateau shift, E_F from the interface), with
  the kernels in core (`ewald.potential`) so other sources can reuse them, and without changing
  sim-agent. Recipes are per template, so work function, EOS and formation energies follow the
  same way.
- **Why:** "ewald에서 notebook으로 처리해야지" (handle it in an EWALD notebook); "sim-agent 수정은
  안 하는게 좋아." (better not to modify sim-agent); "이걸 다른 계산에도 적용할 수 있도록 생각하면서
  일해." (work so that this applies to other calculations too); and the planar average json is
  enough, LOCPOT is not needed.
- **Considered:** having sim-agent store its finalize result and serve it through the results
  API; the AI computing the alignment itself from the numbers; reading LOCPOT over SSH.
- **Landed:** PR #217 (`src/ewald/potential.py`, `ewald.workflow.Analysis`, `add_analysis`), with
  the recipe in frssp/ewald-simagent.

### D19. Restarts inside one dump: a default rule the user can change (2026-10-23)

- **Decision:** when several files or one appended LAMMPS dump are joined on Timestep, a step
  that goes back inside a file is a restart (the later run wins) unless it goes back to or below
  the first step of the run before it, which counts as `reset_timestep` and cuts nothing. That
  rule stays the default, and the user can change it: `join="restart"` (every step going back is
  a restart), `join="files"` (join only between files) or `join="concat"`, in `load(...)` and in
  the dialog that opens several files.
- **Why:** "기본 동작은 이대로 하고 사용자가 조절할 수 있게 하면 되지 않을까?" (keep this as the
  default and let the user adjust it).
- **Considered:** one fixed rule with no option.
- **Landed:** PR #212 (default rule, join dialog), PR #218 (the `join` options).

### D20. Plugin settings dialogs stay short (2026-10-23)

- **Decision:** in the plugin settings dialog a field's help is its tooltip, not a line under it,
  and fields a plugin marks `advanced` (CA file, host aliases, connection name) fold under
  **Advanced**, which says how many of them are set. Preferences pages keep their help lines
  and fold the same advanced fields.
- **Why:** "메뉴가 너무 긴데, 좀 위아래로 줄이는 레이아웃 구성 가능해?" (the menu is too long;
  can the layout be shorter top to bottom?), on the sim-agent settings dialog with a diagnosis
  report under it.
- **Considered:** two columns of fields (wide, and the help still needs room); a dialog that
  scrolls (as long, only hidden).
- **Landed:** PR #222 (`gui/plugin_settings.py`, `gui/preferences.py`, `SettingsField.advanced`).

### D28. Computed properties as plugins, with their knowledge as data (2026-10-23)

- **Decision:** material properties beyond the shared primitives become plugins of their own
  kind, each with a manifest (inputs, outputs and units, method, limits, references, checks, a
  reference case) that the AI reads to list and explain them; the knowledge part is a milestone
  for a general plugin about computed properties that other tools can read. Band structure and
  DOS level stays in core.
- **Why:** "band정도면 코어에 넣겠는데 좀 더 복잡한 물성이면 나중에 밖에서 유저가 추가해도 좋겠다"
  (band-level goes into core, more complex properties users may add from outside later), with
  "ai와 함께쓴다는 걸 고려해서"; the knowledge sharing "일반적인 계산 물성에 대한 지식 플러그인으로
  마일스톤에 두자" (as a milestone: a knowledge plugin for computed properties in general).
- **Considered:** keeping per-source recipes with the kernels in core; knowledge as data with the
  AI writing the code each time; sharing the computing code with other tools (only the knowledge
  is shared).
- **Landed:** milestone in docs/ROADMAP.md (Properties).
### D23. Color bars on translucent cards, drawn once for screen and file (2026-10-23)

- **Decision:** a color bar (ColorCoding, `color_by`, trajectory maps, grid slices) is a thin
  rounded ramp with round-number ticks on a small translucent card in the top right corner;
  several bars stand side by side. The 3D view draws the same overlay items as the pictures
  (`ewald.colorbars`), no longer VTK's scalar bar.
- **Why:** on the old viewport bar, "안 예쁘다. 디자인 다시해라" (it is not pretty, redesign it).
  From four options rendered on the Fe vacancy NEB the owner picked the card once it was clear
  it costs nothing: "성능에 영향없으면 B가 좋아" (if it does not affect performance, B is good).
- **Considered:** a slim bar without a card at the right edge (recommended), a horizontal bar in
  the bottom right corner, a framed matplotlib-style bar.
- **Landed:** PR #231 (`colorbars.py`, `overlays.ColorRamp`, `gui/viewport.py`).

### D22. Generic AI tools in the core, source-specific ones in plugins (2026-10-23)

- **Decision:** AI tools that work on any file, pipeline or workflow source belong to the core;
  a plugin adds only what is specific to its source. Searching workflows by formula, status
  and day and opening a step of one became core tools (`list_workflows` filters,
  `open_workflow`) instead of sim-agent plugin tools.
- **Why:** "ewald측에서 일반적인 파일이나 파이프라인 (sim-agent특화 아님) 툴 정도는 갖춰도 좋아"
  (the EWALD side may well have general file or pipeline tools, not specific to sim-agent).
- **Considered:** `simagent_find` / `simagent_open` inside ewald-simagent, which would have
  left local folders and AiiDA without them.
- **Landed:** PR #232 (`src/ewald/workflow.py` `find`/`target`, `src/ewald/llm/tools.py`).


### D24. Python steps in the tutorials use the decorators (2026-10-23)

- **Decision:** the tutorial notebooks write their Python steps as functions under `@pipe.add`
  marked `@each_frame` or `@all_frames`, and use them where a step works per frame or over the
  whole run (surface atoms over the run, energy and forces in the MD tutorial). New notebooks
  import `each_frame` and `all_frames`.
- **Why:** asked whether the examples used a decorator, the owner answered "Each frame 데코레이터
  적용" (apply the each-frame decorator) and asked for other places to use them, with more plots
  where useful.
- **Considered:** `# %% name [each frame]` cell tags, which read more like a notebook in the GUI
  but do not run as a plain `python` script.
- **Landed:** PR #236.

## Project

### D15. Name, license and openness (2026-10-19, 2026-10-20)

- **Decision:** the name "EWALD: Extensible Workbench for Atomic Lattices & Dynamics" (package
  `ewald`); MIT license, copyright Sunghyun Kim and the EWALD contributors; a public repository.

### D16. How the project is developed (2026-10-19)

- **Decision:** an AI coding assistant writes most changes in pull requests; local test runs are
  the merge gate (full suite under a virtual display for GUI and rendering changes, visual
  regression for renderers); each feature PR updates the feature inventory and the TODO list.

### D29. "AI-native", not "Claude built in" (2026-10-23)

- **Decision:** the README and the manual describe EWALD as an AI-native notebook; Claude is the
  default provider of Ask AI, not the product's identity, and the text names the other providers
  (OpenAI, Gemini, local models) where it matters.
- **Why:** the owner asked to replace "with Claude built in" in the README introduction: "claude
  built in 아니고 ai native? 이정도로" (not "Claude built in", something like "AI-native").
- **Landed:** PR #240.

### D30. The README's lead picture is an Ask AI recording of moving runs (2026-10-23)

- **Decision:** the first picture of the README and the manual's home page is
  `docs/images/ai-demo.gif`: Ask AI analysing three runs that move (Li paths and D* in a
  Li6PS5Cl AIMD run, sp/sp2/sp3 carbon through a melt-quench MD run, the barrier of a Fe vacancy
  NEB) by writing and running cells. The recording zooms like a screen recording, not into the
  3D view, and moves little: in on the chat input while the question is typed, then the chat and
  the notebook held still side by side while the AI works, then over to the structure view.
- **Why:** the owner asked for "AI 사용해서 예제 노트북 수정하는 좋은 케이스" as a GIF in the
  README, then: "줌인줌아웃이 화면에서 타이핑하는 또는 노트북 글자 잘보이게 하라는 거였어. 뷰포트가
  아니라" (zoom so the typing and the notebook text read, not the viewport), "대표 그림도 이걸로
  해도 좋아" (use it as the lead picture), and "나노파티클 보다 뭔가 움직이는 것, neb, md 등이
  관심있어" (something that moves, NEB or MD, rather than a nanoparticle); of the options shown
  (Li AIMD, carbon quench, Fe NEB, or joined) the owner picked all of them joined, "AI 써서 분석하는
  케이스로" (as cases of analysing with AI). On the first cut, which panned between the chat and each cell:
  "지금은 화면이 너무 채팅창-노트북 사이를 빨리 왔다갔다하던데?" (it flips between the chat and the
  notebook too fast), after "화면 전환이 너무 많거나 빠르거나 그러면 어지러워. 그럴 경우 화면을 좀 넓게
  써도 좋아" (too many or fast moves make one dizzy; a wider picture is fine). Then "카메라 좋아. 그리고 neb에 traj. color code
  해줘. viridis" (the camera is good; color the NEB trajectory with viridis).
- **Alternatives:** a Pt nanoparticle site classification with a 3D-view zoom (PR #239, replaced);
  a single run.
- **Landed:** PR #241 (pre-publication repository); the calm cut and the viridis NEB path in public PR #2.
- **Update (2026-10-23): a live model instead of the scripted one.** The owner put an Anthropic key
  into the recording environment ("환경변수 추가 완료") so the GIF could be recorded with a real
  model; `make_ai_demo.py --live` does it with the same three scenes and the same calm camera
  (the work time-lapsed, at most 20 s a scene, since a live model works for a minute or two). Shown
  a take with correct numbers but long answers and a failed cell on screen, the owner chose
  "live로 한 번 더 녹화" (record another live take) over using it or keeping the scripted GIF; the
  next take is the one committed. Alternatives: keep the scripted recording; commit the take
  shown. Landed in public PR #9 (model names taken out of the caption and transcript in public PR #10).

### D32. Publish from a fresh repository (2026-10-23)

- **Decision:** before going public, the history was scrubbed (author name unified to Sunghyun
  Kim, session links and the institution's API gateway identifiers removed with `git
  filter-repo`), and the clean `main` was pushed to a new `frssp/ewald`; the old repository was
  kept private as an archive. The commits stay; pull requests #1-#242 and their reviews do not
  carry over.
- **Why:** GitHub keeps pull request refs pointing at the old commits, which a force push cannot
  remove. Asked whether to delete the repository and create it again, the owner went ahead with
  it ("지금 github에서 저장소를 지우고 다시 ewald를 만들면 되나?").
- **Alternatives:** asking GitHub Support to purge the pull request refs (keeps the pull
  requests, delays publication); publishing with the refs as they were.

### D33. The app icon is an ammonia molecule over an orange chat bubble (2026-10-23)

- **Decision:** the app icon is NH3 (an Azure N, three H and a glass lone-pair lobe) over an
  orange chat bubble on a Graphite tile; the molecule is larger than the bubble and overlaps it.
  Sizes up to 32 px use a variant with heavier bonds. It replaces the teal Ewald sphere of PR #54
  (old repository).
- **Why:** the owner disliked the teal icon ("아이콘이 맘에 안 들어") and asked to explore widely
  first: "너무 완성작을 만들지 말고 한 15가지 정도 디자인 컨샙만 보여주고 거기서 선택한 다음
  다듬어 완성하자". From 15 rough concepts the owner kept a code prompt with an atom, a chat bubble
  with a molecule, a phonon wave and a periodic box, then narrowed to the prompt and the chat
  bubble, asked for "NH3 lone pair" with a large teardrop lobe drawn like a textbook sp3 orbital
  and no electron dots, let the molecule overflow the bubble ("분자가 메세지 창이 넘어가도
  괜찮은데", 1.4 times larger), asked for a clearer and then a bolder bubble colour and picked
  orange, and picked a glass lobe ("L1 glass") over Azure, nested shells and a stippled lobe.
- **Considered:** a code prompt `>` next to an atom on a baseline; the four sp3 lobes alone;
  slate, white, steel blue, violet and raspberry bubbles; a lit atom, a unit cell, a diffraction
  pattern, lattice planes and a 3D Ewald sphere (drafts in the project files `ewald-icons-*`).
- **Landed:** public PR #3.

### D34. The first start after an install or update shows a notice (2026-10-23)

- **Decision:** `ewald gui` shows a small "Preparing EWALD" notice on the first start after
  EWALD, Python or one of its big libraries was installed or updated, from right after PySide6
  loads until the main window is on screen. Later starts show nothing.
- **Why:** on the owner's Mac the first start after an update was very slow and the next was
  fast ("아니다 지금 다시 여니 빠른데?!"); the owner asked "첫 실행은 느리다고 뭔가 노티스를
  띄울 수 있어?".
- **Considered:** leaving the first start silent; a splash screen on every start.
- **Landed:** public PR #7.

### D37. A workflow row shows the group it came from (2026-10-24)

- **Decision:** a workflow source may give each workflow a `group` (the session, project or
  folder it was submitted from, such as the name of the chat session that submitted a
  calculation), and the workflow side bar draws it dimmed under the row's title, on every row.
- **Why:** the owner asked whether the plugin side bar could show the chat session name of each
  calculation ("플러그인에서 채팅 세션 이름을 보여줄 수 있어?") and picked a name per row.
- **Considered:** grouping the side bar under one header per session; showing the name only in
  the row's tooltip; the name after the title on the same line (cut off in a narrow side bar).
- **Landed:** public PR #12.

### D39. Plot settings: a matplotlib style file first, a form over it (2026-10-24)

- **Decision:** the user's plot settings are one matplotlib `.mplstyle` file
  (`<config dir>/plots/user.mplstyle`) drawn over the publication style. Preferences › Plots
  shows its common keys as a form that loads the file when it opens and writes back only the
  rows that changed; *Open as text* edits the whole file in the OS text editor. The Plots panel
  shares the file with notebook cells, kernels and the console.
- **Why:** the owner asked "Matplotlib 을 포함한 plot설정. 설정에 폼을 쓸까? 아님 (기본) 설정
  파일을 텍스트 에디터로 열어서 수정?", picked the hybrid, and set the rule "텍스트 파일 우선으로
  적용. 폼은 열때 파일 로드. 폼 저장하면 파일 업데이트."; and asked "Plot panel도 matplotlib rc 설정
  공유가능?".
- **Considered:** a form only (most rcParams out of reach); a text file only (no help for the
  common keys); TOML or settings.json instead of `.mplstyle` (not usable by `plt.style.use` in
  scripts outside EWALD).
- **Landed:** public PR #19.

### D42. Plot style presets named after cities, a short form (2026-10-24)

- **Decision:** the style file ships seven presets on one slide scale (14 pt type, 2.5 pt lines)
  that differ in look, named after cities and never after journals: Seoul (open axes, vivid
  colorblind-safe colors; what a new style file starts from), London (serif in a box, a line
  style per series), Barcelona (sand plot area, white grid, no frame lines), Boston (dashed
  grid, framed legend), Helsinki (thin gray axes, cool blues), Dongtan (dark background, neon
  lines) and Samlangjin (ticks inside on four sides with minor ticks, a dotted row grid, 3.5 pt lines). Your own presets can be saved from the form (`plots/<name>.mplstyle`) and are listed
  after the built-in ones; the Preferences form shows the preset and four keys (font, font
  size, line width, color cycle), everything else is in the file, which lists its keys by
  topic. The separate "Saved plot font size" preference is retired (the file's `font.size`).
- **Why:** the owner asked "기본 설정파일도 좀 꾸며줘 니가 보기 좋게. 그리고 프리셋 넣고. 그리고
  폼에서 설정할 수 있는 파람이 넘 많은 듯." and, on journal-named presets, "저널이름 쓰지마.
  특징으로 아니면 적당한 이름으로"; the first set (sizes and fonts only) was sent back with
  "Distinction 이 부족. 논문 퀄리티. 스타일 참고해서 다시", and the second with "Publication 이름
  별로 그냥 다른 이름. Slides를 기본으로. 모노크롬 별로 삭제. 다른 것 하나 만드렁봐", "선 굷기랑 글자
  크기를 좀 키우면 어때?" and "프리셋 저장도 되지?". The owner then set the final set: "슬라이드
  기준으로 도시이름 베리에이션 프리셋 / Seoul London Barcelona Boston Helsinki Dongtan", and after seeing them "Good Samlangjin 추가", then "색 팔레트 변경" and "선도 두껍게" for it.
- **Considered:** presets named after journals; presets that differ only in column width and
  type size; presets named by their look (Slides, Boxed, Classic serif, Grid, Gray panel), each
  at its own scale; Monochrome and Minimal presets (dropped: "모노크롬 별로 삭제"; Minimal looked
  like a small Slides, then "아니 제거"); eight form rows (tick direction, minor ticks, legend
  frame, axes line width).
- **Landed:** public PR #20.

### D41. Analysis plots draw their levels; one value per surface is a bar (2026-10-24)

- **Decision:** a table's energy levels, plateaus and barriers (VBM, CBM, E_F, E_vac, Φ) are
  drawn over its curves, and a table with one value per named row (one work function per
  surface) is drawn as one bar per row, not as a line through the row numbers.
- **Why:** looking at the mockups, the owner pointed out that the work-function summary drawn
  as a line was wrong ("저게 선으로 나올 수 있나? 표면 인덱스당 하나 아니고?"), then approved
  the mockups ("적용").
- **Landed:** public PR #18.

### D43. Performance order: bonds as impostors first, then adaptive sampling (2026-10-24)

- **Decision:** of nine measured candidates (bond cylinder impostors, lighter frame switches,
  adaptive sampling that knows the low-discrepancy AO, a CUDA ray tracer, viewport per-atom AO
  and outlines, GUI startup, the cluster notebook kernel, a Jupyter widget, harder AI eval
  tasks), bonds drawn as GPU impostors together with lighter frame switches come first and the
  ray tracer's adaptive sampling second; the rest stays in docs/todo.md.
- **Why:** the owner took the recommended order ("그렇게 진행해"), based on the measurements:
  a ball-and-stick frame took 1.3 s to build at 11k atoms and 11 s at 108k, almost all of it
  bond tubes, and a Publication picture of SrTiO3 at 1600 x 1200 took 12.6 s with adaptive
  sampling saving only 1.0-1.5x.
- **Considered:** the CUDA ray tracer first (largest gain, but it cannot be checked without a
  GPU in the cloud container); analysis kernels and readers (already fast: PTM 0.74 s, Voronoi
  1.4 s at 108k atoms).
- **Landed:** public PR #25 (bond impostors).

### D45. A CUDA ray tracer before a denoiser (2026-10-24)

- **Decision:** to make Publication pictures faster, the ray tracer gets a CUDA path
  (`device="cuda"`, single precision, the same rays as the CPU tracer) rather than an
  edge-aware denoiser over fewer samples or no further work.
- **Why:** the owner picked the CUDA ray tracer on the decision card. The owner then added that
  their own PC has no NVIDIA GPU ("앗 근데 나는 nvidia gpu가 없네", Intel Arc); D48 adds the
  OpenCL build of the same kernel.
- **Considered:** an edge-aware denoiser from the ray tracer's normal and depth buffers
  (recommended, since it runs on every machine and could be checked here); stopping after
  public PR #27 showed that adaptive sampling cannot gain at equal quality.
- **Landed:** public PR #33.

### D46. Viewport color bars fold to chips (2026-10-24)

- **Decision:** the viewport's color bar cards (D23) fold to one-line chips (a short horizontal
  ramp and the title, a down chevron) and unfold again with a click on a card or chip; an up
  chevron on each card shows that it folds. The state is the view setting
  `colorbar_collapsed`, written into the notebook's view cell and the session, so code and the
  AI set it like any other view property. Pictures ignore it and always draw the whole bars.
- **Why:** the owner asked for it ("뷰포트 컬러바 접을 수 있게."); the cards take room in the top
  right corner of the view.
- **Considered:** hiding the bars (already `legend=False`, which also drops them from pictures);
  folding each bar on its own (one switch for all keeps the view cell to one setting).
- **Landed:** public PR #31.
### D49. Closing with unsaved notebooks: Save, Don't Save, Cancel (2026-10-24)

- **Decision:** closing a tab or the window with unsaved notebooks asks with three buttons:
  Save (save, then close; Save All for several notebooks; Save as for one never saved), Don't
  Save and Cancel. A cancelled file dialog or a failed save keeps everything open. The buttons
  are Qt standard buttons, so each platform gets its own order.
- **Why:** the owner: "예스 노만 하지말고 저장 버튼도 보여줘" (not only Yes/No, show a Save
  button too), asking which convention is usual; the save-then-close dialog is what VS Code,
  Office and macOS apps use.
- **Considered:** a Save button that only saves and leaves the window open; the old Yes/No
  "Close anyway?" question.
- **Landed:** public PR #36.

### D48. One GPU ray tracer source for CUDA and OpenCL (2026-10-24)

- **Decision:** the CUDA ray tracer is merged, and the same kernel source also builds as OpenCL
  C (`device="opencl"`, pyopencl, the `opencl` extra), so Intel Arc, AMD and Apple GPUs ray
  trace too. `"auto"` takes CUDA, then an OpenCL GPU, then the CPU. Only the ray tracer uses
  OpenCL; the analysis stays on CuPy or the CPU.
- **Why:** the owner's PC has an Intel Arc GPU and no NVIDIA one ("앗 근데 나는 nvidia gpu가
  없네"); the owner chose "CUDA merge + OpenCL 추가" on the decision card.
- **Considered:** merging CUDA alone and leaving Arc on the CPU; an edge-aware denoiser instead,
  which runs on every machine.
- **Landed:** public PR #39.

### D50. Bond ends: flat where cut, round at a visible atom, the same in every renderer (2026-10-24)

- **Decision:** a half-bond's end is closed by what it means. Where the bond is cut (by the
  periodic cell or a boundary, or its other half is hidden) it ends in a flat disk; at an atom
  that does not hide it (atoms off, smaller than the bond, or see-through) it ends in a
  hemisphere of the bond radius; ends inside an atom or meeting the other half stay open. Every
  renderer draws this the same way: the VTK viewport and images (tube meshes and GPU stick
  impostors), the OpenGL 1.x viewport, the CPU and GPU ray tracers and vector files.
- **Why:** the owner picked "잘린 끝 평면 + 원자 끝 반구" on the decision card after a comparison
  of open, flat, slightly domed and hemispherical ends, and added that the result must not
  depend on the renderer ("렌더러와 상관없이 동일한 경험"). Before, the viewport left tube ends
  open (hollow pipes at every cell face), the stick impostors and vector files ended flat and the
  ray tracer round.
- **Considered:** flat disks everywhere (as OVITO; stick-only joints look angular), a low dome
  (h = 0.35 r) everywhere, hemispheres everywhere (a cut bond then looks continued).
- **Landed:** public PR #41.

### D51. Lines, light and the flat style the same in every renderer (2026-10-24)

- **Decision:** after D50 the renderers were compared scene by scene (atoms, bonds, cell,
  transparency, polyhedra, isosurface and slice, arrows, selection, labels, measurements, flat
  style) and five mismatches are fixed so that the look follows D50's rule: (1) OpenGL pictures
  draw the cell in the same ink as the ray tracer and vector files (light grey on dark
  backgrounds); (2) a line `width` means pixels in a 1600-pixel-high picture and scales with the
  picture height, at least one pixel, in every renderer (VTK, OpenGL 1.x, vector, and the ray
  tracer's tubes unless a radius is set), and the ray tracer spreads its sub-pixel samples evenly
  (R2 sequence) so one-pixel lines are solid; (3) the flat (ASE) style is unlit with the same dark
  outlines in the ray tracer and the OpenGL 1.x viewport; (4) with no `light` set every renderer
  uses the ray tracer's key light (VTK's light kit and the two other head lights are gone), and the
  impostor and OpenGL 1.x materials match the VTK mesh; (5) OpenGL 1.x polyhedra use the default
  grey and the VTK surface material.
- **Why:** the owner asked whether other visual elements needed checking after D50 ("다른 비쥬얼
  요소 점검할 것 있나?"), was shown seven mismatches with comparison images, and picked "1-5
  고치기 (권장)" on the decision card. The rule is D50's "렌더러와 상관없이 동일한 경험".
- **Considered:** fixing only the dark-background bug, 1-4, or all seven (also vector surface
  seams, the ray tracer's shadow of see-through surfaces and the overall material tone); 6-7 stay
  in docs/todo.md.
- **Landed:** public PR #42.

### D52. Phonon arrows follow the motion (2026-10-24)

- **Decision:** `PhononMode` arrows show each frame's displacement by default
  (`arrow_mode="displacement"`), so an arrow shrinks, vanishes at the rest position and flips as
  the atom swings back. `"velocity"` (this frame's velocity) and `"fixed"` (the frame-0 mode
  pattern, the old behaviour, for still figures) stay as options.
- **Why:** the owner found the fixed arrows wrong during the animation ("화살표가 고정이라
  이상한데, 움직이는 방향이 바뀌어도 화살표 방향 크기는 그대로야") and picked "A displacement"
  on the decision card after a side-by-side GIF of the three.
- **Considered:** velocity arrows (longest at the rest position) and the fixed pattern (VESTA's
  convention for still pictures) as the default.
- **Landed:** public PR #49.

### D53. Mac GPU ray tracing through Metal, after trimming the kernel's 64-bit integers (2026-10-24)

- **Decision:** the GPU kernel first moves its indices and item codes to 32-bit (public PR #47),
  and since Apple's OpenCL was still slower than the CPU, the same kernel source gets a Metal
  build (`device="metal"`, PyObjC, the `metal` extra) that `auto` uses on a Mac. Changed the
  same day (public PR #51): on the owner's Mac Metal ran from 2x faster to 20x slower than the
  CPU from run to run, so `auto` is the CPU on a Mac and Metal is chosen by name. Changed back to Metal later that day (D54).
- **Why:** the owner asked "mac에서 opencl말고 다른 방법은 없어?" after Apple's OpenCL took
  19.5 s for a picture the CPU draws in 0.5 s, and chose "64-bit 정리 먼저, 필요하면 Metal" on the
  decision card. After the 32-bit change it took 2.4 s, still slower than the CPU.
- **Considered:** going to Metal at once; Metal's hardware ray tracing API (fastest on M3 and
  later, but a separate renderer); a denoiser instead of a GPU; stopping with the CPU on a Mac.
- **Landed:** public PR #48.

### D54. On a Mac, `auto` ray traces on Metal (2026-10-24)

- **Decision:** `device="auto"` uses Metal on a Mac when the `metal` extra is installed, the CPU
  otherwise; this replaces the "CPU on a Mac" rule of D53 (public PR #51).
- **Why:** the owner picked "auto = Metal (Mac)" on the decision card after measuring on an M2
  MacBook Air, plugged in and with the launches queued (public PR #52): Metal 2.6 s against 9.0 s
  on the CPU for 108 000 fcc Cu atoms at 1600x1200 Publication, 2.5 s against 11.0 s for 500 000,
  and as fast as the CPU on small pictures.
- **Considered:** keeping the CPU as the Mac default and choosing Metal by name.
- **Landed:** public PR #54.

### D55. The library API changes behaviour where results were silently wrong (2026-10-24)

- **Decision:** a step a verb (`rdf`, `cna`, ...) added never replaces what earlier steps wrote
  (its own same-named table goes beside the earlier one); `pipe.compute(i)` raises IndexError out
  of range instead of wrapping; `pipe.render()` returns an `Image` with a one-line repr;
  `show()` returns a `Plot` or, for `show(pipe)` alone, a picture of the structure; and each idea
  gets one argument name across the modifiers, with OVITO's spellings kept as aliases (`bins`,
  `range`, `unwrapped`, `two_theta_step`; `only_selected` off by default everywhere, so the four
  transport modifiers that had it on now need `only_selected=True` after a selection).
- **Why:** the owner asked to check ewald as a plain Python library ("ewald를 lib로 쓸 때 기능
  문법 등을 점검하자") and chose "추천안 전부 적용" on the decision card. The audit found
  `rdf(pipe, cutoff=6)` changing a user's Coordination from 11.6 to 73.8 and `compute(999)` on 5
  frames returning frame 4.
- **Considered:** only the two bug-like changes (verbs, frame wrap); only the non-breaking
  fixes (public PR #50); returning the file path from `render()` (rejected while implementing:
  it would break every caller that uses the pixels, the `Image` array gives the short repr
  without that).
- **Landed:** public PR #55 (behaviour); public PR #58 (names).

### D56. Long cell outputs scroll in a fixed-height box, as in Jupyter (2026-10-24)

- **Decision:** printed text, values and tracebacks longer than `python.output_scroll_after`
  (50 lines; 0 = never by itself) scroll in a box `python.output_box_lines` (20 lines) tall. The
  rule left of the outputs (D47) works as Jupyter's output prompt: a click (Shift+O) scrolls an
  output or shows it whole, also a short one, and a double-click (O) hides the outputs.
- **Why:** the owner asked "주피터 노트북 처럼 stdout이 너무 길면 고정길이에 스크롤바로 만들 수 있게",
  picked the numbers after comparing Jupyter's defaults (classic Notebook: over 100 lines, a
  24em box; VS Code: 30 lines) with "50 넘으면 20줄 정도로 할까?", and added "그리고 수동으로
  접을 수 있게".
- **Considered:** one number for both (30, first draft); the 400-line limit before it (pages
  grew endless); a separate expand button under the output.
- **Landed:** public PR #56.

### D57. The search box in the middle, + Step next to Run all (2026-10-24)

- **Decision:** the toolbar's "Search commands and steps" box sits in the middle of the window
  (VS Code's command center) and the palette opens right below it; the notebook bar gets
  **+ Step** next to Run all, which opens the steps as a list to search and adds the picked one
  after the current cell. The + Step under the cells and Insert › Step stay.
- **Why:** the owner asked to check whether the search box and the step entry are well placed
  ("search command and steps 위치 적절한지 고민해봐") and picked these options on the decision
  cards. The review found the palette opening away from the box it was opened from, and + Step
  only at the bottom of the notebook although it adds after the current cell.
- **Considered:** for the box, leaving it in place, one row with the menu bar (differs on macOS,
  where the menu bar is at the top of the screen) and a button only (JupyterLab); for + Step,
  leaving it under the cells, an inserter between cells, and both.
- **Landed:** public PR #60.

### D58. VESTA-style bond rules with a PBC switch per rule (2026-10-25)

- **Decision:** bond rules A-B, A-* and *-* combine by specificity: the most specific rules for
  a pair decide it (A-B before A-* before *-*, whatever their order; dmax 0 turns a pair off).
  Each rule has a PBC choice: on (bonds through periodic boundaries, half bonds at the cell edge),
  off (that rule's bonds stay inside the cell) or + atoms (`"complete"`: every A atom also gets
  its B partners drawn beyond the cell edge, VESTA's "search additional atoms", per rule and
  with or without a boundary range). Rows without the choice keep their meaning.
- **Why:** the owner asked for "vesta type bond control, A-B / A-* / *-* 여기에 pbc 고려
  옵션도 넣고" and, asked what the PBC option should mean, picked "규칙별 PBC on/off" on the
  decision card, then asked whether a bond through the boundary adds the atom on the other side
  ("pbc가 본드가 생기면 건너편 아톰도 추가해서 그리나?") and to add that per rule ("넣어줘봐").
  Seeing the first take, where an O on the cell face kept a half bond toward the next cell's Ti
  but its added image did not, the owner asked to make the modes consistent ("이상한데 ... 모드
  규칙 재정비"): a + atoms rule draws its bonds whole or not at all, and the atoms it adds get
  the other rules' half bonds like any atom.
- **Considered:** VESTA's full per-rule boundary mode instead of the switch; only the global
  Boundary setting (half, complete, none) for adding atoms. VESTA's recursive molecule search
  per rule is left in docs/todo.md.
- **Landed:** public PR #61.

### D59. View tabs through `view(pipe, tab=...)` (2026-10-25)

- **Decision:** repeated 3D views open as more Structure tabs through a keyword, `view(pipe,
  tab="Top", ...)`: each named tab is the main view with its own settings on top, the same name
  updates the same tab, and without `tab` the main view changes as before. Window › New
  structure tab and the tab menu write such a cell, like `show(..., panel=)` for plots.
- **Why:** the owner asked whether several `view()` calls could open new viewport tabs, chosen by
  "데코레이터나 옵션" (replace the viewport or a new tab), and picked "tab= keyword + 메뉴" on the
  decision card.
- **Considered:** a `# %% [new tab]` cell tag (the tab named after the cell); both the keyword and
  the tag; every view cell its own tab automatically.
- **Landed:** public PR #62.

### D61. Simulation codes as a registry (2026-10-25)

- **Decision:** everything EWALD knows about one simulation program lives in one
  `SimulationCode` entry of `ewald.codes` (files, folder markers, formats, `codes.<name>.*`
  settings, hooks for run info, checks, workflow folders, thermo files and the open prompt).
  VASP and LAMMPS are built-in entries, other codes come as plugins (`@simulation_code`), and
  Preferences has one Codes page drawn from the registry instead of LAMMPS rows under General.
- **Why:** the owner: "Vasp lammps가 중요하긴 한데 지금 고정된 형태로 박혀있어서 좀 거슬리네
  extensible workbench", and picked "전부 registry로" on the decision card so that every
  VASP/LAMMPS special case dispatches through the registry.
  The LAMMPS default type map setting was dropped on review ("Lammps default type map은 거의
  무의미 할 듯"): the prompt starts empty and only whether to ask stays a setting.
- **Considered:** moving only the settings and formats to the registry and leaving run info,
  workflow detection and thermo files hard-coded for VASP and LAMMPS.
- **Landed:** public PR #64.

### D62. The 3D view's controls float over it as chips that fold (2026-10-25)

- **Decision:** the view bar above the 3D view and the tool rail beside it are replaced by chips
  floating over the view (directions and rotations top left; Ortho, Style and Fit top right;
  tools on the left), slightly see-through. As the view gets small they fold into menus in a fixed
  order (a\*/b\*/c\* and rotations, then the directions and Style, then rotations and Ortho
  into *⋯*; the last tools into a *⋯* on the tool chip); overlays in the view start below them.
  Over `ssh -X` the OpenGL 1.x viewport keeps the same chips around its native GL window.
- **Why:** the owner reported that a small viewport (split panes, the new Structure tabs) made the
  a/b/c buttons overlap ("뷰 포트 창이 작아지면 상단 abc 등이 겹치고 이상해져 뷰포트 페널 전체
  리디자인") and picked "B. Floating HUD" on the decision card.
- **Considered:** A, the bar and rail kept with the same folding (recommended, since it needs no
  widgets over the GL view); C, one strip with the tools merged into the top bar.
- **Landed:** public PR #63.

### D63. A frame's timestep and time sit in the timeline, not in the 3D view (2026-10-25)

- **Decision:** the "Frame N timestep T" text in the 3D view's top left corner is gone; the
  timeline shows the frame's "Timestep" and "Time" beside the frame number, and nothing for a
  single frame. The `viewport.show_overlay` preference now switches that label.
- **Why:** on the floating chips (D62) the owner said the caption "Frame timestep 글자도 안
  이쁘네. 위치를 바꾸거나 다른 곳에 폼을 갖춰 넣거나 대안을 생각해봐" and picked "B. timeline
  안으로" on the decision card.
- **Considered:** A, a chip at the bottom right of the view; C, a pill at the top center; D, the
  panel header beside "Structure".
- **Landed:** public PR #63.

### D64. Cache slow step results, drawn bonds and the AI conversation; not yet across Run all or on disk (2026-10-25)

- **Decision:** steps slower than `Pipeline.checkpoint_seconds` keep their own output (editing
  a later step starts there), the views reuse bond searches keyed by content, and the Anthropic
  chat caches the conversation prefix. Results that survive Run all (content keys across
  pipelines) and a reader index on disk stay open in docs/todo.md.
- **Why:** the owner asked "캐싱 전략 쓸만한 곳?", read a short risk analysis of the five
  candidates and picked "1+2+5 (작고 안전한 것)" on the decision card.
- **Considered:** the same plus the on-disk reader index; all five, including content-keyed
  results across Run all; the step checkpoints only.
- **Landed:** public PR #67. The two open items followed in D108.

### D65. Profile plots and the 3D view follow each other, as a general link (2026-10-24)

- **Decision:** a plot whose x is a position along the cell (any table with
  `attributes["axis"]`, not only the potential lineup) is tied to the 3D view in three ways. *Align
  3D view* turns the view side-on with the plot's range across its width, and zooming or panning
  either one moves the other. A dragged range selects that slab of atoms and shows it as a box in
  the 3D view (the owner: "아래는 선택 영역. 위는 한 플레인. 이상"). Hovering shows a plane at
  that position, and picked atoms show as ticks on the plot.
- **Why:** after seeing the lineup in the Plots panel the owner asked whether the 3D view could be
  synchronized with the plot below it "마우스 동작이나 버튼으로". They added: "동기화하는 것은 좀
  일반적인 툴로 만들면 다른 문제에도 써먹을 수 있을 듯". From the rough concepts (align, slab
  brush, position marker) they picked all three on the decision card.
- **Considered:** the alignment alone, and the alignment with the slab selection.
- **Landed:** public PR #53.

### D66. Trajectory lines can be drawn as thin tubes, 0.08 Angstrom by default (2026-10-25)

- **Decision:** `trajectory_style="tube"` (View tab › Elements › Draw as) draws trajectory lines as
  thin shaded cylinders with round joints, the same in every renderer; `trajectory_radius` sets
  their radius, 0.08 Angstrom by default. Plain lines stay the default style.
- **Why:** the owner asked for "트라젝토리를 단순한 선이 아니라 가는 원기둥으로 쓰는 옵션", and
  picked the thinnest of the rendered radii on the decision card.
- **Considered:** a default radius of 0.12 Angstrom, or 0.15 Angstrom (the bond radius).
- **Landed:** public PR #68.

### D67. Warn before a large vector figure, never block a script (2026-10-25)

- **Decision:** vector output (SVG/PDF/EPS) estimates its file size and time from the number of
  shapes it draws (atoms, half-bonds and lines, mesh faces and edges; costs measured with
  `benchmarks/vector_size.py`) and above about 10 s or 10 MB warns before drawing. Python gets a
  `LargeVectorWarning` and the figure is drawn anyway (`large_vector="ignore"` silences it,
  `"raise"` stops); the GUI asks in a dialog: render a PNG instead, the vector file anyway, or
  cancel.
- **Why:** the owner: "vector graphic rendering은 원자가 많으면 너무 불리해. 그런 경우 사용자가
  시도할 때 경고 주면 어때?", after a protein figure came out as a 9.7 MB SVG in 14 s.
- **Considered** (not put to the owner): refusing vector output above a limit, or switching to raster
  silently.
- **Landed:** public PR #70.

### D68. Ask AI edits the cell that does the job; a copy needs again=true (2026-10-25)

- **Decision:** the AI chat sends the notebook with cell numbers, states and outputs, and the
  model is told to edit and rerun the cell that already does something rather than add a copy
  with other options. `add_modifier` and `insert_cell` refuse a cell that repeats an existing one
  (a step of the same modifier with the same `output`, a plot of the same table, the same view
  tab, the same code) and name the cell to edit, unless the model passes `again=true` because the
  user wants both. An answer's code block that does what exactly one cell does replaces that
  cell's code.
- **Why:** the owner: "AI가 새로운 셀을 자꾸 만드네. 그러다보니 중복된 셀도 많아지고. 전체 노트북
  맥락을 파악해서 해야하는데. 뭔가 옵션만 고치고 싶은데 그냥 다시 새 셀에 옵션 고쳐서 새로
  실행하게 하네". Real-model runs showed a second step of one modifier silently overwriting the
  first one's results, so the owner picked refusing over warning on the decision card.
- **Considered:** a warning in the tool result only, leaving the cell; changing only the prompt
  and the notebook context.
- **Landed:** public PR #71.

### D69. Code of conduct reports go to the maintainer's e-mail (2026-10-26)

- **Decision:** `CODE_OF_CONDUCT.md` adopts the Contributor Covenant 2.1 by reference, and
  reports go to frssp.kim@gmail.com.
- **Why:** after the repository went public the owner asked "공개했으니 contribution 문서 필요?"
  (now that it is public, do we need contribution docs?) and picked this address on the decision
  card, where it was recommended because it is already public as the commit author address.
- **Considered:** another, project-only address; no code of conduct for now.
- **Landed:** public PR #72.

### D70. Whole studies by the AI come next, measured by a harder eval first (2026-10-26)

- **Decision:** of five ambitious goals proposed on 2026-10-26 (a real-time million-atom
  viewport, TB-scale trajectory analysis, notebook kernels on a cluster, the AI doing a whole
  analysis alone, publication renders in seconds) the owner chose the AI doing a whole analysis
  first: one sentence ("find the diffusion path and activation energy of this AIMD") leads the AI
  through comparing runs, an Arrhenius fit, figures and a paper-ready paragraph, all as notebook
  cells. The work starts with eval tasks of that size (the `study` category: traps, wrong
  premises, a follow-up question, a written paragraph), measured with real models before and
  after the agent changes.
- **Why:** the owner: "4 부터 넣고" (start with 4). Building the measurement first was the
  recommended option on the decision card, because the 53-task suite was saturated.
- **Considered:** the other four goals (the million-atom viewport was the other one recommended);
  building agent features (a plan step, report cells) before the eval; grading the paragraph's
  writing with a second model.
- **Landed:** public PR #73.

### D71. The 3D view stays a QOpenGLWidget with floating chips (2026-10-26)

- **Decision:** the 3D view stays a QOpenGLWidget, so the view chips keep floating over it
  (D60, D62), even though on the owner's Windows laptop it makes the first maximize of a session
  stall about 4 s on the Intel Arc GPU. Moving the view into a native window (as the legacy-gl
  view does) maximizes in 90 ms there, but the chips would have to sit in strips around the
  view. After the stall turned out to be the Intel driver (0.24 s on the same laptop's GeForce
  RTX), the owner chose to measure on the RTX before adding a startup warm-up.
- **Why:** the owner, after seeing both layouts: "이전 모양이 좋은데?" (the previous look is
  better).
- **Considered:** a native-window VTK view with chip strips; a transparent maximize at startup
  (moves 2-2.5 s into startup on Intel); another default OpenGL format (no change).
- **Landed:** public PR #78.

### D72. The running cell is a tinted card, waiting cells have a dashed border (2026-10-26)

- **Decision:** while notebook cells run, the cell running now is tinted in the accent color
  (`accent_soft`) with a 2 px accent border, its run button becomes a stop button with a
  turning ring and its counter counts the seconds; cells waiting their turn get a dashed border
  and `*`. A chip beside Interrupt names the running cell and jumps to it, the notebook's tab
  shows a play icon, and `python.follow_running` (default `follow`) scrolls to a cell that
  starts off screen. This came from the owner's report "노트북 어느셀이 돌아가는 중인지 ui확인이
  안 됨" (the UI does not show which cell is running).
- **Considered:** an accent bar on the running cell's left with a muted bar on waiting cells
  (recommended), and an indeterminate progress line along the top of the running cell. After
  seeing all three in Paper and Graphite, the owner picked the tinted card ("B").
- **Landed:** public PR #84.

### D73. 1M atoms in real time: measure first, then frame switches and lighter bonds (2026-10-26)

- **Decision:** the work toward a 3D view that turns 1M atoms at 30 fps and switches frames in
  about 0.1 s goes in phases ([plan](viewport-performance.md)): a benchmark that runs on the
  owner's GPU (phase 0), frame switches that keep the actors with the bond search and reading
  ahead off the GUI thread (phase 1), and lighter bonds within VTK's stick mapper (phase 2). An
  own GPU bond renderer (phase 3) and culling and level of detail (phase 4) wait until the
  benchmark has run on the owner's Intel Arc. The owner asked for a plan first ("계획부터
  세워봐") and then picked this scope on the decision card.
- **Considered:** the benchmark alone first; phases 0-1 only; all five phases at once.
- **Landed:** public PR #90.

### D74. Polyhedra get their own View tab card (2026-10-26)

- **Decision:** the View tab has a Polyhedra card after Bonds. Without a Coordination polyhedra
  step it offers the center types and *Add polyhedra* (a notebook step); with one it shows the
  centers, *Edit step* (the step's form) and the look (shown, color, transparency, edges) as the
  view's `surfaces["coordination-polyhedra"]`. The owner found polyhedron settings missing from the
  View panel ("polyhedron 설정이 view 패널에 없음"), saw the rendered card in both states and
  approved it ("머지").
- **Considered:** polyhedra inside the Bonds card; keeping them as one row of the Surfaces card.
- **Landed:** public PR #91.

### D75. Agent workflows arrive as AiiDA archives; recipes stay in the agent's plugin (2026-10-27)

- **Decision:** a results server of an AiiDA-based agent sends a finished workflow as an AiiDA
  archive (the database alone when only the steps' inputs are needed), and ewald-aiida opens it
  read-only (no database server; extracted to a folder, which is the form that behaves on
  Windows) and describes each step by what it was run with: inputs, retrieved files and a
  `shape` (kind and flags from the INCAR, k-points and structure). Analyses find their steps by
  that, so a new workflow template needs no plugin release. Recipes that read one agent's own
  files or task layout stay in that agent's plugin; ewald-aiida keeps only the generic part, and
  the core gains nothing. The owner chose AiiDA as the format so that any agent can use it ("굳이
  [이 agent]가 아니라 aiida를 사용하는 다른 agent도 그렇게 할 수 있지"), and put the recipes in the
  agent's plugin ("[agent]와 관련있는 것은 [agent plugin]에 넣어야한다").
- **Considered:** extending the agent's JSON description with per-step input summaries; recipes
  declared by the server per template; recipes in ewald-aiida.
- **Landed:** public PR #96; frssp/ewald-plugins PR #28 (ewald-aiida 0.2.0).

### D76. The standalone app installs pip plugins with a bundled pip (2026-10-27)

- **Decision:** the Windows and macOS apps bundle pip and setuptools; `ewald.exe` answers
  python's command lines (`-m`, `-c`, a script), and the Plugins side bar runs
  `ewald.exe -m pip install --prefix <app data>/ewald/python` with every bundled package pinned
  at its version and no build isolation. GitHub `git+https` sources are fetched as GitHub's
  archive of the pinned commit when git is not installed. The owner reported that installing
  plugins from the exe did not work and picked this over the alternatives.
- **Considered:** only `.py` file plugins in the app, with a pointer to the Python install for
  pip plugins; bundling the light first-party plugins into the app.
- **Landed:** public PR #98.

### D77. The first public release is 0.2.0, Windows and Linux first (2026-10-28)

- **Decision:** the first tag is v0.2.0, not v0.1.0: the 0.1.0 section prepared in the private
  repository stays in the CHANGELOG as never released, and 0.2.0 carries everything since. The
  release ships the sdist, Linux and Windows wheels and the Windows apps (CPU and GPU); macOS
  waits until its build has been run once. The owner had checked the Windows exe beforehand.
- **Considered:** releasing as 0.1.0 with the unreleased changes folded in; including the macOS
  wheels and disk images in the same release; 1.0 (rejected, the API still changes).
- **Landed:** public PR #99.

### D78. OPTIMADE and the .npz reader move into the core (2026-10-28)

- **Decision:** two first-party plugins become built-in plugin groups that can be switched off:
  NumPy `.npz` trajectories ("npz", reader and writer) and OPTIMADE ("optimade": the `optimade:`
  reader, `search()`, the side bar, the read-only `optimade_search` AI tool, Preferences ›
  OPTIMADE, `ewald optimade`). `ewald-optimade` 0.2 only re-exports `ewald.optimade`, and an
  older copy left installed is not loaded. Plugins with heavy or outside dependencies stay
  plugins: ewald-mp (mp-api, pymatgen), ewald-phonopy, ewald-aiida, ewald-plumed.
- **Why:** the owner asked "플러그 인 중 그냥 코어로 넣을 만한 작은 것? 예를 들면 파일 포멧
  지원 정도?" and picked "npz + OPTIMADE" on the decision card; neither adds a dependency to
  the core.
- **Considered:** the npz reader alone; npz + OPTIMADE + the LocalComposition modifier example;
  leaving every plugin where it is.
- **Landed:** public PR #100; frssp/ewald-plugins PR #29 (ewald-optimade 0.2.0, catalog entries removed).

### D79. pymatgen is a core dependency; Windows gets an online installer next to the offline app (2026-10-28)

- **Decision:** `pymatgen` joins the required dependencies (pip installs and the standalone apps,
  which bundle it), so notebooks, plugins and `to_pymatgen()`/`from_pymatgen()` can count on it.
  Windows releases add `ewald-X.Y.Z-win64-online-setup.exe`: a private Python 3.12 into which
  setup pip-installs ewald and its dependencies from the network, so plugins install like in any
  Python. The offline CPU and GPU installers stay in every release.
- **Why:** installing the Materials Project plugin in the standalone app pulled in about 50
  packages. The owner asked "Exe 설치파일 에서 네트워크로 pip 설치하게 하면 안되나?" and, on
  structure manipulation and analysis without pymatgen, "그럼 원소 조작 분석은 어떻게해?", then
  picked "필수 dep + 네트워크 setup" on the decision card, and "둘 다 배포" (keep the offline
  installer as well) on the next one.
- **Considered:** keeping pymatgen optional with the offline app only (recommended at the time:
  core used pymatgen only in two converters); bundling pymatgen in the standalone app only; the
  online installer alone, dropping the PyInstaller build.
- **Landed:** public PR #101 (with ewald-mp 0.2, frssp/ewald-plugins PR #30, which no longer needs
  mp-api or pymatgen).
- **Replaced in part:** the offline GPU installer was dropped by D80 (2026-10-28).

### D80. GPU compute is an installable feature, not a separate Windows build (2026-10-28)

- **Decision:** the Windows standalone app is one build (`ewald-X.Y.Z-win64-setup.exe` and
  `-portable.zip`) without CuPy. GPU compute installs from the app: Preferences › Compute ›
  Optional components › Install, or `ewald gpu --install`, pip-installs `cupy-cuda12x[ctk]`
  (CuPy with the CUDA 12 libraries as wheels) into the Python EWALD runs in, for the standalone
  app its add-on folder. The online installer keeps its GPU checkbox.
- **Why:** with pymatgen bundled (D79) the GPU setup.exe and zip grew to about 1.8 GB each. The
  owner wrote "용략이 작도록 할려면 오프라인 버젼은 좀 손봐야겠네" and asked "Gpu버젼 따로 하지
  말고 그냥 피쳐 처럼 사용자가 설치하게 해야하나?", then picked "GPU는 설치형 기능으로" on the
  decision card.
- **Considered:** keeping the GPU build and dropping CUDA libraries we call rarely (cuSPARSE);
  keeping both builds as they were.
- **Landed:** public PR #102.

### D81. Display settings belong to their notebook; a new one starts from the defaults (2026-10-29)

- **Decision:** a notebook whose view nothing set yet starts from the Preferences defaults
  (Default style, bond radius, bond length factor, radius preset), not from the display style of
  the tab shown before. Radius scale, theme, colors and the other view settings stay with the
  notebook they were set in.
- **Why:** the owner reported "노트북을 새로 여는데 이전 세팅이 적용되서 보임. 기본 세팅이 아니라.
  예를 들면 atom>radius scale".
- **Considered:** the earlier behavior, one window style carried into every untouched notebook
  (only settings for elements the new structure lacks were dropped).
- **Landed:** public PR #103.

### D82. Fix what the Ask AI probe found, and give show() comparison plots (2026-10-29)

- **Decision:** after a probe of Ask AI with researcher-style requests, fix the small tool and API
  gaps it found (tool argument errors, set_view's settings already set, OVITO's `?:` and backtick
  names in expressions, `paint(label=)`, two python_api recipes, answer in the user's language, no
  computed values pasted into cells) and design a comparison plot API for `show()` (several frames,
  several columns, stacked panels).
- **Considered:** the small fixes with new eval tasks only; a report and no code changes.
- **Landed:** public PR #104 (the small fixes); public PR #108 (the plot API, D86).

### D83. Step cells are edited in Python only; the step form is gone (2026-10-29)

- **Decision:** a step cell's header keeps the on/off checkbox, the time, the results and
  *Python*, and loses *Form* (the parameter form generated from the constructor with its Apply
  button). Arguments are changed in the cell's code and the cell is run again. A new step
  (**+ Step**, Insert › Step) and *Edit step* in the View tab's Bonds and Polyhedra cards open the
  cell's code. `ParameterForm` stays for visual element plugins and overlays.
- **Why:** asked whether the form was needed beside the Python view, the owner saw a mockup of
  folding the form under the parameter line and answered "아니 python만으로 가자. 필요없이 복잡해."
- **Considered:** keeping both buttons; merging them (the parameter line unfolds the form, with or
  without a shaded background).
- **Landed:** public PR #107.

### D84. Ask AI analyses: steps first, and no silent analysis windows (2026-10-29)

- **Decision:** after a second probe with whole research analyses (16 tasks on the paper
  datasets), the owner approved the proposed design and its order ("진행시켜"): first fix the
  analyses whose numbers depend on a hidden choice (MSD fitted over a fraction of each run's lags,
  so runs of different length fit different times; FindRings counting chains that close only
  through the periodic boundary), then steer Ask AI to steps (a step-first rule in the system
  prompt and a read-only tool that finds existing steps), then analysis metadata as variables at
  the top of the notebook and sources without a structure (HILLS, logs, tables of runs). Where
  metadata is missing the AI proceeds with a stated assumption instead of asking first, and the
  full API reference stays one read (D31).
- **Considered:** asking the user before assuming missing metadata; splitting python_api into
  sections; prompt changes only.
- **Landed:** public PR #110 (`MeanSquaredDisplacement`/`IonicConductivity` `fit_time`, the fitted
  window as attributes, FindRings without winding rings unless `periodic_rings=True`); public PR #111
  (the step-first paragraph in the system prompt and the `search_api` tool); public PR #112 (whole
  docstrings in `search_api`, plugin functions in the reference); public PR #113 (`sensitivity()`);
  public PR #114 (the matching steps carried in each question); public PR #116
  (OVITO's `data.particles.count`/`.positions`); public PR #118 (OVITO's cell matrix,
  `Table.attribute`, the check_run tool's field names); public PR #119 (the `research` eval
  category, graded per subtask with the code lines the model wrote); public PR #120
  (`SiteHopping(sites="density")` and `min_stay`); public PR #121 (`load_table` for files without a
  structure; metadata typed into several cells turned out rare, so nothing changed for it). All landed.

### D85. Ask AI is a coding agent when it may run cells (2026-10-29)

- **Decision:** with permission to run cells, Ask AI works as a coding agent: it computes and
  changes results by writing and running cells, looks up the API with `search_api`, and is
  offered only the cell tools, `search_api`, `python_api`, `render_image`, `get_view`,
  `describe_trajectory`, `describe_selection`, `check_run` and plugin tools. Without that
  permission it keeps every tool, since it cannot run code of its own.
- **Why:** the owner: "근데 이거는 코딩 에이전트라고 봐야하지 않아? 툴이라니 좀 어색하네". Asked
  whether to change D31, the owner chose to compare the two ways in an A/B run first, then picked
  the switch from the numbers (Sonnet 5.5: 15/15 against 13/15 research analyses, about the same
  cost; full eval suite 65/69 against 66/69 at 16% less cost).
- **Considered:** fewer tools but the whole reference read first (D31 kept); keeping every tool
  and only adding the matching steps to each question.
- **Landed:** public PR #115.

### D86. Comparison plots overlay by default, with offset and stack layouts (2026-10-29)

- **Decision:** `show(pipe, table=..., frame=[...])` and `y=[...]` draw the frames or columns over
  each other on one axis, frames in viridis order; `layout="offset"` shifts each curve up
  (waterfall) and `layout="stack"` gives each its own panel with a shared x axis.
- **Why:** shown the concepts (concepts.png: color, highlight, offset, stack for frames; overlay or
  split for columns), the owner picked overlay with both the stack and the offset options.
- **Considered:** overlay and stack only; a highlighted reference frame when two frames are
  compared, overlay for more.
- **Landed:** public PR #108.

### D87. Cells drag by their left column, as in JupyterLab (2026-11-02)

- **Decision:** a cell's left column (run button, count and the space under them) is a drag
  handle: press and move drags the cell (or the selection), a click selects it, and the column
  shows a faint tint and an open-hand cursor on hover. The dotted grip at the top right stays.
  (The hover tint and cursor were removed by D90, the grip by D89.)
- **Why:** on Windows the owner found that cells did drag by the grip but asked whether a small
  grip at the top right was good UI and how Jupyter does it ("주피터 랩 방식 아니면 점 여섯개가
  왼쪽으로 오던지?"); shown both at 200 %, the owner picked the JupyterLab way.
- **Considered:** moving the six-dot grip to the left of the run button (12 px more left margin
  on every cell).
- **Landed:** public PR #123.

### D88. Installed plugins are listed most recently installed first (2026-11-02)

- **Decision:** the Plugins side bar lists installed plugins with the most recently installed or
  updated one first; a menu on the INSTALLED title switches to name order and the choice is kept
  (`python.installed_plugin_order`).
- **Why:** the owner asked "플러그인 설치된 것 리스트는 최신 설치 순으로 정렬가능?" and, shown name
  order as the default, chose "기본을 최근 순으로".
- **Considered:** name order as the default (the list before this change).
- **Landed:** public PR #124.

### D89. Cells drag from any free spot, no grip, and tight card margins (2026-11-02)

- **Decision:** a press anywhere on a cell that is not code, a button or an output (the left
  column, the card's margins, a step's title) selects the cell, and press-and-move drags it or
  its selection; the dotted grip at the top right is gone. The card's margins around the code
  are tight (3 px top and bottom, 4 px right at 100 %), and step cells drop the empty rows under
  their code.
- **Why:** after trying D87 on Windows the owner asked: "점 6개 남아있음", "코드 영역이 아닌
  부분, 기능성 영역이 아닌 어디를 잡아도 드래그 되게 만들면?" and to check the margin between
  the cell border and the code. Shown four margin sets at 200 %, the owner picked the tight one.
- **Considered:** keeping 5/8/6 px, an even 8 px (recommended), a roomy 10/12/10 px.
- **Landed:** public PR #125.

### D90. No hover mark on the cell's left column (2026-11-02)

- **Decision:** the left column of a cell no longer shows a tint and an open-hand cursor on
  hover; it drags like every other free spot of the card. This replaces that part of D87.
- **Why:** "어디를 잡아도 드래그 되는데 셀 오른쪽 앞부분만 쉐이드가 생기니 이상하네, 그 부분도
  그냥 반응 안 오게 할까?"
- **Landed:** public PR #126.

### D91. A dragged notebook tab stays inside the tab row (2026-11-03)

- **Decision:** while a notebook tab is dragged to reorder it, it stops at the two ends of the
  visible tab row (and before the scroll arrows when they show) instead of following the mouse
  into the hidden area past the panel. Reordering works as before.
- **Why:** "노트북 탭을 드래그하니 그 패널을 넘어서 안 보이는 영역까지 가네. 그냥 바운더리를 못
  넘어가게 할까?"
- **Alternatives:** Qt's default, where the dragged tab follows the mouse without a bound.
- **Landed:** public PR #127.

### D92. OpenCode answers Ask AI as an ACP agent, set by its command alone (2026-11-03)

- **Decision:** Preferences › AI gets an *OpenCode (ACP)* provider. EWALD starts `opencode acp`
  and speaks the Agent Client Protocol to it, the way the Obsidian Agent Client plugin does; the
  only setting is the `opencode` command, and OpenCode keeps its own models and sign-in. OpenCode
  gets no ewald tools in this first step: its answers' ```python blocks become cells, and its own
  edit/bash tools are refused. Driving EWALD from OpenCode through `ewald mcp` stays as it is.
- **Why:** "Gui에서 지금 api provider처럼 동작하기만 하면 된다. Mcp로 뭔가 큰걸 하고 싶지 않다",
  and "오픈코드 사내 서비스라서. 옵시디안 처럼 오픈코드 설정을 opencode커맨드 패스만 넣으면 되게
  하면 편하겠는데".
- **Alternatives:** OpenCode Zen's OpenAI-compatible endpoint through the existing provider (needs a
  Zen key, not the company setup); reading OpenCode's provider settings and calling the model
  directly; growing `ewald mcp` so OpenCode drives the open GUI.
- **Landed:** public PR #132.

### D93. Saved AI connections come first on the AI page and bring their own key (2026-11-03)

- **Decision:** *Saved connections* is the first section of Preferences › AI, above Provider.
  Each saved connection keeps a copy of its provider's API key in the keychain, and picking the
  connection brings that key back with the address and headers.
- **Why:** "ai setting저장해놓은 것 불러왔을 때 api key나 head 등이 하나도 안 불러와진다. 그리고
  provider 저장해 놓은게 설정에서 맨 위에 있는게 좋을 듯."
- **Alternatives:** one key per provider for every connection (as before), which two gateways
  behind the OpenAI-compatible provider cannot share.
- **Landed:** public PR #132.

### D94. The AI chat side bar has the notebook tabs as its own tab row (2026-11-03)

- **Decision:** the AI chat side bar's title bar is a tab row that mirrors the notebook tabs (same
  notebooks, order and names); clicking a tab in either row switches both. A gray dot marks a
  notebook with a chat, an orange one an answer on its way, which also puts the AI icon on that
  notebook's own tab.
- **Why:** each notebook already had its own chat, but the side bar showed no tab or name: "chat은
  탭이 안나오잖아", "노트북과 챗 탭들을 싱크해야해".
- **Alternatives (rendered in Graphite and Paper):** the notebook's name in the chat header only;
  a notebook dropdown in the chat header; the chat as a pane inside each notebook tab, beside the
  cells. The owner picked the mirrored tab row.
- **Landed:** public PR #133.

### D95. New chat keeps the old chat in a per-notebook History (2026-11-03)

- **Decision:** a notebook shows one chat at a time; *New chat* puts the current one into the
  notebook's earlier chats (`Notebook.chats`, saved with the chat in `.ewd`) instead of deleting
  it, and *History* lists them to open one again (the current one takes its place) or to delete
  the current chat. History and New chat are icon buttons at the right end of the chat tab row,
  like the notebook row's **+**, and the pick line moves from the old header row to a chip above
  the input.
- **Why:** asked "new chat 이 어떻게 동작할지 생각해봐. 한 노트북에 두가지 챗을 허용할지?", the
  owner picked keeping one visible chat per notebook with a History, which keeps the chat tabs one
  to one with the notebook tabs and never loses a conversation.
- **Alternatives:** New chat clearing the chat as before; several chats open at once in one
  notebook (more chat tabs than notebook tabs, two AIs editing the same cells). For the buttons
  (rendered): text buttons in the header row; icons in the tab row with the pick line kept in
  its own row. The owner picked icons in the tab row with the pick line as a chip.
- **Landed:** public PR #133.

### D96. Performance after the battery freeze: scene build on the worker, then frame indexes on disk (2026-11-03)

- **Decision:** after the freeze on battery (public PR #135), the owner asked to consider overall
  performance as well ("전체적인 성능 개선도 고려해줘") and picked doing both offered items, the
  worker first: build a new frame's 3D scene on the compute worker so the GUI thread only adds
  actors and renders, then keep the frame indexes of big trajectory files on disk so reopening
  them skips the scan.
- **Alternatives:** only one of the two; a battery saver mode for the 3D view (lower resolution
  or frame rate on battery), which changes what the view looks like.
- **Landed:** public PR #136 (scene build on the worker), public PR #137 (frame indexes on disk).

### D97. Web pages open calculations in EWALD with ewald:// links (2026-11-04)

- **Decision:** asked whether a button on a results web page could open EWALD, the owner picked
  a custom URL scheme (`ewald://open?location=...`, opened like Open location after a
  confirmation) together with a button that copies the location, over the copy button alone.
  The owner also asked what happens without EWALD installed ("만약 사용자가 ewald가 없다면?");
  the page answers with an install hint, since it cannot detect an unhandled link.
- **Alternatives:** only a copy button for Open location (Ctrl+L), with no change to EWALD.
- **Landed:** public PR #138.

### D98. Movie export's ffmpeg and the MCP server become extras; pymatgen stays in core (2026-11-05)

- **Decision:** `imageio-ffmpeg` and `mcp` leave the required dependencies for the `movie` and
  `mcp` extras, which `[all]`, the standalone apps and the Windows online installer include.
  pymatgen stays a core dependency (D79).
- **Why:** the owner asked to check whether EWALD has too many dependencies ("의존성이 지나치게
  많지 않은지 확인"). The audit measured a 121-package, 1.5 GB core install on Linux, with
  imageio-ffmpeg a 170 MB binary used only for MP4/AVI/MOV and mcp bringing 12 packages for
  `ewald mcp` alone. The owner picked "ffmpeg와 mcp만 extra로" on the decision card.
- **Alternatives:** also moving pymatgen (160 MB, 18 packages) to an extra, which reverts D79;
  keeping the core install as it was.
- **Landed:** public PR #143 (after #141, which made the `gui` extra install PySide6-Essentials).

### D99. A workflow step carries what it was run with as fields; finished workflows come from one builder (2026-11-06)

- **Decision:** `WorkflowStep` gains `uuid`, `inputs`, `shape`, `files` and `extras` as real
  fields (in `as_dict()` except `inputs`). A plugin that reads a results server through another
  plugin's archive reader takes that reader's step tree for finished workflows instead of
  building a second one and copying facts onto it by UUID. A workflow that is still running
  lists only its calculations, each opened on its own, until it finishes.
- **Why:** the owner picked option B ("archive-first") of the workflow line review ("B안으로
  가면 될 것 같은데"), and for running workflows proposed "실행 중인 건 그냥 개별 계산만 다운
  가능하도록". The facts used to be attributes set on dataclass instances that `as_dict()`, the
  AI's `describe_workflow` and type checks never saw, and two tree builders could disagree
  silently.
- **Alternatives:** option A, typed fields with both builders kept; option C, a richer JSON
  description on the server (rejected 2026-10-27); a running workflow keeping its full tree from
  the JSON description.
- **Landed:** public PR #145.

### D100. Three measured hot spots, all taken, in the order plots, all-frames analyses, notebook cells (2026-11-10)

- **Decision:** of three performance candidates measured on `main` (playback redrawing every
  plot of the notebook on each frame; the all-frames analysis path: XDATCAR and OUTCAR parsing,
  the pipeline's per-frame bookkeeping, MeanSquaredDisplacement's three FFT passes; the
  notebook rebuilding every cell widget on each edit) all three are done, one pull request
  each, in that order.
- **Why:** the owner chose "셋 다, 2 → 3 → 1 순서" from the options (all three, or any one alone).
  The order puts the smallest change first and the notebook cells last, since they share files
  with the notebook state fixes of public PR #147.
- **Alternatives:** only the playback plots; only the all-frames analyses; only the notebook
  cells.
- **Landed:** public PR #148 (playback plots), public PR #149 (all-frames analyses), public
  PR #150 (notebook cells).

### D101. Of what D100 left, the batch reader and plot blitting; the notebook's widgets on open wait (2026-11-10)

- **Decision:** of the three items D100 left open, do two, one pull request each: a reader call
  that returns many frames' positions at once for the all-frames analyses, then redrawing only
  the frame marker of the plot on screen (blitting) during playback. Building only the cell
  widgets on screen when a notebook opens or runs all stays in docs/todo.md.
- **Why:** the owner picked "batch reader + plot blitting" from the options, as recommended:
  the first two show in everyday AIMD analysis and playback, the third only in notebooks of
  hundreds of cells, and it touches many GUI code paths.
- **Alternatives:** all three; the batch reader alone; none.
- **Landed:** public PR #151 (batch reader), public PR #152 (plot blitting).

### D102. Library design review: the nine small defects first, the design questions one by one (2026-11-10)

- **Decision:** a design review of the library looked at three things: whether an AI can use it
  well, how much freedom it gives, and the angles nobody had asked about (whether cached results
  can be wrong, units, the state a failure leaves behind, API stability). It found nine small
  defects (A1-A9: a stale all-frames result below a Python step, `render()` ignoring unknown
  keywords, a misleading `load()` hint, a failed verb leaving its step in the pipeline, frame
  indices that wrap, mistakes with steps that surface late, bare KeyErrors and expression errors,
  an API search that misses plain words, a 24 GiB allocation for a cutoff beyond the cell) and
  four design questions (B1-B4: output names of steps, units, `data.with_structure`, API
  stability). The nine defects are fixed first, in one pull request; the four design questions
  are put to the owner one at a time afterwards.
- **Why:** the owner asked for the review ("ewald lib 설계 [...] 재검토. AI가 쓰기 좋은지,
  자유도가 높은지, 그리고 내가 모르지만 검토해야되는 관점에서") and chose "작은 수정 A1-A9 먼저"
  from the options, as recommended: the A items are defects that need no decision, the B items
  need names and policies picked.
- **Alternatives:** all of A together with design drafts for B; only A1-A3 (the wrong results);
  the report alone, with the items recorded in docs/todo.md.
- **Landed:** public PR #153.

### D103. A structure edited with ASE or pymatgen goes back with `data.with_structure`; a changed atom count drops what cannot follow, with a warning (2026-11-10)

- **Decision:** `DataCollection.with_structure(structure)` returns the frame with its atoms and
  cell taken from an ASE `Atoms`, a pymatgen `Structure` or `Molecule`, or another
  `DataCollection`. Attributes, tables, grids and surfaces are always kept; per-atom properties
  and bonds are kept while the number of atoms is the same. When the number changes, the
  properties the new structure carries itself are taken from it and the rest is dropped, with
  one warning that names what was dropped. This is not structure editing (still deferred): it
  only stops the pipeline from losing its results when the user edits with another library.
- **Why:** question B3 of the design review (D102): a step that returned
  `DataCollection.from_ase(...)` lost the attributes and tables of the steps above it. The owner
  chose "넣음, 원자 수 바뀌면 warning" from the options, as recommended; the recommendation's
  reason was that the common case then takes one line and what is lost is visible.
- **Alternatives:** an error when the atom count changes unless the caller passes a mapping
  (`index=`) or `drop=True` (nothing is lost silently, one more line every time); not adding it
  and documenting that `from_ase` starts an empty frame.
- **Landed:** public PR #154.

### D104. The public API is pinned by a snapshot test and notebooks record the ewald version; no DeprecationWarning yet (2026-11-10)

- **Decision:** `ewald api --signatures` prints the public API (the names of `ewald.__all__` with
  their members, the functions `llms.txt` documents, modifier constructors, `ewald.plugin_api`,
  `render()` keywords, view settings). `tests/data/api/current.txt` is its snapshot, so a pull
  request that changes a signature shows it in its diff, and `released.txt` is the API of the
  last release: a change that breaks code written for that release fails a test until
  `CHANGELOG.md` names the function and the parameter. Saved `.py` notebooks record the ewald
  version in their header as `.ipynb` and `.ewd` files did. Old names that still work keep
  working without a `DeprecationWarning`.
- **Why:** question B4 of the design review (D102): the public surface was only `__all__`,
  nothing noticed a changed signature, and a `.py` notebook did not say which version wrote it.
  The owner chose "snapshot test + version 기록" from the options, as recommended; the
  recommendation's reason was that this catches unintended API changes without anything a user
  sees, and that warnings can still be switched on when names are cleaned up for 1.0.
- **Alternatives:** the same plus a `DeprecationWarning` for old names and old arguments from
  the next release (old notebooks would show warnings under their cells); only recording the
  version; leaving it.
- **Landed:** public PR #154.

### D105. Units are labels: results say what their numbers are in, nothing is converted (2026-11-10)

- **Decision:** ewald never converts the numbers it reads. A frame's unit system is its `Units`
  attribute (a LAMMPS dump's `ITEM: UNITS`, or `load(path, units="real")` for LAMMPS files);
  without one, lengths are Å and energies eV. Tables, plot axes and attributes carry the units
  of their numbers (`Table.units`, `data.units`): time axes are in ps when the time between
  frames is known and in frames otherwise, and a diffusion coefficient without a time step is
  reported per frame.
- **Why:** question B2 of the design review (D102): `msd(pipe)` without `time_per_frame`
  reported D per frame under a column called `Time`, and the LAMMPS readers knew no unit
  system. The owner chose "단위 표시만, 숫자는 그대로" from the options, as recommended; the
  recommendation's reason was that a LAMMPS dump does not always say its units, so a conversion
  could silently be wrong, while labels keep the numbers equal to the file's.
- **Alternatives:** converting everything to eV, Å and ps on read; labelling only the MSD time
  axis; leaving it.
- **Landed:** public PR #155.

### D106. Every step takes `output=` for the names of its results, and replacing an earlier step's result warns (2026-11-10)

- **Decision:** every modifier takes `output="name"`; what it writes is then called
  "Coordination (name)", "coordination-rdf (name)", ... and what earlier steps wrote keeps its
  plain name. A step without `output=` that replaces a property, attribute or table an earlier
  step wrote, with other values, warns once and says how to keep both. Default names stay
  OVITO's. Names several steps change on purpose (`Color`, `Selection`, the structure) are left
  alone.
- **Why:** question B1 of the design review (D102): two `CoordinationAnalysis` steps overwrote
  each other and CNA and PTM shared `Structure Type`, silently. The owner chose
  "output= 인자 + 덮어쓰기 warning" from the options, as recommended; the recommendation's
  reason was that default names stay the same as OVITO's and that people and the AI can use
  the same analysis twice (first and second shell) without depending on the order of the steps.
- **Alternatives:** numbering a second step of the same kind automatically ("Coordination 2",
  no argument, but names change when steps are reordered); only the warning, with no way to
  name results; leaving it (the later step wins silently).
- **Landed:** public PR #156.

### D107. The two deferred performance items are done now: a LAMMPS dump batch reader and long notebooks built as they scroll (2026-11-14)

- **Decision:** after the D100/D101 rounds, the owner started both remaining items at once, in
  a thread of their own and in parallel with the caching work ("성능 캐싱 둘다 시작 별개
  스레드 병렬진행?"): `LammpsDumpReader.read_positions` for all-frames analyses, and opening
  a notebook without building every cell widget (deferred in D101). Cells off screen stand in
  at about their height and are built as they scroll into view or when something asks for
  them.
- **Alternatives:** keep building every widget but faster (cheaper menus, highlighter and
  parsing, done as well: about 15 % for 200 cells); build the rest in the background after
  the first screen (the whole cost still spent while the person starts working).
- **Landed:** public PR #158.

### D108. Results survive Run all by content; the disk frame index follows grown and remote files (2026-11-14)

- **Decision:** the two caching items D64 left open are done. Pipelines also keep their reusable
  results in one store per process (`ewald.result_store`, 512 MiB), keyed by contents only: the
  source's files with size and modification time, the frame, each built-in step's class and
  settings, and the size and modification time of local files a setting names. A notebook's Run
  all, which makes a new pipeline and new steps, finds them; so do all-frames steps (`msd`,
  `@all_frames`) over the same trajectory. Keys that name an object by identity are never
  shared. The on-disk frame index (#137) was extended rather than duplicated: a file that only
  grew is scanned from its old last frame on, and remote files are kept under their SFTP size
  and modification time.
- **Why:** the owner asked to start both open caching items ("성능 캐싱 둘다 시작"), after
  D64 had left them open.
- **Alternatives:** keeping the old pipeline's caches across Run all and matching its steps to
  the new ones by position (breaks when cells move); only the disk index; leaving both open.
- **Landed:** public PR #157.

### D109. Ideas from NVIDIA ALCHEMI's coding-agent setup, all eight adopted (2026-12-03)

- **Decision:** after a review of how coding agents drive NVIDIA ALCHEMI Toolkit (its agent
  skill and skill eval, and the agentic track of the ALCHEMI Bootcamp notebooks, where the agent
  fills notebook cells over JupyterLab's MCP server), the owner took every idea the review
  proposed: "전부 구현". In ewald: (1) an agent skill in the Agent Skills format
  (`src/ewald/skills/ewald/SKILL.md`) and `ewald setup` to install it for Claude Code, Codex or
  Pi; (2) Preferences › AI › Write analysis cells (`llm.analysis_cells`), the AI's reading of a
  result as a markdown cell marked 🟢 or ⚠️; (3) the AI draws figures with ewald, not its own
  matplotlib code, and the eval counts the cells that do; (4) a baseline arm (`ewald eval
  --baseline`, `--no-reference`) that runs the tasks without the API reference and reports
  what the reference adds; (5) `scope` and `negative` eval categories and a Langevin-thermostat
  study, with `check_run` naming stochastic thermostats (`RunInfo.thermostat`); (6) AST code
  checks on every task (own plots, frame-by-frame compute loops, in-place writes); (7) small
  exploratory runs first and "Not executed" for numbers that did not run; (8) an ALCHEMI
  trajectory reader plugin in frssp/ewald-plugins.
- **Alternatives:** take some of them; build ewald's notebook on JupyterLab and its MCP tools
  instead of its own notebook (not proposed: ewald already enforces the notebook-only rule in
  code, D4/D40).
- Analysis cells are off by default; the owner did not choose a default.
- **Landed:** public PR #161; plugin in frssp/ewald-plugins.

### D110. ALCHEMI Zarr stores stay a plugin format; core takes no zarr dependency (2026-12-04)

- **Decision:** reading NVIDIA ALCHEMI Toolkit Zarr stores stays in the `ewald-alchemi` plugin
  (frssp/ewald-plugins); the core gets no Zarr reader and no `zarr` dependency or extra, and the
  open item to check the plugin on a store written by nvalchemi's `ZarrData` sink was dropped.
  The owner answered "빼" to the proposal to keep Zarr out of core.
- **Why:** only ALCHEMI users need Zarr, so the core's dependencies stay lean (the reason given
  with the proposal the owner accepted).
- **Alternatives:** a built-in Zarr reader in core, as OPTIMADE and `.npz` became in D78.
- **Landed:** public PR #162.

### D111. Refactoring: the owner picked five of ten tech-debt candidates (2026-12-04)

- **Decision:** after a read-only survey ranked ten refactoring candidates (oversized classes,
  repeated code, module boundaries, dead code), the owner picked the recommended bundle, items
  1-5: one `SceneOptions` for the scene keywords every renderer repeats; one `workers.Job` /
  `workers.start` instead of hand-written QThread workers; the AI tool definitions split by group
  into `llm/tooldefs/` (the definitions the model sees stay byte for byte the same); the 8.5k-line
  `tests/test_gui.py` split into `tests/gui/`; and small cleanup (an unreachable
  `titleChanged.emit()` in `NotebookView._insert`). The same day, after 1-5 landed, the owner
  also took items 6, 8 and then 7 ("6번 8번은 바로 해도 될 듯", "7번도 바로 해도 될 듯"): one
  Qt-free picking module for both 3D views and the HUD out of `Viewport`, now rather than after
  the 1M-atom viewport phases 3-4 as the survey suggested; the AI, plot style and Codes pages
  out of `PreferencesDialog` as a pure move (the API key path unchanged); the Display cards out
  of `DisplayPanel`, keeping the file and class names while the gui renames stay deferred. The
  notebook GUI core and a table-driven `plugins.py` stay open (docs/todo.md).
- **Alternatives:** all of items 1-8; only the small items (2, 3 and 5); another combination;
  for item 6, waiting for the 1M-atom viewport work.
- **Landed:** public PR #163 (items 2-5), public PR #164 (item 1), public PR #166 (items 6-8).

### D112. Notebook GUI split: design first, then S0-S3 before deciding on the rest (2026-12-04)

- **Decision:** for refactor item 9 (`NotebookView`, `CellWidget`, `Notebook`), the owner asked
  for a design with diagrams before any code ("설계안 뽑고 목업 보여줘"). The design keeps the
  screen as it is and moves state into layers: a Qt-free `RunState` for queued and running cells,
  a `NotebookSession` whose `edit()` does the redraw, undo entry, recompute signal and retitle of
  every edit at once, a `CellList` for kept and lazily built widgets with one place that applies
  their marks, and cell widgets that send requests instead of changing cells. Of seven staged
  PRs (S0 tests, S1 output widgets out of `cell_widget.py`, S2 `RunState`, S3 `edit()`, S4
  `CellList`, S5 per-kind cell bodies, S6 cleanup) the owner chose to land S0-S3 first and decide
  on S4-S6 after seeing them.
- **Alternatives:** all seven steps in order; revising the design first.
- **Landed:** public PR #165 (S0), public PR #167 (S1), public PR #168 (S2), public PR #169 (S3), public PR #170 (S4; after S3 the owner chose
  "S4만 하고 다시 보기": S4 alone, then decide on S5-S6), public PR #171 (after S4 the owner chose
  "실행 worker·drag·toolbar 분리": move the run worker, drag and drop and the toolbar out of
  `NotebookView` next, over S5-S6 as designed or stopping there), public PR #172 (S5; the owner
  then said "진행": go on with S5 and S6), public PR #173 (S6, cleanup; the split is complete).

### D113. Refactoring follow-up: the last survey candidate and GUI test coverage (2026-12-06)

- **Decision:** from a list of five pieces of work that need no answers from the owner, the
  owner picked four ("1 2 3 5"); item 5 was the refactoring candidates still open after D111 and
  D112, plus more GUI test coverage. The one open candidate was survey item 10, which the survey
  had ranked "later": the plugin kinds now come from one `plugins.PLUGIN_KINDS` table (registry,
  entry point group, `status()` row, catalog kind name) instead of four hand-kept lists. Further
  splitting of `NotebookView` stays out, as D112 left it to the owner.
- **Alternatives:** the other items of the list (AI eval tasks, the AI failure follow-ups, todo
  items that need no answer, a portability audit), which went to their own threads; the 1M-atom
  viewport phases 3-4, JOSS and structure editing were not offered (waiting or deferred).
- **Landed:** public PR #178.

### D114. Harder AI eval tasks before other open work (2026-12-06)

- **Decision:** of five pieces of work the coordinator proposed for the owner's solo week (a
  harder AI eval, fixes from the AI failure probe, closing docs/todo.md items, a cross-platform
  audit, cleanup after the notebook split) the owner picked four ("1 2 3 5"), the harder eval
  first. The suite had saturated (all three Claude 5.5 models 53/53, studies 21-22/22), so the
  new `hard` category is made of studies whose traps check_run does not flag, several traps at
  once, unit conversions and a premise the data contradict, run with the real models.
- **Alternatives:** the cross-platform audit (item 4, not picked); leaving the suite as it is.
- **Landed:** public PR #174.

### D115. A failed AI tool's chip in red text (2026-12-07)

- **Decision:** in the AI chat, a tool that failed keeps the normal chip shape and shows
  "✗ name failed" in the theme's error color (option B). The owner picked it from three
  options rendered from the real widget in Graphite and Paper.
- **Alternatives:** A, text only in the normal chip color (what public PR #181 shipped); C, a
  red-tinted fill with a red border and bold text. The recommendation for B: a failed tool is
  usually fixed by the model at once, so C would read as an alarm on an answer that succeeded.
- **Landed:** public PR #187.

### D116. Narrow windows: keep the three columns, the center gives way first (2026-12-07)

- **Decision:** the window keeps its three columns (AI chat, notebook, structure view) and
  their minimum widths shrink so that the window fits a 1280 px wide screen with all three
  open (it needed 1459 px, more than a 2560 px screen at 200 % scaling): tool rows fold their
  least needed controls (the timeline's speed, stride and loop go behind a "more" button), the
  structure view gives way first, and the side bars close with VS Code's keys (Ctrl+B the
  notebook, Ctrl+Alt+B or Ctrl+J the AI chat). The owner asked how other applications handle
  it ("보통 다른데선 어떻게해? 예를 들면 vscode?") and, shown VS Code's way, answered "그렇게해".
- **Alternatives:** (a) the AI chat as a tab of the notebook side bar below a window width;
  (b) the AI chat floating over the structure view in a narrow window.
- **Landed:** public PR #189.

### D117. A failed cell says the cause first (2026-12-07)

- **Decision:** under a failed cell the exception line and the cell's own line come first, the
  traceback is folded behind "Traceback (N lines)" with Copy and "Ask AI to fix" beside it, a
  run that stops says "Run stopped at cell N. M cells below did not run." with "Run from here",
  and a `show()` that failed leaves no plot card or Plots tab. The owner picked "Mockup대로"
  from a comparison of the real capture with the mockup in Graphite and Paper (item P2 of the
  2026-12-07 UI/UX review: the whole traceback was red with the cause on its last line, and
  nothing said that Run all had stopped).
- **Alternatives:** only the "Run stopped" note with the traceback as it was; leaving it.
- **Landed:** public PR #189.

### D118. A step cell shows only the arguments you wrote (2026-12-07)

- **Decision:** a run step cell lists the arguments that differ from the modifier's defaults
  and counts the rest ("time_per_frame=0.01 · 10 defaults", all of them in the tooltip), and
  shows what the step did as chips that wrap, with the small plot under them. The owner picked
  "(a) 쓴 인자만 + 결과 chip" from a comparison of the real capture with the mockup (item P3 of
  the 2026-12-07 UI/UX review: every default was listed, and the result text was cut off).
  Steps stay Python only (D83): arguments are still edited in the cell's code.
- **Alternatives:** (b) the cell's code line with the chips; (c) only fixing the cut-off text.
- **Landed:** public PR #189.

### D119. Panel tabs: tools underlined, plots as pills (2026-12-07)

- **Decision:** in a tab group the fixed tools (Python console, View, Data inspector, Plots,
  Log) stay underlined tabs and the plot tabs you opened are drawn as pills with their close
  mark; a narrow group first uses the tools' short names ("Console", "Data") and then lists
  the tabs that do not fit under "+N" instead of cutting names to "Py…". The owner picked
  "(a) Mockup대로" from a comparison of the real capture with the mockup (item P4 of the
  2026-12-07 UI/UX review: tools and plots looked the same, and a narrow group cut the names).
- **Alternatives:** (b) only the short names and "+N", the look unchanged; (c) leaving it.
- **Landed:** public PR #190.

### D120. Start screen: same layout, examples listed (2026-12-07)

- **Decision:** the window before a file is open keeps its layout; the notebook side's welcome
  text lists example files to open at once (with Recent above them once there are any), and the
  empty structure view's chips are drawn dimmed. The owner picked "(b) 지금 배치 + 내용만 보강"
  over the recommended single start page (item P5 of the 2026-12-07 UI/UX review).
- **Alternatives:** (a) one start page that hides the empty structure view, chips, timeline
  and console until a file is open (recommended, not picked); (c) leaving it.
- **Landed:** public PR #190.

### D121. Links take the accent color; Paper's hover gets darker; borders stay light (2026-12-08)

- **Decision:** links in text cells and labels use the theme's accent color instead of Qt's
  default blue (nearly unreadable on Graphite), and the Paper theme's hover and pressed shades
  are darker (hover against the panel 1.09:1 before, 1.18:1 now). The borders of fields and
  buttons stay as light as they were: the owner picked "(b) link와 hover만" (item P9 of the
  2026-12-07 UI/UX review) over the recommended darker control borders.
- **Alternatives:** (a) also field and button borders at 3:1 against the background
  (recommended, not picked); (c) the link color only; (d) leaving it.
- **Landed:** public PR #191.

### D122. A keyboard focus ring, the activity bar in the Tab order, 24 px close buttons (2026-12-08)

- **Decision:** a button that got the focus from the keyboard (Tab, Shift+Tab, a shortcut)
  shows an accent border, and one clicked with the mouse does not; the activity bar's buttons
  can be reached with Tab; the close button of a tab is 24 px instead of 20. The owner picked
  "(a) 셋 다 제안대로" (item P10 of the 2026-12-07 UI/UX review: no visible focus, seven
  buttons outside the Tab order, a close target under 24 px).
- **Alternatives:** (b) the focus ring and the Tab order without the larger close button;
  (c) leaving it.
- **Landed:** public PR #191.

### D123. Four small consistency fixes (2026-12-08)

- **Decision:** the Preferences buttons come from a button box, so OK, Cancel and Apply sit in
  the platform's order; plugin names made from file names keep acronyms in capitals ("QE code",
  "UI themes"); the toolbar's Save button shows its name like Open beside it; a long output's
  scrolled box takes the mouse wheel only in the current cell, so scrolling the notebook does
  not get caught in it. The owner picked "네 가지 모두" (item P12 of the 2026-12-07 UI/UX review).
- **Alternatives:** the three text and order fixes without the scrolling change; leaving it.
- **Landed:** public PR #191.

### D124. AI chat: chips wrap, a failed cell is named, lists indent 16 px (2026-12-07)

- **Decision:** the chips and cell links of one tool wrap onto further lines instead of being
  cut at the side bar's edge; a failed tool that wrote a cell says so in the reader's words
  ("✗ Cell 5 failed: KeyError", still in the error color of D115, the full error in the
  tooltip) while a tool without a cell keeps its name; lists in an answer are indented by
  16 px instead of Qt's 40. The owner picked "(a) Mockup대로" from a comparison of the real
  capture with the mockup (item P6 of the 2026-12-07 UI/UX review).
- **Alternatives:** leaving the chat as it was.
- **Landed:** public PR #191.

### D125. Ctrl+K rows: matched letters, path apart, steps and commands grouped (2026-12-08)

- **Decision:** a palette row shows the name with the typed letters in the accent color, the
  menu path in muted text at the right and the shortcut as a key cap; while typing, steps and
  commands are listed under their own headers (the arrow keys skip them). The owner picked
  "(a) Mockup대로" from a comparison of the real capture with the mockup (item P7 of the
  2026-12-07 UI/UX review: name, path and key ran together on one line and nothing showed why
  a row matched).
- **Alternatives:** leaving the rows as they were.
- **Landed:** public PR #192.

### D126. A low Plots panel keeps one row of controls and a smaller screen font (2026-12-08)

- **Decision:** below 300 px the Plots panel keeps the table and column choosers with the hint
  on one row and puts Save plot…, Clear, Keep as selection, Align 3D view and the histogram
  chooser under a ⋯ menu (a chosen histogram keeps its chooser in view); the screen font
  shrinks with a low canvas to 78 % so axis titles are not cut. A saved plot keeps the style's
  size. The owner picked "(a) Mockup대로" (item P8 of the 2026-12-07 UI/UX review: two rows
  of controls took a third of a low panel and the y label was cut to "Energy (e").
- **Alternatives:** (b) only the smaller font, two rows kept; (c) leaving it.
- **Landed:** public PR #192.

### D127. The type legend: bold names in their colors on a quiet panel, in the 3D view too (2026-12-08)

- **Decision:** `type_legend` draws each particle type's name in bold in its color, without the
  round swatch, on a rounded panel close to the background (5 % toward the ink); a color that
  would read worse than 3:1 on it (a white H on white, grey Ti or C) is moved toward black or
  white until it reads. The 3D view draws the same legend under its view chips, so the view and
  a saved picture match. The owner's words while choosing (item P11 of the 2026-12-07 UI/UX
  review): "원형으로 만들 필요가 있을까 싶은데. 글자를 볼드로 하고 글에 색을 지정하면?", then
  "뒤에 배경 패널을 넣으면?", and of a dark panel "너무 어두운데? 확 튀네"; picked
  "3. 연한 panel + 색 보정".
- **Alternatives:** swatch and black name as before (also drawn in the 3D view); a dark panel
  behind the colored names; a translucent dark panel; a quiet panel with an outline on faint
  colors; the legend in pictures only.
- **Landed:** public PR #192.

### D128. ffmpeg is installed on demand and Qt Quick/QML leave the Windows app (2026-12-11)

- **Decision:** the Windows standalone app bundles no ffmpeg (imageio-ffmpeg, 84 MB): MP4/AVI/MOV
  export installs it into the add-on folder when asked, as GPU compute does since D80 (File ›
  Export › Movie offers "Install ffmpeg" or "Save as GIF"; Preferences › Compute › Optional
  components; `ewald movie --install`). Qt pieces nothing loads (Qt Quick, QML, the virtual
  keyboard, Qt PDF, Data Visualization, Qt's translations) are dropped from the build. The owner
  picked this item ("2" of the open "In progress" list, 2026-12-11), whose next steps were these two.
- **Alternatives:** keep ffmpeg bundled (movies work offline without a step); move the ffmpeg
  binary to a separate download instead of pip.
- **Landed:** public PR #200.

### D129. Hidden atoms take their bonds and their legend row (2026-12-11)

- **Decision:** an atom hidden with `hide`/`isolate` (Transparency 1, or a view `transparency` of
  1 on its type) takes both halves of each of its bonds, so its visible neighbours keep no stub
  pointing at nothing, and a type whose atoms are all hidden leaves the type legend; faded atoms
  keep both. The same in every renderer (OpenGL, ray tracer, vector) and both viewports (VTK,
  Legacy GL). The owner saw before/after images in Graphite and Paper and picked "이대로 머지".
- **Alternatives:** remove the stubs but keep hidden types in the legend; keep both as before.
- **Landed:** public PR #198.

### D130. The AI writes analysis cells by default (2026-12-11)

- **Decision:** Preferences › AI › Write analysis cells (`llm.analysis_cells`) is on by default:
  when Ask AI interprets a result it also writes its reading as a markdown cell marked 🟢 or ⚠️
  under the cell that made it. The measurements behind the choice (docs/developer/ai-eval.md,
  2026-12-11): the same study and hard tasks pass with the cells on and off, the cells mark the
  trap tasks with ⚠️, and they cost 26% (Opus) and 32% (Sonnet) more on those tasks. Claude
  recommended keeping it off for that cost; the owner picked "기본으로 켜기" on the decision card
  and gave no further reason. `ewald eval` keeps it off unless `--analysis-cells` is given, so new
  runs compare with the saved ones.
- **Alternatives:** keep it off (recommended), the reading staying in the chat.
- **Landed:** public PR #208.

### D131. Vibrational DOS and the Lindemann index are built in (2026-12-13)

- **Decision:** `VelocityAutocorrelation` also writes the vibrational density of states
  (the VACF's cosine transform) and a new `LindemannIndex` step gives Berry's pair index per
  atom and per block of frames. Repeating analyses from papers on LAMMPS runs, Ask AI wrote both
  by hand (a cosine transform for the Cu phonon DOS, 40 lines for the Lindemann index of a
  heating run). Claude proposed adding both; the owner picked "둘 다 추가" on the decision card
  and gave no further reason.
- **Alternatives:** only the vibrational DOS; neither for now (left in docs/todo.md).
- **Landed:** public PR #210.

### D132. Ask AI uses the steps it finds: their numbers, uninstalled plugins and a list of missing steps (2026-12-13)

- **Decision:** asked whether the AI does not know EWALD's syntax, the owner told the thread to
  start the capability lookup tool the design of D84 proposed ("그래 시작해"). That tool was
  already there (`search_api` and the matching steps in each question, D84), so the thread
  checked what it still missed: across the 183 `search_api` queries of all saved runs the search
  found the right step nearly every time, and the code models still wrote by hand computed a
  number the step did not give. So `CoordinationAnalysis` writes g(r)'s first peak, first minimum
  and first-shell count, `BondAngleDistribution` the mean and spread of the angles; `search_api`
  also names plugins of the catalog that are not installed; `report_missing_step` keeps a local
  list of computations ewald has no step for; `ewald eval` counts calls of ewald's steps. The
  A/B with Sonnet 5.5 is in docs/developer/ai-eval.md.
- **Considered:** a separate `find_capability` tool next to `search_api` (it would search the
  same index); only adding more steps.
- **Landed:** public PR #211.

### D133. Frame helpers in the search, a "no match" answer and hints on cells that rewrite ewald (2026-12-13)

- **Decision:** the owner asked for a second, independent review of how Ask AI finds steps
  ("그 부분 부터 fable로 다시 리뷰해봐"). It read 95 saved runs and agreed with D132 that steps
  are found (87% of 164 searches led to an entry the notebook used), and named two causes of
  hand-written code that more step outputs do not remove: the search index held steps only (a
  minimum-image fold in about half of the long notebooks although `Cell.minimum_image` exists;
  frame loops instead of `TimeSeries`), and models search once, at the start, while the
  hand-written code appears later in sub-problems. Of the five options offered (A index and
  signals, B hints when a cell is written, C a catalog in the system prompt instead of
  retrieval, D declared outputs per step, E metrics) the thread recommended A and B first and
  the owner took them: "진행하고 테스트까지".
- **Considered:** C (a one-line-per-step catalog in the prompt; needs its own A/B), D (declared
  outputs for about 100 steps), embedding search (a new dependency, and neither cause is a
  ranking problem). Left in docs/todo.md.
- **Landed:** public PR #212.

### D134. Performance review of 2026-12-13: averaged g(r), OUTCAR open and the batch read first (2026-12-13)

- **Decision:** the owner asked for a review that proposes performance improvements ("성능 개선
  아이디어"). It measured readers, single-frame and all-frames steps, the notebook, GUI start
  and the saved Ask AI runs, and offered seven candidates ranked by measured cost: (A) frame
  averages in small cells (an averaged g(r) of 200 atoms x 20000 frames took 61 s, 78% of it a
  numpy all-pairs search), (B) OUTCAR and vasprun.xml scanned in full on every open, (C) the
  batch read lost when a step such as UnwrapTrajectories is above MSD, (D) GUI start, (E) two
  transport kernels, (F) numba threads spinning on small inputs, (G) Ask AI round trips. The
  owner picked "A+B+C (+F)" on the decision card.
- **Considered:** D, E and G (left in docs/todo.md with their numbers). The owner also asked
  whether neighbors should be reused between frames as LAMMPS does ("nearlist neighbor를
  lammps는 매번 찾는 것 같지 않던데 우리도?"): not taken for now, since in a small cell a third of
  all pairs are within the cutoff already, saved frames are usually many MD steps apart, and
  the averaged g(r) no longer builds a pair list at all.
- **Landed:** public PR #214 (A and F), public PR #215 (C), public PR #216 (B, OUTCAR).

### D135. GUI start after the performance review: what is cut and what is only moved (2026-12-13)

- **Decision:** after A, B and C of D134 the owner asked about the GUI ("Gui 성능은?") and,
  offered candidate D of the review (GUI start), said "진행". Done: `import matplotlib.pyplot`
  moved from the GUI thread to the thread that imports the 3D view's modules (other threads'
  first matplotlib import waits at a gate until it is in), the View tab's cards are built when
  the tab is first shown or asked for, the Python console is built once its modules are
  imported on a thread and the 3D view stands instead of joining the import thread right after
  the first paint, and `scipy.spatial` is imported when a non-periodic neighbor query needs it.
- **Considered:** building the Render page on demand (measured alone it takes 0.07 s; the
  0.4 s the review saw was the interpreter lock held by the import thread); letting the import
  thread yield while the window is built (window 0.3 s sooner, 3D view 0.3 s later: not kept);
  importing numba lazily (left open, several modules use it at import).
- **Landed:** public PR #217.

### D136. EWALD updates itself from the GitHub repository (2026-12-13)

- **Decision:** the owner asked for an update menu in the GUI that updates from the GitHub
  repository ("Gui app에 update메뉴를 넣고 깃헙레포 기준으로 업데이트 가능?"). Help › Check for
  updates and `ewald update` compare the install with GitHub and update it the way it was
  installed: a git checkout fast-forwards main (and reinstalls only when the C++ part or the
  metadata changed), a pip install gets a release wheel or a wheel built from the source
  archive, the Windows installer runs the next release's setup.exe. Files are replaced only
  after EWALD has exited, by a helper that then starts EWALD again, because Windows keeps a
  running program's files locked.
- **Considered:** releases only (there is one release, 0.2.0, and the owner works from main, so
  "auto" follows main for checkouts and installs from main and releases for wheels and the app;
  `general.update_channel` switches); running pip inside the open window (fails on Windows on
  `ewald.exe` and the loaded extension); checking at every start (off by default, opt-in daily
  check, so EWALD never goes online by itself).
- **Landed:** public PR #218.

### D138. After the review: averaged bond angles and the two slow transport steps (2026-12-16)

- **Decision:** asked what was next ("다음?") and shown the candidates left from the review of
  D134 (averaged bond angles with E; the VASP open paths; a lazy numba import; stopping), the
  owner picked "평균 bond angle + E": the averaged bond-angle histogram, `SelfIntermediateScattering`
  and `NonGaussianParameter` get compiled paths.
- **Considered:** finishing the VASP open paths (a vasprun.xml index, the first OUTCAR search),
  importing numba lazily (0.17 s of the start), candidate G (Ask AI round trips; left out of the
  card since measuring it costs tokens). They stay in docs/todo.md.
- **Landed:** public PR #220.

### D139. The LAMMPS follow-ups: image flags, per-frame times, show(x=), melting, answer language (2026-12-17)

- **Decision:** shown the open items of docs/todo.md, the owner picked the LAMMPS bundle ("Lammps
  묶음"): the five items left from repeating paper analyses on LAMMPS runs (D131). Trajectory
  steps unwrap with a dump's `ix iy iz` (exact for sparse dumps) and keep minimum image as the
  fallback; `run_info` reads every frame's time of a variable-time-step run; `show()` takes
  `x=`; the melting recipe points to the volume jump or `LindemannIndex`; and Ask AI answers in
  the language of the question.
- **How:** frames unevenly spaced in time get `RunInfo.frame_times` and no `time_per_frame`,
  so lag analyses count frames rather than use a wrong time. The answer language turned out to
  be an eval artifact (the eval's English answer hint came after the Korean request); a
  question in a non-Latin script now ends with a line naming its language, in the GUI too.
- **Considered:** taking the mean time between frames as `time_per_frame` of a variable-step run
  (wrong for every lag); resampling MSD onto even times (left open in docs/todo.md); warning when
  minimum image meets a sparse dump without flags (left open).
- **Landed:** public PR #221.

### D140. Steps name their attributes "<StepName>.<output>" (2026-12-22)

- **Decision:** shown the two open choices left from the D102 library review (the attribute
  prefixes that differed between steps, and a frame field in File › Open), with the
  recommendation "새 규칙 `StepName.output`로 통일하고, 예전 이름은 한 버전 동안 deprecated
  alias로 남기는" so that existing notebooks keep working, the owner answered "진행". Every
  attribute a built-in step writes now starts with the step's class name:
  `WignerSeitz.*` became `WignerSeitzAnalysis.*`, `Voronoi.*` `VoronoiAnalysis.*`,
  `SelectExpression.*` `ExpressionSelection.*`, `NEB.*` `NebEnergyProfile.*`, `Phonon.*`
  `PhononMode.*` and the bare `MSD` of `CalculateDisplacements` `CalculateDisplacements.msd`.
  This sets aside the rule to keep OVITO's attribute names (CLAUDE.md): OVITO itself names
  these after older class names.
- **How:** the old names still read (`data.attributes[...]`, `in`, `.get`, selection
  expressions, `[name]` in text overlays) with a DeprecationWarning, and stop working in 0.4;
  `tests/test_attribute_names.py` fails when a step writes a prefix that is no step name.
  Not renamed: readers' attributes (`NEB.Source`, `Energy`), the `ColorCoding.*` legend
  channel that `VectorVis` and `GridSlice` also fill, the `<identifier>.*` names the user
  chooses for isosurfaces and slices, and `TimeAveraging`'s `<name> (Average)`.
- **Considered:** keeping OVITO's names (two spellings of one rule); renaming without aliases
  (breaks saved notebooks at once).
- **Landed:** public PR #224.

### D141. File › Open has a Frames field, in Qt's own file dialog (2026-12-22)

- **Decision:** shown the recommendation to wire File › Open to the existing `load(frames=)`
  so a long trajectory need not be read whole, the owner answered "진행". The system's file
  dialog cannot hold an extra field, so a decision card offered the field inside Qt's own file
  dialog (the same on every platform, without Windows Explorer's quick access, OneDrive and
  previews) or the native dialog followed by a small question only for trajectories over 1000
  frames; the owner picked "Qt dialog 안에 Frames 칸".
- **Considered:** the native dialog plus the question (one more click for every long file,
  and the frames have to be counted first).
- **Landed:** public PR #225.

### D142. The open performance items, one pull request each (2026-12-25)

- **Decision:** shown the performance items still open in docs/todo.md (a vasprun.xml index, large-cell
  averaged bond angles, importing numba only when a kernel compiles, the first OUTCAR search, Run all
  keys for Python steps), the owner said to go ahead ("perf 진행"). Each item is measured before and
  after and lands on its own; one that does not pay for its risk is left in docs/todo.md with the numbers.
- **Considered:** candidate G (Ask AI round trips), left out again since measuring it costs tokens;
  keeping a Python step's per-frame results across Run all by its code, left out since a step that
  reads a file, a clock or random numbers would silently show stale results.
- **Landed:** public PR #226 (vasprun.xml keeps its search on disk), public PR #227 (numba imported
  only when a kernel compiles), public PR #230 (averaged bond angles of large cells), public PR #232
  (the first tables of a process without numba, a compiled line search for big OUTCAR and vasprun.xml opens).

### D144. Lag analyses bin uneven frames by time instead of interpolating them (2026-12-25)

- **Decision:** the owner picked the uneven frame times left from D139 out of docs/todo.md
  ("진행"), and, shown a measurement of the candidates, confirmed binning by time ("응 진행해").
  `IonicConductivity`, `VanHoveCorrelation`, `SelfIntermediateScattering` and
  `NonGaussianParameter` average pairs of stored frames by their time difference, in bins of the
  mean spacing; `SiteHopping` and `LindemannIndex` use each frame's own time.
- **Measured:** Brownian motion stored 0.1 to 3 mean spacings apart, at the first lag: linear
  resampling gives half the true MSD and a non-Gaussian parameter of 0.14 (true 0), counting
  frames one of 0.89, binning the true MSD and 0.09.
- **Considered:** resampling linearly onto even times, as MSD and VACF do since D139 (keeps the
  slope, shrinks short displacements). Those two are unchanged; moving MSD to bins is in
  docs/todo.md.
- **Landed:** public PR #229.

### D145. The MSD bins uneven frames by time too (2026-12-25)

- **Decision:** the owner had the binning of D144 applied to `MeanSquaredDisplacement` as well
  ("시작"), told that `msd` numbers of notebooks with unevenly spaced frames change. The total,
  per-type, per-axis and per-particle MSD average pairs of stored frames by their time
  difference; `Time` is each bin's mean. This replaces the interpolation of D139 for the MSD.
- **Measured:** Brownian motion with strongly uneven frames: 0.52 of the true MSD at the first lag
  before, 1.00 now, the same D. Ballistic motion is about 9 % too large at the first lag, where
  interpolation was exact.
- **Considered:** keeping the interpolation (right slope, short lags too small). The VACF keeps
  it, since its transform to the vibrational density of states needs even lags.
- **Landed:** public PR #231.

## Adding an entry

Add an entry in the same pull request that implements a decision, whenever the owner chooses
between real alternatives, sets a rule, or rejects an approach. Write the date, the decision,
the owner's reason (quote the owner where possible), what else was considered and the PR. Do
not record implementation details that the code already shows, and do not invent reasons: if
the reason was not stated, leave "Why" out. Name the pull request by its number ("public PR #N"): open the
pull request first and write the number in before merging, since "this PR" means nothing once
it has merged (`tests/test_docs.py` checks). Take the next free number (the highest D-number plus one), even when the
entry goes into an earlier section; `tests/test_docs.py` fails on a number used twice. A decision that is later reversed keeps its entry,
with a line saying what replaced it and when.

### D137. A pip install registers ewald:// links by itself; links to a run open every step (2026-12-15)

- **Decision:** the owner asked whether `ewald://` links could work without the separate
  `ewald register-links` step a pip install needs ("ewald link 등록을 별도로 안할 방법은 없나?
  지금 pip로 설치하면 등록을 수동으로 해야하잖아") and said to go ahead with registering at GUI
  start ("진행해"). The GUI registers the links for the user (HKCU on Windows, a desktop entry on
  Linux; no admin rights) only when nothing installed handles them or the registered program is
  gone; a working registration, such as the installer's, is left alone, and
  `general.register_links` turns it off.
- **Also:** the owner reported that Open in EWALD on a sim-agent work-function WorkGraph showed
  only the bulk calculation ("work function wg에가서 open in EWALD했는데 그냥 벌크 계산만
  뜨는데?"). Links and Open location loaded `simagent:<id>` as one file; a location a workflow
  source describes as steps now opens as the Workflows side bar opens it.
- **And load():** the owner then asked that `load()` treat a workflow-able target as a workflow
  too ("load()도 대상이 workgraph같이 workflow-able 하면 workflow로 열어야지") and picked
  "Pipeline that knows its run" on the decision card: `load("simagent:<run>")` still returns a
  Pipeline of the run's main result, now with the run in `pipe.workflow`, and
  `load(path, step=...)` loads a step by name. Rejected there: returning a Workflow object
  (breaks `pipe = load(run)` followed by `pipe.add(...)`) and leaving `load()` as it was.
- **Considered:** a pip post-install hook (wheels run no code at install); a local HTTP port
  that pages call instead of a custom scheme (needs EWALD running, meets browsers' private
  network access rules, and lets any page reach the port); taking the links over from an
  installed EWALD at every start (two installs would fight over them).
- **Landed:** public PR #219.

### D143. Steps declare their outputs; the eval counts expected steps and rewritten code (2026-12-25)

- **Decision:** of the options the step search review of D133 left open, the owner picked "D와 E
  같이" on a decision card: D, every step declares what it writes (properties, attributes,
  tables with their columns, units, the option that makes it write them) in machine-readable
  form, plugin steps the same way, and the declarations show in `search_api`, `python_api`
  and `llms.txt`, so the model reads an output by its name instead of probing with `hasattr`
  or `keys()`; E, the eval records per task which steps it expects and whether the notebook
  used them, and counts rewritten code.
- **How:** `Modifier.outputs` holds `ewald.outputs.Output` entries (or plain tuples, so a
  plugin still loads in an older ewald); `{step}` is the step's name and `<...>` a part the
  data decides. All 68 built-in steps and the three `ewald-plumed` steps declare theirs, and
  `tests/test_outputs.py` runs the steps (with the options that write more) and fails on a
  name a step writes without declaring it. `llms.txt` lists names and units per step (78 KB
  to 89 KB); a `search_api` hit adds one line per output with its description; the question's
  related-steps block and the running pipeline are unchanged, and the search scores entries
  without the Outputs list so rankings stay as they were. `ewald eval` takes the expected
  steps from each task's reference solution (or `Task.expected_steps`; a verb counts for its
  step), reports `expected_steps` used/expected and the misses, and adds `reinvented_lines`
  and `probing` to the code report.
- **Considered:** declarations in one central table (the step and what it writes would drift
  apart); dropping the "Writes ..." sentences from `llms.txt` to keep its size (they also
  carry ids and conventions, such as CNA's 0-4, that the short list does not).
- **Landed:** public PR #228.

### D146. Cavities from cavitas as a plugin step; see-through spheres colored by kind (2026-12-29)

- **Decision:** after the cavitas benchmark (2026-12-28), the owner said "진행해" to wrapping
  cavitas's cavity engine as an EWALD step, and picked "See-through, colored by kind" on a
  decision card for the default look of its display: a see-through sphere (opacity 0.35) of
  radius equal to the widest clearance at each cavity's widest point, pockets blue and channels
  orange.
- **How:** the first-party package `ewald-cavitas` in frssp/ewald-plugins (`Cavities` step,
  `Cavity spheres` visual) depends on `cavitas` (Apache-2.0) and copies none of its code; EWALD's
  core is unchanged. `opacity`, `color` and `scale` change the look from a notebook.
- **Considered:** see-through grey (quiet next to element colors, but pockets and channels look
  alike); small solid markers (show where cavities are, not how large); porting the engine into
  EWALD (cavitas already ships it as a self-contained component).
- **Landed:** ewald-plugins PR #40, recorded in public PR #235.

### D147. Cavities written in EWALD itself, without cavitas (2026-12-29)

- **Decision:** right after D146 the owner asked "Cavity plugin? 의존성을 써?", then "왜? 안 하는게
  좋지 않아?" and "거기서 레슨을 배워서 쓰지.": learn from cavitas's approach and write the cavity
  finder in EWALD instead of depending on the package. `Cavities` is now a core step
  (`ewald.cavities`, `ewald.modifiers.Cavities`), numpy/numba/scipy only, and the
  `ewald-cavitas` plugin leaves the catalog. The display keeps D146's look (see-through spheres,
  pockets blue, channels orange), drawn as a surface mesh by the built-in Surfaces element.
- **How:** the rules cavitas states (clearance grid to van der Waals surfaces, watershed from the
  widest point down, a lower basin stays a cavity when it rises at least a third of its height
  above the probe over its window, channels where a basin meets its own image) are implemented
  from that description; no cavitas code is copied. Volumes are the space a guest centre reaches
  (Zeo++ accessible volume), not cavitas's. Counts and widest clearances match cavitas within
  0.01 A on aluminium fumarate (unit cell, P1, 2x2x2, perturbed), a tube, simple cubic Si,
  graphite and diamond; an expanded diamond lattice whose windows are almost as wide as its
  bulges is one 3D channel here and 20 pockets in cavitas.
- **Considered:** keeping the cavitas dependency (a Rust wheel that is not on PyPI, and a second
  structure model inside a step); vendoring cavitas's engine (Apache-2.0 code to keep in step).
- **Landed:** public PR #236, ewald-plugins PR #41 (withdraws `ewald-cavitas`).


### D148. CLAUDE.md puts judgment first (2027-01-01)

- **Decision:** the owner asked "Claude.md 업데이트 더 advanced 된 claude가 더 자유롭게 잘 하게."
  and "예" to doing the same in EWALD: CLAUDE.md opens with "Judgment first". The reason behind a
  rule is the rule; an agent decides implementation, refactors, cleanup, adjacent fixes, test
  scope and PR split alone and reports after; it brings the owner visual choices, a feature's
  intent, scientific choices and anything irreversible; the public-repo, security, AI-through-cells,
  portability, licensing and no-Actions rules stay hard lines.
- **Considered:** rewriting every section as principles (a larger diff for rules that already
  carry their reasons); leaving the file as it is.
- **Landed:** public PR #237.

### D149. Results that depend on Python steps stay in their pipeline; sync edits step cells in place (2027-01-02)

- **Decision:** a whole-code review reproduced two silently wrong results: an `@all_frames`
  function that reads a file gave the old value after Run all once the file changed (so did a
  built-in trajectory step below such a function), and `Notebook.sync()` rewrote a step cell
  such as `CoordinationAnalysis(cutoff=rc, number_of_bins=2*100)` into literals after a setting
  changed in the console. Shown both, the owner chose to fix them now ("지금 고치기"). Results
  that depend on a Python step are no longer shared across pipelines (this narrows D108), and
  sync writes only the changed arguments, in place.
- **Considered:** recording the files a Python step opens while it runs and checking them before
  reuse (keeps Run all fast, but adds more fingerprint machinery and still misses the clock,
  environment variables and network reads); an explicit key a Python step can declare (left in
  docs/todo.md); leaving a changed cell alone and marking it stale (the outside change would be
  undone by the next run).
- **Landed:** public PR #238.

### D150. After the code and direction review: keep building, narrow the pitch, shrink and freeze (2027-01-02)

- **Decision:** shown the 2027-01-01 review's open questions on decision cards, the owner picked
  (by tapping, with no reason written): no feature freeze, development goes on as before; the
  positioning narrows to three strengths, run awareness (`check_run`, `load_runs`, workflow
  folders, remote and growing files), an AI that changes results only through cells, and
  analyses verified against reference results, rather than leading with MCP and outside agents;
  Modifier Forge shrinks (its plugin is saved switched off, so a model's code is not imported at
  every start); the GPU ray tracer backends (CUDA, OpenCL, Metal), self-update and Legacy GL
  (`ssh -X`) parity are frozen: kept working, with no new backend, update kind or parity work for new
  features; the docs and decision process shrinks (docs/todo.md holds open items only, history
  goes to CHANGELOG and pull requests, a D-number only for a choice the owner picks, CLAUDE.md
  keeps rules); README's first part is rewritten around the three strengths, merged only after
  the owner approves it.
- **Considered:** a 4-6 week feature freeze for a "fewer, faster, verified" 0.3; MCP and agent
  skills first in the README; removing Forge, or moving it into a plugin package.
- **Landed:** public PR #239 (Forge), public PR #240 (docs diet), then the README pull request.
