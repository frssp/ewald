# Architecture

ewald is a Python package (`src/ewald/`) with one C++ extension. Everything a user does,
in a script, the GUI or through Claude, goes through the same objects:

```text
file ──reader──▶ source ──▶ Pipeline ──modifiers──▶ DataCollection ──▶ render / GUI / tools
                  (lazy)    (frame cache)  (per frame, on a Backend)
```

`import_file` picks a reader and wraps it in a `FileSource`. A `Pipeline` holds the source and
a list of modifiers; `pipe.compute(frame, device=...)` reads (or takes from the cache) the
source frame, runs each enabled modifier on a `ComputeContext` that carries the array backend,
and returns a `DataCollection`. Renderers, the GUI and the AI tools only consume that
result, which is why a figure made in the GUI can be printed as a script and an analysis asked
for in words ends up as an ordinary pipeline.

## Layout

| Path | Contents |
|---|---|
| `data.py` | `DataCollection` (particles, attributes, tables, cell) and `Cell` |
| `pipeline.py` | `Pipeline`, `Modifier`, `PythonModifier`, `ComputeContext`, the frame cache |
| `__init__.py`, `__main__.py` | `import_file` and the public names; the `ewald` CLI |
| `io/` | native lazy readers (`lammps_dump.py`, `lammps_data.py`, `xdatcar.py`, `vasp_output.py`, `vasp_h5.py`, `extxyz.py`, `xsf.py`, `h5md.py`, `mdtraj_h5.py`; `_textparse.py` is their shared numba atom-table parser), MDAnalysis for XTC/TRR/DCD, everything else through `ase_reader.py`; grids, NEB, phonon and thermo files in `volumetric.py`, `neb.py`, `phonon.py`, `thermo.py`; `remote.py` and `profiles.py` for SSH paths; `base.py` has `FrameReader` and file helpers |
| `backend.py` | `Backend` and `get_backend`: NumPy or CuPy as `xp` |
| `neighbors.py` | `find_pairs`: numba CPU cell list, CUDA cell list, vectorised fallback |
| `cuda_kernels.py` | CUDA C sources launched through CuPy `RawKernel` |
| `kernels.py` | RDF, unwrapping, MSD/VACF FFTs, clustering, trajectory helpers |
| `modifiers/` | one module per family; `__init__.py`'s `__all__` is the public list and resolves OVITO names |
| `modifiers/ovito_bridge.py` | DXA and `OvitoModifier` through the optional `ovito` package |
| `_csrc/` | C++ ports of OVITO's CNA, PTM, Voronoi and CSP plus vendored ptm, voro++ and mwm_csp |
| `scene.py` | the renderer-neutral scene: `VisualElement`s (built-in Particles, Bonds, Surfaces, Vectors, Trajectory lines, Simulation cell, and plugins) turn a `DataCollection` into primitives (`Spheres`, `Cylinders`, `Lines`, `SurfaceMesh`, `Arrows`) |
| `boundary.py` | VESTA's boundary range for drawing: periodic images inside a fractional range, bonds and polyhedra completed across the cell; `scene.build(boundary=...)` runs the elements on that display copy and maps every primitive back to its real atom |
| `overlays.py` | image-space overlays for every renderer: text label, legends, scale bar, and `OverlayElement`s (Coordinate tripod, Attributes, plugins) returning 2D items |
| `colormaps.py`, `themes.py` | color maps by name (matplotlib plus `@colormap` plugins, with a grayscale check) and themes (element colors, background, cell color, radius preset; VESTA colors in `tables/colors.json`) |
| `render.py`, `raytrace.py`, `vector.py` | draw a scene: VTK/PyVista (impostors above 150k atoms), the numba ray tracer, SVG/PDF via matplotlib; each draws every primitive kind |
| `notebook.py`, `notebook_io.py`, `shell.py`, `kernel.py` | the notebook every GUI tab is: percent-format `.py` cells in one namespace (`pipe` is the pipeline), `.ipynb`/`.ewd` files, cells run through IPython, or in another Python through jupyter_client (`kernel_bridge.py` is its kernel side); `progress.py` draws tqdm under a cell |
| `views.py`, `view3d.py`, `paint.py`, `verbs.py`, `display.py` | what notebook cells call: `show` and the view cells, `pipe.view` (every display setting of the 3D view as code), `paint`/`hide`/`isolate`, analysis verbs (`rdf`, `msd`, ...) that add a step and return its `Table`, and the Jupyter pictures |
| `color_rule.py`, `colorbars.py`, `plotstyle.py`, `view_style.py`, `ui_tokens.py`, `framing.py`, `replicate.py` | what colors the atoms (for legends and the AI), color bars as overlay items, the matplotlib look of every plot, the Qt-free view style and theme palettes, the Render frame region, and replicated-cell display |
| `session.py`, `movie.py` | `.ewald` sessions; GIF/PNG and ffmpeg movies |
| `runinfo.py`, `runs.py` | what a run is (from INCAR, `in.lammps`, logs) and `check_run`; several runs as one notebook (`load_runs`, `arrhenius`) |
| `workflow.py`, `workflow_folder.py`, `workflow_table.py`, `potential.py` | workflows (calculations in steps) from plugin sources or plain folders, their numbers as tables, and the electrostatic potential analyses (planar and macroscopic averages, lineup, work function) |
| `plugins.py`, `plugin_kinds.py`, `plugin_manifest.py`, `plugin_api.py`, `plugin_catalog.py` | the registry of every plugin kind (built-in formats included), `ewald-plugin.toml` manifests, the versioned surface plugins import from, and installing from catalog indexes |
| `trust.py`, `keychain.py`, `fileops.py` | the gates that keep untrusted notebooks, sessions and files from running code; secrets in the OS keychain; replacing files safely on every platform |
| `settings.py` | user preferences as a registry of `Option`s, stored as JSON with only non-default values |
| `gui/` | PySide6 main window (`app.py` plus the `window_*.py` mixins), notebook tabs and cells, viewport (and the OpenGL 1.x one for `ssh -X`), View tab (`DisplayPanel`), generated parameter forms, render page, preferences, side bars (AI chat, Plugins, Workflows, Remotes), console, inspector, plots |
| `llm/` | AI agent and providers (`providers.py`, `chat.py`), tools (`tools.py`, with the built-in tool definitions in `tooldefs/`, one module per group; `notebook_tools.py` and `notebook_prompt.py` for the notebook the GUI chat works in; `access.py` for which files and SSH hosts the tools may read), descriptors, narration, Modifier Forge, MCP server, the eval suite (`evals.py`, `eval_tasks.py`), and `reference.py`, the source of `llms.txt` |

### One feature, three layers

A feature that has science code, a file format and a pipeline step keeps the same module name in
each layer (the phonon support: `phonon.py`, `io/phonon.py` and `modifiers/phonon.py`):

| Layer | Holds | Examples |
|---|---|---|
| `ewald/<name>.py` | the domain library: plain functions and types with no pipeline or GUI | `diffraction.py`, `electronic.py`, `bonds.py` |
| `ewald/io/<name>.py` | readers and writers for that domain's files | `io/neb.py`, `io/volumetric.py` |
| `ewald/modifiers/<name>.py` | `Modifier` classes that call the library inside a pipeline | `modifiers/neb.py`, `modifiers/diffraction.py` |

Dependencies point one way: `modifiers/` imports the root module and `io/`; the root module may use
`io.base` helpers to parse files but never imports `modifiers/`, `gui/` or `llm/`. New features follow the same split; a feature
that is only a pipeline step needs only the `modifiers/` module. Support tied to one outside
code (phonopy, PLUMED) is a first-party plugin in
[frssp/ewald-plugins](https://github.com/frssp/ewald-plugins) (`packages/ewald-<name>`) rather
than a core module.

## Principles

**One API.** The GUI, the CLI and the AI tools are clients of the Python API; none of them
has analysis code of its own. A feature lands in the API first.

**Follow OVITO.** Property names, attribute names, structure type ids, colors and modifier names
match OVITO, so OVITO users and OVITO-trained LLMs are productive at once, and ported analyses
can be tested against OVITO's numbers.

**Compute once, on any device.** Compute code is written against an array module, so NumPy in
CI exercises the CUDA path. See [Compute backends](backends.md).

**Python first.** numba or C++ only for a measured hot spot, with the timing in
`benchmarks/`.

**Optional dependencies stay optional.** `gui`, `gpu`, `ovito`, `llm` and `movie` are imported
lazily, inside the functions that need them, and tests skip with `pytest.importorskip`.
Headless `compute()` and `render()` never read user settings implicitly.

**One place decides about running code.** `trust.py` describes every gate (restricted `.ewd`
notebooks, `allow_code` for sessions and AI tools, plugin `sha256`), and
`tests/test_security.py::EXEC_SITES` lists every `exec`/`eval`/import-by-name with its gate, so a
new one fails until it is reviewed and listed.

**The core never imports the GUI.** `ewald.gui` sits on top; data both sides need lives in the
core (`view_style.py` for the view style, `ui_tokens.py` for the theme palettes) and `ewald.gui`
re-exports it. `tests/test_architecture.py` fails when a core module imports `ewald.gui` or
PySide6, when headless compute or rendering imports `ewald.settings`, or when importing the core
loads Qt.

## Where to start reading

`pipeline.py` and `data.py` are short and define the contracts everything else follows.
`modifiers/coloring.py` is a small complete modifier, `modifiers/trajectory.py` shows modifiers
that read other frames, and `io/xdatcar.py` a small lazy reader. For the notebook side, `notebook.py` (cells and how a step or view cell is recognised) and
`views.py` come first. In the GUI, a notebook tab is `gui/notebook_panel.py` `NotebookView`, which
joins its `NotebookSession` (`gui/notebook_session.py`: the notebook, undo and run state; every
change of the cells goes through `session.edit()`), `CellList` (`gui/cell_list.py`), the runner,
toolbar and drag handler; one cell is `gui/cell_widget.py` with its body from `gui/cell_bodies.py`.

## Module notes

What each module of `src/ewald/` is for, in more detail than the table above (moved from
CLAUDE.md on 2027-01-02, D150).

- `data.py` (`DataCollection`, `Cell`), `pipeline.py` (`Pipeline`, `Modifier`, `PythonModifier`,
  `ComputeContext`, frame cache), `__init__.py` (`import_file`), `__main__.py` (CLI `ewald ...`).
- `io/`: native lazy readers (`lammps_dump.py`, `lammps_data.py`, `xdatcar.py`, `vasp_output.py` for
  OUTCAR/vasprun.xml/OSZICAR, `vasp_h5.py`, `extxyz.py`, `xsf.py`, `h5md.py`, `mdtraj_h5.py`), MDAnalysis
  for XTC/TRR/DCD (`mdanalysis_reader.py`), everything else via `ase_reader.py`; each module also has its
  writer. `io.builtin_readers()`/`builtin_writers()` register them in `plugins.py` (reader and writer registries).
  `remote.py` opens `host:/path` / `ssh://` paths (paramiko): `base.open_binary` streams them to the
  native readers, `FileSource` downloads them to a local cache for every other reader. Tests use the
  in-process server in `tests/helpers/sftp_server.py` (fixtures `server`, `ssh_env` in conftest), no sshd.
  `profiles.py` keeps saved SSH computers (no secrets; passwords in `keychain.py`; GUI
  `gui/remotes_panel.py`, CLI `ewald remote`). `_textparse.py` is the numba atom-table parser shared by the dump and extxyz readers. Write a native
  reader only where an index plus that parser beats ASE by a wide margin (big text trajectories);
  delegate everything else (docs/developer/readers.md has the measurements and the rule).
- `bonds.py` (`Bonds`: Topology + Periodic Image, bond search), `mesh.py` (`SurfaceMesh` for
  `data.surfaces`: polyhedra now, surface meshes later); both drawn by `render.py` and `raytrace.py`.
- `backend.py` (numpy/CuPy `xp` backends), `neighbors.py` (numba CPU cell list, `find_pairs`),
  `cuda_kernels.py` (CUDA C via CuPy `RawKernel`), `kernels.py` (RDF, unwrap, MSD).
- `modifiers/`: one module per family; `__init__.py` `__all__` is the public list and also resolves
  OVITO names (`XxxModifier` -> `Xxx`) and moved ones (`MOVED`: an ImportError with the pip hint for
  the plugin). `ovito_bridge.py` wraps the optional `ovito` package (DXA).
- `_csrc/`: C++ ports of OVITO CNA/PTM/Voronoi/CSP plus vendored ptm, voro++, mwm_csp; origins and
  licenses in `_csrc/README.md`. Built by `setup.py` (pybind11).
- `radii.py`: radius presets (covalent, Slater, Clementi, vdW, Shannon ionic with oxidation-state and CN guessing);
  tables in `tables/radii.json`, regenerated from pymatgen with `tables/make_radii.py`, never by hand.
- `scene.py`: renderer-neutral Scene IR (Spheres, Cylinders, Lines, SurfaceMesh, Arrows) and
  `VisualElement`s (built-in Particles, Bonds, Cell, ... and `@visual` plugins); every renderer
  draws a `Scene`, so new geometry goes into an element, not into one renderer.
  `boundary.py`: VESTA boundary ghosts (display copy with periodic images, bonds/polyhedra completed);
  `scene.build(boundary=...)` applies it and maps primitives back to real atoms. Display only.
- `render.py` (VTK/PyVista offscreen; impostors above 150k atoms; per-type default colors and radii in
  `type_style.py`, re-exported), `raytrace.py` (numba ray tracer,
  the publication renderer; pip VTK has no OSPRay), `vector.py` (SVG/PDF/EPS via matplotlib),
  `camera.py` (the camera basis every renderer and overlay uses), `overlays.py` (text, color/type legends, scale bar and `OverlayElement`s returning 2D items, for every
  renderer), `colormaps.py` (`get_colormap`: matplotlib names plus `@colormap` plugins; use it instead of
  `matplotlib.colormaps[...]`), `themes.py` (element colors, background, cell color, radius preset;
  VESTA colors in `tables/colors.json`, regenerated with `tables/make_colors.py`, never by hand), `movie.py` (GIF/PNG via
  Pillow, MP4/AVI/MOV via ffmpeg), `session.py` (`.ewald` JSON: source, modifiers, style, camera).
- `plugins.py`: reader, writer, modifier, visual element, overlay, color map and theme registry. Built-in formats (`io.builtin_readers()`, with
  priorities) plus plugins from `ewald.readers` / `ewald.modifiers` entry points and
  `<config dir>/plugins/*.py`; every kind (registry, entry point group, `status()` row) is one row of
  `PLUGIN_KINDS`; `io.open_reader`, the GUI open filter and menu, the Claude tools and
  `ewald.modifiers.__getattr__` read it. Plugin modifiers stay out of `__all__` and `llms.txt`.
  Examples in `examples/plugins/`. The plugin dataclasses and built-in entries are in
  `plugin_kinds.py`, manifests and version checks in `plugin_manifest.py` (re-exported by
  `plugins.py`, which keeps the registry state tests monkeypatch). `plugin_api.py` is the
  supported surface plugins import from, versioned by `PLUGIN_API`: changing a name there
  incompatibly means raising it.
- `assets/icon/`: app icon. `ewald.svg` (and `ewald-small.svg` for 16-32 px) are the sources; the PNG
  sizes, `ewald.ico` and `ewald.icns` are rendered by `make_icons.py` (cairosvg), never by hand.
  `gui.icons.app_icon()` loads them.
- `view_style.py` (`ViewStyle`, the Qt-free view style sessions and the GUI share) and `ui_tokens.py`
  (theme palettes, `derive`); `gui/style.py` and `gui/theme.py` re-export them. The core never imports
  `ewald.gui` (`tests/test_architecture.py`).
- `settings.py`: user preferences as a registry of `Option(...)`, stored as JSON with only
  non-default values; `EWALD_CONFIG_DIR` overrides the location (tests set it per test).
- `view3d.py` (`pipe.view`: every 3D display setting as code, drawn by GUI, render and Jupyter alike),
  `color_rule.py` (what colors the atoms; steps that write "Color" call `record`), `colorbars.py`
  (color bars as overlay items), `plotstyle.py` (the matplotlib look of every plot), `framing.py`
  (the Render frame region), `replicate.py` (display-only `na x nb x nc` tiling), `fileops.py`
  (atomic file replace, Windows-safe), `_tls.py` (OS trust store for downloads).
- `codes.py`: the simulation code registry (`SimulationCode`; VASP and LAMMPS are built-in entries,
  plugins add codes with `@simulation_code` / `ewald.codes`): files, markers, formats, `codes.<name>.*`
  options (Preferences › Codes) and hooks that `runinfo`, `workflow_folder`, `io.thermo` and the GUI's
  open dispatch through. New per-code behavior goes into a code's entry, not into `if code == "vasp"`.
- `runinfo.py` (`run_info`, `check_run` from INCAR/in.lammps/logs), `runs.py` (`load_runs`),
  `workflow.py` (workflow sources, `Analysis`), `workflow_folder.py` (plain folders of calculations
  as a workflow), `workflow_table.py`, `potential.py` (planar/macroscopic averages, lineup, work
  function); GUI side `gui/workflow_panel.py`.
- `paint.py` (`paint`/`hide`/`isolate`/`fade`/`resize` for Python steps), `views.py` (`show`, the
  notebook view cells), `verbs.py` (`rdf`/`msd`/`sq`/... add a step and return its `Table`), `display.py` (`_repr_png_` of Pipeline/DataCollection/Table for Jupyter, `options`), `plugin_catalog.py` (installed plugins, catalog indexes, install/remove;
  GUI side `gui/plugins_panel.py`, the left Plugins side bar).
- `inventory.py`: `ewald inventory`, docs/features.md from the registries, CLI parser and GUI menus.
- `plumed.py`: stub aliasing the `ewald-plumed` plugin module (frssp/ewald-plugins), where the
  code and its tests live. `phonon.py`: VASP OUTCAR and phonopy yaml modes plus the `PhononMode`
  animation, core since D27; what needs the phonopy package stays in `ewald-phonopy`.
- Domain modules: `electronic.py` (VASP DOS/bands), `diffraction.py` (XRD, S(q)), `arrows.py`
  (per-atom vectors), `measure.py` (distances/angles/dihedrals of the view's `measurements`),
  `linking.py` (linked selection between plots and the 3D view), `keychain.py`
  (Claude key, SSH secrets); readers `io/volumetric.py` (CHGCAR/cube grids), `io/neb.py`, `io/thermo.py`.
- `manual.py`: Help-menu links into docs/ (GitHub by default, or `general.docs_url`).
- `notebook.py`: notebooks as percent-format `.py` files (`# %%` cells, one namespace, `pipe` is the
  pipeline; step cells = one `pipe.add(...)`, view cells = one `show(pipe, ...)` from
  `views.py`). The GUI is built on it; the OVITO-style classic layout (pipeline list + properties
  panel) was removed on 2026-10-20 and must not come back.
  `notebook_run.py` (`RunState`, Qt-free: which cells of a run wait and which one runs now).
  `step_edit.py` writes a setting changed outside a step cell back into that cell, only the
  changed argument, in place (`Notebook.sync`).
  `notebook_io.py` reads and writes `.ipynb` and `.ewd` (zip: notebook.ipynb, manifest.json,
  figures/, data/, plugins/); an `.ewd` opens restricted until `Notebook.trust()`. `kernel.py`
  (`Kernel` via jupyter_client, `KernelSource`) runs a notebook's cells in another Python;
  `kernel_bridge.py` is its kernel side (cells run by a Notebook there, frames back as `.npz`).
  `shell.py`: cells run through IPython (`NotebookShell`, one per notebook; magics, `display()`,
  MIME-bundle outputs); stdout/stderr, `sys.displayhook` and the global display publisher are
  per-thread routers, so never swap them for a cell. `progress.py` is tqdm drawn under the cell.
  Use them instead of hand-written exec/capture code.
- `gui/`: `app.py` main window (frames, recompute, styling; built from mixins: `window_menus.py` toolbar,
  menus, activity bar and minimal mode, `window_files.py` open/export/sessions/notebooks, `viewport_menu.py`
  right-click menu, `window_links.py` picks, plot links (Plots tab and view cells), Ask AI and console),
  `notebook_panel.py` (`NotebookView`/`NotebookPanel`: running, undo, tabs; `notebook_session.py`
  `NotebookSession`, a tab's notebook, undo and run state: change cells only inside `session.edit(label)`;
  `cell_list.py` `CellList`, the cell widgets: kept, built lazily, marked; `notebook_runner.py` `NotebookRunner`,
  runs the cells off the GUI thread (`CELL_BUDGET`); `notebook_toolbar.py` the bar over the cells; `cell_drag.py`
  dragging cells by their grip; `cell_widget.py` one cell (gutter, menu, folding, marks, keys, drag),
  `cell_bodies.py` what each kind shows (code, text, step header, view plot; changes go through
  `CellWidget.edit_cell`), `cell_outputs.py` its outputs and live `PlotsPanel`s; `code_editor.py` the editor and highlighter), `notebook_tabs.py` (one tab per
  open notebook), `plugins_panel.py` (Plugins side bar), `viewport.py` (VTK; `viewport_hud.py` its floating
  chips and tool rail; `legacy_viewport.py` + Qt-free `legacy_gl.py` are the OpenGL 1.x viewport for `ssh -X`,
  chosen by `gui.viewport_backend`; both pick through the Qt-free `ewald/picking.py`), `pipeline_panel.py`
  (step menus and `DisplayPanel`, the visual elements side bar; its cards are mixins in `display_<card>.py`,
  their shared widgets in `display_widgets.py`), `params.py`, `render_page.py`,
  `preferences.py` (dialog; its AI, plot style and Codes pages are mixins in `pref_ai.py`, `pref_plotstyle.py`,
  `pref_codes.py`; `pref_widgets.py`, `element_table.py`, `prefs_apply.py` apply settings to the window),
  `remote_dialog.py` (SSH browser), `workers.py` (`detach` for QThreads that may outlive their widget, `relay` for pool threads,
  `start`/`Job` to run a function off the GUI thread and call back with its result or error), `ask_panel.py` (AI chat side bar), `console.py`,
  `inspector.py`, `plots.py`, `timeline.py`, `palette.py`, `theme.py`, `collapsible.py` (fold buttons in dock
  title bars), `header.py` (one panel header: height, inset, icon buttons; no glyph labels), `macos.py` (menu bar name; Finder file-open
  events go through `app.EwaldApplication`). Frozen apps: `packaging/windows/` and `packaging/macos/` (EWALD.app,
  docs/developer/macos-release.md); the macOS workflow is manual only (10x minutes) and never needs to run for a PR.
- `llm/`: AI agent (`agent.py`) over any provider: `providers.py` (Claude by default, OpenAI, Gemini,
  OpenAI-compatible servers such as Ollama; gateways with their own auth come as plugins;
  `@ai_provider` plugins; `llm.*` settings, `from_settings()` and saved connections `llm.profiles`) and `chat.py` (`Chat`: one conversation in a provider's format, `AnthropicChat`/`OpenAIChat`; the agent
  loop, forge and narrator use only it), tools (`tools.py`: `Toolset`, `CELL_WRITERS`; the built-in
  tool definitions in `tooldefs/`, one module per group, in the order the model sees them), `credentials.py` (API keys in the OS keychain via
  `keyring`, one entry per provider, 0600 file fallback, never in settings.json or os.environ; every client comes
  from `credentials.client(provider=...)`), Modifier Forge (`forge.py`: the model writes a
  plugin + tests, verified in a subprocess, saved to the plugin folder), descriptors (`describe.py`, `narrate.py`),
  `selection.py` (descriptor + close-up scene for Ask about selection; GUI side `gui/ask_panel.py`),
  notebook tools and the GUI chat's notebook prompt (`notebook_tools.py`, `notebook_prompt.py`), which files and SSH hosts tools may read (`access.py`), MCP server (`mcp_server.py`), `reference.py`, the source of `llms.txt`, and the AI eval suite
  (`evals.py` harness and graders, `eval_tasks.py` tasks, `eval_data.py` the synthetic MD series of the
  `study` tasks; `ewald eval`, never in the default
  pytest run since it costs tokens; `tests/test_evals.py` plays each task's reference solution).
