# Changelog

All notable changes to ewald. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and versions follow [Semantic Versioning](https://semver.org/) (before 1.0, a minor version may
change the API). Pull request numbers refer to <https://github.com/frssp/ewald/pulls>.
Pull request numbers up to #242 refer to the pre-publication repository, which is kept private; the public repository's numbering starts again at #1 (decision D32).
How to cut a release is in [docs/developer/release.md](docs/developer/release.md).

## [Unreleased]

### Changed

- Modifier Forge saves a verified plugin switched off: the plugin folder is imported at every
  start, and a model's code now runs there only after `ewald plugins --enable <id>` (or
  `ewald forge --enable`, `forge(..., enable=True)`) (D150).

### Fixed

- Run all and Restart no longer show an old result of a Python step (`@all_frames`, or any step
  below a Python step, such as `MeanSquaredDisplacement` under a `@pipe.add` function) after a
  file the function reads changed: results that depend on a Python step are reused only inside
  their own pipeline, never by a new one made by running the cells again. Run all computes such
  steps again (D149).
- A step setting changed outside its cell (the console, a menu, Ask AI's tools) no longer rewrites
  the whole cell from the step's settings: `CoordinationAnalysis(cutoff=rc, number_of_bins=2*100)`
  kept `rc` and became `number_of_bins=50`, where it used to become
  `CoordinationAnalysis(cutoff=3.5, bins=200, partial=False)`. Only the arguments that changed are
  written, in place; new ones are added as keywords (`ewald.step_edit`, D149).

### Added

- `Cavities` step: the cavities and channels of a porous framework that a guest of radius `probe`
  fits in, as tables (`cavities`, `cavity-windows`), attributes (`Cavities.count`, `.channels`,
  `.volume`, `.void_fraction`, `.largest_clearance`) and see-through spheres colored by kind.
  EWALD's own numpy/numba code following cavitas's stated rules; no cavitas dependency (D147). The
  `ewald-cavitas` plugin is withdrawn from the catalog.
- Every step declares what it writes (`Modifier.outputs`, `ewald.outputs.Output`, also
  `ewald.plugin_api.Output`): properties, attributes, tables with their columns, and units. The
  API reference (`llms.txt`, Ask AI's `python_api`) lists them per step and `search_api` hits
  describe each one, so Ask AI reads a result by its name. Plugin steps declare theirs the same
  way (plain tuples work in older ewald too). (D143)
- `ewald eval` reports, per task, the steps its reference solution uses and whether the model's
  notebook used them (`expected_steps`), and counts `reinvented_lines` and `probing` (`hasattr`,
  `.keys()` lookups) in the code report. (D143)
- The first frame a script reads no longer waits 0.35 s for numba (D142): the first eight small
  atom tables of a process are read with `np.loadtxt` (the same numbers), then the compiled parser
  takes over. The first open of a large OUTCAR or vasprun.xml finds the lines it needs in one
  compiled pass (139 MB OUTCAR 6.3-6.8 s, now 4.7 s; 139 MB vasprun.xml 2.8-3.3 s, now 2.4 s).
- The averaged bond-angle histogram (CreateBonds + BondAngleDistribution + TimeAveraging) of a
  cell at least three cutoffs wide goes through one compiled loop over all frames with a cell list
  per frame (D142), as small cells did since D138: a LAMMPS dump of 4000 atoms x 1000 frames took
  13.8-16.4 s, now 4.2 s.
- `import ewald.modifiers` and the desktop app's main module no longer import numba (D142): the
  neighbor list, kNN, planar-fault and bond-stick kernels compile on first use, as the parser's
  already did. `import ewald.modifiers` takes 0.22 s instead of 0.41 s in the container, and the
  window comes up about 0.1 s sooner.
- A large vasprun.xml opens again without being searched (D142): where each ionic step's
  structure, forces and stress start, its energies and stress, and where the DOS and bands start
  are kept in the cache folder as an OUTCAR's are (files of 32 MB or more, same size and
  modification time). A 139 MB vasprun.xml of 5000 steps opened in 2.4 s each time; the second
  open now takes 0.05 s. A grown file is searched again in full.
- File › Open has a *Frames* field: `::10`, `100:`, `-1` or `0, 5, 10` open only those frames of a
  trajectory, and the notebook's `load()` cell gets the same `frames=`. The dialog is Qt's own on
  every platform, since the system's file dialog cannot hold the field. (D141)
- The contour map of a `GridSlice` table is clipped to the section's outline (the table's
  `outline` attribute), so an oblique cell's edge is straight instead of a staircase at the mesh
  step, and its values carry their unit (e/Å$^3$ for VASP charge densities, eV for LOCPOT).
- Edit › Find in notebook (Ctrl+F): the lines of every cell in a list to search; the one picked
  is shown with its line selected.
- The command palette (Ctrl+K) and + Step list the steps that cannot work on the current frame
  greyed, with the reason, after the ones that can (they were left out). The palette's recent
  commands are kept across sessions (`recent_commands.json` in the config folder).
- A code cell dragged into another notebook tab keeps its outputs (marked stale: they came from
  the other notebook's namespace).
- `MeanSquaredDisplacement(frame_times=)` and `VelocityAutocorrelation(frame_times=)`: with frames
  unevenly spaced in time (a LAMMPS variable time step, `fix dt/reset`, with a dump every N
  steps) lags are times, not frame counts: the MSD averages pairs of frames by their time
  difference, in bins of the mean spacing, and the VACF resamples the velocities linearly; the
  `msd` and `vacf` verbs pass `run_info().frame_times` on and say so in `.choices`.
- `frame_times=` on `IonicConductivity`, `VanHoveCorrelation`, `SelfIntermediateScattering` and
  `NonGaussianParameter`: pairs of frames unevenly spaced in time are averaged by their time
  difference, in bins of the mean spacing; on `SiteHopping` and `LindemannIndex`: hops, stays,
  rates and blocks at each frame's own time. They counted frames.
- Minimum-image unwrapping (MSD, VACF, `UnwrapTrajectories` without `ix iy iz`) warns when
  atoms moved more than a third of the cell between stored frames (a sparse dump):
  `kernels.long_steps`.
- A LAMMPS NEB takes its unit style from the input script beside the master log (or a `units`
  line in the log), so `real` energies are labeled kcal/mol, not eV. `IonicConductivity` gives
  NaN conductivities (with a warning and a `.choices` line) in unit styles where S/cm has no
  meaning (`lj`, `si`, `nano`, ...). `describe_frame` names the steps' units
  (`attribute_units`) and the run's unit style (`unit_system`).
- CreateBonds, VoronoiAnalysis, PolyhedralTemplateMatching and CommonNeighborAnalysis record
  their choices (`"<Step>.choices"`: cutoffs by mode, tessellation and face thresholds, RMSD
  cutoff, CNA flavor).
- Expressions take OVITO's `!` for not (`Position.Z > 5 && !Selection`).
- Ask AI as a coding agent: when a model call of a tool it is not offered (`add_modifier`,
  `set_view`, ...) fails, the error comes with the cell to write instead
  (`Toolset.call(..., model=True)`); plugin tools still call them by name.
- `show(..., x="Temp")` and `figure(..., x=)` put another column than the first on the x axis
  (D139); `show(table, x="t")` was a TypeError. `show(load_table("log.lammps"), x="Temp",
  y="Volume")` shows a heated crystal's melting by its volume jump.
- `RunInfo.frame_times` (D139): each frame's time (ps) when a LAMMPS run with a variable time
  step (`fix dt/reset`) stores frames unevenly spaced in time, from the dump's `ITEM: TIME` of
  every frame or the log's `Time` column; `check_run` warns that lag analyses then count
  frames. `FileSource.frame_times()` and `.frame_timesteps()` read them without reading atoms.
- Ask AI names the language of a non-Latin question (Korean, Japanese, Chinese, ...) at the end
  of the turn, so the answer follows it (`ewald.llm.notebook_prompt.question_language`, D139).

- `load()` knows runs (D137): `load("simagent:1234")` on a run a workflow source describes keeps
  the run in the new `Pipeline.workflow`, and `load(path, step="slab_100")` loads a step by name.
- A pip install registers `ewald://` links by itself when the GUI starts (D137), for the user and
  without admin rights, when no installed EWALD handles them or the registered program is gone;
  an installer's registration is left alone. Preferences › General › Register ewald:// links at
  start (`general.register_links`) turns it off; `ewald register-links` still works.
- Help › Check for updates and `ewald update [--check]` update EWALD from GitHub (D136): they
  show how far this install is behind main or the latest release, then update a git checkout
  (fast-forward, `pip install -e .` only when the C++ part or the metadata changed), a pip
  install (release wheel, or a wheel built from the source archive) or the Windows installer,
  and open EWALD again. Files are replaced only after EWALD has exited, by a helper, since
  Windows keeps a running program's files locked. Preferences › General › Update from
  (`general.update_channel`: auto, main, release) and an opt-in daily check
  (`general.check_updates`).
- Frame helpers for what cells kept writing by hand (D133): `data.distances(i, j)` (minimum-image
  distances), `data.neighbors(cutoff, of=, to=)` (pairs within a cutoff under periodic boundaries,
  by type name, mask or indices), `data.type_counts` and `data.density` (g/cm^3). With
  `data.cell.minimum_image` and `data.summary` they have their own section in the API reference
  (`llms.txt`, "Frame helpers") and are found by `search_api`.
- Ask AI reuses them (D133): a cell the AI writes that folds vectors to the nearest image, runs its
  own neighbor search, loops over frames for one attribute, reads a peak off g(r), computes bond
  angle statistics from the histogram, draws with matplotlib, loads runs in a loop or counts types
  gets a hint with the result of `insert_cell`/`edit_cell` naming what ewald has (once per kind in
  a conversation; `ewald/llm/reinvent.py`); `search_api` says when no entry matches a query well
  instead of returning chance matches without comment; a question with several parts carries the
  best step of each part, not only of the one whose words weigh most (up to 8 lines); `TimeSeries`
  and `load_runs` are found by "per frame" and "per run" wordings; `python_api` no longer asks to
  be read before every cell. `ewald eval` reports `reinvented` (cells left that rewrite a helper or
  a step output), each task's weak searches and the hints its cells drew.

- Ask AI finds and uses ewald's steps more (D132): `CoordinationAnalysis` (and the `rdf` table)
  writes g(r)'s first shell as attributes (`.first_peak`, `.first_peak_height`, `.first_minimum`,
  `.first_shell`, per type pair with `partial`), and `TimeAveraging` the same of an averaged g(r); `BondAngleDistribution` writes the mean, spread and
  count of the angles (`.mean`, `.std`, `.count`); `search_api` also names plugins of the last
  catalog read that are not installed (kept in `plugin-catalog-cache.json` in the settings folder,
  `plugin_catalog.cached_catalog()`); the new `report_missing_step` tool keeps a local list of
  computations Ask AI needed and ewald has no step for (`ai/missing-steps.jsonl`); `ewald eval`
  reports `ewald_steps` (calls of ewald's steps and verbs) and each task's missing steps. Models
  computed these numbers by hand after finding the right step.

- `VelocityAutocorrelation` also writes the vibrational density of states (`tables["vdos"]`:
  `Frequency`, `Wavenumber` in cm⁻¹ with ps, `VDOS` and per type, unit area; attribute
  `VelocityAutocorrelation.vdos_peak`; new last parameter `vdos_window`), and the new
  `LindemannIndex` step gives Berry's pair Lindemann index per atom and per block of frames,
  with the block's thermo temperature (D131); `LindemannIndex.choices` says the neighbor cutoff
  and how it was picked, the blocks and the time per frame. Both were written by hand by Ask AI when it was
  asked to repeat phonon and melting analyses from papers.

- `GridSlice` also writes its section as a 2D table (`data.tables["slice"]`: `u`, `v` in Å and the
  values, NaN outside the cell), so `show(pipe, table="slice")` draws a contour map with equal axes.
- In the GUI, `show()` of numbers a cell computed (a dict, a DataFrame) and comparisons
  (`frame=[...]`, `y=[...]`, `layout=`) are live plots instead of pictures: wheel and drag zoom,
  the range goes into the `show` call, `panel=True` puts them in the Plots panel, and a range on a
  comparison of a linked table or histogram selects atoms of the 3D view's frame. Opened from a
  file they are the saved picture until the cell runs again.
- New notebooks import `bond_angles`, `cna`, `ptm`, `voronoi` and `clusters` with the other
  analysis verbs (Ask AI's cells called `cna(...)` and failed with a NameError).
- `load_table` on a LAMMPS log or OSZICAR puts a `Time` column (ps, from the input files' MD time
  step) in front and labels temperatures (K) and OSZICAR energies (eV). `check_run` takes such a
  table or the file's path, and every `RunCheck` has `equilibrated_from_time` (ps),
  `equilibrated_step`, `mean(column)` and `std(column)` over the equilibrated part.
  `show(..., mark=x or {label: x})` draws dashed lines at x values. Ask AI's research request on
  an OSZICAR went from 90 hand-written lines (its own equilibration test) to 27.
- Steps record the analysis choices they make themselves as the text attribute `"<Step>.choices"`
  (`ewald.choices`; `Table.choices` for a verb's table): MSD's fit window and where its time
  per frame came from, VACF's velocity source and averaging window, IonicConductivity's charges
  (given, a property or guessed oxidation states) and fit window, SiteHopping's site and hop
  definitions, StructureFactor's `"auto"` method, CreateIsosurface's automatic level and
  GrainSegmentation's automatic merge threshold. Ask AI is told to quote them.
- `@table_reader` plugins (`ewald.plugin_api.table_reader`, entry point group
  `ewald.table_readers`): readers of files that hold a table, which `load_table` tries first;
  example `examples/plugins/ipi_properties.py` (i-PI's properties output).
- `ewald eval --category research` has three more tasks: a series checked from its OSZICARs
  alone, Li6PS5Cl Nernst-Einstein and collective conductivity with the charges, volume and fit
  window used, and ring statistics of amorphous carbon.
- The API snapshot (`python -m ewald api --signatures`, D104) lists the names of the core
  `settings.json` options (`settings['viewport.backend']`), so renaming or removing one has to
  be named here like a removed parameter. A Python step's `output=` is kept in sessions.
- Simulation codes: first-party plugins for Quantum ESPRESSO, CP2K, GPAW and Gaussian
  (frssp/ewald-plugins `ewald-qe`, `ewald-cp2k`, `ewald-gpaw`, `ewald-gaussian`; Plugins side bar):
  run info from their inputs, `check_run` findings, Workflows side bar steps and `load_table` of
  the energies per step. phonopy is a built-in code (folders recognized through the registry, tried
  before VASP), VASP and LAMMPS NEB folders come from those codes' `workflow_step`.
  Preferences › Codes switches any code off (`codes.set_enabled`, its readers stay), the AI has a
  read-only `list_codes` tool, `SimulationCode(priority=)` orders folder and content detection,
  `thermo` names may be patterns (`"*-1.ener"`), and CP2K `-pos-1.xyz` frames take their MD step
  from the comment line (`i = ...`) as `Timestep`.
- Unit labels (after D105): `run_info` reads a LAMMPS dump's own `ITEM: UNITS` and
  `ITEM: TIME` (the time between frames from it); a `log.lammps` `units` command gives the
  frames their `Units`, so `PotEng`/`TotEng` of the `Steps` table and the energy
  drift of `check_run` are in the run's units (kcal/mol for `real`; the drift limit is still
  1 meV/atom/ps); the trajectory analyses label their time axes τ for a run in `lj` units and the
  verbs take τ from the input; a VACF from a `Velocity` property labels D in the velocities'
  units (Å$^2$/fs for `vaspout.h5` and ASE files, recorded by the readers as
  `data.units[(ewald.units.PROPERTY, "Velocity")]`); kernel frames, `TimeAveraging` and
  `@all_frames` steps keep `data.units` and a table's labels.
- Cells can be dragged into another notebook tab: held over the tab's name it opens, and the
  cells (with the selection) move there; dropped on the tab they go to the end.
- A long output's scrolled or shown-whole state and a hidden output are saved with the cell in
  `.ipynb` and `.ewd` as Jupyter's `scrolled` and `collapsed` metadata; other cell metadata
  (tags, timings) is kept on a round trip.
- In a notebook that runs in another Python (kernel), the cells below that run again after a new
  `pipe` are marked running one after the other, as in the app's own Python.
- The Windows standalone app no longer bundles ffmpeg (84 MB) or Qt Quick/QML, Qt PDF and Qt's
  translations (D128). MP4/AVI/MOV export installs ffmpeg when asked: File › Export › Movie
  offers "Install ffmpeg" or "Save as GIF", and `ewald movie --install` installs it from the
  command line (into the app's add-on folder there).
- Trajectory tubes merge nearly straight runs of steps into one cylinder (within a fifth of the
  radius, color maps kept), so long smooth paths draw with far fewer cylinders in every renderer.
- `load(path, frames=...)` / `import_file(path, frames=...)` keep some of the frames, as ASE's
  `index=`: `"::10"`, `"100:"`, `-1`, `[0, 50, 99]` or a `slice`; sessions and the notebook's
  `load(...)` line keep it, an open slice follows a running simulation. A phonon `band.yaml`
  keeps its own `frames=` (frames per period).
- A table a step wrote as a plain dict reads back as an `ewald.verbs.Table`
  (`data.tables["x"]["missing"]` names the columns there are; `.x`, `.columns`, `show(table)`).
- The Legacy GL viewport (`ssh -X`) shows the Render page's picture frame, dragged and fitted as in
  the VTK view.
- On Windows below OpenGL 3.2 (virtual machines, Remote Desktop without GPU) pictures are ray traced:
  the GUI sets `EWALD_OPENGL=0` for itself and its kernels, and the Render page greys out OpenGL
  with the reason; `renderer="opengl"` there raises with that reason instead of a Linux display hint.
- The Legacy GL viewport (`ssh -X`) draws atom labels, the values of kept measurements and a
  profile's see-through plane and slab, as the VTK view does.
- The Legacy GL viewport (`ssh -X`) shows the particle type legend (D127), the color bar cards
  (a click folds them) and the structure type swatches, the same pictures the VTK view draws,
  sent once as `glDrawPixels` display lists.
- `show()` draws numbers a cell computed: a dict of columns or a pandas DataFrame, with error
  bars from a `"<name> err"`/`std`/`sem` column, one bar per named row, filled contours with a
  color bar for a 2D column (free energy surfaces, density maps) and `histogram=` of a column;
  `title=` for `show` and a title text for `figure`. Ask AI is told to use it instead of
  matplotlib of its own, and its chat marks a tool that failed ("✗ insert_cell failed" in the
  theme's error color, D115; the error in the tooltip). A tool name that is one of ewald's Python functions (`show`, `rdf`)
  tells the model to write it in a cell.
- `ewald eval --category hard` (D114): eight studies that separate models, with traps check_run
  does not flag (a run too short to hold enough hops, a heating ramp), several traps at once, an
  oxide-ion conductor, Nernst-Einstein conductivity and room-temperature extrapolation in the
  units asked for, a premise the data contradict and two follow-ups; `hard-drift` (a run whose
  whole cell drifts) and `hard-melt` (a host that melts at the top temperature).

- Preferences › Atoms › Color scheme offers VESTA next to Jmol and CPK; Preferences, the
  renderers' default colors and themes now share one lookup (`themes.element_color`).
- Ask AI's `list_cells` says which cell runs now and which wait (`phase`) while a run is under
  way; `Cell.state` is the `ewald.notebook.CellState` enum (a `str`, so comparisons with
  `"ok"` and saved notebooks are unchanged).
- LAMMPS logs written with `thermo_modify line yaml` are read like one-line thermo output, and
  XDATCARs that separate configurations with blank lines instead of `Direct configuration=`
  (VASP 4 style) open natively.

- `ewald ask` and `ewald mcp` take `--read-folder DIR` and `--allow-host HOST` (repeatable)
  to limit the files and SSH hosts the AI's tools read; `ewald ask --ask-hosts` asks on the
  terminal. `ewald.session.code_warnings(path)` lists what a session would run with `allow_code`.

- Preferences › Compute › Memory › *Results kept across Run all* (`performance.result_memory`,
  512 MB, 0 keeps none) sizes the store of results Run all reuses
  (`ewald.result_store.shared.resize`).

- Ideas from NVIDIA ALCHEMI's coding-agent setup (D109): `ewald setup` installs ewald's agent
  skill (`SKILL.md`) for Claude Code, Codex or Pi; Preferences › AI › *Write analysis cells*
  (`llm.analysis_cells`) has the AI write its reading of a result as a 🟢/⚠️ markdown cell;
  `ewald eval --baseline`/`--no-reference` measures what the API reference adds; `scope` and
  `negative` eval categories; code habit counts (own matplotlib, frame-by-frame compute loops,
  in-place writes) on every eval task; `RunInfo.thermostat` and a `check_run` note on stochastic
  thermostats (transport from Langevin or Andersen runs is biased low). Ask AI draws figures
  with ewald, tries new code on a few frames of a large trajectory first and writes "Not
  executed" for numbers that did not run.

- Lower resolution while playing (Preferences › 3D view › Performance › *Resolution while
  playing*, `viewport.play_resolution`): a playing trajectory is drawn into fewer pixels and
  stretched to the view, and is sharp again *Refine after* the last frame. Auto lowers it only
  when a full-resolution frame misses the target frame rate. `benchmarks/viewport.py --scales`
  times frame switches at each resolution.

- Results survive Run all (D108, #157): built-in steps' results are also kept by what they were
  computed from (the source files' size and modification time, the frame, the steps' settings
  and the files they name), so a notebook's Run all, which makes a new pipeline, gets them back
  instead of computing again; so do all-frames steps (`msd`, `@all_frames`). Up to 512 MiB in
  `ewald.result_store`; `pipe.share_results = False` or `EWALD_SHARED_RESULTS=0` turns it off.
  The frame index kept on disk now resumes a file that grew from its old last frame and is
  kept for remote files too.

- Every step takes `output="name"` (D106, #156): what it writes is then called
  "Coordination (name)", "coordination-rdf (name)", "CommonNeighborAnalysis.counts.FCC (name)",
  and what earlier steps wrote keeps its plain name, so two `CoordinationAnalysis` cutoffs, or
  CNA beside PTM, stay side by side. Verbs pass it on (`cna(pipe, output="b")` adds a second
  step instead of replacing the first). A step that replaces a property, attribute or table an
  earlier step wrote, with other values and without `output=`, warns once and says how to keep
  both; `Color`, `Selection`, the structure and Python steps are not warned about. Default
  names stay OVITO's; `ComputeProperty` and `GridDifference` keep their own `output` argument.

- Units as labels (D105, #155): tables, plot axes and attributes say what their numbers are in;
  the numbers themselves are never converted. `load(path, units="real")` (LAMMPS dump and data
  files) names the LAMMPS unit style when the file does not, and a dump's `ITEM: UNITS` is read;
  the style is the frame attribute `Units`, and without one lengths are Å and energies eV.
  `Table.units` and `data.units` hold the units, `plotstyle.axis_label(name, unit)` takes one.
  MSD, VACF, conductivity, F(q,t), non-Gaussian and site-hopping steps record their time axes
  in ps, or in frames when the time between frames is not known, and their diffusion
  coefficients as Å$^2$/ps or Å$^2$/frame.

- `data.with_structure(atoms)` (D103, #154): a step that changes the structure with ASE or
  pymatgen returns it instead of `DataCollection.from_ase(atoms)`, which lost the attributes and
  tables of the steps above. Attributes, tables, grids and surfaces are kept; per-atom
  properties and bonds too while the number of atoms is the same; when it changes, what the new
  structure does not carry is dropped with a warning that names it. The cell keeps its origin
  and types that are no element symbols keep their names. Takes an ASE `Atoms`, a pymatgen
  `Structure` or `Molecule`, or another `DataCollection`.
- The public API is pinned (D104, #154): `ewald api --signatures` prints every public name with
  its signature (`ewald.__all__`, modifier constructors, `ewald.plugin_api`, `render()`
  keywords, view settings), `tests/data/api/current.txt` is its snapshot, and a test compares
  the code with the API of the last release (`released.txt`): a removed name or parameter, a
  changed default or a moved positional parameter fails until the changelog names it
  (docs/developer/api-stability.md).
- Notebooks say which ewald saved them (D104, #154): the header of a `.py` notebook now starts
  with `version: "X.Y.Z"` as `.ipynb` and `.ewd` files already did, `Notebook.ewald_version` reads
  it, and a notebook saved by a newer ewald than the one running says so when it opens.

- Links from web pages: `ewald://open?location=...` opens a reader location (`aiida:…`, plugin
  schemes) after a confirmation, in the EWALD already running when there is one; the Windows
  installers and EWALD.app register the scheme, `ewald register-links` a pip install (#138).
- Freeze report: when the window stops responding for 5 s (Preferences › General › Report freezes
  after), every thread's stack goes to `freezes.log` in the settings folder; Help › Freeze log opens
  it. `ewald gpu` and Help › About show battery or mains, and the status bar warns when High
  performance was asked for but the 3D view got the integrated GPU (e.g. on battery) (#135).
- The AI chat side bar has a tab row mirroring the notebook tabs: either row switches both, and
  dots mark notebooks with a chat or an answer on its way (D94, #133).
- AI chat *History*: New chat keeps the old chat with the notebook (saved in `.ewd`), and History
  opens it again. History and New chat are icons in the chat tab row; the pick line sits above the
  input (D95, #133).

- Preferences › AI › Provider *OpenCode (ACP)*: Ask AI answered by the OpenCode coding agent
  (`opencode acp`, Agent Client Protocol) with OpenCode's own models and sign-in, a company's
  setup included; the only setting is the opencode command (`llm.command`). Its answers'
  python blocks become cells; OpenCode's edit/bash tools are switched off. (D92, #132)
- `load_table(path)` opens files without a structure as a `Table` for `show(t, y=...)`: a LAMMPS
  log or OSZICAR on its own, or a plain text table (whitespace or comma separated, named by a
  header line or a `#` comment such as `#! FIELDS ...`). `load()` on such a file names
  `load_table` and its columns instead of failing inside ASE. New notebooks import it. Eval task
  `research-oszicar`. (D84, #121)
- `SiteHopping(sites="density")` finds the sites in the run itself, as the maxima of the ions'
  time-averaged density (empty sites the ions visit included), and `min_stay` counts a hop only
  when the ion stays at the new site that long; the occupancy table carries the site positions.
  The AI hand-wrote both in 80-170 line notebooks. Eval task `research-li-sites`. (D84, #120)
- AI eval category `research`: long requests in Korean with several subtasks (Li D along x, y
  and z with the fit window and how much it moves; sp/sp2/sp3 fractions over six carbon
  densities with the bond cutoff; an NEB barrier and the energy used), graded per subtask. Every
  result now has a `score` (share of checks passed) and `code_lines` (code the model wrote), and
  the summary and `--compare` report both. (D84, #119)
- Code written the OVITO way or from the check_run tool's output reads the same numbers:
  `data.cell[...]` is OVITO's 3 x 4 cell matrix (read-only), `Table.attribute(name)`,
  `RunCheck.equilibrated_from_frame` and `finding["level"]`; new notebooks also import
  `export_file` and `snapshot`. The AI's cells failed on each of these in the eval suite. (D84, #118)
- `show(pipe, table=..., frame=[...])` and `y=[...]` compare frames or columns in one plot:
  over each other (default), `layout="offset"` (waterfall) or `layout="stack"` (one panel each,
  shared x); in the GUI drawn under the cell for now. (D82, D86, #108)
- `data.particles.count` and `data.particles.positions` work as in OVITO (read-only shortcuts for
  `data.count` and `data.positions`): the AI wrote them in 11 of 69 eval tasks. (D84, #116)
- NumPy `.npz` trajectories are read and written built in (`positions`, `types`/`numbers`, `cell`,
  per-atom and per-frame arrays such as `forces` and `energies`; group "npz"). (D78, #100)
- Windows online installer `ewald-X.Y.Z-win64-online-setup.exe`: a private Python into which setup
  pip-installs ewald and its dependencies, so plugins and packages install as in any Python; an
  NVIDIA GPU checkbox adds CuPy. The offline installers stay. (D79, #101)
- GPU compute installs from the app: Preferences › Compute › Optional components › Install (or
  `ewald gpu --install`) pip-installs CuPy with the CUDA 12 libraries, also into the Windows
  standalone app's add-on folder; only the NVIDIA driver is needed. (D80, #102)
- `MeanSquaredDisplacement` writes the per-atom property `MSD`, and `ExpressionSelection(expression,
  top=n, by=...)` keeps the n particles with the largest value, so "the paths of the 5 Li with the
  largest MSD" is three steps; Ask AI gets the recipe and a new eval task (`li-top-msd-paths`).
  Expression names drop characters a name cannot hold (`SqDispAverage`). (#105)
- `MeanSquaredDisplacement` and `IonicConductivity` take `fit_time=(t0, t1)`, so runs of different
  length fit the same lag times; the MSD writes the fitted window as `.fit_start`/`.fit_end`. (D84, #110)
- Ask AI's `search_api` tool finds the step, function or recipe for a job and returns its whole
  docstring; the system prompt asks for steps before hand-written code and for how much a number
  moves with each analysis choice. Plugins offer functions to cells and to the AI with
  `@api_function`. (D84, #111, #112)
- Ask AI's questions carry the steps and functions of ewald that match their words (signature and
  first sentence, paths and file names left out), so the model starts from them rather than from
  its own code; Preferences › Notebook › Show the AI related steps (`llm.related_steps`). (D84, #114)
- With permission to run cells, Ask AI works as a coding agent: it is offered only the cell tools,
  `search_api`, `python_api`, `render_image`, `get_view`, `describe_trajectory`,
  `describe_selection`, `check_run` and plugin tools, and computes everything in cells it writes
  and runs; without that permission it keeps every tool. (D85, #115)
- `sensitivity(pipe, step, parameter, values, attributes)` tries each value of a step's parameter
  (a fit window, a cutoff) and returns the step's results per value with their relative spread;
  Ask AI is told to use it when it reports how a number depends on a choice. (D84, #113)

### Changed

- Steps name the attributes they write "<StepName>.<output>" after their class (D140):
  `WignerSeitz.*` is now `WignerSeitzAnalysis.*`, `Voronoi.*` `VoronoiAnalysis.*`,
  `SelectExpression.num_selected` `ExpressionSelection.num_selected`, `NEB.*` (of
  `NebEnergyProfile`) `NebEnergyProfile.*`, `Phonon.*` (of `PhononMode`) `PhononMode.*`, and
  `CalculateDisplacements`' `MSD` `CalculateDisplacements.msd`. The old names still read, in
  `data.attributes`, selection expressions and text overlays, with a DeprecationWarning;
  **deprecated**, they stop working in 0.4. The NEB reader's `NEB.Source` keeps its name.
- MSD and the other trajectory steps (VACF from positions, NonGaussianParameter, Van Hove,
  SelfIntermediateScattering, IonicConductivity, trajectory lines, ...) unwrap with a LAMMPS
  dump's image flags `ix iy iz` when the dump has them, exactly however far apart the stored
  frames are, and take `xu yu zu` as they are (D139); minimum image between frames stays the
  fallback. The batch position reader (`read_positions`) reads the flags in the same pass.
  `ewald.kernels.unwrap(..., images=)` and `unwrap_images` do it for arrays.
- A LAMMPS dump of `xu yu zu` gives frames a 'Periodic Image' of zeros (they are unwrapped), and
  `ix iy iz` next to them no longer shift them a second time in `UnwrapTrajectories`.
- `run_info` of a LAMMPS dump with `ITEM: TIME` takes the mean time between all frames, not the
  first two, and with `fix dt/reset` and no time in the files gives no `time_per_frame` instead
  of steps times the initial time step (D139).
- The melting recipe and the PTM/CNA docs say not to read melting from FCC fractions (they fall
  on thermal noise from 800 K in a superheated Cu crystal) and point to the volume jump or
  `LindemannIndex` (D139).

- Averaging g(r) over a trajectory is 5 to 25 times faster (D134): `TimeAveraging("table:coordination-rdf")`
  under `CoordinationAnalysis` reads the file's positions in large pieces and counts the pairs
  of every frame in one compiled loop on every core, with no pair list (`ewald.kernels.rdf_frames`),
  when the steps above leave the atoms as they are and the cutoff is within half the cell. In the
  cloud container (4 cores): XDATCAR of 200 atoms x 20000 frames, cutoff 6 A, 61 s before, 2.2 s
  now; LAMMPS dump of 4000 atoms x 1000 frames 12.5 s, now 2.6 s. The table and the
  `TimeAveraging.first_*` numbers are the same to 1e-13. Other cases (a GPU run, a step that
  removes or moves atoms, a cutoff beyond half the cell, frames of more than 200k atoms) run
  frame by frame as before.
- The neighbor search of small cells is compiled (D134): `find_pairs(..., method="auto")` on the
  CPU visits every pair in a numba loop when the cell is under three cutoffs wide or holds fewer
  than 256 atoms (most ab initio MD cells), where it used numpy array code before (200 atoms,
  cutoff 6 A: 3.4 ms, now 0.6 ms a frame). Every step that searches neighbors per frame gains
  (CoordinationAnalysis, CreateBonds, structure identification). `method="brute"` is still the
  array code. `Cell.perpendicular_widths` takes 6 us instead of 50.
- Three slow analyses over a whole trajectory are faster (D138; 4 cores, LAMMPS dump of 4000
  atoms x 1000 frames / XDATCAR of 200 atoms x 20000 frames): `SelfIntermediateScattering`
  8.2 / 9.9 s, now 1.5 / 1.7 s; `NonGaussianParameter` 15.8 / 14.4 s, now 1.3 s; the averaged
  bond-angle histogram (`CreateBonds`, `BondAngleDistribution`, `TimeAveraging("table:bond-angle-distr")`)
  32 / 48 s, now 12 / 3.7 s. On the CPU the scattering function computes its phases in a compiled
  loop, transforms on every core and inverts the summed power spectrum once per q; the
  displacement moments are a compiled loop over the time origins; `bond_angles` is compiled
  (the same angles in the same order; a single frame of 160000 angles 23 ms, now 2 ms); and with
  a uniform bond cutoff of at most half the cell, up to 2048 atoms and no partition, the
  averaged histogram comes from one compiled loop over all frames, read from the file in large
  pieces (checked against the pipeline's own first frame; anything else goes frame by frame as
  before). GPU runs and installs without numba use the array code as before; results agree to
  rounding.
- The window starts a little sooner (D135; `benchmarks/startup.py` in the Linux container, medians
  of six runs: `MainWindow()` returns after 2.03 s instead of 2.33 s, the 3D view is built at
  2.36 s instead of 2.50 s, the console at 2.64 s instead of 2.88 s, and `import ewald.gui.app`
  takes 0.44 s instead of 0.57 s). `import matplotlib.pyplot` runs on the thread that imports
  the 3D view's modules, no longer on the GUI thread before the window is built; another
  thread's first import of a matplotlib module waits until it is in. The View tab's cards are
  built when the tab is first shown. The Python console is built when its modules have been
  imported (on a thread) and the 3D view stands; before, it waited for the import thread on the
  GUI thread right after the window's first paint. `scipy.spatial` is imported when a
  non-periodic nearest-neighbor query needs it, which also takes 0.15 s off `import ewald.modifiers`.
- A large OUTCAR opens again without being searched (D134): what the search for its ionic steps
  found (where each step's lattice, positions and magnetic moments start, its energies, pressure
  and stress) is kept in the cache folder next to the frame indexes of dumps and XDATCARs, for
  files of 32 MB or more, under the file's size and modification time. A 139 MB OUTCAR of 40000
  steps opens in 0.25-0.3 s instead of 5.2-5.9 s the second time; one VASP has appended to is
  searched only from where the kept part ends; `EWALD_INDEX_CACHE=0` turns it off. The first
  open and vasprun.xml are as before.
- Trajectory steps keep reading the file in large pieces below more steps (D134):
  `UnwrapTrajectories` above MSD, VACF, IonicConductivity and the other all-frames steps no longer
  sends every frame through the pipeline; the file is read in pieces and unwrapped as the step
  does it, images counted from frame 0 in each frame's cell (XDATCAR of 200 atoms x 20000
  frames, Unwrap then `MeanSquaredDisplacement(unwrapped=True)`: 7.0 s, now 1.9 s). The analysis
  steps that only add results count as `reads_only` now: CoordinationAnalysis, CreateBonds,
  CommonNeighborAnalysis, PolyhedralTemplateMatching, VoronoiAnalysis, CentroSymmetry,
  SteinhardtOrderParameters, AcklandJones, ChillPlus, IdentifyDiamond, ClusterAnalysis,
  ColorCoding, the bond angle and length distributions, SpatialBinning, ReduceProperty,
  StructureFactor, PowderDiffraction, FindRings and CalculateDisplacements.

- Preferences › AI › Write analysis cells (`llm.analysis_cells`) is on by default (D130): Ask AI writes
  its reading of a result as a 🟢/⚠️ markdown cell under the cell that made it.
- `paint`, `hide`, `isolate`, `fade` and `resize` called without the frame's data
  (`pipe.add(hide("..."))`) say that they belong in an `[each frame]` cell, with an example;
  `data["ParticleType"]` names "Particle Type" as the Python spelling; an expression with
  HTML-escaped `&lt;`/`&gt;`/`&amp;` (as models sometimes write them) reads as `<`, `>`, `&`.
- The table `load_table` makes of a LAMMPS log or OSZICAR starts with `Time` (ps) when the time
  step is known, so `t.x` and `show(t, y=...)` run against time; `t["Step"]` is still there.
- `check_run` fits the energy drift over the equilibrated part, so a hot start no longer reads
  as drift.
- `ewald.io.thermo.read_thermo(path)` no longer guesses: the simulation code that names the file
  (its `thermo` names, its `files` or its `detect`, e.g. a LAMMPS log of any name that starts
  with `LAMMPS (`) reads it, otherwise it raises ValueError; `load_table` then reads the file as a
  plain text table as before.
- `vacf(pipe)` takes the run's time per frame for every code and unit style, not only VASP and
  LAMMPS `metal`; from velocities in Å/fs (`vaspout.h5`, real units) its diffusion coefficient
  is in Å$^2$/fs (it was the same numbers integrated over ps and taken as Å$^2$/ps, 1000x off).
- `ewald.load` (and `ewald.plugin_api.load`) shows `import_file`'s parameters,
  `load(path, format=None, frames=None, **kwargs)`, instead of `(path, *args, **kwargs)`:
  parameter `*args` removed; nothing positional past `format` was ever taken.
- The color rule of a frame is `data.color_rule`, no longer `data.attributes["Color.rule"]`
  (attributes hold results; `ewald.color_rule.rule(data)` reads it as before, and a rule a
  plugin still writes as the attribute is read too).
- The `frames` keyword of `load()` is now its frame selection: a reader option named `frames`
  (other than the phonon readers' own) is no longer passed to the reader.
- The type legend (D127): `type_legend=True` writes the types' names in bold in their colors on
  a quiet panel, without the round swatches, and the 3D view shows it too.
- A low Plots panel (D126) keeps one row of controls, with Save plot…, Clear and the histogram
  chooser under ⋯, and draws its screen font smaller so the axis titles fit.
- Ctrl+K (D125): the typed letters are highlighted, the menu path and the shortcut sit at the
  right of each row, and steps and commands are listed under their own headers.
- AI chat (D124): the chips and cell links of a tool wrap instead of being cut off, a failed
  cell reads "✗ Cell 5 failed: KeyError", and lists are indented by 16 px.
- Keyboard and small targets (D122): a button focused with Tab shows an accent border (a click
  does not leave one), the activity bar's buttons are in the Tab order and a tab's close button
  is 24 px. Links use the theme's accent color and the Paper theme's hover shade is darker
  (D121). Preferences puts OK, Cancel and Apply in the platform's order, plugin names keep
  acronyms in capitals ("QE code"), the toolbar's Save button shows its name, and a long
  output's scrolled box takes the mouse wheel only in the current cell (D123).
- Start screen (D120): the welcome text lists example files to open at once, and the empty
  structure view's chips are dimmed.
- Panel tabs (D119): the tools are underlined tabs and the plots you opened are pills. A narrow
  group uses short names ("Console", "Data") and lists the tabs that do not fit under "+N";
  names are no longer cut to "Py…".
- Step cells (D118) show only the arguments that differ from the defaults, with a count of
  the rest ("time_per_frame=0.01 · 10 defaults"; hover for all), and what the step did as
  chips that wrap; the result text is no longer cut off in a narrow notebook.
- A failed cell says the cause first (D117): the exception and the cell's line, with the
  traceback folded behind "Traceback (N lines)", Copy and "Ask AI to fix". Run all that stops
  at an error says so under the cell ("Run stopped at cell 3. 4 cells below did not run.")
  with "Run from here", and a `show()` that failed no longer leaves an empty plot card.
- Narrow windows (D116): with the AI chat, the notebook and the structure view open the window
  now fits a 1280 px wide screen (it needed 1459 px). The timeline, the bar over the cells, the
  plot bar and the Render page's view bar fold their least needed controls when narrow (the
  timeline's speed, stride and loop, and Render's Fit and Reset frame, behind a "more"
  button), and the Render settings column is no longer cut off on the right.
- Ctrl+B shows or hides the notebook side bar and Ctrl+Alt+B the AI chat (also Ctrl+J).
  Closing a side bar gives its room to the structure view and it opens again at its own width.

- `StructureFactor(method="direct")` and the powder pattern go through the atoms in chunks
  and compute only the part of each reciprocal plane inside `q_max`, with the same numbers:
  100k atoms, x-ray, `q_max=10`: 96 s and 3.0 GB, now 67 s and 1.9 GB.
- All-frames steps (MeanSquaredDisplacement, VACF, ...) below selection steps (SelectType,
  ExpressionSelection, Invert/Clear/ExpandSelection, Slice with `select=True`) read the
  positions straight from the file in a few pieces, as without them, and analyses separated
  by a selection step share one read (`selects_only`; 200 atoms x 5000 frames: 31.7 s, now 0.5 s).
- Load session asks before running code also for steps nested in another step's settings and
  lists the steps; `load_session` puts their warnings in `Session.warnings`. The GUI's answer
  about an SSH host the AI named holds for the window, new chats included.

- Faster: `import ewald` no longer imports numba (its kernels compile on first use,
  `ewald.numba_guard.lazy_jit`); all-frames steps over an OUTCAR read the positions of many ionic
  steps in one parser call (`msd` of 200 atoms x 3000 steps 6.8 s, now 0.3 s); `kernels.unwrap`
  runs on every core (4000 atoms x 1000 frames 0.37 s, now 0.07 s).
- Plot axes of time series read "Time (ps)" or "Time (frames)" instead of "Time", the Arrhenius
  plot "$D$ (Å$^2$/ps)", and lengths, energies and q follow the frame's unit system ("$r$ (nm)"
  for a `nano` dump) (D105, #155). `views.compare_data` series are now
  `(label, x, values, column, units)`.
- A `.py` notebook saved by ewald always has the comment header now (it holds the version), also
  a notebook without viewer state or data links, which used to be saved as the bare cells
  (#154). The file still runs as a plain script.
- Plugin API: `Workflow(...)` takes the fields of a step added in #145 (`uuid`, `inputs`, `shape`,
  `files`, `extras`) before `label`, so positional arguments after `scalars` moved; pass the
  fields of a `Workflow` by keyword (found by the API snapshot, #154).
- Frame indices mean one thing everywhere (D102, #153): `pipe.source_frame(i)` and
  `ctx.source_frame(i)` take the indices `pipe.compute(i)` takes and raise IndexError out of range
  (`source_frame(999)` on 10 frames gave frame 9); `pipe.frames(start, stop, step)` counts as a slice
  (`pipe.frames(-2)` is the last two frames, it yielded 12 of 10); `frame_offset` of `AtomicStrain`
  and `WignerSeitzAnalysis` raises when it leaves the trajectory (frame 0 with `-1` took the last
  frame); `kernels.trajectory_msd/vacf/rdf`, the `compute_msd` AI tool and
  `MeanSquaredDisplacement(start=, stop=)` clip a `stop` past the end and count a negative `start`
  from the end (they read frames twice).
- `render()`, `pipe.render()`, `snapshot()` and `render_animation()` raise TypeError for a keyword
  no renderer knows, on every renderer and before any work; the ray tracer and vector files ignored
  them. They take the 3D view's names for one picture (`cell=False`, `colors=`, `radii=`, ...).
  `ewald.display.options` refuses a key that is neither an option nor a render keyword (#153).
- Reader keywords are checked before the file is opened: `load(path, typemap=...)` names the
  reader's keywords and the one meant. The cube, CHGCAR/LOCPOT and XTC/TRR/DCD readers no longer
  drop keywords they do not take, so `type_map` on such a file (also `ewald ... --type-map` and
  `LoadTrajectory(type_map=...)`) is an error, as it was for ASE formats (#153).
- Setting a misspelt setting on a modifier (`m.cutof = 3`) raises AttributeError with the setting
  meant; `pipe.add(CoordinationAnalysis)` (the class), a Python step that returns something other
  than a DataCollection or None, and `pipe.modifiers = step` raise at once (#153).


- Long notebooks open fast: only the cells of the first screens are built when a notebook
  opens; the others are built as they scroll into view. Cell menus are filled when they open
  and the hidden View tab rebuilds its cards when it is shown. The tutorial notebook plus 200
  cells: 1.8 s, now 0.36 s; the ran tutorial saved as `.ipynb` with its plots: 0.56 s, now
  0.37 s (container) (D107, #158).
- MSD, VACF and the other all-frames analyses read a LAMMPS dump's positions straight from the
  file, like an XDATCAR's (#151), with each frame's atoms sorted by id: `msd` over 4000 atoms x
  1000 frames 2.1 s, now 1.8 s (container) (D107, #158).
- Playback with a time series in front no longer draws the plot on every frame: the
  current-frame marker is drawn over the picture kept from the last drawing (with the tutorial
  notebook's energy plot in front: 138 ms per frame until idle, now 98 ms), and a per-frame
  histogram finds its axis limits from its bars (#152).
- MSD, VACF and the other all-frames analyses read an XDATCAR's positions straight from the file
  when no step above them changes the particles: the atom lines of 32 MB of file at a time go to
  the compiled parser in one call instead of one frame at a time through the pipeline. `msd` over
  a 200-atom, 20000-frame XDATCAR: 5.8 s, now 2.5 s (container). Readers can offer the same
  through `read_positions` (#151).
- Notebook edits are immediate: adding, deleting, moving a cell, undo and cells the AI writes
  keep the widgets and plots of the cells that did not change instead of building all of them
  again (a new cell in the tutorial notebook with four plots: 0.75 s, now 0.01 s) (#150).
- Analyses over a whole trajectory are faster: XDATCAR and OUTCAR atom tables go through the
  compiled parser, `MeanSquaredDisplacement` computes its total, per-type, per-axis and
  per-particle values in one pass on every core, and steps added one after the other (`msd`,
  then `vacf`, van Hove, site hopping) read the file once. For a 200-atom, 20000-frame XDATCAR
  `msd` went from 7.8 to 4.5 s and `vacf` after it from 18 to 1.2 s. Plugins and scripts get
  `ctx.input_frames(frames)` for such sweeps (#149).
- Playback with a notebook's plots open is lighter: a plot in a tab behind another one is drawn
  when its tab is shown instead of on every frame, and a frame that changes nothing on a plot (no
  pick, the same table) no longer repaints its canvas. The tutorial notebook with four plots
  open took 177 ms per frame until the window was idle and takes about 100 ms (container) (#148).
- `imageio-ffmpeg` (MP4/AVI/MOV export) and `mcp` (`ewald mcp`) are no longer installed by
  `pip install ewald`: use the `movie` and `mcp` extras, or `[all]`. The apps still bundle both,
  and Preferences › Compute › Optional components installs the ffmpeg (D98, #143).
- The `gui` extra installs `PySide6-Essentials` instead of the `PySide6` metapackage: the Addons,
  WebEngine and Pdf wheels (about 450 MB, 3 distributions) were never imported, and ovito pins
  `PySide6-Essentials` too, so `[gui,ovito]` no longer mixes two Qt versions.
- Opening a big LAMMPS dump, XDATCAR or extxyz file again skips the frame scan: the index of local
  files of 32 MB or more is kept in the cache folder while the file is unchanged (340 MB XDATCAR
  3.9 s -> 0.02 s; `EWALD_INDEX_CACHE=0` turns it off) (D96, #137).
- A new trajectory frame's 3D scene (atoms, bonds, polyhedra) is built on the compute worker, so the
  window stays responsive while big frames change; the GUI thread only adds the actors and draws
  (D96, #136).
- `FindRings` leaves out chains that close only through the periodic boundary (counted in
  `FindRings.periodic_rings`; `periodic_rings=True` keeps them, as OVITO does). (D84, #110)
- Step cells are edited in Python only: the *Form* button and its generated parameter form are
  gone; a new step and View › Edit step open the cell's code. (D83, #107)
- The Windows standalone app is one build, `ewald-X.Y.Z-win64-setup.exe` / `-portable.zip`; the
  separate GPU build (about 1.8 GB per file) is gone, since GPU compute now installs from the app.
  The app bundles the whole standard library, so packages pip installs later find what they
  import. (D80, #102)
- `pymatgen` is a required dependency (also bundled in the standalone apps): `to_pymatgen()`,
  `from_pymatgen()` and bond-valence oxidation states for ionic radii always work. (D79, #101)

- OPTIMADE structure databases are built in (group "optimade"): `load("optimade:mp/mp-149")`,
  `ewald.optimade.search`, the OPTIMADE side bar, the read-only AI tool `optimade_search`,
  Preferences › OPTIMADE (settings kept) and the new `ewald optimade search|databases`. They were the
  `ewald-optimade` plugin, which an older install no longer loads; `ewald-optimade` 0.2 only
  re-exports `ewald.optimade`. (D78, #100)

### Fixed

- A LAMMPS dump with an `element` column is read frame by frame about ten times faster (104,000
  atoms: 100 ms a frame, now 9.5 ms; 6,656 atoms: 7.1 ms, now 0.9 ms). The element words went to
  the compiled number parser, which then rejected every row and left the frame to `np.loadtxt`
  and a Python split; they are now cut out by the parser itself, as in extended XYZ files.

- On Python 3.14 an all-frames Python step (or a step above one) whose code has a constant slice
  such as `x[:, 2]` kept its old result after a variable it reads had changed. Python steps whose
  code cannot be read at all now run again rather than count as unchanged.
- `ewald.workflow.find` names today's weekday in English whatever the locale.
- `render(bonds=True)` draws the automatic covalent bonds, as `view(bonds=True)` does (it was a
  1 Å cutoff).
- `load(path, index=0)` says to use `frames=` instead of ASE's "multiple values for keyword
  argument 'index'"; `Frame | 1.5` in an expression explains `&`/`|`.
- The warning that a step replaced an earlier step's result is also checked on the frames a
  trajectory step reads, not only on the frame shown.
- `WrapAtoms` keeps a 'Periodic Image' particle property consistent with the positions it moves.
- `check_run` of a `fix dt/reset` run gave the equilibration time as steps times the initial time
  step; it reads the log's `Time` column now (a 1 keV cascade: 1.23 ps, not 2.2 ps).

- An `ewald://` link or Open location naming a whole run (`simagent:<WorkGraph>`) opens it as the
  Workflows side bar does, a notebook with every step, instead of the one result the reader
  loads; a work-function WorkGraph opened as its bulk step only (D137).

- Reading small frames used every core without being faster: numba's cache on disk does not
  distinguish a function compiled with and without `parallel`, so the atom-table parser's serial
  version (tables up to 20000 rows) was the parallel one whenever that had been cached first, and
  its threads kept spinning between the thousands of small reads of a trajectory analysis (an
  averaged g(r) of a 200-atom XDATCAR: 32 s of CPU time in 9 s). `lazy_jit` now compiles each
  version under a name of its own (`ewald/numba_guard.py`).

- Found by repeating analyses from papers on fresh LAMMPS runs (LJ argon, Cu EAM, a 1 keV Cu
  cascade; `tests/test_lammps_paper_runs.py`):
  - `WignerSeitzAnalysis` in its default output (the reference sites) gave every frame the
    reference frame's `Time`, `Timestep` and thermo columns, so defect counts against time all
    fell on t = 0. The frame's own global values are kept now, as in OVITO.
  - `unwrapped=True` of `MeanSquaredDisplacement`, `NonGaussianParameter`,
    `SelfIntermediateScattering`, `VanHoveCorrelation` and `IonicConductivity` on wrapped
    positions (a LAMMPS dump's `x y z` with `ix iy iz`) took every boundary crossing as a jump of a
    box length (D of an LJ liquid 1.6 times too large). Positions that jump across the cell
    between frames are unwrapped anyway, with a warning.
  - `run_info`/`check_run` read a LAMMPS input that equilibrates under `fix nvt`, `unfix`-es it
    and dumps a `fix nve` run as NVT (Ask AI then told the user the run was NVT). The fixes in
    force during the dumped run count now.
  - A LAMMPS log with `reset_timestep 0` between runs gave frames of the later run values of the
    earlier one at the same step (step 0 of production kept `E_pair` of the starting lattice).
    A step lower than the one before starts the table over from there.
  - `PowderDiffraction`'s peak table named a peak of a thermally displaced supercell after a
    nearly absent reflection at the same 2-theta ((10 2 2) for (6 6 6) of 6x6x6 Cu) and counted
    those reflections in `Multiplicity` (30 instead of 8). Only reflections that carry the peak
    count and name it now.
- `show(pipe, table=result)` with the `Table` a verb returned plots that result instead of raising
  `TypeError: unhashable type: 'Table'` (seen in the 2026-12-11 eval runs).
- Atoms hidden with `hide`/`isolate` (Transparency 1) take both halves of their bonds with them, so
  visible neighbours keep no stubs pointing at nothing, and a type whose atoms are all hidden (or
  whose view `transparency` is 1) leaves the type legend, in every renderer and both viewports.
- Wrapped trajectory paths (`unwrapped=False`) are cut at the cell faces, as OVITO does, instead
  of breaking with a gap where a step crosses the cell; tubes end flat there.
- SVG/PDF paint trajectory tubes and lines in short pieces at their own depths, so a path that runs
  behind an atom no longer covers it.
- The ray tracer (CPU and GPU) draws unlit meshes (`SurfaceMesh.lit=False`, grid slices) in their
  own colors without light, shadows or ambient occlusion, as the other renderers do.
- Closing a notebook frees its IPython shell and the data in its namespace: IPython's exit hook kept
  every shell alive until quit, then cleared and garbage-collected each one, so quitting after many
  notebooks took long.
- `fig.tight_layout()` after a color bar no longer fails in notebook cells ("Colorbar layout of
  new layout engine not compatible"): the notebook plot style keeps its constrained layout.

- The vector (SVG/PDF) renderer and the ray tracer no longer produce NaN when a camera's `up`
  lies along the view direction; they, the overlays and the Render frame share one camera basis
  (`ewald.camera.basis`).
- The Plugins side bar listed what an installed plugin adds to workflow sources and simulation
  codes under no kind (`k.rstrip("s")` gave `workflow` and `code`); the kinds now come from one
  `plugins.PLUGIN_KINDS` table that also drives the entry point groups and `ewald plugins`.

- In the standalone app, the Modifier Forge's Verify, a notebook kernel on "This Python" and the
  OpenGL probe started `ewald-gui.exe` as if it were Python; they now start the console launcher
  `ewald.exe`, as plugin installs did (`ewald.interpreter.python_executable`).

- A step that reads a file its settings name kept its old output after the file changed, while
  the frame cache held it; the cache now keys such a step by the file's size and time too, as
  the result store did (`ewald.pipeline.KEYS_STAMP_FILES` tells plugins, which may then set
  `cacheable`).

- A new notebook made right after the window opened (File › New notebook, or opening a structure
  file) could import IPython at the same time as the 3D view's modules loading in the background,
  leaving IPython half-imported: every cell then failed with "module 'IPython' has no attribute
  'core'" until a restart. The new notebook now waits for those modules first, as running a cell
  already did.

- Every renderer takes the same scene keywords, from one list (`ewald.scene.SceneOptions`, D111):
  the ray tracer now draws `cell_width` and vector files `cell_radius`, which they used to accept
  and drop. `render.build_scene`, `raytrace.scene_from_data` and `vector.render_vector` take
  these keywords as `**options` and still refuse a name they do not know.

- The window no longer freezes while a cell computes the same pipeline: the phonon mode click,
  View › Redraw from scratch, Export movie and view cells of another pipeline give up after a
  second (and say so) instead of waiting for the cell; Export data runs on a worker with Cancel.
- Closing the window interrupts running cells and stops Ask AI answers on their way, so it no
  longer hangs on a cell or ends in a crash when an answer was still calling into the window; a
  cancelled SSH connect still running at exit no longer crashes it either.
- Parallel numba kernels started from two threads at once (the compute worker, a cell, a file
  read) no longer end the process on numba's `workqueue` threading layer, the fallback where
  OpenMP and TBB are missing (`ewald.numba_guard`).
- Ask AI: a plugin tool that changes a step's settings without a cell is undone like one that
  adds or removes steps; `export_file` no longer writes into settings and start-up folders that
  have no leading dot (`%APPDATA%`, `~/Library/LaunchAgents`, ewald's config folder) or onto
  Windows network shares, and `load_structure` asks before opening a network share.
- Movies: ffmpeg starts without a console window on Windows, and a failing ffmpeg shows its own
  message instead of a broken pipe.
- The fallback secrets file (`credentials.json`) is written through a temporary file, so a crash
  or a full disk never loses the secrets already saved; `.ewd` files unpack names Windows refuses
  (`a:b.xyz`) under valid names, stream their files, and are refused above 8 GB.

- Library defects found by a design review (D102, #153):
  - MSD, VACF, `@all_frames` and the other all-frames results below a Python step were reused
    after a variable the step reads had changed (the probe: MSD 0.838 where 18.5 A^2 was right).
    A Python step now counts with what its function computes from: its code, defaults, closure,
    the globals it and its helpers read, objects by their attributes and arrays by content (a
    large read-only array by identity). What cannot be read (a random generator, an open file, a
    pipeline) counts by identity, and so does a step that changes what it reads (it appends to
    a list). A fingerprint that takes over 50 ms warns once and says how to avoid it.
  - `load()` answered a wrong reader keyword or format with "holds no structure, it is a table";
    the hint is given only when the file fails as a structure by itself.
  - A verb that fails (`rdf(pipe, cutoff=40)` out of memory, a cancelled run) takes its step out
    of the pipeline again; every later `compute` failed the same way.
  - `data["Coord"]`, `data.tables["rdf"]`, `data.attributes[...]`, `table["g"]` and
    `show(pipe, y="g")` name what exists and the closest match instead of a bare KeyError;
    `data["Position.Z"]` says how to take a column in Python.
  - Expressions take OVITO's `&&` and `||`; `=` for `==` and `a < 5 | b > 11` without parentheses
    say what to write instead. The Data inspector's filter shows such messages unmangled.
  - `search_api` (the reference search of Ask AI) finds entries by the words a researcher uses
    (`supercell` finds `Replicate`, `write POSCAR` finds `export_file`, `make a movie` finds
    `render_animation`, which the reference now lists) and reads Korean terms of the field
    (`배위수 분포`); it returned nothing for them.
  - A cutoff beyond the cell (`rdf(pipe, cutoff=40)` on 108 atoms) asked for 24 GiB: the periodic
    image search lists only pairs that start in the cell, and a pair list or partial g(r) that
    cannot fit into memory is refused before it is allocated, with the cutoff that would fit
    (`ewald.backend.MEMORY_BUDGET` sets the limit). An unknown device name lists the valid ones.


- State that was tracked by scattered flags lost transitions (#147). A run asked for while cells
  run no longer vanishes: Shift+Enter says the notebook is busy, and the AI's `run_cell` gets an
  error instead of the cell's old result. Closing a notebook tab interrupts its running cells,
  and the chat's Stop interrupts the cell its `run_cell` waits for. Live reload reads the growing
  file under the pipeline's compute lock (it raced the frame being computed). Open files on an
  SSH host reconnect after the connection dropped (sleep, network change), and a host out of
  reach no longer holds up the others. Smaller ones: the "Computing" note after a cancelled
  frame, refines during playback or behind another tab, a structure tab made while playing, the
  AI chat taking a question before the last answer was shown, a kernel without ewald giving its
  install hint only once and leaking its temp folder after a crash, OpenCode requests waiting
  forever after an agent restart, the prompt after a stopped OpenCode answer, and a cancelled
  pip row that kept spinning.
- Trajectory tubes no longer leave dots behind: a redraw of the 3D view removes every actor the last
  scene added (the tubes' round caps stayed). View › Redraw from scratch (F5) forgets cached frames,
  step results and bonds and draws the view anew; wrapped trajectory paths break where they cross the
  cell (#146).
- Opening a sim-agent job or another file on an SSH host no longer freezes the window for a
  minute when the host is out of reach: the new notebook's `check_run` cell is left out for remote
  files (run it in a cell), local run files are read on a worker, and workflows are described on
  a worker with Cancel. After an update, numba compiles its kernels in a separate Python process
  instead of holding the window's GIL. SSH connects on the GUI thread now fail the tests (#144).
- The 3D view's modules, imported on a thread since #140, could meet another thread importing
  matplotlib, pyvista or IPython (a cell, the console, an early view) and leave one of them
  half-initialized ("partially initialized module", "cannot import name 'global_theme'"), so
  the view or the cells failed until a restart. matplotlib is imported first and the others wait (#144).
- Closing the window or pressing *Restart now* while the Plugins side bar's pip/uv still ran
  printed "QProcess: Destroyed while process is still running" and a `_pip_done` traceback; Quit
  now asks first and stops pip cleanly (#142).
- The window no longer freezes for seconds right after a cold start (seen as a freeze when
  maximizing it on Windows): pyvistaqt and VTK are imported on a thread and the 3D view is built
  when they are in (#140).
- "Plot bands" in a workflow notebook (relax, scf and bands loaded, `pipe` the relaxation) could
  draw the relaxation's k-mesh eigenvalues as a band structure. A VASP run on a uniform k-mesh
  (Gamma, Monkhorst-Pack, automatic) no longer gets a `Bands` table (`ElectronicStructure.kmesh`;
  `show(..., table="Bands")` says to open the band-structure step), and the notebook Ask AI gets
  ends with what each pipeline variable holds (path, what a workflow path opened through the new
  `FrameReader.opened`, DOS, band path or k-mesh), with a note to use the step the user names.
  Eval tasks `nb-workflow-bands`, `nb-workflow-scf-dos`. (#134)
- Picking a saved AI connection brings back its own API key too (each keeps a copy in the keychain),
  and Saved connections is now the first section of Preferences › AI. (D93, #132)
- Reading a file over SSH while another thread used the same connection (the GUI's compute
  worker and the Remotes side bar, say) could break the SFTP session with "Garbage packet
  received": every SFTP call now holds the connection lock, and a broken session is reopened on
  the same SSH connection and the call retried once. Double-clicking a computer in the Remotes
  side bar no longer raises an AttributeError. (#128)

## [0.2.0] - 2026-10-28

The first public release. 0.1.0 below was prepared in the private repository and never tagged,
so this release also carries everything listed there.

### Added

- The standalone Windows and macOS apps install pip plugins from the Plugins side bar: they bundle
  pip, `ewald.exe` runs `-m pip` like python, and plugins go into the app's data folder with the
  bundled packages kept as they are. Without git, GitHub plugins are fetched as zip archives. (D76)

- The notebook shows which cell runs and which wait: a tinted card with an accent border, a stop
  button with a turning ring and the elapsed time on the running cell, a dashed border and `*` on
  waiting ones, a chip beside Interrupt ("Cell 3 · 2.8 s · 2 waiting") that jumps to it, a play
  icon on the notebook's tab, and `python.follow_running` to scroll along (D72). Before, a cell that ran longer than 0.1 s lost its `*`.
  `Notebook.on_cell(cell, running)` reports each cell's start and end. (#84)

- Laptops with two GPUs: Preferences › 3D view › GPU for the 3D view (`viewport.gpu`), `EWALD_GPU`
  and `ewald gpu [--prefer high-performance]` move the 3D view to the NVIDIA/AMD GPU (the Windows
  Graphics settings choice for this Python, PRIME offload on Linux); About lists the GPUs and says
  when the view draws on the integrated one; OpenCL prefers a discrete GPU.
- `ewald eval --category study`: whole analyses from one sentence (activation energy from a series
  of MD runs with a trap in it, the Li diffusion path, a paragraph for a paper, a follow-up
  question, wrong premises), on synthetic VASP MD series (`ewald.llm.eval_data`) and the LLZO data.
- `MeanSquaredDisplacement(by_axis=True)`: the MSD along x, y and z and 1D diffusion coefficients;
  the AI's `compute_msd` reports how the MSD splits over the axes.
- New notebooks import `rdf, msd, vacf, sq, xrd, load_runs, check_run, run_info, arrhenius`.
- `Arrhenius.plot()` and `.savefig(path)`, `arrhenius({T: D})`; `runs["500"]` finds the run
  labelled "T500". (#73)
- Every color argument (view settings, steps, overlays, step forms) takes the same forms through
  `ewald.colors`: names in any case, hex with or without `#`, `rgb()`/`rgba()`, grey levels and
  0..1 or 0..255 numbers; a bad color fails when set, and the GUI writes hex into the view cell.
  Step forms get a color field with a swatch. (#74)
- Ask AI › Test connection shows the server's reason for an API error (a 422's missing header,
  for example), not only the status code.
- Ask AI, OpenAI-compatible provider: *API key header* (send the key as `api-key` for Azure
  OpenAI or a gateway's own header), `{uuid}` in *Extra headers* for a new id per request, and
  *Test connection* falls back to a chat request on servers without a models endpoint.
- MIT license (`LICENSE`); the `Private :: Do Not Upload` classifier is gone.
- `CITATION.cff` (GitHub's *Cite this repository*), `CONTRIBUTING.md`, `SECURITY.md`, issue
  templates and `.github/FUNDING.yml`, in preparation for a public repository.
- A pull request template and `CODE_OF_CONDUCT.md`; `CONTRIBUTING.md` now covers the
  Windows/macOS/Linux rules and how design decisions are recorded.
- `ewald.plugin_api`, the supported import surface for plugins, versioned by `PLUGIN_API` (1). A
  plugin declares `plugin-api` in its manifest and an ewald that does not support that version
  refuses it before importing it. The example plugins, the plugin docs and Modifier Forge use it.
- Plugin catalogs can give a `.py` entry a `sha256`; *Install* refuses a download that does not
  match it. `ewald.trust` collects the code-execution checks (`UntrustedCode`, a
  `PermissionError`, is raised for an untrusted `.ewd` notebook).

### Changed

- Playing a large trajectory: the bond search of each frame runs on the compute worker instead of
  the GUI thread, the next frame is read while the current one is drawn, and the neighbor-list
  kernels let the window paint while they run; the color legend no longer loops over every atom in
  Python (0.3 s per frame at 1M atoms). `benchmarks/viewport.py` measures the 3D view (D73). (#90, #93)
- Bonds in the 3D view: the half-bonds and their GPU sticks are built by parallel numba kernels
  (1M Cu atoms: about 10 s down to 2-3 s), and the two halves of a bond in one color are one stick
  (half the GPU memory, same picture). Above Preferences › 3D view › Performance › *Bond
  cylinders at most* (`viewport.max_bond_sticks`, 8M) the view leaves bonds out and says so
  instead of running out of GPU memory. `Cylinders.partner` pairs the halves of a bond. (#95)

- New app icon: an ammonia molecule with a glass lone-pair lobe over an orange chat bubble
  (replaces the Ewald sphere).
- The separate `gateway` AI provider and its *User id* / *System name* settings are gone; a
  gateway is set up as an OpenAI-compatible server with an API key header and extra headers.
- Fewer extras: spglib, imageio-ffmpeg, h5py, anthropic, openai, mcp, jupyter_client and ipykernel
  are core dependencies, so symmetry, MP4 export, HDF5 formats, Ask AI with every provider and
  kernels work in a plain install. Extras are `gui`, `gpu`, `formats` (MDAnalysis), `ovito` and
  the new `all` (gui, formats and ovito); `symmetry`, `movie`, `llm`, `kernel` and `remote` remain
  as empty aliases so old commands work.
- A step that fails because a package is missing reports it once instead of on every frame: the
  pipeline stops retrying it (with `errors="skip"`) until its settings change or
  `Pipeline.invalidate()`, and the GUI logs a step's error once until it changes.

- Notebook trust works as in Jupyter: the app opens any `.py`, `.ipynb` or `.ewd` notebook you did
  not save or trust yourself restricted (before, only `.ewd`), and asks before it runs. Saved and
  trusted files are remembered by content hash (`ewald.trust.is_trusted_file`/`remember_file`), so
  your own notebooks open and run without the question, and a saved `.ewd` reopens trusted in a
  script too. *Run notebooks when opened* = *always* now means the same as *ask*.
- Notebook cells in the app's own Python run on a worker thread: a long cell no longer freezes the
  window, and **Interrupt** (or `Notebook.interrupt()`) stops it with `CellInterrupted`, as it
  already did in another kernel. pyplot in cells draws off screen (Agg).
- Frames the pipeline caches are read-only: a modifier, plugin or script that writes into an array
  in place (`data.positions[0] += 1`) now raises `ValueError: assignment destination is read-only`
  instead of silently changing the cached frame and every later result. Replace the array instead
  (`data.positions = data.positions + d`). `DataCollection.freeze()` does this for any collection.

### Fixed

- A notebook tab dragged to reorder it stays inside the tab row and stops at its ends, instead
  of following the mouse past the panel into the hidden area. (D91, #127)
- The Windows app no longer crashes on exit while the Plugins side bar is still reading the
  catalogs, nor when started on a Qt platform without OpenGL (`QT_QPA_PLATFORM=offscreen`); the
  frozen app's release build passes its smoke tests again.
- Applying a new UI theme in Preferences restyles the open Preferences dialog too (its pages,
  icons, element table and switches), not only the main window; windows that draw theme colors
  themselves define `retheme()`. (#83)
- The window no longer freezes while the Plugins side bar installs, updates or removes a pip
  plugin: the package metadata read around pip (seconds, longer on Windows) moved off the GUI
  thread, Cancel also works before pip starts, and catalogs older than ten minutes are read
  again when the side bar is shown, so new versions get their *Update* button. (#80)
- No more small windows flashing up when the GUI starts or opens a notebook (dock title bars,
  tab groups and notebook bars were shown before they had a parent). (#81)
- Bond ends look the same in every renderer (D50): bonds cut by the periodic cell end in flat
  disks instead of hollow tubes in the viewport (and instead of round ends in the ray tracer),
  and bond ends at hidden, small or see-through atoms are round, so stick-only drawings have
  smooth joints in the viewport, the OpenGL 1.x viewport, the ray tracer and vector files.
- Every renderer looks alike in four more ways (D51): OpenGL pictures draw the cell light grey on
  dark backgrounds (it vanished in black before); lines are as wide in every renderer, scaling with
  the picture height (`cell_width` pixels at 1600 high, at least 1), and ray-traced one-pixel lines
  are solid instead of dotted (sub-pixel samples follow the R2 sequence); the flat (ASE) style is
  unlit with dark outlines in the ray tracer and the OpenGL 1.x viewport too; with no `light` set,
  every renderer uses the ray tracer's key light (the VTK viewport's light kit and the impostors'
  and OpenGL 1.x viewport's own head lights are gone), and polyhedra in the OpenGL 1.x viewport
  are grey instead of washed out.
- Plugins side bar *From file…* also takes a downloaded `.zip`, `.whl` or `.tar.gz` package and installs it with pip.
- Plugin index and example downloads trust the OS certificate store (`truststore`), so they work behind a
  company proxy that re-signs HTTPS ("certificate verify failed"). In a uv environment without pip, the
  Plugins panel installs with `uv pip ...`, asking uv for the OS store through
  `UV_NATIVE_TLS`/`UV_SYSTEM_CERTS` instead of a flag, so it works with every uv version
  (`error: unexpected argument '--system-certs'` on older uv).

### Changed

- Phonon support (phonopy and VASP IBRION=5-8 readers, `PhononMode`) and PLUMED support (`Plumed`,
  `LoadColvar`, `FreeEnergySurface`, `ewald.plumed`, the PLUMED Claude tools) moved to the
  first-party plugins `ewald-phonopy` and `ewald-plumed` in frssp/ewald-plugins. Old imports and
  sessions work once the plugin is installed; without it they raise an `ImportError` with the
  install command. The `plumed` extra is gone (#75).

### Fixed

- DOS, band structure and phonon band plots looked different when a notebook ran in another
  Python kernel: frames from a kernel now carry the `Electronic Structure` (and `Phonon Modes`)
  attribute, so the Plots tab and view cells draw them exactly as in-process.

### Added

- Plain matplotlib plots in notebook cells, notebook kernels and the GUI console use the
  publication style by default (`ewald.plotstyle.Session`: per-notebook rcParams swapped in around
  each cell, so rcParams a cell sets are kept and ewald's renderers are untouched). Preference
  `python.plot_style` (Publication, Publication in UI theme colors, Matplotlib default);
  `plotstyle.use("default")` opts a notebook out.
- Publication style for every plot (`ewald.plotstyle`): journal column sizes, 8 pt sans-serif
  type, inward ticks with minor ticks, axis labels with units, a colorblind-safe color cycle in
  Paper and Graphite variants, and editable text in PDF/SVG. *Save plot…* now redraws the plot as
  a print figure (white background, chosen width, PNG at the image-quality DPI) instead of
  saving the panel; new preferences `plots.size` and `plots.font_size`.
- UI theme plugins (`@ui_theme`, `ewald.ui_themes` entry points): color themes for the desktop app
  built on a built-in theme, chosen under Preferences › General › UI theme; example
  `examples/plugins/ui_themes.py` (Nord, Sepia).
- Built-in UI themes Midnight, Solarized light, Solarized dark and High contrast; Graphite (dark)
  is now the default. The Python console, open plots, notebook code colors and the activity bar
  follow a theme switch at once, and the plot color cycle starts with the theme's accent.
  The 3D view background follows the theme too (`viewport.follow_theme`, on by default).
- Claude tool plugins (`@claude_tool`, `ewald.tools` entry points); built-in formats listed as
  plugins that `ewald plugins --disable` can switch off (#75).

## [0.1.0] - 2026-10-19 (not released)

First release: EWALD (Extensible Workbench for Atomic Lattices & Dynamics), an atomistic
structure and trajectory viewer and analysis library with an OVITO-style pipeline API
(`import_file` → `pipe.modifiers` → `pipe.compute(frame, device=...)` → `pipe.render(...)`),
a PySide6 desktop GUI built around Python notebooks, and Claude tools.

### Core and compute

- Data model (`DataCollection`, `Cell`), pipeline with a frame cache, `PythonModifier`, headless
  Python API and the `ewald` command line (`render`, `movie`, `info`, `describe`, `examples`,
  `gui`, `ask`, `narrate`, `plugins`, `forge`, `mcp`, `api`, `inventory`, `--version`) (#3).
- Array backends: NumPy and CuPy behind `ctx.xp`, `device="auto"` picks CUDA when CuPy finds a GPU;
  numba CPU cell-list neighbor search and a CUDA `RawKernel` neighbor list (#3, #4, #66).
- C++ extension `ewald._native` with ports of OVITO CNA, PTM, Voronoi and CSP; ewald still installs
  without a C++ compiler, minus those analyses (#7, #49).
- Bonds in the data model, bond editing and coordination polyhedra (#16); per-particle vectors as
  arrows (#29); volumetric data with isosurfaces and slice planes (#19).
- Large systems: interactive level of detail, a memory cap on the frame cache, a parallel dump
  parser and faster dump indexing for multi-million-atom files (#17, #25).

### Readers and writers

- Native lazy readers for LAMMPS dump, XDATCAR, extxyz, XSF and H5MD; MDAnalysis for XTC/TRR/DCD;
  everything else through ASE, with a writer registry (#6, #23, #56).
- VASP and LAMMPS results (OUTCAR, vasprun.xml, OSZICAR, log.lammps) plotted against the timeline
  (#31); CHGCAR/LOCPOT/ELFCAR/cube (#19); VASP 6 `vaspout.h5`/`vaspwave.h5` and MDTraj/OpenMM HDF5
  (#39); DOS, PDOS and band structures (#47); phonopy `band.yaml` and OUTCAR phonon modes (#37);
  NEB runs as trajectories with the energy barrier synced to frames (#35).
- Files over SSH: `host:/path` and `ssh://` paths, and a remote file browser in the GUI (#21).
- Live reload of trajectories a running job is still writing (#59).
- Reader fixes found on real VASP and LAMMPS outputs (#68).

### Analysis modifiers

- Ported from OVITO: Common Neighbor Analysis, Polyhedral Template Matching, Voronoi, Wigner-Seitz,
  Centrosymmetry, Ackland-Jones, Identify Diamond, Chill+, atomic strain, cluster analysis with a
  GPU connected-components kernel, and a DXA bridge through the optional `ovito` package (#7, #9).
- OVITO Pro analyses: histogram, spatial binning, reduce, bond angles and lengths, rings,
  Steinhardt order parameters (#30); elastic strain, grain segmentation, fcc planar faults (#60);
  FreezeProperty, UnwrapTrajectories, ExpandSelection, LoadTrajectory, CombineDatasets (#55).
- Trajectory analysis: MSD and VACF diffusion, time averaging, time series, trajectory lines (#13);
  ion transport: conductivity and Haven ratio, van Hove, F_s(q,t), non-Gaussian parameter, site
  hopping (#58).
- Symmetry (spglib), powder X-ray and neutron diffraction, S(q) (#38).
- PLUMED collective variables: `Plumed`, `LoadColvar`, `FreeEnergySurface` (#32).
- Published analyses reproduced on paper data, with examples (#68, #69).

### Rendering and publication output

- Offscreen VTK rendering with GPU impostor spheres, FXAA and a software OpenGL warning (#42); a
  numba ray tracer as the publication renderer (#5).
- Vector SVG/PDF/EPS, color and type legends, scale bar, movies (GIF, MP4/AVI/MOV), `.ewald`
  sessions and Draft/Standard/Publication quality presets (#18).
- Radius presets: covalent, atomic, van der Waals and Shannon ionic (#24); VESTA element colors and
  VESTA-style boundary ghosts with bonds and polyhedra completed across the cell (#57); a Simple
  (ASE) style and Ball & stick with automatic bonds by default (#48).
- A renderer-neutral Scene IR with visual element, color map, theme and overlay plugins (#33, #36).
- Visual regression tests against reference images (#27).

### Desktop GUI

- PySide6 main window with an embedded IPython console, timeline, pipeline panel, Preferences
  backed by `ewald.settings` (#5, #10).
- Notebook layout: notebooks as percent-format `.py` files with Python cells, view cells, paint
  helpers and notebook tabs; a VS Code-style Plugins side bar; minimal mode (#63). Notebook files
  as `.ewd` (notebook, results, figures, data and plugins in one file, opened restricted until
  trusted) and `.ipynb` (#70).
- The UI style sheet is set only when it changes (#72).
- Linked plots: drag on a plot to select atoms or frames (#34); atom info on hover (#51);
  context-dependent right-click menu and toolbar icons (#45); example files to open first (#41).
- Phonon mode animation (click a band to play) (#37).
- Remote displays: OpenGL probe with a Mesa fallback and a legacy OpenGL 1.x viewport for `ssh -X`
  (#44, #49); readable Qt startup errors (#40).
- The EWALD app icon, an Ewald sphere (#54).

### Plugins and Claude

- Plugins for readers, writers, modifiers, visual elements, overlays, color maps and themes, from
  entry points or the user plugin folder (#14, #22, #33, #36); `ewald-plugin.toml` manifests with
  a `requires-ewald` check, enable/disable and `plugins.installed()` (#65); plugin catalogs with
  an Update button, compatibility check, a default index and GitHub tokens (#71).
- `ewald.llm`: structure descriptors, a Claude tool layer, an agent and an MCP server (#8); Modifier
  Forge (`ewald forge`) writes and verifies plugins (#22); Ask about selection (#26); API key in
  the OS keychain, model and effort in Preferences › Claude (#52).

### Packaging and docs

- Windows release build: wheels for Python 3.10 to 3.13, a standalone app (CPU and GPU) with an
  Inno Setup installer and portable zip (#15), now with the EWALD icon.
- macOS support: clang build, Finder file-open, `EWALD.app` in a `.dmg` for Apple Silicon and
  Intel, CPU fallback on Apple GPUs (#73).
- Release tooling: one version source (`ewald.__version__`), `ewald --version`, sdist and Linux
  wheels (`release.yml`), release notes from this file, and
  `packaging/release_check.py` to build and smoke-test a release locally before tagging.
- The manual (user guide, plugin author guide, developer guide, API reference) (#20), a feature
  inventory generated from the code and one TODO list (#28), `llms.txt` for LLM use.
- Security and license fixes from the code health review (#46).

[Unreleased]: https://github.com/frssp/ewald/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/frssp/ewald/releases/tag/v0.2.0
[0.1.0]: https://github.com/frssp/ewald/releases/tag/v0.1.0
