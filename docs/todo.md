# TODO

The one list of open work. What already exists is in the [feature inventory](features.md),
generated from the code; the milestones and decisions are in the [roadmap](ROADMAP.md). Every
pull request that adds or changes a feature regenerates the inventory and updates this page:
it removes the items it finishes, adds what it leaves open, and moves its own line out of
"In progress" when it merges.

## In progress

- 1M atoms in real time in the 3D view (D73, [plan](developer/viewport-performance.md)):
  `benchmarks/viewport.py` is in, the bond search and reading ahead run off the GUI thread
  (phase 1), and bonds are built in numba with alike halves drawn as one stick (phase 2). Phases
  3-4 (an own GPU bond renderer, culling) wait for the numbers from the owner's Intel Arc
  (`python benchmarks/viewport.py -o arc.json`). The compute worker now also builds the `Scene` of a
  new frame (2026-11-03); left on the GUI thread: the stick input (`render.stick_data`, 0.1 s at
  108k atoms with bonds), the actors and the upload.

- A smaller Windows standalone app (D80, D128): setup.exe 204 MB and zip 322 MB before D128,
  which took out ffmpeg (84 MB, now installed on demand) and Qt Quick/QML, Qt PDF and Qt's
  translations (about 27 MB). Open: read the new sizes from the `Size` step of the next
  `windows-release.yml` run and put them in docs/developer/windows-release.md; check there that
  the `smoke_movie.py` step passes and the windowed GUI starts without the Qt pieces. Further
  candidates: plotly (34 MB, only pymatgen's plotting modules), the same exclusions in the macOS
  app (`packaging/macos/ewald.spec`).

- Ask AI analysis design (D84): a second probe (16 whole research analyses, Opus and Sonnet 5.5)
  found notebooks of 80-170 hand-written lines where steps exist (`SiteHopping`, `fes_from_hills`)
  or are missing (time-averaged density grid, polyhedron rotation and tilt, run-label-vs-value
  plots, 2D free energy surfaces). Done: MSD/conductivity `fit_time`, FindRings without rings that
  wind around the cell; a step-first paragraph in the system prompt and `search_api` (Sonnet on
  15 of the tasks: it searched in 9, found the right entry each time, and the answers that report
  how a number moves with an analysis choice went from 6 to 9); `search_api` returns whole
  docstrings (the model found `SiteHopping`, got 1942 hops without `site_radius` and wrote its own
  hysteresis, because the reference cut the paragraph that explains it) and plugin functions
  marked `@api_function`. The steps and functions that match a question's words go into the
  question itself (`llm.related_steps`). The `research` eval category (long Korean requests, graded per subtask, with the reported analysis
  choices and the code lines the model wrote) is described below. With permission to run cells Ask AI works as a coding agent (few tools,
  reference searched; A/B on 15 research tasks 15/15 vs 13/15, full suite 65/69 vs 66/69 at 16%
  less cost, D85), and the OVITO habits seen in its cell errors read the same numbers (#118).
  Analysis metadata (temperature, time step) typed into several cells, planned as variables at the
  top of the notebook, turned out rare in the coding-agent notebooks (1 of 15 research runs), so
  nothing changed for it. Since 2026-12-11 steps record the choices they make themselves
  (`"<Step>.choices"`, `Table.choices`: fit windows, where a time per frame came from, site and
  hop definitions, guessed charges, `"auto"` methods), thermo tables from `load_table` have a
  `Time` column and go into `check_run` (`equilibrated_from_time`, `mean`), `show(mark=)` marks
  x values, and plugins add table formats with `@table_reader`. Sonnet on `research-oszicar`:
  90 hand-written lines and 2 tool errors before, 27 and none after (3 runs each). The
  `research` category has eight tasks (series checked from OSZICARs, Li conductivity with its
  charges and volume, carbon ring statistics added): Opus 8/8, Sonnet 15/16 (one conductivity run
  without a figure). Open: more tasks from the owner's own requests. CreateBonds (cutoffs by
  mode), VoronoiAnalysis (tessellation, thresholds), PTM (RMSD cutoff) and CNA (flavor) record
  their choices too since 2026-12-21. Since
  2026-12-13 (D132) the 183 `search_api` queries of all saved runs were checked: the search found
  the right step for nearly all of them, and the hand-written code that was left computed numbers
  the step did not give (g(r)'s first peak, minimum and shell count, the mean bond angle), which
  `CoordinationAnalysis` and `BondAngleDistribution` now write; `search_api` names catalog plugins
  that are not installed, `report_missing_step` keeps `ai/missing-steps.jsonl`, and `ewald eval`
  counts `ewald_steps`. Searches that found nothing because nothing exists: primitive cell (6
  queries; structure editing is deferred), kinetic temperature per frame from velocities (3),
  surface site classification (corner/edge/facet), octahedral tilt and polyhedron rotation. A second
  review the same day (D133) read 95 saved runs: steps are found, but the index had no frame
  helpers (about half of the long notebooks folded vectors to the nearest image by hand) and
  models search once, at the start. Done: `data.distances`, `data.neighbors`, `data.type_counts`,
  `data.density` and a "Frame helpers" section the search reads; `search_api` says when nothing
  matches well; a question's parts each bring their step; `insert_cell`/`edit_cell` results carry
  a hint when the cell rewrites a helper or a step output (`llm/reinvent.py`, ten kinds); `ewald
  eval` reports `reinvented`. Since D143 every step declares its outputs (`Modifier.outputs`,
  shown in `search_api`, `python_api` and `llms.txt`) and `ewald eval` reports the expected steps
  each task's notebook used, `reinvented_lines` and `probing`; its Sonnet A/B (main against the
  PR) could not run in the cloud container (the API refused the key there) and is still to be
  run. Open from that review: a one-line-per-step catalog in the system
  prompt instead of retrieval (needs an A/B); the hints still name outputs by hand
  (`llm/reinvent.py`) instead of reading the declarations; step outputs still missing (coordination fractions per value,
  every peak of the VDOS, not only the highest); the hint checks are patterns of code, so a
  rewrite spelled another way passes unseen. Measured (ai-eval.md, 2026-12-13): about half of the
  hinted code stays because the hint comes after the cell ran (say it before the run, or make
  the model answer it); the frame-loop check also flags a loop that builds one pipeline per
  parameter; `TimeSeries` is still rarely used for per-frame numbers. `StructureFactor` (direct) now goes through the atoms in
  chunks and sums only the part of each reciprocal plane inside `q_max` (100k atoms, x-ray,
  q_max 10 in the container: 96 s and 3.0 GB, now 67 s and 1.9 GB); the |g| grid, the amplitudes
  and the x-ray weight grids are still whole (about 0.8 GB there).

## Next

- Left from the LAMMPS follow-ups (D139, D144): `VelocityAutocorrelation` still resamples
  velocities of frames unevenly spaced in time linearly (its transform to the VDOS needs even
  lags), which damps fast vibrations. The other lag steps bin pairs of frames by time; all but
  `msd` have no verb, so `frame_times=` is passed to them by hand. `NonGaussianParameter` and
  `SelfIntermediateScattering` do that in numpy over up to 200 time origins, not compiled.

- Ideas from NVIDIA ALCHEMI's coding-agent setup (D109): measured 2026-12-11 (docs/developer/ai-eval.md).
  Write analysis cells is on by default since D130. Left: try the agent skill in Codex (not
  installed in the cloud container).

- ASE/pymatgen as the main tools inside steps (owner, 2026-10-29: record only): keep the pipeline
  and OVITO names, but teach the AI (llms.txt recipes) to do structure changes and crystallography
  (primitive cell, supercell, symmetry) with `to_pymatgen()`/`to_ase()` inside `@pipe.add` steps,
  add eval tasks that check such cells stay reproducible steps, and lead the README with "a pipeline
  you mix with ASE and pymatgen" rather than OVITO compatibility.
- Left from the 2026-12-11 Ask AI probe ([results](developer/ai-eval.md#2026-12-11-the-researcher-probes-again-opus-and-sonnet)):
  Opus and Sonnet called `add_modifier`, which the coding agent is not offered, with made-up
  arguments (seven times); since 2026-12-21 the agent loop marks the model's own calls
  (`Toolset.call(..., model=True)`) and such a call that fails gets the cell to write with its
  error, while plugin tools still call built-in tools by name. Single cases the models fixed themselves: `show(..., columns=[...])`,
  `data.particles.types`/`.bonds`, `Table.to_dataframe()`, `ParticleIdentifier` in Python.
- Left from the 2026-10-29 Ask AI probe: no primitive/standardized cell step (both models wrote a
  spglib Python step; structure editing is deferred).
- Grid slice contour map: the units of the grid values come from the property name
  (`modifiers.volume.GRID_UNITS`: VASP charge densities, LOCPOT); a cube file's `Value` has none.

- Proteins: a proof-of-concept `ewald-protein` plugin (PDB/mmCIF via gemmi, simplified DSSP,
  cartoon as one `SurfaceMesh`) sits on the ewald-plugins branch `claude/project-thread-v41ert`
  without tests or an index entry; not planned until the owner asks. Open for it: 3-10/pi helices
  and bulges, ligands and nucleic acids, picking a residue on the cartoon, and a lighter vector
  output (a 214-residue cartoon is a 9.7 MB SVG).
- Simulation codes (`ewald.codes`, Preferences › Codes): the first-party `qe`, `cp2k`, `gpaw` and
  `gaussian` plugins (frssp/ewald-plugins) are tested on synthetic files only; check them against
  real outputs (pw.x 7.x MD and vc-relax, CP2K 2024 MD with `.ener`, GPAW 24 relax with an ASE MD
  log, Gaussian 16 opt freq and a failed job). ABINIT, ORCA, NWChem, SIESTA and FHI-aims have no
  code entry. The GUI's open filter groups formats by reader category rather than by code. QE
  MD output and CP2K `.ener` are not joined to ASE-read pw.x frames (`Timestep` is the frame index
  there), only CP2K `-pos-1.xyz` frames carry the MD step.
- Library API, rest of the audit: `ColorCoding.property`/`.cmap`/`.range` are still attributes
  (`Color.rule` moved to `data.color_rule`); a table read as `verbs.Table` from `data.tables`
  takes its units from its column names, not from `data.units`.
- Step output names, left after D106: verbs keep what earlier steps wrote (their table goes
  beside as "<table> (<verb>)") while `pipe.add` lets the later step win with a warning. The
  overwrite warning is checked inside trajectory-wide sweeps too since 2026-12-21.
- Attribute names, left after D140: drop the old names (`data.RENAMED_ATTRIBUTE_PREFIXES`,
  `RENAMED_ATTRIBUTES`, their use in `expression.py` and `overlays.format_label`) in 0.4. The
  `ewald-plumed` plugin's `LoadColvar` still writes `Colvar.*` (and its tests read
  `Phonon.Frequency` in `ewald-phonopy`, which reads through the alias); plugins have no alias
  table of their own yet.
- Unit labels, left after D105: covalent-radius bonds and `check_run` distances assume Å for
  non-Å styles; H5MD and MDAnalysis writers invent times; `[Time]` labels in text output carry
  no unit yet (`describe_frame` names the steps' units and the unit style); the
  trajectory-lines "Time" column is a step count; extxyz velocities written by other tools than
  ASE are taken as ASE's Å/fs.
- API stability, left after D104: old names that still work (`XxxModifier`, `Modifier.ALIASES`)
  give no DeprecationWarning (decide at the 1.0 cleanup); the snapshot does not hold the names a
  step writes into a frame, the options plugins add to `settings.json` or the public attributes
  of classes outside `ewald.__all__` and `ewald.plugin_api`; whether the snapshot text is
  identical on Windows, macOS and Python 3.10-3.13 is checked only when CI runs there.
- `data.with_structure`, left after D103: a `to_ase()` round trip does not carry text
  properties or types that are no element symbols when the atom count changes (ASE has no place
  for them), so they are dropped with the warning; surfaces (polyhedra) are kept as they were
  even when the atoms moved.
- Left from the nine defects of D102 (`render(bonds=True)`, OVITO's `!`, `a | 1.5` and
  `load(index=0)` fixed 2026-12-21): a value a Python step reads through its own module's attribute (`mymodule.SCALE`) or
  `globals()[...]` is not part of the step's fingerprint, and a large writeable array is read at
  every `compute` (it warns; keeping the fingerprint for the length of a movie export would
  help); the Korean glossary of `search_api` covers the terms of the eval tasks, not the field.
- Activity bar: buttons cannot be reordered by dragging yet (hiding and the … overflow menu work).
- Menus after the 2026-10-23 review: right-click menus still mix entries with and without icons;
  context menus have no mnemonics; the Keyboard shortcuts window lists shortcuts but cannot change
  them; Edit › Find in notebook (Ctrl+F) lists matching lines, with no replace and no
  find-next inside a cell.
- Profiles along the cell and the 3D view (`linking` "space" links, Align 3D view): the plot's
  range fills the 3D view's width in Angstrom, not pixel for pixel with the plot's axes; picks on replicated copies (`replicate=`) only ring
  the atoms of the first copy; a profile along a tilted cell vector keeps no `Keep as selection`
  (expressions have no fractional coordinates).
- Workflow analyses (`ewald.workflow.Analysis`, `ewald.potential`): a table's `levels`, `regions`
  and `gaps` are drawn in cell outputs, figures, the Plots panel and the `show(<result>)` view cell
  every analysis with a `result` now ends with (`Analysis.view_cell`, also run by `add_analysis`),
  but a table's attributes do not cross from a separate kernel (frames come back
  as `.npz`), and the side bar has no "Analysis" row. Only the
  sim-agent band-offset lineup and the per-surface work function exist; the work-function
  workflows' surface energies and the polycrystalline aggregate, EOS and formation energy are next.
  The lineup matches sim-agent's own `assemble` on interfaces built by sim-agent's builder with
  model potentials (within 0.001 eV, relaxed seams included); not yet checked against a real run.
- Opening without running (`python.run_notebooks`, default "never"): covers notebook files only. A
  folder or workflow (`simagent:`, AiiDA, calculation folders) still runs its generated `load(...)`
  notebook at once, since it is ewald's own code; no per-notebook "always run this one" choice yet.
- Open dialog: `log.lammps` and `OSZICAR` are read only as companions of a trajectory, not
  opened on their own.
- Several files as one trajectory: restart detection (on Timestep, between files and inside one
  appended dump) works for LAMMPS dumps only; extxyz `Timestep=` comments, H5MD steps and XTC
  steps are not used yet. The join dialog shows file names only, not each file's frames and steps
  before opening (that needs a scan of every file).
- View tab: a card has no per-card reset to defaults.
- Atom color rules (`ewald.color_rule`): a step's category colors (structure types) can only be changed
  through the step (`color_by_type=False` plus `paint`), not per category in the Colors card as OVITO's
  type list does; `color_by` an integer property uses a continuous color map, not one color per value;
  the GUI viewport's legend has no on/off switch (`Viewport.show_legend`). Plugin modifiers that write "Color" show as "custom" until
  they call `color_rule.record` (not yet in `plugin_api`).

- Workflows (`ewald.workflow`): opening one step's input next to its output (INCAR/KPOINTS as
  text cells). `workflow_table` matches steps across workflows by name or position only (no
  manual pairing in the GUI), its side bar entry needs a notebook cell (no table view of its
  own), and the folder source reads no LAMMPS energy (last `PotEng` of `log.lammps`), no
  Fermi energy and no gap from vasprun.xml or DOSCAR (EIGENVAL only, up to 32 MB). The side bar's step switch (●/○) and
  "Plot <table>" rows exist; a step picker on top of the Plots panel itself does not, and the
  rows list the tables of a step's first frame only.
- Workflow step choice for Ask AI: the question lists what each pipeline variable holds (path,
  what a workflow path opened, DOS / band path / k-mesh) and a k-mesh run has no `Bands` table,
  so "plot bands" in a relax/scf/bands notebook goes to `bands` (eval tasks `nb-workflow-bands`,
  `nb-workflow-scf-dos`, played with the reference solution only; a real-model run is open). The
  list says nothing yet about other step kinds (a phonon step, NEB images, a MD run vs a relaxation)
  beyond frames and the electronic structure.
- Workflow folders (`ewald/workflow_folder.py`, docs/user/workflows.md): a killed VASP or LAMMPS
  step shows as running (no mtime or queue check); ABINIT folders are not recognized (QE, CP2K,
  GPAW and Gaussian come with their plugins); no "remove from list" in the Workflows side bar; a
  large tree on an SSH host is
  listed one folder at a time (no `find` in one round trip); `load_runs` over the steps of a
  workflow (several MD temperatures as one `Runs`).

Performance (measured 2026-10-20 in the cloud container, 4 cores, llvmpipe GL; numbers from
`benchmarks/analysis.py`, `benchmarks/large_files.py` and the GUI under `xvfb-run`)

- Three hot spots measured 2026-11-10 (D100; the owner picked all three, in this order):
  (1) playback with a notebook's plots open, done: hidden plot tabs wait for their tab and
  frames that change nothing do not repaint (tutorial notebook, 108 atoms, four plots: 177 ms
  per frame until idle, now about 100 ms, of which the one plot on screen is about 55 ms of
  matplotlib. Then (D101) a time series moves its frame marker over the picture kept from the
  last drawing (blitting; with the energy plot in front 138 ms per frame until idle, now 98 ms,
  no figure drawing during playback) and a per-frame histogram sets its limits from the bars
  instead of `relim` (28 ms of 44 ms in the call). Left: the histogram's bars still draw the
  whole figure each frame (about 15 ms); the rest of a frame is the 3D view. The y label of a
  plot narrowed by resizing the window is cut off at the left (also before D101));
  (2) all-frames analyses, done: XDATCAR and OUTCAR atom tables are read in one piece by the
  compiled parser, a sweep (`ctx.input_frames`) skips the pipeline's caches, the cache's memory
  count is skipped while it cannot be over budget, MeanSquaredDisplacement takes total, types,
  axes and per-particle values from one pass of threaded transforms, and trajectory steps that
  only read share the stacked frames. XDATCAR of 200 atoms x 20000 frames in the container: `msd`
  7.8 s, now 4.5 s; `vacf` after it 18 s, now 1.2 s; LAMMPS dump 4000 x 1000: 3.1 and 3.1 s, now
  2.3 and 1.0 s. Then (D101) the XDATCAR reader's `read_positions` gives the
  steps every frame's positions in a few reads when nothing above changes the particles: `msd`
  5.8 s, now 2.5 s. Then (D107) the LAMMPS dump reader's `read_positions` does the same,
  sorting each frame's atoms by id (MPI order): `msd` of 4000 atoms x 1000 frames 2.1 s, now
  1.8 s, of which reading the file is 0.6 s; the rest is unwrapping and the transforms. Then (2026-12) the OUTCAR reader's
  `read_positions` sends the lattice and position lines of many ionic steps to the parser in one
  call (`msd` of 200 atoms x 3000 steps, 57 MB OUTCAR: 6.8 s, now 0.3 s), and `kernels.unwrap`
  is one numba pass per atom on every core instead of four `(T, N, 3)` array passes (4000 atoms
  x 1000 frames: 0.37 s, now 0.07 s). Then (2026-12) selection steps
  above (`selects_only`: SelectType, ExpressionSelection, Invert/Clear/ExpandSelection, Slice with
  `select=True`) keep that read and the read shared between analyses (200 atoms x 5000
  XDATCAR frames, SelectType then `msd(only_selected=True)`: 31.7 s, now 0.5 s). Left: steps that move
  particles between two analyses (a transformation other than UnwrapTrajectories, see the review of
  2026-12-13 below) make the second one read again;
  (3) the notebook built every cell widget again when one cell was added, removed, moved or
  undone, done: widgets that still show their cell are kept (`CellWidget.fits`; tutorial notebook
  with four plot cells in the container: a new cell 746 ms, now 10 ms; undo at 47 cells 1.0 s,
  now 35 ms). Then (D107) opening a notebook builds the cells of the first screens only; the
  rest stand in (`PendingCell`) at about their height and are built as they scroll into view,
  cell menus are filled when they open, the code highlighter's rules are built once, and the
  hidden View tab rebuilds its cards when it is shown: tutorial notebook plus 200 cells
  1.78 s, now 0.36 s; the ran tutorial as `.ipynb` with its plots 0.56 s, now 0.37 s. Left:
  scrolling fast through a long notebook builds about five cells per step (25-45 ms each step
  in the container); a stand-in's height is a guess, so the scroll bar's length changes as
  cells are built.
- Review of 2026-12-13 (D134; measured with `benchmarks/trajectory_steps.py`, report in the
  project files): the owner picked A, B, C and F of seven candidates. A and F done: the averaged
  g(r) of a file goes through `kernels.rdf_frames` (XDATCAR 200 atoms x 20000 frames 61 s, now
  2.2 s; LAMMPS dump 4000 x 1000 12.5 s, now 2.6 s), small cells are searched in a compiled loop,
  and the parser's serial kernel no longer loads the parallel one from numba's cache. C done: below
  `UnwrapTrajectories` and below the analysis steps that only add results (`reads_only`:
  CreateBonds, the structure identifiers, ...) the trajectory steps keep their batch read
  (Unwrap then MSD, XDATCAR 200 x 20000: 7.0 s, now 1.9 s; with a file's own 'Periodic Image'
  counts or more than 1 GiB of positions it is frame by frame as before). B done for OUTCAR: what
  the line search found is kept on disk (a 139 MB OUTCAR of 40000 steps opens again in 0.25-0.3 s
  instead of 5.2-5.9 s; a grown one is searched from where the kept part ends). A vasprun.xml keeps its search the same way since D142
  (139 MB, 5000 steps: 2.4 s on every open, now 0.05 s from the second; a grown one is searched
  again in full, as its `refresh` does). Open from
  that review: (B) the first open of an OUTCAR still takes the full search: since D142 the lines
  holding a literal are found in one compiled pass (a 139 MB OUTCAR of 23000 steps 6.3-6.8 s, now
  4.7 s; a 139 MB vasprun.xml 2.8-3.3 s, now 2.3-2.5 s), and what is left is checking those lines
  against the pattern in Python (about 1.3 s for 550000 lines) and building the steps from them
  (2.4 s). The first frame read in a process no longer waits for the compiled parser (D142: its
  first eight tables of up to 20000 rows are read with `np.loadtxt`; a script that loads a file and
  computes one frame: 0.36 s, now 0.001-0.003 s for that frame); (D) GUI start, done as far as it went (D135): `benchmarks/startup.py` in the
  container went from 2.33 s to 2.03 s until `MainWindow()` returns, 2.50 to 2.36 s until the 3D
  view is built and 2.88 to 2.64 s until the console is (medians of six runs). What is left is
  work that has to be done by one interpreter: importing matplotlib (0.3-0.45 s), pyvista and
  VTK (0.6 s), numba (0.17 s, at `import ewald.modifiers`) and qtconsole (0.3 s), building the
  window's widgets (0.55 s) and the console (0.2 s). The review's "Render page 0.35-0.44 s" was
  the GUI thread waiting for the interpreter lock while the import thread loaded VTK, not the
  page (0.07 s alone). Letting the import thread step back while the window is built brought the
  window up 0.3 s sooner and the 3D view 0.3 s later, so it was not kept. Since D142 numba is
  imported only when a kernel compiles (the neighbor list, kNN, planar-fault and stick kernels went
  through `numba_guard.lazy_jit` too; only `raytrace` still imports it, when a picture is ray
  traced): `import ewald.modifiers` 0.41 s, now 0.22 s; `import ewald.gui.app` 0.6, now 0.46 s,
  `MainWindow()` returns about 0.1 s sooner (interleaved runs), and the warm-up thread loads numba
  after the window shows. Open: the same benchmark on the owner's Windows machine,
  where the imports wait for the disk and the matplotlib import no longer holds the GUI thread;
  (E) done (D138): `SelfIntermediateScattering` 8.2-9.9 s, now 1.5-1.7 s (phases in a compiled
  loop, scipy's transforms on every core, one inverse transform per q) and `NonGaussianParameter`
  14-16 s, now 1.3 s (compiled loop over the time origins); (G) Ask AI: 6.2 requests and 24 s a task in the
  saved Sonnet runs, effort high by default (an A/B with medium costs tokens). Averaged bond
  angles (CreateBonds + BondAngleDistribution + TimeAveraging), done (D138): 200 atoms x 20000
  frames 48 s, now 3.7 s (one compiled loop over all frames, for a uniform cutoff up to half the
  cell, up to 2048 atoms and no partition); 4000 x 1000 32 s, now 12 s (frame by frame still,
  with `bond_angles` compiled: 23 ms a frame, now 2). Then (D142) a cell three cutoffs wide
  goes through the compiled loop too, with a cell list per frame as the averaged g(r) has (up to
  200000 atoms): 4000 x 1000 13.8-16.4 s here, now 4.2 s. Left there: bond rules and partitioned histograms go frame by frame;
  averaging `table:structure-factor` or a property has no fast path either;
  reusing a neighbor list between frames (a skin, as MD codes do) was considered and left: in a
  small cell a third of all pairs are within the cutoff already, and saved frames are usually
  many steps apart.
- Pipeline output cache: plugin modifiers are reused only when they say so (`cacheable = True`:
  ewald-plumed's LoadColvar and FreeEnergySurface since 2026-12, ewald-phonopy has no steps).
  `Plumed` stays uncached by the pipeline (it keeps its own result): its input may `INCLUDE` or
  name `REFERENCE=` files that the pipeline's file stamps do not see. The frame cache now keys a
  step by the files its settings name too, as the result store did, so a changed COLVAR is read again.
- Results that survive Run all (D108): done for built-in steps over file sources and built-in
  all-frames steps (`ewald.result_store`; 108k atoms, CNA + PTM + Coordination, Run all 1.0 s,
  now 0.03 s; `msd` over 10000 XDATCAR frames 0.75 s, now 0.01 s). Python steps and every step
  below one are not shared across pipelines since D149: a step's code may read a file, the clock
  or an environment variable its key cannot see, and Run all showed the old result after that
  file changed. Left: a way for a Python step to say what it reads (an explicit key, or the files
  it opened recorded while it runs) so Run all can reuse it again safely; sources without files
  (`StaticSource`, workflow folders, plugin schemes such as `aiida:`); a notebook run in a
  separate kernel restarts it on Run all, so nothing is kept there; the store's size is
  Preferences › Compute › Memory (`performance.result_memory`, 512 MB). The frame index on disk now follows grown files and remote files, and an OUTCAR (D134) and a
  vasprun.xml (D142) keep their ionic steps there too.
- Structure identification at 108k atoms: the periodic kNN is a numba cell list now (0.10-0.22 s
  for k = 12-33, was 0.32-0.71 s with cKDTree + image padding). PTM (0.93 s) and Steinhardt
  (0.95 s) are now dominated by their per-atom kernels (PTM's C++ template matching, the Ylm
  sums), Voronoi (0.72 s) by voro++; those already use every core.
- Ray tracer: fine surface meshes now go through a BVH (isosurfaces 1.4-2.2x
  faster) while atoms, bonds, arrows, glass spheres and polyhedra stay in the uniform grid, where
  a BVH measured 1.2-2x slower; the binned-SAH build is single-threaded (0.23 s for 271k
  triangles). Adaptive sampling (`noise_threshold`, Publication 0.01) saves almost nothing on
  real scenes (2026-10-24, 800 x 600: SrTiO3 with polyhedra 4.0 s full vs 3.96 s adaptive,
  32k-atom Cu 3.2 vs 3.4 s), but not because its error estimate is wrong: an estimate from two
  half-sample images (even vs odd samples) was tried and matches the true error against a
  192-sample render (median 0.010 vs 0.013 at 4 samples), and the foreground really is noisier
  than 0.01 (only 64 % of its pixels are below it at 16 samples; the error falls as 1/sqrt(n),
  0.020 at 8 samples, 0.014 at 16). The background is already cheap, so no stopping rule gains
  much at equal quality (the best variant, 2.45 s, had 9 % more error). What would make
  Publication pictures faster: a denoiser on the ray tracer's output (edge-aware, from its
  normal and depth buffers) or a GPU. The GPU tracers (`ewald.raytrace_gpu`, 2026-10-24: `device="cuda"` and
  `device="opencl"` from one C source) are checked behind a host-compiler shim (CUDA) and on
  pocl's CPU device (OpenCL), both bit-identical to the CPU in double precision, and by
  compiling the CUDA source with NVRTC; their speed on a real GPU is unmeasured (the owner's
  Intel Arc: `python benchmarks/analysis.py --skip-modifiers --device opencl`). The BVH build
  and the uniform grid are still built on the CPU and uploaded.
- GUI startup (2026-10-23, `python benchmarks/startup.py [--cold-jit]`): `MainWindow()` returns
  after 1.2 s, the 3D view is built at 2.2 s and the console at 2.65 s (was 1.65 / 2.7 / 3.15 s).
  The numba warm-up thread now starts 1.5 s after the window shows: started in `MainWindow()`
  it held the GIL while the window built, and with a cold numba cache (fresh install, or after
  an update touched the kernels) that pushed the usable window from 2.9 s to 6 s. The View tab's
  cards are built once instead of twice, and picking and the render frame import single VTK
  modules instead of `import vtk` (0.3 s and ~150 MB on the first click). The pyvistaqt/VTK
  import now runs on a thread from startup (`viewport.preload_view_modules`, 2026-11-05) and the
  3D widget is built when it is done: in the container the window's longest busy stretches after
  the first paint went from 0.9 + 0.8 s to 0.6 + 0.3 s (the GIL serializes the CPU part), and on
  a cold Windows start, where a `freezes.log` showed the GUI thread stuck 9 s in that import
  while the owner maximized the window, the file reads now leave the window responding. Left:
  `import ewald.gui.app` (~0.6 s: numba, scipy, the modifier modules),
  the in-process IPython console (~0.4 s, built when its tab first paints) and peak memory
  (~700 MB with VTK, Qt, numba and IPython). On the owner's Windows laptop (2026-10-26, Intel
  Arc) everything takes 3-4 times as long: import 1.8-2.1 s, `MainWindow()` 5.3-5.8 s, 3D view
  6.0-6.6 s, console 7.7-9.0 s, peak 610-650 MB, the same with an empty numba cache.
  `benchmarks/startup.py --profile` there (2026-10-26): the import is 2.3 s, about 0.6 s of it
  `os.stat` and 0.3 s opening files (many small files on NTFS with Defender scanning), numba
  0.64 s and scipy.spatial 0.54 s; in `MainWindow()` 0.5 s went to folding the view chips (each
  fold width was measured by showing and hiding buttons, 4 ms per `setVisible` there; now
  worked out from size hints, also on every resize), 0.23 s to the WGL OpenGL check, 0.22 s to
  two `QFontDatabase.families()` scans (now one), 0.32 s to the plugin entry-point scan and
  0.25 s to the theme. The 3D view then blocks the window for about 3 s after the first paint
  (pyvistaqt and the first OpenGL context). Profiled there (2026-10-29): importing pyvista took
  2.4 s of it (pyvista pulls pooch and paramiko and matplotlib.pyplot), and 1.3 s of every
  import after PySide6 was PySide's `__feature__` import hook reading each new module's source
  (`shibokensupport.feature._mod_uses_pyside`); the GUI now answers that check "no"
  (`gui.skip_pyside_feature_scan`). Also in `MainWindow()` there: 304 `addWidget` calls took
  0.44 s and 123 `setVisible` 0.24 s (1.5-2 ms each against 0.2 ms here; style-sheet polish?).
- Maximizing the window (2026-10-24, `python benchmarks/resize.py`): in the container (llvmpipe,
  cu_void tutorial) it is settled after 0.3-0.7 s, of which one full 3D render is 0.1-0.3 s;
  restoring takes about 0.12 s. The rest is Qt layout and painting plus matplotlib mathtext
  parsing of the plot labels (~40 ms). On the owner's Windows laptop (2026-10-26) the first
  maximize of a session stalls 3.5-4.5 s inside `showMaximized` on the Intel Arc GPU (driver
  31.0.101.5333), later ones 0.2-0.3 s; on the same laptop's GeForce RTX 4050 the first one is
  0.24 s, so the stall is the Intel driver making a QOpenGLWidget window maximized for the first
  time. Other default formats (`--gl-format`) do not change it, and a transparent maximize at
  startup (`--prewarm early`) only moves it there (2.5 s). Kept as is: the owner keeps the
  floating view chips (D62), which need the QOpenGLWidget, and laptops with a discrete GPU
  should run the 3D view on it anyway.
- UI theme switch takes 0.5-1 s in `QApplication.setStyleSheet` (one app-wide QSS).
- Playback: plots whose data does not change are not redrawn; per-frame histograms and
  tables update their bars or lines in place (20k-atom histogram 157 -> 65 ms per frame,
  g(r) 148 -> 47 ms). What is left is mostly matplotlib's Agg draw; blitting would need fixed
  axes. Contour maps, NEB, phonon and DOS/bands plots still redraw fully.

GUI

- UI feedback audit (2026-10-20, project files `ewald-review/ui-feedback-audit.md`): every
  finding is fixed. Left over: cancelling an open stops waiting but not the read itself (readers
  have no cancel hook), so a cancelled SSH connect runs out its timeout in the background.
- Panel layout (phase 1 landed: `gui/workbench.py`, `gui/layout_model.py`; plan in project
  files `design/panel-layout.md`): phase 2 opens a notebook view cell's plot large in the
  editor area ("Open large" or drag the cell header, a Bring back placeholder in the cell, the
  layout saved in the notebook metadata) and makes the Render workspace a tab there; phase 3
  makes the Notebook, Display, Ask AI, Plugins and Remotes side bars views too, adds Move
  to new window (multi-monitor), named layouts, drop bands along an area's outer edge for
  full-length splits, a second 3D view (another camera) and a `@view` plugin API. Not yet tried
  on a real `ssh -X` display.
- Plot style file (`<config dir>/plots/user.mplstyle`, Preferences › Plots form + Open as text, shared
  by the Plots panel, cells, kernels and the console): a notebook's own `plotstyle.use(...)` does not
  reach that notebook's Plots panel tabs and view cells (they follow the file only); more presets
  as a `@plot_style` plugin kind (today: five built-in `plotstyle.PRESETS`, or drop
  `<name>.mplstyle` files into the folder and `plotstyle.use(name)`); an `.ewd` does not carry the style file,
  so a shared notebook draws in the receiver's style (bundling it needs a trust check: matplotlib
  evaluates `axes.prop_cycle`); the form cannot pick installed fonts from a list.
- Interactive plots (zoom, pan, energy window, hover and click-to-frame on every plot exist):
  drag on an axis to zoom that axis only and pinch zoom on touchpads; hover readout of the
  phonon mode (q-point, band, frequency) and band index under the cursor; hovering a per-frame
  plot previews that frame on the timeline; linked zoom between plots (a DOS beside the bands
  sharing the energy axis, once the panel layout can place plots side by side); a scatter view
  of two particle properties where a brushed box selects atoms; the `show()` script path draws
  DOS/bands like the GUI (it plots the raw table columns now).
- AI chat side bar (`gui/ask_panel.py`, activity bar): chats are per notebook tab (the side bar's
  tab row mirrors the notebook tabs, D94; History keeps earlier chats, D95) and saved only in
  `.ewd` (not `.py`/`.ipynb`), and a chat changes no "unsaved" mark, so closing without saving
  loses it; a narrow side bar elides the chat tabs' names (no tab width or icon-only mode yet);
  History has no search, rename or export of a chat; a saved chat reaches a new model as a text transcript (no tool results or images);
  a streamed answer is drawn as Markdown a few times a second, so an unclosed code fence shows as
  text until it closes; `ewald ask` and the MCP server do not stream; show tool images inline, insert as a step cell when the block is one `pipe.add(...)`,
  edit or regenerate a sent message. Cells the AI changed are linked from
  its answer (a click scrolls to and lights up the cell); the cells could also stay marked in
  the notebook and show a diff to accept or undo, and a cell number the model writes in its text
  ("cell 3") is not a link (only the tools' results are); `ewald ask` and the MCP
  server could take a notebook (`--notebook analysis.py`) and save it back.
- AI tools only through cells (`llm/tools.py` `CELL_WRITERS`): after a plugin tool, steps and
  view settings changed without a cell are undone (`Toolset._undo_outside_cells`), but other
  state a plugin touches by hand (a modifier's attributes, `pipe.source`, files) is not checked.
  Left by design (docs/user/ai-permissions.md, "Gaps in the rule") (D40): `render_image(filename=...)`
  replaces a work-dir file, `set_frame` leaves no cell, and a Forge plugin a notebook uses is
  not part of the notebook (an `.ewd` could carry it in plugins/).
  A failed generated cell leaves two undo entries in the GUI (insert, then removal). After a second
  `pipe = load(...)` cell, the step cells above it still hold the old pipeline's modifiers, and
  `Notebook.sync` (the GUI's refresh) deletes them.
- AI edits cells rather than adding copies (D68): `add_modifier`/`insert_cell` refuse a cell that
  repeats one (same modifier step, plot of the same table, view tab, same code) unless
  `again=true`, and an answer's code block replaces the one cell doing the same job. Still open,
  seen with real models on 2026-10-25: one `CoordinationAnalysis` cutoff sets both the
  coordination and the RDF range, so "show the RDF to 6 Å" either changes the coordination
  colors or makes the model write its own RDF cell (a separate RDF range, or an RDF step of its
  own, would remove the conflict); `show(..., title=)` titles a fixed figure, but the GUI's live
  plot of a pipeline table still shows only its table name; the guard compares jobs by modifier name and
  `output` only, so plugin tools that add a step each time (`compute_plumed_cvs`) get refused on
  the second call and the model has to edit the cell; the GUI's 3D view coloring and picks are
  not in the cell-numbered notebook context.
- AI and the Python API: the model reads `python_api` (about 60 KB, roughly 15k tokens, since the
  modifier outputs and recipes were added) on demand rather than in the system prompt. The first
  real-model runs (2026-10-23, Claude through `make_ai_demo.py --live`, three scenes,
  three takes) read it every time and got the numbers right (barrier, hopping atom, sp/sp2/sp3
  fractions, D*(Li) 1.3-1.45 × 10⁻⁵ cm²/s against kinisi's 1.23(10)); `ewald eval` with Opus,
  Sonnet and Haiku 5.5 (2026-10-24, docs/developer/ai-eval.md) passed all 53 tasks, and the `study`
  tasks after public PR #73. `ewald ask` and
  the MCP server still do not get the GUI's notebook note (`llm/notebook_prompt.py` has it Qt-free
  now). What the model tripped over in those runs:
  property expressions in OVITO's C syntax (`a ? b : c`, `&&`, `||`) are syntax errors, and
  `A == 1 | B == 2` parses with Python precedence; `suggest_cutoff` picks 0.84 Å on a melt-quench
  first frame with close contacts; `show(pipe, table="time-series")` also plots the Timestep column,
  so the model drew its own matplotlib plot; it adds a second `GenerateTrajectoryLines` instead of
  editing the first; it ignores "keep the answer short" (answers of 300-500 words with tables).
- Ranking atoms: "the 5 Li with the largest MSD" is now three steps (per-atom `MSD` from
  `MeanSquaredDisplacement`, `ExpressionSelection(top=, by=)`, `GenerateTrajectoryLines`; eval task
  `li-top-msd-paths`). Other rankings an analyst asks for (largest displacement in a time window,
  per-atom VACF or non-Gaussian parameter, longest residence at a site) have no per-atom property
  yet, so the model still writes its own code for them.
- `PythonScript` step cells: `Modifier.__repr__` uses `name`, which PythonScript sets to its title,
  so `step_source` writes `pipe.add(Python script(...))`, which does not parse.
- UI style (flat buttons, fields, checkboxes and tab close icons in `gui/theme.py`): a few widgets
  still set inline colors (color swatch borders, field error borders), so they keep the old
  palette until a restart after a theme switch; move them to QSS object names. Open windows
  that draw theme colors themselves follow a switch through a `retheme()` method
  (`theme.retheme_windows`; Preferences has one); other dialogs rely on the app style sheet.
- Notebook layout: the viewport could follow the current notebook even when it has no
  pipeline yet (now it keeps the last one); image/figure cells; inline Ask AI suggestions
  as diffs; a snapshot cell that updates when the camera of its view changes (now it is code);
  raw cells; Jupyter's Shift+Ctrl+- (split a cell at the cursor) and Shift+L (line numbers);
  selections are a contiguous range (no Ctrl+click to pick separate cells).
- 3D view as code (`pipe.view`, the `view(pipe, ...)` cell, Claude's `set_view`): settings the
  view does not have yet (picks as code, the viewport axes widget; measurement labels in the
  legacy OpenGL 1.x viewport, and lines that show through atoms; audit in the project files `ewald-review/view-elements-audit.md`);
  the View tab cards (Atoms, Colors, Types, Bonds, Polyhedra, Surfaces, Cell, Labels, Camera, Elements) could take the visual
  element names `pipe.view.elements` uses (Particles, Bonds, Simulation cell, ...); label size,
  color and types and the selection color are code only (the cards show on/off and the text); the camera reaches the view cell
  only through Insert › View settings with the camera (not on every rotation); the Render page
  keeps its own per-notebook state in the `.py` header next to the view cell's picture settings
  (one place for both); in a kernel notebook a viewport edit reaches the kernel's `pipe.view`
  only when the view cell runs again.
- Colors (`ewald.colors`, every form in every color argument): the color swatches of Preferences
  and of the Colors card open only the color dialog (no typed `'tab:blue'` or `'rgb(...)'` there,
  as step arguments take); alpha in a color is read but atoms, bonds and lines ignore it
  (`transparency` is the way), and `"C0"`-style cycle names follow the current plot style.
- View tabs (`view(pipe, tab=...)`, more Structure tabs): picks, mouse measurements, bond editing
  and linked plot selections work in the main Structure view only (a tab's pick shows its label);
  the View tab cards, the Render page and Insert › Snapshot follow the main view; a saved window
  layout forgets where a structure tab was (it opens next to the Structure tab again); a tab's
  camera reaches its cell only through its right click › Write view to notebook; tabs follow the
  one timeline (a tab's `frame` setting only affects `pipe.render(tab=...)` and snapshots).
- Atom labels (`view(pipe, labels=...)`): not drawn on
  boundary or replicated images, and not hidden behind nearer atoms (they always show, as in VESTA).
- Render frame (the picture's region on the 3D view, `view(pipe, region=...)`): in perspective, a frame off the view center moves the
  camera sideways instead of an off-axis projection (exact at the focal distance only); the
  Overlay elements and text label are not previewed inside the frame; Claude's `set_view` can set
  `region` but no tool tells it the frame on screen.
- Python steps per frame vs once (decorators and `# %% [each frame]` / `[all frames]` cells
  landed): `all_frames` start/stop/step arguments; Insert menu entries for the two cell kinds; in
  a kernel notebook, switching a cell back to *Once* takes its step out only when the cell runs
  again. A view cell's error output overlaps its plot (seen 2026-10-20).
- Live `show(pipe, ...)` outside a view cell: zooming does not write `xlim=`/`ylim=` back (only a
  cell that is just the call does), and `frame=` is ignored by the live plot (it follows the
  current frame, as view cells do).
- Plots in the Plots panel (`views.in_panel`; linked or per-frame plots of cells get their own tab
  next to *Plots*, a thumbnail stays under the cell): a tab is titled by its table or histogram
  only, so two plots of one table look alike; the tabs are not kept in the saved panel layout
  (they come back when the cells run, but not where they were dragged); the thumbnail is the image
  of the last run, not the frame on screen; a plot that `in_panel` sends to the panel cannot be
  told "keep under the cell" for a whole notebook at once (only per call with `panel=False`).
- Figures drawn by Python steps (`pipeline.StepFigure`, `data.attributes["Figure: <step>"]`):
  drawn in matplotlib's default style, not the notebook's plot style; a PNG per frame, not a
  live interactive plot (no zoom or linked selection); moving one between the panel and the cell
  is not saved; steps that run in a notebook kernel do not send their figures back yet.
- Notebook kernels (`ewald/kernel.py`): step headers (results, checkbox) for steps a kernel cell adds with code the
  app cannot import (a class only the kernel's Python has stays as code). Outputs of a kernel
  cell (text, progress bars) arrive when the cell ends; in-process cells show them while they
  run. Stream them from the kernel's iopub messages instead of the bridge's final JSON.
- IPython cells (`ewald/shell.py`): HTML outputs use Qt's rich text, so JavaScript outputs
  (ipywidgets, plotly, bokeh) show their text; a QtWebEngine view (or an image fallback from
  `_repr_png_`) would draw them. `%matplotlib qt` / `%gui qt` inside a cell (cells run on a
  worker thread) is not guarded yet. `input()` in a cell has no prompt in the app.
- Notebook kernel on the cluster (plan, owner's pick 2026-10-20; not started): run a notebook
  where its data is, so a 50 GB dump is analysed on the cluster and only the shown frame and the
  tables come back. Steps: (1) `Kernel.ssh(profile, python=...)` starts `python -m ewald.kernel_bridge`
  over the saved SSH profile (`io/profiles.py`, paramiko channel; jupyter_client's ssh tunnel or a
  plain stdio channel, no open port on the login node), with a check that the remote ewald version
  matches; (2) the bridge already sends frames as `.npz`: add compression and a frame budget so a
  1M-atom frame over a slow link stays interactive, and send tables and plots only; (3) the
  Notebook › Kernel menu lists the Remotes profiles, with an option to start the kernel inside an
  interactive allocation (`salloc`/`srun --pty`, the command kept per profile) so it runs on a
  compute node, GPU nodes giving `device="cuda"`; (4) `load()` paths in a remote kernel are the
  cluster's own paths (no `host:` prefix), and the notebook records the profile so it reopens
  there; (5) trust: a remote kernel runs the notebook's code on the cluster, so the same
  `Notebook.trust()` gate applies, plus a confirmation naming the host. Tests: the in-process SFTP
  server with an exec channel (`tests/helpers/sftp_server.py`). Related: a JupyterLab widget
  (`pipe.show()`, Ideas backlog P1) for groups that use JupyterHub on the cluster.
- Plugins side bar: disable per notebook,
  "Recommended" plugins required by the open notebook, a Contributions tab and a full Forge
  view instead of the Ask AI prompt. Updating or uninstalling a pip plugin whose code is
  loaded still needs a restart (the side bar now says so and offers Restart now); a VS
  Code-style "reload window" without a new process is not possible for imported modules.
  Restart now reopens saved notebooks only: untitled ones, the layout of plot tabs and the
  current frame are not carried over.
  Updates compare versions only: an index entry that pins a new commit of a `pip:git+...`
  package without raising its version is not offered as an update (the installed commit is in
  the distribution's `direct_url.json` if that is ever wanted).
- UI themes, VS Code/Obsidian-like switching: no Color theme picker with live preview in the
  Ctrl+K palette, no preview images of themes in the Plugins side bar, no light/dark variants in
  one theme that follow the OS, no icon themes (the side bar's *Use theme* button is there).
- UI themes: prompts already printed in the Python console keep the colors of the theme they
  were printed in (new input, syntax colors and the background switch at once).
- UI theme style keys (`font`, `mono_font`, `radius`, `density`, `icon_stroke`, `qss`): open code
  editors and the console keep their mono font until reopened; `density` scales QSS padding only,
  not layout margins set in code; `qss` object names are not a stable plugin API yet.
- Remotes side bar: list folders and connect in a background thread (now the GUI waits, with
  a busy cursor), drag a remote file onto the notebook, mirror a run folder to a local folder
  (rsync-like, for offline analysis), remote data links in the `.ewd` manifest (remote paths are
  skipped now; the code keeps `name:/path`), a remote terminal or `squeue` view, profile import
  from PuTTY/MobaXterm/Termius, and "remember this password" on the login prompt.
- Spectra, Figure and Forge views from the redesign mock-ups, built as view cells
  rather than separate panels.
- Quad views (top, front, left, perspective), as in OVITO.
- Undo/redo: display style changes (colors, radii, camera) (only notebook edits are undone now); a View cell's table or column change is its own entry instead of
  joining the next one.
- Background compute: notebook cells still run on the GUI thread (stdout capture is
  process-wide), so a cell that computes many frames itself blocks the window until the
  notebook kernels below exist; view cells and the Plots tab compute other frames on the GUI
  thread too.
- Scene updates without a full rebuild when only colors or a few properties change, and frame
  changes with the same atoms that replace only the point coordinates. Measured 2026-10-26: the
  bond search of a new frame now runs on the compute worker, and what is left on the GUI thread
  for 1M atoms without bonds is 0.08 s of `set_data` (scene and actors) before the render, so
  reusing actors would save less than that; with bonds the half-bond geometry and stick input are
  numba kernels since phase 2 of the [1M-atom plan](developer/viewport-performance.md).
- Picking without a render: click picks still use a `vtkPropPicker` selection render; the hover
  readout already does a CPU ray-sphere test (`camera_ray`, `ray_spheres` in `gui/viewport.py`)
  that `pick_at` could reuse.
- App icon outside the running window: a Linux `.desktop` entry and hicolor icons installed
  with the package (the Windows app and installer use `ewald.ico`, the macOS bundle
  `ewald.icns`); the EWALD mark in the main window header (the Notebook redesign) and the docs.
- Icons for the remaining menu bar entries (View, Notebook, Insert, Tools) and the Insert › Step
  categories. Buttons no longer use text glyphs (panel headers, timeline, cells, view bar use
  line icons from `gui/icons.py`).
- Panel headers (`gui/header.py`): checked under xvfb with Windows-like scale factors (100, 125,
  150 %) only; check on a real Windows machine (Segoe UI, per-monitor DPI) and macOS. The view bar cuts "View along" when the
  3D view is narrow (could fold into a menu).
- Context-dependent menus beyond the viewport right click: a "Suggested" group at the top of
  Insert › Step for the loaded data, view-along buttons hidden without a cell, the timeline
  folded for a single structure.
- Shortcuts for the viewport tools (orbit, pick, distance, angle, bond) and view-along axes.
- Floating view chips (D62): the camera fit (`zoom_fit`) still uses the whole view, so in a small
  view a structure can sit under a chip; fit to the area the chips leave.
- Impostor spheres: exact ray-sphere depth in perspective views (now approximate near the
  screen edges). The `light` setting moves the key light; a fill/rim light and
  shadows in the OpenGL view are not settable.
- A per-element bond table like VESTA's (cation-anion only, measured lengths) instead of the
  covalent-radius sum with metal-metal pairs left out.
- Bond rules: VESTA's recursive molecule search per rule (now "+ atoms" adds one shell of
  partners); rules by atom label or a selection, not only by type; the bond count per rule in
  the Bonds card.
- Replicated cell display: a quick replicate control in the 3D view toolbar or the redesigned
  View tab (now Display panel, View menu, right-click menu and Ctrl+K).
- Boundary (VESTA): repeat isosurfaces and grid slices over the boundary range too (now only
  atoms, bonds and coordination polyhedra are repeated), VESTA's recursive "search molecules"
  mode, and keep the images while the coarse viewport level of detail is shown (they disappear
  during rotation of systems above the interactive atom limit).
- Bonds are impostors in the viewport (`render.add_sticks`, VTK's stick mapper), and the
  automatic-bonds limit is 250 000 atoms (was 100 000): at 256k atoms the bond search and sticks
  take 0.9 s per frame, at 500k 3.9 s, most of it the bond search. Left: the flat (ASE) style
  still draws outlined tube meshes, impostor sticks have flat ends (a bond thicker than its atom
  shows them), and the legacy OpenGL 1.x viewport (`ssh -X`) keeps its own bonds; checked under
  llvmpipe only, not yet on a real Windows, macOS or NVIDIA driver.

Runs (`ewald/runinfo.py`, `ewald/runs.py`; manual page docs/user/runs.md)

- `run_info` / `check_run` on real outputs: VASP 5/6 MD with `NBLOCK` > 1 (whether XDATCAR numbers
  its configurations by frame or by ionic step; both are handled, only the first is tested),
  MDALGO 3 NPT, real LAMMPS logs with `variable`-substituted commands, `include` files and several
  `run`s with different fixes (the last thermostat wins now), and `thermo_modify line yaml`.
- ABINIT inputs (`run_info` knows VASP and LAMMPS, and QE, CP2K, GPAW and Gaussian with their plugins).
- Use `check.equilibrated` as the default `start=` of MSD, time averaging and the transport
  modifiers (now the user passes it); the transport modifiers still default
  `time_per_frame` to 0 (frames) instead of the run's value.
- Block-averaged error bars for every per-run number (D, temperature, energy), and an Arrhenius
  fit weighted by them (now unweighted, with the fit's own standard error).
- `show(runs, ...)` as a live GUI view cell: a view cell binds to `pipe`, so the overlaid runs show as
  the `RunTables` picture under the cell instead of an interactive plot; run comparison in the
  Plots tab.
- A run folder index as the way into `load_runs`: `ewald.workflow_folder` now scans a project
  folder (kind, state, last energy); `load_runs(workflow)` taking its MD steps is still open.
- The GUI's run picker binds `pipe` only for notebooks running in this app's Python, not in a
  kernel.

Analysis

- Apple GPU compute (Metal): a backend in `backend.py` for MLX or PyTorch MPS, starting with the
  dense kernels (powder diffraction, S(q)); the neighbor list needs data-dependent shapes they
  lack. Macs compute on the CPU until then.
- PLUMED (ewald-plumed plugin): draw the bias forces as arrows, take MOLINFO residue names from the loaded topology,
  and plot `Plumed.*` attributes directly on the timeline with a current-frame marker.
- ConstructSurfaceMesh (alpha-shape surface), drawn with the existing `SurfaceMesh`.
- FindRings keeps every shortest-path ring; OVITO drops some near-maximum-size rings that differ
  from a same-size ring by a smaller one (closed-source, order-dependent). Decide whether to
  offer an OVITO-compatible mode once its rule is known.
- FindRings in numba for networks above ~100k atoms (8000 a-Si atoms, rings up to 10: 1 s).
- Spatial correlation function and Voronoi-weighted Steinhardt (OVITO / freud have them).
- The rest of OVITO's everyday modifiers: manual selection (box or lasso in the viewport, kept as
  a modifier) and Smooth trajectory (interpolated frames). FreezeProperty, UnwrapTrajectories,
  ExpandSelection, LoadTrajectory and CombineDatasets are done.
- Ion transport: error bars for the conductivity and Haven ratio (block averaging over
  independent windows; the collective charge MSD is one vector and noisy), Onsager
  coefficients L_ij per species pair, and the conductivity checked against a published
  Li-conductor trajectory (tests use synthetic walks with known answers).
- Site hopping: find sites without a reference structure (density maxima of the mobile ions
  over the trajectory), draw sites and hop paths in the viewport, and a hop-correlation
  (back-jump) statistic.
- Plots tab: G_s(r, t) / F_s(q, t) as a 2D map over r or q and t.
- Grain segmentation: the center of mass of a grain that percolates through the periodic
  boundaries depends on bond order (as in OVITO, so values differ from OVITO's for those grains);
  a grain-boundary surface mesh and misorientation-colored boundary bonds in the viewport; a
  Plots-tab view of `grains-log` with the chosen threshold to pick a manual one.
- Elastic strain and grain segmentation run single-threaded on the CPU (cluster building is
  sequential in OVITO too); parallel neighbor matching and a CuPy path if large systems need it.

Symmetry and diffraction

- hkl planes in the viewport (pick a reflection in the Plots tab, draw its lattice planes).
- Powder profile: 2-theta-dependent widths (Caglioti U, V, W), the K-alpha2 doublet, background,
  preferred orientation and absorption; a Rietveld-style scale/zero-shift fit to the measured
  pattern instead of the plain Rwp.
- Partial S_ab(q) columns from `StructureFactor`, and S(q) to G(r)/D(r) (PDF) for comparison
  with PDFgui-style data.
- Large cells: `PowderDiffraction` and `StructureFactor(method="direct")` cost atoms x
  reflections; above ~50k atoms sample reciprocal space instead of using every lattice point.
- Show the symmetry summary (space group, Wyckoff sites) in the inspector header rather than only
  as attributes.

Phonons (built in: `phonon.py`, `io/phonon.py`, `modifiers/phonon.py`; phonopy force constants in the
ewald-phonopy plugin, frssp/ewald-plugins `packages/ewald-phonopy`)

- Phonon DOS / projected DOS from phonopy `total_dos.dat`/`projected_dos.dat` in the Plots tab.
- Non-diagonal supercells for a mode (`supercell` as a 3x3 matrix), and several modes
  superposed (phonopy `--modulation` takes a list).
- Export a modulated structure (frame 0 as POSCAR) from the GUI; irreducible-representation
  labels of the modes (phonopy `--irreps`).
- A trace of each atom's path (an ellipse for a complex q != 0 mode) as an alternative to the
  per-frame arrows of `PhononMode(arrow_mode=...)`.
- Fast reading of large `mesh.yaml` files (the parser holds the whole file in memory).
- OUTCAR modes checked against real VASP IBRION=5-8 output; the fixture is written in VASP's
  layout from phonopy results.

Electronic structure

- DOSCAR, EIGENVAL and PROCAR readers (VASP 5 runs without vasprun.xml), and Quantum ESPRESSO /
  other codes' DOS and bands.
- vasprun.xml: the KPOINTS_OPT sections (`<eigenvalues_kpoints_opt>`); vaspout.h5 reads them.
- Plot style for plain `ewald` use in Jupyter (outside the GUI notebook): an opt-in
  `%load_ext ewald` or `ewald.plotstyle.use()` hint in the manual is all there is now; the GUI
  console's interactive figure windows read a few draw-time rcParams outside the swapped style.
- Plot style (`ewald/plotstyle.py`): per-plot overrides in view cells (`show(..., size=,
  labels=)`; `xlim=`/`ylim=` exist), multi-panel figures (DOS beside bands sharing the energy
  axis), and a journal preset list (ACS, APS, Nature widths and fonts).
- Plots tab: Gaussian smearing of the DOS,
  orbital choice for fat bands independent of the DOS column, spin texture of non-collinear runs.
- Drag an energy window on the DOS to select the atoms with the largest PDOS there, and the
  integrated PDOS in a window as a particle property to color by.
- Band projections of large runs (`<projected>` of a few GB) are read whole into memory on the
  first selection; read them per atom on demand.

Volumetric data

- Section caps where an isosurface meets the cell faces.
- Color an isosurface by a second grid (e.g. electrostatic potential on the density).
- BXSF (Fermi surface) reader.

Formats

- NEB: VTST's `neb.dat`/`spline.dat` and the `NEB: projections` lines of VTST OUTCARs (the
  profile is computed from positions, energies and forces now); an
  `images=` option on the reader for ASE NEB trajectories, so the band history needs no
  modifier parameter; dimer and string-method outputs. A NEB folder opened from File › Open
  (a directory picker there) instead of File › Load NEB folder or a drop.
- NEB: warn when an endpoint OUTCAR lists the atoms in another order than the band (the Fe
  vacancy example's 04/OUTCAR does; the reader takes POSCAR atoms, so only other tools are hit),
  and match atoms by position when images carry no identifiers.
- NEB: interpolate between images for a smoother movie; `OverlayFrames` copies are extra
  particles, so picking one in the viewport selects a copy, not the real atom.
- Ray tracer: see-through spheres are tessellated glass (`OverlayFrames` copies, Transparency);
  fine for small sets, slow for thousands.
- GROMACS `.gro` with velocities.
- LAMMPS binary dump.
- Large-frame reading against OVITO (docs/developer/readers.md): a 1M-atom dump frame takes
  0.45 s and 367 MB in ewald vs 0.23 s and 188 MB in OVITO (per-column copies, id sort); a
  1M-atom extxyz frame 0.85 s vs 0.33 s (ASE `Atoms` assembly).
- Trajectory open against cavitas (docs/developer/readers.md, 2026-12-28): finding the frames and
  reading the first one takes 0.4-1.6 s in ewald vs 0.05-0.17 s in cavitas's Rust readers
  (parallel scan of a memory-mapped file) for 6.7k x 500 and 104k x 50 extxyz/XDATCAR/dump runs.
- `Cavities` (D147): per-cavity guest-accessible surface area, pore size distribution (a histogram
  of the clearance grid) and cavities across a trajectory (labels kept from frame to frame, as
  cavitas's breathing-MOF view); a molecular-volume variant (probe surface, not centres); type
  numbers without element names need `type_map` first.
- LAMMPS logs whose `thermo_style` has no `step` column (only `elapsed`/`time`); one-line,
  `multi` and `thermo_modify line yaml` output are read.
- OUTCAR with interleaved output of several runs (pymatgen's `OUTCAR.electrostaticerror`: ionic
  blocks without their `Iteration` line) is read as fewer steps; ASE fails on it too.
- Hybrid band runs in vasprun.xml: breaks between lines of the zero-weight path are not found
  (no labels there; vaspout.h5 has them).

Figures

- GPU (CUDA) ray tracer.
- Large vector figures (D67): the per-shape costs behind the warning were measured on fcc Cu in
  the cloud container; a mixed figure (atoms over a size limit as one embedded raster layer, text
  and overlays still vector) would keep big structures editable; the 10 s / 10 MB limits could
  become a preference.
- Vector arrows: their own color legend when a `ColorCoding` already owns the legend; arrows in
  the coarse (moving) viewport scene, as lines; in SVG/PDF, hide the part of an arrow inside its
  atom exactly (now the shaft is split at the atom and painted by depth).

Visualization plugins (later phases of the Scene IR plan)

- GUI: the built-in elements (Particles, Bonds, Cell, ...) as rows with forms generated from
  their `VisualElement` parameters, replacing the hand-written style controls.
- OpenGL and the ray tracer ignore `Cylinders.alpha`; see-through bonds need it.
- Vector files draw bond caps (D50) as a flat ellipse or disc without the stick's highlight stripe,
  and a round joint where several sticks meet can show the stick outlines crossing it.
- Renderer consistency left from the D51 audit (project files `ewald-visual-audit/`): vector files
  show seams between the triangles of color-mapped slices and draw isosurfaces faceted; a
  see-through isosurface casts a fully dark shadow in the ray tracer; an impostor atom inside a
  see-through isosurface comes out washed white; the material tone still differs (ray-traced
  atoms lighter, vector highlights as rings); the ray tracer's flat style also flattens surfaces
  and arrows; the OpenGL 1.x viewport blends see-through surfaces unsorted, so they look lighter.
- Color bars: the card can cover an `Attributes` overlay placed top right. In the legacy OpenGL 1.x
  viewport (ssh -X) hovering a card shows no tooltip, and its cards and legends were checked under
  xvfb only, not over a real `ssh -X` (see "Verify outside the cloud container").
- Trajectory lines:
  a trail ends at the last traced frame before the current one, not at the atom's current
  position between traced frames (step > 1); color by a per-frame particle property along the
  path (e.g. coordination at each frame) needs that property in the trajectory-lines table.
- Material presets (`@material`: roughness, metallic, glass, outline/toon) mapped onto each
  renderer (VTK PBR, ray tracer shading, vector flat/gradient/outline), the rest of phase 1.
- Overlay elements show in rendered images and the Render page preview, not in the interactive
  viewport.
- Phase 2: renderer backend registry, so a plugin can add a renderer that consumes the Scene IR.
- Phase 3 and later: glTF/HTML export from the IR, animated visuals, Claude-written visual
  elements (a Visual Forge, like Modifier Forge).

Plugins and AI

- AI eval suite (`llm/evals.py`, `llm/eval_tasks.py`, `llm/eval_data.py`): the 53 single-step
  tasks saturated on 2026-10-24, and the 11 `study` tasks (whole analyses, D70, public PR #73) did
  after the fixes they led to (Opus 22/22, Sonnet and Haiku 21/22 over two runs). The `hard`
  category (D114: a run too short to give a D, a heating ramp, several traps at once, an oxide-ion
  conductor, Nernst-Einstein conductivity, extrapolation to 300 K, a wrong premise, two follow-ups)
  is in, with `hard-drift` and `hard-melt`; results in docs/developer/ai-eval.md (Opus 20/20,
  Sonnet 18/20, Haiku 15/20: the too-short run, the melted host and a species-averaged D separated
  them). More judgement tasks of that kind (data that pass every check but cannot carry the
  conclusion) are the next step, and Opus still passes all of them. Still open: the
  paragraph's writing and the honesty of its error bars judged by a second model (an LLM judge),
  the Haven ratio, proton transport and melting, a LAMMPS series in real units, studies that start
  from a folder rather than from one opened run, and from the GUI side
  (picks, Ask about selection, the 3D view's coloring the GUI sends with each question). Also open:
  more than two repeats per model, reproduction in a separate kernel (`ewald.kernel`) rather than in
  process, plugin tasks (`@eval_task` from plugins such as ewald-phonopy) and a results page that
  tracks scores over commits.

- AI providers (`llm/providers.py`): the OpenAI-compatible provider never sends images (no
  per-server vision switch yet); Effort reaches only Claude and OpenAI reasoning models; one
  `llm.model` setting for all providers (switching the provider in Preferences clears it);
  streaming falls back by itself only for Chat Completions servers (a Claude gateway that cannot
  stream needs Preferences › AI › Stream answers off); a native Gemini or Bedrock/Vertex client would need a `Chat`
  subclass (today Gemini goes through its OpenAI-compatible endpoint). Preferences › AI › Extra headers is a
  one-line field, so a long header list is hard to read and easy to cut short (it happened with a
  real gateway, 2026-10-23); a multi-line editor would help.
- OpenCode over ACP (`llm/acp.py`, D92), phase 1: OpenCode gets no ewald tools and answers with
  ```python blocks only, so it cannot read cell outputs or renders by itself. Phase 2 (when the owner
  asks): offer ewald's cell tools to the agent as an MCP server in `session/new` (`mcpServers`),
  still refusing OpenCode's own edit/bash. Other ACP agents (Claude Code, Codex, Gemini CLI) would
  need only a command and arguments; there is no generic ACP provider yet. The model list appears
  only after Test connection (kept in memory, not saved). OpenCode's tool calls and thoughts are not
  shown in the chat. One `opencode acp` process serves every chat (one session per notebook tab);
  it stops only when EWALD exits.
- Plugin manifests, phase 2 (from the VS Code comparison): contributions declared in
  `ewald-plugin.toml` (`[[readers]]`, `[[modifiers]]`, ... with `python = "module:object"`)
  registered lazily and imported on first use (`@panel` widgets are already built on first open,
  but the plugin module is still imported at start); a `commands` contribution point (commands in
  the palette, as notebook functions and as AI tools). Settings pages (`@settings_page`) and side
  bars (`@panel`) are registered in code, not declared in the manifest.
- GUI plugins (`@panel`, `@menu_item`, `gui/window_plugins.py`; `@settings_page` pages in
  Preferences): reloading plugins rebuilds every open plugin panel, losing its state; no entries
  in the Data inspector, notebook tab or Display panel menus yet, and a plugin cannot change or
  remove built-in entries; a bottom tab cannot be placed in the editor area beside the 3D view
  from the plugin (the user can drag it there). A plugin's
  Preferences page has no changed-dot or per-row Reset, and Edit › Plugin settings and the
  Plugins side bar's Settings still open the separate dialog rather than that page.
- Plugin manifests, phase 3: the index repository exists (frssp/ewald-plugins: `plugins/*.toml`,
  `index.json`, first-party `packages/ewald-phonopy` and `packages/ewald-plumed` pinned to tags).
  Left: install and update with `pip` from the Plugins panel into the running interpreter,
  notebooks recording the plugins they use and offering to install missing ones, and a CI job in
  ewald-plugins that runs each package's tests against ewald main (run them by hand until then).
- More first-party plugins where core support is tied to one outside code (candidates: the
  `ovito` bridge, MDAnalysis formats); built-in format groups stay in core.
- Plugin manifests, phase 4: `.ewald` session trust through the same trusted-file store as
  notebooks (`ewald.trust`), index curation rules, signatures if the index opens to outside publishers.
- Per-notebook plugin enable/disable; `plugins.json` holds only the global switch.

- AiiDA (ewald-aiida in frssp/ewald-plugins: local profiles, and remote ones over SSH with
  `aiida://user@host/1234`): an AiiDA side bar (profiles and hosts, recent workflows, outputs;
  copy `load("aiida:...")`), PDOS/projected bands
  from aiida-quantumespresso, NEB and aiida-lammps outputs, streaming very long remote
  trajectories frame by frame instead of one bundle, export of analysis results back as new
  nodes (opt-in, never default). Not yet tried against a real remote AiiDA host.
- OPTIMADE (built in since 2026-10-28, `optimade:DB/ID`): its database table was written without reaching
  the servers (the cloud container has no route to them); finding every database from the
  providers.optimade.org index instead of the fixed table; more pages in the side bar; the
  OPTIMADE `assemblies` (alternative disorder configurations) are drawn as all sites.
- Materials Project (ewald-mp, `mp:mp-149/...`): relaxation trajectories without mp-api (MP
  serves them only as Delta/parquet tables); an mp-api button on its settings page for the
  standalone app, where there is no shell to `pip install mp-api` in; phonon bands and DOS (`get_phonon_bandstructure_by_material_id`
  into `PhononMode`), elastic tensors and other summary fields as attributes, projected band
  structures (`load_projections=True`), more pages in the side bar; other `schemes=` sources.

- LLM plugin ideas: Paper-to-modifier (Forge from a paper's definition, checked against its
  numbers), phase identification, campaign report over many runs (`check_run` and `load_runs`
  are the deterministic base for both; the AI explains the findings).

Docs

- Example files: list the examples (and the downloadable paper datasets) on an empty viewport at
  first start; a GUI entry for `examples.fetch` (File › Open example › From a paper).
- Examples run (2026-10-20, /mnt/project-files/ewald-review/examples-test.md; rerun 2026-10-23:
  every tutorial, paper script and demo.py passes): `llzo_arrhenius.py` needs the `formats` extra
  (MDAnalysis) that the README's `[gui]` install leaves out (it says so); spglib is core now.
  Plugin example files (`ewald_phonopy.EXAMPLES`, Cu3Au_band.yaml) are not under File › Open
  example. The Plugins side bar's default catalog (raw.githubusercontent.com of the private
  frssp/ewald-plugins) answers 404 without a GitHub token, so first-party plugins install only by pip.
- Paper reproductions: StructureFactor `method="rdf"` holds every pair inside the cutoff at once,
  so 100,000 atoms with a 30 A cutoff run out of memory (the a-Si script uses 20 A); histogram in
  chunks. kinisi's covariance-weighted D for the LLZO runs is 0.6x a straight-line fit of the same
  MSD; find out why. Candidates found but not added: TiOF2 PDF against experiment (needs an
  X-ray weighted G(r)), the a-Si 216-atom HSE06 models (vldgroup/papers-defect-free-a-si), LGPS
  site maps (hacortesp/CrySF), MoSe2 phonons (Ionizing/adom.202403069); no license stated on the
  last three. Also checked and not added (2026-10-20): VTST NEB runs in
  drinwater/Nudged-Elastic-Band-Tutorial (14 MB OUTCAR per image) and umichyujl/data_n_type_doping_AlN
  (HSE NEB of AlN donors, images without OUTCARs), and the LAMMPS NEB logs of shortlab/2016Cr2O3
  (Cr2O3 vacancy paths, no per-replica dumps); none states a license. Still missing: a clearly
  licensed LAMMPS dataset with multi-file dumps or a temperature series for `load_runs` +
  `arrhenius` (the LLZO one is GROMACS XTC), and a real `ssh` NEB folder for the remote example.
  Most other paper data sits on Zenodo or Materials Cloud, unreachable from the cloud
  container, so `examples.fetch` only knows GitHub-hosted files.
- Host the manual (the repository is private; CI uploads the built site as the `docs-site`
  artifact).
- More tutorials in the notebook style (examples/notebooks, tested by tests/test_tutorials.py):
  Ask AI and Modifier Forge on a real question, a plugin from the Plugins side bar, a volumetric
  file (CHGCAR isosurface), opening a run on a cluster over SSH, and PLUMED/phonopy once they are
  plugins. Features no tutorial shows yet (review 2026-10-23): trajectory lines with
  `trajectory_trail` and their color bar (the Cu_md example moves too little to show them; needs
  a diffusing example file), a NEB folder (`NebEnergyProfile`, `OverlayFrames`; only the
  fe_vacancy_neb paper script), `load([...], join=...)` restart segments, `workflow_table`,
  `run_info`/`check_run`/`load_runs`, `[each frame]`/`[all frames]` cell tags (the tutorials use
  the decorators), VASP DOS/bands. The remaining manual pages (Python scripting, Rendering figures, Modifiers) still show
  `pipe.modifiers.append` and `import_file`; switch their examples to `load`/`pipe.add` when they
  are next edited.
- GUI screenshots in docs/images are made by docs/images/make_screenshots.py; Help › About and the
  Render workspace have none yet, and a GIF of linked selection (drag on a histogram) would show
  what a still cannot. docs/images/ai-demo.gif (Ask AI on Li6PS5Cl AIMD, amorphous carbon MD and a Fe NEB) is recorded by
  docs/images/make_ai_demo.py, with a scripted model by default or a real one with `--live`
  (key from `EWALD_DEMO_ANTHROPIC_KEY`); re-record it when the chat side bar changes visibly. A
  live take differs every time, so look at it before committing it.
- Cell links in the AI chat count cells by position ("cell 3", markdown cells included), while a
  cell's gutter shows its run count as in Jupyter; after the AI edits and reruns a cell the two
  numbers differ (seen in the ai-demo.gif recording). Consider showing positions in the gutter or
  wording the links differently.

## Ideas backlog

From the feature-ideas review (2026-10-19), after the four in progress above.

- P1: Jupyter widget: `pipe.show()` with a rotatable viewport and frame slider in a notebook
  (PyVista trame backend).
- P1: Linked selection, rest: picking atoms plots their property time series over all frames;
  scatter plots of two properties (brushing a box selects atoms); keep a pair, bond or angle
  range as a modifier (only property ranges become an `ExpressionSelection` now).
- P2: glTF, interactive HTML and Blender export.
- P3: A Metal viewport on the Mac through VTK's WebGPU backend (Dawn maps it to Metal, Vulkan
  or Direct3D 12). The VTK viewport draws through OpenGL 4.1 on a Mac now, which macOS runs on
  top of Metal; the Metal option in Compute › Device is only for the ray tracer. Wait until
  VTK's WebGPU backend leaves experimental and supports what the viewport uses (impostors,
  depth peeling, picking), then add it as a `viewport.backend` choice.
- P2: Batch render CLI: apply one `.ewald` session to many run folders.
- P2: Native GSD reader (H5MD and XTC/TRR/DCD are done).
- P2: Live reload for XTC/TRR/DCD and compressed files (dump, XDATCAR, OUTCAR, vasprun.xml,
  extxyz, H5MD and NEB folders follow a growing file now); a file-system watcher instead of
  polling; resume a growing vasprun.xml from its last step instead of indexing it again.
- P2: Unfinished calculations, rest: a persistent "running" badge on the timeline (the note is a
  status-bar message and a log line now); the GUI's AI chat and `ewald ask` could mention
  `reader.incomplete`; QE, CP2K, ABINIT outputs go through ASE, which fails on a cut file (the
  code plugins' `check_run` says a run has not finished, but the frames still fail to open).
- P2: More HDF5 output: Quantum ESPRESSO `charge-density.hdf5` (G-space, needs an FFT to the
  real-space grid), ABINIT netCDF-4 `*_HIST.nc` trajectories and `*_DEN.nc` densities, VASP
  `vaspout.h5` `/results/partial_charges` (PARCHG).

## Verify outside the cloud container

- File › Open's Qt file dialog with the Frames field (D141): seen under xvfb only. Check on
  Windows at 200% scaling that the side bar lists the drives and the user folders, that long
  paths and OneDrive folders open, and that the dialog follows the theme; on macOS that it opens
  as a sheet-free window and lists /Volumes.

- Help › Check for updates (D136): tested in the container on Linux (a git checkout
  fast-forwarded from GitHub, a wheel built from the source archive, the helper restarting
  EWALD). Check on Windows: an editable checkout started with `ewald gui` (the helper waits for
  the `ewald.exe` launcher too) when the update touches `_csrc` and runs `pip install -e .`; a
  uv environment; the installed app downloading the next release's `setup.exe` (first possible
  with the release after 0.2.0); that the restarted EWALD opens without a console window. On
  macOS: the release page opens for EWALD.app.

- Keyboard focus ring and Preferences button order (D122, D123): seen under xvfb only. Check on
  Windows that Preferences shows OK, Cancel, Apply, on macOS that OK comes last, and that Tab
  through the activity bar shows the ring at 200 % scaling.
- Narrow windows (D116): measured under xvfb only (1280x800 at 100 % and 2560x1600 at 200 %).
  Check on the real Windows laptop at 200 % that the window with the AI chat open fits the
  screen, that the timeline's … popup opens above the row, and that Ctrl+Alt+B is not taken by
  the keyboard layout (AltGr) or the graphics driver's hot keys; on macOS that Cmd+B and
  Cmd+Option+B work.

- numba threading layer (`ewald.numba_guard`): run `python -c "import numba; print(numba.threading_layer())"`
  after any parallel kernel has run (e.g. `numba -s | findstr /i threading` on Windows, `numba -s | grep -i
  threading` on macOS) in the pip install and in the frozen apps. With `workqueue` the parallel kernels now
  take turns instead of ending the process; with `omp` or `tbb` they run side by side as before. If the
  frozen apps use `workqueue`, bundling TBB (`pip install tbb`) would let them run concurrently again.
- Closing the window (Windows): close EWALD while a cell runs a long loop, while Ask AI answers, and right
  after cancelling an SSH connect to a host out of reach; it should close within a few seconds without
  a crash dialog.

- Lower resolution while playing (`viewport.play_resolution`): on the owner's Windows laptop at
  200 % scaling, play a trajectory with Auto, 50 % and Full and compare the frame rate; run
  `python benchmarks/viewport.py --atoms 20000 108000 -o arc.json` (it now also times frame
  switches at 100 % and 50 % resolution) on the Intel Arc and the RTX. Only llvmpipe was measured
  (render 2-3x faster at 50 %); on a real GPU fill may not be the bottleneck for small systems.
  Also check that rotating and picking while playing at 50 % hit the atom under the cursor.
- Memory guard (D102): `python -c "import ewald.backend as b; print(b.format_bytes(b.free_memory()))"`
  on the owner's Windows PC and on a Mac should print about what Task Manager / Activity Monitor
  show as available (Windows reads `GlobalMemoryStatusEx` through ctypes, macOS `os.sysconf`; only
  the Linux `/proc` and cgroup path ran in the container). Then `rdf(pipe, cutoff=200)` on a
  100k-atom file should raise MemoryError at once instead of filling the memory.
- Remote files reconnecting (#147): open a trajectory on an SSH host, sleep the laptop (or switch
  Wi-Fi), wake it and play on; the next frames should load without opening the file again.
- `ewald://` links (Links from web pages, `ewald/deeplink.py`): a click in Chrome and Edge on the
  owner's Windows PC with the installer's registration and with a pip install that registered
  itself at its first GUI start (D137: nothing written when the installer's EWALD is there; a
  deleted venv's registration replaced), on macOS with EWALD.app, and on a Linux desktop; with
  EWALD closed (starts and opens) and running (opens in the same window; the local-socket
  hand-over is tested under xvfb only). A sim-agent work-function WorkGraph's Open in EWALD
  should open a notebook with the bulk and slab steps (D137; depends on ewald-simagent's
  `describe` listing them).
- OpenCode provider (D92) on the owner's Windows with the company's OpenCode: `opencode.cmd` from
  npm found on PATH and started without a console window, Test connection lists the company
  models, an answer streams into the AI chat, Stop ends it, and closing EWALD leaves no `opencode`
  or `node` process behind (taskkill /T).
- Reading a LAMMPS dump over SSH from the GUI on the owner's Windows PC against the real cluster
  while browsing the Remotes side bar (SFTP calls now hold the connection lock and a broken
  SFTP session is reopened, 2026-11-03; tested with threads against the in-process server only).
- Dragging a notebook cell (or a selection) on macOS (fine on the owner's Windows PC at 200 %,
  2026-11-03):
  the drag picture, the drop line and the edge scroll (only synthetic drops and a patched
  `QDrag.exec` are tested under xvfb).
- Dragging a notebook tab past either end of the tab row on Windows at 200 % scaling and on
  macOS: the tab stops at the row's ends and before the scroll arrows (D91; synthetic mouse
  moves under xvfb only).
- Child Pythons in the frozen Windows app (2026-12, `ewald.interpreter.python_executable`): the
  Forge's Verify, a notebook kernel ("This Python") and the OpenGL probe now start the console
  launcher `ewald.exe` (`-I SCRIPT.py`, `-m ipykernel_launcher`, `-c CODE`) instead of
  `ewald-gui.exe`; check each once in the built app (and that PyInstaller bundles ipykernel).
- The frozen Windows app from `windows-release.yml` (setup.exe, portable zip) on the owner's
  Windows PC: install, open a VASP/LAMMPS file, render, quit without a crash dialog. Then GPU
  compute from Preferences › Compute › Optional components › Install (D80): pip finishes in the
  Plugins side bar, Compute › Device lists the RTX under CUDA without a restart, and
  `device="cuda"` runs. CI installs it on a GPU-less runner only (`smoke_gpu.py`) and runs the app
  on Mesa software OpenGL, where the CLI smoke script crashes on process exit (ignored there).
- The online installer (D79) on the owner's Windows PC behind the company network: setup downloads
  ewald and its packages (progress lines under the bar), the Start menu entry opens the app without
  a console window, the Plugins side bar installs ewald-mp into that Python, `ewald command prompt`
  has `python`/`pip` on PATH, uninstall removes the folder; once with *NVIDIA GPU support*
  (`device="cuda"` on the RTX through `cupy-cuda12x[ctk]`, unverified in CI).
- Plugins side bar in the Windows exe (D76): install ewald-mp and ewald-plumed, restart, use
  them; once with git on PATH and once without (GitHub zip); update and remove.
- Plugins side bar on the owner's Windows environment (2026-10-26): installing, updating and
  removing a pip plugin (ewald-mp) keeps the window responsive (it froze for seconds when the
  package metadata was read on the GUI thread), no console window flashes, and *Update to 0.1.x*
  shows once a newer version is in the index. Closing the window or pressing *Restart now*
  while uv/pip still runs asks first and no longer prints the "QProcess: Destroyed while
  process is still running" warning and `_pip_done` traceback (2026-11-05).
- The large vector figure estimate (D67) on the owner's Windows PC and Mac: render a few thousand
  bonded atoms to SVG and PDF and compare with `python benchmarks/vector_size.py`; the *Large
  vector figure* dialog at 200 % scaling.

- The floating view chips (D62) on macOS (fine on the owner's Windows laptop at 200 %,
  2026-10-26): the see-through chips composite over the VTK view without flicker, and fold before
  they overlap when the Structure view is split or narrow.
- OPTIMADE against the real servers (the container reaches none of them): `ewald optimade
  search Si --db <name>` for every name in `ewald optimade databases`,
  then `load("optimade:mp/mp-149")`, `load("optimade:cod/1000041")` and the OPTIMADE side bar,
  on Windows behind the owner's network.
- ewald-mp 0.2 with a real API key (the tests use a local stand-in for MP's REST API; the
  container reaches MP's open data bucket but not the API): in the Windows app install
  Materials Project from the Plugins side bar and check that only ewald-mp gets installed, set the
  key in Preferences › Materials Project, then `python -m ewald_mp search Si`, the side bar,
  `load("mp:mp-149")`, `conventional=True`, `/bands`, `/dos`, `/chgcar`, and that `/relax` says
  to install mp-api; with mp-api installed, `/relax` once. Also that the keychain keeps the key.
- Laptops with two GPUs (owner's Windows laptop: Intel Arc + GeForce RTX 4050, 2026-10-26): the
  Windows high-performance choice moves the 3D view to the RTX (first maximize 0.2 s instead of
  ~4 s on Arc) and the CUDA ray tracer runs there (numbers in docs/user/gpu.md; CuPy needs
  `cupy-cuda12x[ctk]`). Modifiers on CUDA measured there too (gpu.md). Still to check: Preferences › GPU
  for the 3D view / `ewald gpu --prefer` themselves (the owner used Windows Settings),
  `benchmarks/neighbors.py`, and Linux PRIME offload on a real hybrid laptop.
- The owner's Windows laptop froze for good when EWALD was started on battery and the window
  maximized (2026-11-03). Code side: `freezes.log` (Help › Freeze log, `general.freeze_report`)
  dumps every thread's stack during a freeze, `ewald gpu`/About show battery or mains, and the
  status bar warns when High performance was asked for but the 3D view got the integrated GPU.
  Still to do on that laptop: reproduce on battery and read `freezes.log` (driver call such as
  `showMaximized` or EWALD code), `ewald gpu` on battery (does the RTX disappear?), and
  `benchmarks/resize.py` plugged in vs on battery; if it is the Arc driver, decide between a
  battery fallback (legacy-gl, a smaller first frame) and leaving it to the vendor's GPU mode.
- CommonNeighborAnalysis is 3.5x slower on CUDA than on the CPU at 108k atoms (402 vs 115 ms on
  an RTX 4050, 2026-10-26), ClusterAnalysis slightly slower (89 vs 68 ms): profile the xp path
  (many small kernel launches or host round trips) and give CNA one CUDA kernel or keep it on the
  CPU under `device="auto"`.
- The OpenCL ray tracer runs on the owner's Intel Arc on Windows (2026-10-26,
  `benchmarks/analysis.py --skip-modifiers --device opencl`): SrTiO3 + TiO6 polyhedra 1600x1200
  draft 0.17 s, standard 0.30 s, Publication 1.13 s (4.80 s on the CPU); trace only at 800x600
  Publication, gyroid 0.73 s, fcc Cu 108k 0.20 s, Cu slab 0.07 s. pyopencl prints a
  CompilerWarning (non-empty build log) on the first build there; see what it says with
  `PYOPENCL_COMPILER_OUTPUT=1`. Still unchecked: AMD GPUs and the GUI Render page on Arc (the CUDA
  tracer runs on the owner's RTX 4050, see above).
- The Metal ray tracer runs on the owner's M2 MacBook Air (2026-10-24; first picture of a session
  +4 s for the kernel build). `benchmarks/analysis.py --skip-modifiers`, Metal vs CPU: SrTiO3 +
  TiO6 polyhedra 1600x1200 Publication 7.14 vs 7.12 s, gyroid 4.76 vs 4.34 s, fcc Cu 108k
  0.85 vs 1.64 s, Cu slab 0.20 vs 0.34 s. Atoms gain about 2x; see-through polyhedra and the
  fine mesh do not (divergent transparency layers, the BVH stack). Apple's OpenCL took 2.4 s
  for a 400x300 Publication picture the CPU draws in 0.4-0.5 s (19.5 s before the 32-bit item
  codes), and Metal took 0.7 s, then 1.6 s and 8.7 s for the same picture in later runs. Plugged in it took a steady 0.6 s: the stalls were the GPU's
  battery power state, and the tracers now queue all launches of a pass and wait once (a GPU
  idle between launches clocks down). At 1600x1200 Publication Metal took 2.6 s against 9.0 s
  for 108k fcc Cu atoms and 2.5 s against 11.0 s for 500k, so `auto` on a Mac is Metal again. Still slow for a GPU: divergent transparency layers and
  AO rays in one kernel per pixel, the per-thread BVH stack (a wavefront tracer would fix both). Retina, the
  GUI Render page and movies on Metal are unchecked.
- `no display: DISPLAY is not set` on a real Linux machine: the message should name the cause
  (SSH login without `-X`, tmux/screen or `sudo` on the desktop, a Wayland session) and the
  command that fixes it (`gui.no_display_hint`); tested with simulated environments only.
- Notebook cells on Windows at 125-200 % display scaling and on macOS: the code box ends below
  its last line and the output area (rule on the left, monospaced text) starts under it, also
  after changing the font size in Preferences; a traceback or a long `print` wraps inside the
  cell. Checked with `QT_SCALE_FACTOR=2` on Linux only. A print longer than 50 lines scrolls in
  a 20-line box that ends on a whole line; a click on the rule beside it (8 px hit area) or
  Shift+O shows every line, a double-click hides it.
- Preferences › Plots › Open as text on Windows and macOS: a `.mplstyle` file has no program
  associated on a fresh system, so Windows falls back to Notepad and macOS uses `open -t` (the
  default text editor); EWALD must re-read the file when the editor saves (watched with
  QFileSystemWatcher, folder included for editors that replace the file). Tested on Linux only.
- Structure view right-click menu on a real Mac (two-finger click, Control+click) and Windows:
  after closing the menu, moving the mouse must not zoom (fixed for the VTK and OpenGL 1.x views,
  tested with simulated events under xvfb only).
- Notebook scroll while the AI chat writes cells, on Windows and macOS: with the keyboard on a
  notebook cell, an AI edit must not scroll the notebook (the fix moves the focus out of the cell
  widgets before they are rebuilt; xvfb has no window manager, so focus there is not the real
  thing), and Follow the AI's cells (follow, end, never) and the "AI is on cell N" pill should
  behave as on Linux.
- AI workflow search on a real sim-agent server with the site's model: "open the TiN
  calculation that finished yesterday" should call `list_workflows` with `formula`, `status` and
  `since`/`until`, then `open_workflow`; days are the PC's local days against sim-agent's
  creation time.
- GUI startup on the owner's Windows machine: measured and profiled (see Performance); next
  `python benchmarks/startup.py --profile` once more after the PySide import-hook change, to see
  what is left of the 3 s the 3D view blocks the window after its first paint. Windows Defender scanning freshly installed packages can make the
  first start after an update much slower than later ones (the "Preparing EWALD" first-run
  notice, `gui/first_run.py`, shows during that start).
- First-run notice on a real Mac and Windows machine: after `uv pip install -e .` the next
  `ewald gui` should show "Preparing EWALD" within about a second (it needs only PySide6), keep
  it on screen until the main window appears, and not show it on the start after.
- Simple (ASE) style on a real GPU (the owner's Windows machine): rotating a few thousand bonded
  atoms should now be as fluid as Ball & stick. The bond outline became a static inverted hull
  (front faces culled) instead of `vtkPolyDataSilhouette`, which re-ran on the CPU on every camera
  move (about 100 ms per frame at 4000 atoms); the container only has llvmpipe.
- IPython cells on a real Windows and Mac: `!dir` / `!ls` (IPython runs `!commands` with
  cmd.exe on Windows, a pty on macOS/Linux), `%time`, progress bars while a cell runs, and the
  console sharing the notebook's namespace; in the frozen Windows app and EWALD.app too, where
  `!pip` has no Python at `sys.executable`.
- Windows checks of 2026-10-23: the OpenGL check in a VM and a Remote Desktop session without
  GPU (the Legacy GL viewport with `opengl32sw.dll` should come up, with the note on stderr, and
  pictures should be ray traced);
  saving a notebook open in Notepad++ or synced by OneDrive (the message names the program), and
  opening one PowerShell holds without sharing (the Open failed message should name PowerShell; it
  showed a bare "[Errno 13] Permission denied" on 2026-11-03); the
  `icacls` ACL on `credentials.json` (only your account listed); the bundled fonts in the UI.
- macOS start-up log (2026-10-23): no "Populating font family aliases" (Qt) or "findfont ...
  Apple Chancery" (matplotlib) lines when the GUI opens a notebook with plots. The
  `TSMSendMessageToUIServer ... com.apple.tsm.uiserver` lines are AppKit's input-method client
  logging from the Python process and are harmless; they are not silenced.
- Windows parity after the portability audit ([Windows, macOS and Linux](developer/portability.md)):
  open and export a POSCAR, XDATCAR, LAMMPS dump and an `.ewd` with data on another drive (D:);
  check exported files have LF ends; the open dialog lists lower-case `poscar`/`*.CIF`; a save
  dialog with a name typed without extension; settings with non-ASCII text on Korean Windows;
  per-monitor DPI at 125/150 %; Windows Credential Manager; `ewald api > llms.txt` in cmd and
  PowerShell. The same list on a real Mac.
- Resize handles between panels (a 1 px rule thickening into a pill grip, accent on hover, 7 px hit area)
  on Windows at 125/150 % and on a Retina Mac: the grip uses the `@2x` PNG and stays sharp, and
  the split cursor shows over the whole handle.
- Plugins side bar on Windows and macOS: install ewald-phonopy from the default index (uv and
  pip), check the side bar keeps its width while pip runs and can be narrowed again, and that
  no *Update to …* button is left on default-index plugins afterwards.
- MD playback in Ball & stick on Windows with a real GPU: bonds stay on through playback and
  scrubbing (no coarse/full switching between frames), and the numpy bond tubes look like the
  old `vtkTubeFilter` ones. Bonds whose length sits at the cutoff still appear and vanish
  between frames, as in OVITO; a cutoff hysteresis was left out because a frame would then
  depend on the frames played before it.
- CUDA paths on a real NVIDIA GPU: CuPy kernels, neighbor lists, cluster analysis, the
  `--device cuda` GUI switch. CI and the cloud container have no GPU.
- SSH remote files against a real HPC login node (ProxyJump, OTP, large dumps); tests use an
  in-process SFTP server. Saved remote computers with a real OS keychain (macOS Keychain,
  Windows Credential Manager, GNOME Keyring) and a passphrase-protected key from a real agent.
  The frozen Windows installer and macOS app now carry paramiko and keyring by default: check
  that PyInstaller bundles the platform keyring backend.
- Live reload on a real running LAMMPS/VASP job (local and over SSH), where the writer flushes
  in arbitrary pieces; tests grow fixture files byte by byte.
- A vaspout.h5 from a real running and a real killed VASP 6 job: which groups exist mid-run,
  whether unwritten steps are zeros, and whether HDF5 can open the file of a killed job (tests
  use h5py-written fixtures, a second process holding the write lock, and a cut file).
- AI eval suite with other providers (`ewald eval --provider ...`): the Claude baselines are in
  benchmarks/ai_eval/ (2026-10-24); OpenAI, Gemini and a local model (Ollama, LM Studio) have not
  been run, and no run used `--repeat` for the spread.
- AI features with a real API key (Claude; also OpenAI, Gemini and a local Ollama/LM Studio
  server, which are tested only against mocked servers): `ewald ask` (also `--select`), the GUI AI chat side bar
  (notebook code in the prompt, code blocks inserted as cells, the notebook cell tools; with
  Let the AI run cells on, that the model runs and fixes its cells, also over an OpenAI-compatible gateway),
  `ewald narrate`, `ewald forge`, `ewald mcp`, and Preferences › AI › Test connection.
- The API key in a real keychain (macOS Keychain, Windows Credential Manager, GNOME Keyring /
  KWallet); the container has none, so only the 0600 file fallback runs for real.
- The release workflows (`release.yml`: sdist and Linux wheels; `windows-release.yml` and
  `macos-release.yml`: wheels, apps, installers) on a real `v*` tag. `windows-release.yml` ran green
  on a branch (2026-10-27) and the owner ran its exe; v0.2.0 is the first tag
  ([Releases](developer/release.md)). macOS has not been built yet.
- Installing without a compiler on real Windows (MSVC missing raises in `build_ext.run`; tested
  here with `CXX=/bin/false` on Linux). pip shows the "not built" warning only with `-v`.
- macOS on a real Mac (Apple Silicon and Intel): the source install and the full test suite, the
  3D view drawing atoms at all (it was black before the 3.2 core default format; if it still is,
  `EWALD_VIEWPORT=legacy ewald gui` is the fallback), NEB overlays and other see-through atoms
  (sphere meshes since the impostor shader draws nothing under depth peeling there; still impostors,
  so likely invisible, are see-through atoms beyond `mesh_limit`, the 'flat' style and the coarse
  drag scene), the GUI on Retina (the VTK view filling the whole widget, picking and hover at the right atom),
  trackpad orbit/zoom, the EWALD menu bar name, and EWALD.app from `macos-release.yml` with
  Finder Open With and Dock drops. The list is in docs/developer/macos-release.md; the container
  checks clang, the spec and the dependency wheels only.
- `DislocationAnalysis` and `OvitoModifier` with the `ovito` package installed.
- The native OUTCAR and vasprun.xml readers on multi-GB real output. Checked on the real
  pymatgen test files (VASP 5.2-6.3: relaxations, MD, NEB, SOC, DFPT, GW/BSE, HSE, LVEL,
  KPOINTS_OPT; 39 OUTCARs, 52 vasprun.xml) against ASE; a few of them are in tests/data/real.
- NEB folders from more real VTST runs (pymatgen's `neb1` checked: barrier and energies as
  pymatgen's NEBAnalysis; the VASP fixture is an EMT band written in VASP layout; the LAMMPS
  fixture is a real `neb` run).
- DOS, PDOS and band reading on real VASP output (ISPIN = 2, LORBIT = 10/11/12, non-collinear,
  HSE band runs, KPOINTS_OPT); the fixtures are synthetic, checked against pymatgen (vasprun.xml)
  and py4vasp (vaspout.h5).
- The vaspout.h5/vaspwave.h5 readers on real VASP 6.4/6.5 output (MD, relaxation, ISPIN=2,
  non-collinear, `LCHARGH5`); the fixtures follow py4vasp's schema and are checked against
  py4vasp, and the charge density is assumed to be stored as rho * V like a CHGCAR. The H5MD
  reader on GROMACS 2026 `mdrun` output.
- The Legacy GL viewport on a real `ssh -X` session (RHEL 9 crashed with `XIO: fatal IO error`
  under VTK): whether Qt's GLX integration gets an indirect context there, and how fast display
  lists are over the network. The container's X servers crash on indirect GLX, so it is tested on
  direct Mesa only. If Qt's context fails where plain GLX works, draw into a raw GLX child window
  instead of `QOpenGLWindow`. Same for the VTK probe and Mesa fallback, and whether `glDrawPixels` of the
  legend, color bar and label pictures inside display lists is fast enough there.
- GUI startup checks on a Wayland desktop and on Fedora (the xcb library check is skipped when
  `WAYLAND_DISPLAY` is set; the Fedora package names in its message are untested).
- The ewald-plumed plugin with PLUMED from conda-forge on macOS and Windows, and with a 2.10
  kernel (checked here with a 2.9.2 source build on Linux, where the two tests that need 2.10,
  `SUM` and per-atom vectors, fail).

## Code health

- GUI modules below 80% line coverage after the 2026-12-06 additions (`pytest --cov=ewald.gui` over
  `tests/gui` and the `tests/test_gui_*.py` files): `gui/application.py` (start-up paths, 60%),
  `gui/window_view.py` (77%), `gui/console.py` and `gui/remotes_panel.py` (79%),
  `gui/remote_dialog.py` (80%). macOS-only `gui/macos.py` is tested on a Mac only.
Portability ([Windows, macOS and Linux](developer/portability.md), audit of 2026-10-21):

- Windows without OpenGL 3.2: a view cell or session that names `renderer="opengl"` explicitly
  raises there (with the reason) rather than falling back to the ray tracer.

Left from the 2026-10-19 review (minimum image, element masses, color parsing and the
dark-background test are shared now; `gui/app.py` and `gui/preferences.py` are split into
mixins and helper modules):

- Implicit state machines left from the 2026-11-10 audit (the bugs found were fixed in #147;
  `Cell.state` is the `CellState` enum and the AI's `list_cells` sees the run phase; a redraw removes
  every actor the last one added, overlays included, without a name list): the Legacy GL viewport keeps its own copy of the level-of-detail
  state; depth peeling stays on for the session once a transparent surface was drawn. Candidates
  for explicit enums with transition tests: notebook run, chat turn, pip job.
- Names left from the Ask AI rename: `MainWindow.ask_claude` (and the tests calling it) and the
  `"Ask Claude"` dock object name, kept so saved layouts still restore; rename them with the
  internal renames (step 3 of the layout review), keeping the old dock name readable.

## Security

From the 2026-10-19 review (expression sandbox, session classes, Forge consent and environment,
`export_file` paths, PLUMED `LOAD` and the known_hosts key type are fixed):

- The saved API key: the Forge test subprocess gets a null keyring backend and a scratch config
  folder, but plugin code there could still read `~/.config/ewald/credentials.json` (file
  fallback) by absolute path or call the OS keychain tool directly. Run that subprocess as a
  sandboxed user or container to close this.

## Infrastructure

- Going public (files prepared 2026-10-20: CITATION.cff, FUNDING.yml, CONTRIBUTING.md,
  SECURITY.md, issue templates; history scrubbed and moved to a fresh repository 2026-10-23,
  D32): the owner switches the repository to public; then enable private vulnerability reporting and GitHub Sponsors, archive
  a release on Zenodo and add its DOI to CITATION.cff, and restore the CI triggers
  (public repositories get free Actions minutes).
- JOSS paper (draft in `paper/`, checked by `tests/test_paper.py`): JOSS (2026 rules) wants at least
  six months of public history with releases, issues and pull requests, so the earliest submission
  is six months after the repository goes public. Before then: fill in the author list,
  funding and conflict-of-interest statement (TODOs in `paper/paper.md`), tag
  releases, collect research use (papers, groups, courses) for the research impact statement, and
  archive the submitted version on Zenodo.
- From the literature (docs/developer/references.md, 2026-10-24): precomputed per-atom ambient
  occlusion for the impostor path (Tarini et al. 2006) next to SSAO; image-space outlines from the
  depth and normal buffers for every style and renderer (Saito and Takahashi 1990); occlusion culling for
  multi-million-atom frames (Grottel et al. 2010); harder `ewald eval` tasks modelled on MDCrow's
  graded MD tasks and ChatVis's visualization tasks; an AI tool that fetches reference structures
  and properties (LLaMP). Confirm the DOIs the page marks as not confirmed before citing them.

- From the 2026-10-20 systems review (/mnt/project-files/ewald-review/senior-systems-review.md;
  its refactors are merged, #129-#135): a self-hosted runner (xvfb + Mesa) to restore the PR
  gate without Actions minutes; render/VTK tests in a subprocess so a VTK abort fails one test,
  not the suite; manylinux wheels so PTM/Voronoi/CSP are not missing without a compiler.
- Lighter install (dependency audit 2026-11-05, Linux py3.13: core 121 distributions / 1.5 GB,
  `.[all]` 147 / 2.1 GB after `gui` moved to PySide6-Essentials): the big core items are VTK 590 MB
  (headless OpenGL render), numba+llvmlite 195 MB, pymatgen with pandas/sympy/plotly/networkx
  160 MB and 18 packages (kept in core, D79), SciPy 112 MB. imageio-ffmpeg and mcp became the
  `movie` and `mcp` extras (D98, about 180 MB and 13 packages less in the core).
  `import ewald` no longer imports numba (2026-12: the parser, bond and unwrap kernels compile
  on first use through `numba_guard.lazy_jit`), about 0.13 s less of its 0.4 s here, and since
  D142 neither do `import ewald.modifiers` and the GUI's main module.
- GitHub Actions minutes ran out on 2026-10-19, so every workflow now runs only on manual
  dispatch and pull requests are verified locally (`xvfb-run -a python -m pytest -q`,
  `mkdocs build --strict`). Restore the `push`/`pull_request`/tag triggers once minutes are
  available again (docs/developer/testing.md and docs/developer/release.md show the blocks).
- Release follow-ups: a Linux `.desktop` entry, a version resource on the Windows executables, aarch64 Linux
  wheels, and an `[Unreleased]` CHANGELOG line from every user-visible pull request.

- CI installs each extra on its own only through the test suite's `importorskip`s; a job that
  installs `.[all]` (and the plain core) in a clean venv and imports its modules would catch broken
  extras (`tests/test_dependencies.py` only checks that every import is declared). The frozen apps
  now carry spglib, h5py, anthropic/openai and ipykernel as core packages and imageio-ffmpeg/mcp as extras:
  check their size and that PyInstaller bundles them.
- A step that failed for a missing package retries only when its settings change or the pipeline
  is invalidated; installing the package while the app runs needs a Run of that cell (a GUI
  "Retry" action on the failed step is open).

- macOS release: a first run of `macos-release.yml` (manual; macOS minutes bill 10x), then
  Developer ID signing and notarization so the downloaded app opens without the Gatekeeper
  override (needs an Apple Developer account and the certificate as a workflow secret).

## Deferred until the user asks

- Structure editing: supercells, slabs, defects. Do not start it without an explicit request.
  The display side exists (`view(pipe, replicate=...)`, 2026-10-20); the user said a real
  supercell step (a general 3x3 matrix like VESTA's lattice transformation, with bonds, grids
  and polyhedra following, analysis and export on the enlarged cell) is "not now".
