# TODO

The one list of open work. It holds only what is still open, one or two lines per item: what
exists is in the [feature inventory](features.md) (generated from the code), what changed and
when is in the [changelog](https://github.com/frssp/ewald/blob/main/CHANGELOG.md), and the
owner's choices are in the [decision log](developer/decisions.md). A pull request that finishes
an item deletes it; one that leaves something open adds a short line here. Measurements and
history go into the pull request, the changelog or a developer page, not here.

## In progress

- 1M atoms in real time in the 3D view (D73, [plan](developer/viewport-performance.md)): phases
  3-4 (own GPU bond renderer, culling) wait for `benchmarks/viewport.py -o arc.json` from the
  owner's Intel Arc. Still on the GUI thread: `render.stick_data`, the actors and the upload.
- Smaller Windows app (D80, D128): read the new sizes from the next `windows-release.yml` run and
  check `smoke_movie.py` and the windowed start; then plotly and the same exclusions for macOS.
- Ask AI analysis design (D84, D132, D133, D143): more `research` eval tasks from the owner's
  own requests; a Sonnet A/B of D143 (could not run in the container); a one-line-per-step
  catalog in the system prompt (needs an A/B); hints in `llm/reinvent.py` should read
  `Modifier.outputs` and come before a cell runs; missing outputs (coordination fractions per
  value, every VDOS peak).

## Frozen

The owner froze these on 2027-01-02 (D150): keep what exists working, fix its bugs, but add
nothing new until the owner reopens them.

- GPU ray tracer backends (CUDA, OpenCL, Metal in `raytrace_gpu`): no new kernels, no speed work.
- Self-update (Help › Check for updates, `ewald update`): no new update paths.
- Legacy OpenGL 1.x viewport (`ssh -X`): no parity work for new features; new features may be
  missing there.
- Modifier Forge is shrunk, not frozen: saved plugins stay off until enabled; no Forge view,
  Visual Forge or Paper-to-modifier.

## Next

- `VelocityAutocorrelation` resamples uneven frame times linearly (damps fast modes); lag steps
  other than `msd` have no verb, so `frame_times=` is passed by hand.
- Python steps and Run all (D149): a way for a Python step to declare what it reads (explicit key
  or recorded opened files) so the result store can share it again; sources without files
  (`StaticSource`, workflow folders, `aiida:`) are not stored either.
- A value a Python step reads through a module attribute or `globals()[...]` is not in its
  fingerprint; a large writeable array is hashed on every `compute`.
- `PythonScript` step cells: `step_source` writes `pipe.add(Python script(...))`, which does
  not parse (`name` is the title).
- After a second `pipe = load(...)` cell, the step cells above it hold the old pipeline's steps
  and `Notebook.sync` deletes them.
- Simulation code plugins (`qe`, `cp2k`, `gpaw`, `gaussian`): check against real outputs; ABINIT,
  ORCA, NWChem, SIESTA, FHI-aims have no entry; QE/CP2K energies are not joined to ASE frames.
- Library API leftovers: `ColorCoding.property/.cmap/.range` still attributes; a `verbs.Table`
  from `data.tables` takes units from column names, not `data.units`.
- Attribute names (D140): drop the old names in 0.4; `ewald-plumed` still writes `Colvar.*` and
  plugins have no alias table.
- Units (D105): covalent bonds and `check_run` distances assume Å; H5MD/MDAnalysis writers invent
  times; `[Time]` labels carry no unit; trajectory-lines "Time" is a step count.
- API stability (D104): old names give no DeprecationWarning (decide at 1.0); the snapshot does
  not cover attribute names, plugin settings or classes outside `__all__`.
- `data.with_structure` (D103): non-element types and text properties are dropped when the atom
  count changes; surfaces are kept as they were.
- Workflow analyses: only the band-offset lineup and work function exist (next: surface energies,
  EOS, formation energy); the lineup is unchecked against a real run; table attributes do not cross
  from a kernel.
- Workflows: input next to output (INCAR/KPOINTS cells); manual step pairing in `workflow_table`;
  folder source lacks LAMMPS energy, Fermi energy and gap; a killed job shows as running;
  `load_runs` over a workflow's MD steps.
- Opening without running covers notebook files only; folders and workflows still run their
  generated notebook.
- `log.lammps` and `OSZICAR` open only as companions of a trajectory.
- Restart detection in joined trajectories works for LAMMPS dumps only (not extxyz, H5MD, XTC).
- Color rules: per-category colors in the Colors card; one color per integer value; a legend
  switch; `color_rule.record` in `plugin_api`.
- Profiles along the cell: pixel-exact alignment with the plot; picks on replicated copies;
  `Keep as selection` along a tilted vector.
- Ranking atoms: per-atom displacement in a window, per-atom VACF/NGP, site residence time.
- Runs: `check.equilibrated` as default `start=`; transport steps default `time_per_frame` to 0;
  block-averaged error bars and a weighted Arrhenius fit; `show(runs)` as a live view cell; run
  picker in kernel notebooks; real VASP `NBLOCK`>1, MDALGO 3 and complex LAMMPS logs.
- Ask AI: `CoordinationAnalysis` cutoff sets both coordination and RDF range; the duplicate guard
  refuses plugin tools that add a step each time; picks and 3D coloring are not in the notebook
  context; `ewald ask`/MCP lack the notebook note and streaming.
- AI chat: saved only in `.ewd`; no search, rename or export in History; tool images inline; edit
  or regenerate a message; "cell 3" in the model's text is not a link; cell numbers vs run counts.
- AI tools through cells: state a plugin changes by hand (attributes, `pipe.source`, files) is not
  checked; a failed generated cell leaves two undo entries.
- AI providers: OpenAI-compatible sends no images; one `llm.model` for all providers; a native
  Gemini/Bedrock `Chat`; a multi-line Extra headers editor.
- OpenCode over ACP (D92) phase 2, when the owner asks: ewald's cell tools as an MCP server; a
  generic ACP provider.
- AI eval: an LLM judge for the written paragraph; Haven ratio, proton transport, melting, LAMMPS
  real units, studies from a folder, GUI-side tasks; more repeats; plugin `@eval_task`s.

## GUI

- Panel layout phases 2-3 (`design/panel-layout.md` in the project files): open a plot large,
  side bars as views, Move to new window, named layouts, second 3D view, `@view` plugins.
- Background compute: cells still run on the GUI thread; view cells and the Plots tab compute
  other frames there too.
- Notebook kernels: stream outputs from iopub; step headers for classes only the kernel has;
  step figures back from the kernel.
- Notebook kernel on the cluster (owner's pick 2026-10-20, not started): `Kernel.ssh(profile)`,
  compressed frames, kernel inside `salloc`, cluster paths, trust gate naming the host.
- IPython cells: JavaScript outputs (ipywidgets, plotly); `%matplotlib qt` guard; `input()`.
- Notebook: Ctrl+click multi-select; split cell; raw and image cells; long-notebook scroll builds
  cells in steps and the scroll bar length changes.
- Plots: axis-only zoom, pinch; phonon and band hover readout; linked zoom; a property scatter
  with brushing; `show()` of DOS/bands as in the GUI; Plots panel tabs named by table only and not
  kept in the layout; step figures ignore the plot style and are static PNGs.
- Plot style: a notebook's `plotstyle.use` does not reach its panel tabs; `@plot_style` plugins;
  `.ewd` does not carry the style; font picker; per-plot `size=`/`labels=`; multi-panel figures.
- 3D view as code: picks and axes widget as code; camera written only through Insert › View
  settings; Render page state in the `.py` header; kernel `pipe.view` updated only on rerun.
- View tabs: picks, measurements and cards only in the main Structure view; tab positions not
  restored.
- Render frame: off-axis projection in perspective; overlays not previewed inside the frame.
- Undo for display changes (colors, radii, camera).
- Scene updates without a full rebuild; picking without a selection render (`pick_at` could use
  the hover ray test).
- Menus: mixed icons in right-click menus, no mnemonics, shortcuts not editable, no replace in
  Find; icons for View/Notebook/Insert/Tools; "Suggested" steps; viewport tool shortcuts;
  activity bar reordering; per-card reset in the View tab.
- Themes: live theme picker in Ctrl+K, OS light/dark variants, icon themes; console prompts keep
  old colors; `density` scales QSS only; inline colors left in swatches and field borders.
- Remotes: list and connect off the GUI thread; drag remote files; mirror a run folder; `squeue`
  view; PuTTY/MobaXterm import; remember password; cancelling an SSH connect does not stop it.
- Plugins side bar: per-notebook enable (`plugins.json` is global); recommended plugins of a
  notebook; updates compare versions only; Restart now drops untitled notebooks and layout.
- GUI plugins: reloading rebuilds panels and loses state; no entries in inspector, tab or Display
  menus; plugin Preferences pages lack changed-dot and Reset.
- Plugin manifests: lazy contributions declared in `ewald-plugin.toml`; a `commands` point;
  notebooks recording their plugins; a CI job in ewald-plugins; `.ewald` session trust through
  `ewald.trust`; index curation.
- Bonds: flat-style tube meshes; flat ends of thick impostor sticks; a VESTA-like per-element bond
  table; recursive molecule search; rules by label or selection; bond count per rule.
- Boundary: repeat isosurfaces and grid slices; keep images at coarse LOD.
- Replicate control on the 3D view; quad views; camera fit that avoids the view chips; exact
  impostor depth at screen edges; fill/rim light and shadows.
- Atom labels: drawn on boundary/replicated images, hidden behind nearer atoms.
- App icon: Linux `.desktop` entry and hicolor icons; the EWALD mark in the header and docs.
- Colors: typed color strings in swatches; alpha in a color is ignored for atoms and bonds.

## Analysis and formats

- Rings: OVITO-compatible mode once its rule is known; numba above ~100k atoms.
- Missing steps: ConstructSurfaceMesh, spatial correlation, Voronoi-weighted Steinhardt, manual
  selection, smooth trajectory, primitive/standard cell (structure editing is deferred).
- Ion transport: conductivity and Haven ratio error bars, Onsager L_ij, a real Li-conductor check.
- Site hopping: sites without a reference, sites and hops in the viewport, back-jump statistic.
- Grains: boundary mesh and misorientation bonds; Plots view of `grains-log`; parallel matching.
- `Cavities` (D147): per-cavity surface area, pore size distribution, cavities over a trajectory.
- G_s(r,t)/F_s(q,t) 2D maps; averaged `structure-factor` and property averages without a fast path.
- Diffraction: hkl planes in the viewport; Caglioti widths, K-alpha2, background, Rietveld fit;
  partial S_ab(q) and G(r)/D(r); reciprocal sampling above ~50k atoms; symmetry in the inspector.
- `StructureFactor(method="rdf")` holds every pair at once (chunk it); the |g| grid of the direct
  method is still whole.
- Phonons: DOS/PDOS from phonopy files; 3x3 supercells and superposed modes; export a modulated
  POSCAR; irreps; atom path ellipses; streaming `mesh.yaml`; real IBRION=5-8 check.
- Electronic: DOSCAR/EIGENVAL/PROCAR readers; KPOINTS_OPT in vasprun.xml; DOS smearing, fat-band
  orbital choice, spin texture; PDOS energy window selection; projections read per atom.
- Volumetric: section caps; color by a second grid; BXSF reader; grid units of cube files.
- NEB: VTST `neb.dat`/projections; `images=` for ASE NEB; dimer/string outputs; atom order warning;
  interpolated movie; picks on `OverlayFrames` copies.
- Readers: LAMMPS binary dump; `.gro` velocities; thermo without `step`; interleaved OUTCARs;
  hybrid band breaks; 1M-atom dump frame 2x OVITO's time; trajectory open vs cavitas.
- First OUTCAR open: regex check and step building in Python (about 3.7 s of 4.7 s at 139 MB).
- CNA is 3.5x slower on CUDA than CPU at 108k atoms; ClusterAnalysis slightly slower.
- Apple GPU compute (MLX or MPS backend) for the dense kernels.
- PLUMED plugin: bias arrows, MOLINFO names, `Plumed.*` on the timeline.
- AiiDA, OPTIMADE, Materials Project plugins: side bars, more outputs, real-server checks.

## Figures

- Vector: mixed raster/vector for big structures; limits as a preference; arrow legends; exact
  arrow-in-atom clipping; bond cap highlight; triangle seams and faceted isosurfaces.
- Renderer consistency (D51): see-through isosurface shadows and washed atoms in the ray tracer;
  material tone; `Cylinders.alpha` ignored by OpenGL and the ray tracer.
- Trajectory lines end at the last traced frame; per-frame property coloring along the path.
- Scene IR: built-in elements as generated forms; `@material` presets; overlay elements in the
  viewport; renderer backend registry; glTF/HTML export.
- Ray tracer: a denoiser on its output; glass spheres are slow for thousands.

## Docs and examples

- Examples on an empty viewport and File › Open example › From a paper; plugin example files.
- Tutorials: Ask AI on a real question, a plugin, CHGCAR, SSH, trajectory lines, NEB, joins,
  `workflow_table`, `run_info`/`load_runs`, cell tags, DOS/bands.
- Manual pages still using `pipe.modifiers.append`/`import_file`.
- Licensed LAMMPS dataset with a temperature series; a real `ssh` NEB folder; kinisi's D vs a
  straight fit (0.6x) for LLZO.
- Screenshots of Help › About and Render; a linked-selection GIF.

## Ideas backlog

- P1: Jupyter widget (`pipe.show()` with trame); linked selection rest (time series of picks,
  pair/bond ranges as steps).
- P2: glTF/HTML/Blender export; batch render CLI; native GSD; live reload for XTC and compressed
  files; a running badge; QE HDF5, ABINIT netCDF, PARCHG.
- P3: a Metal viewport through VTK's WebGPU backend, once it leaves experimental.
- ASE/pymatgen inside steps (owner, 2026-10-29, record only).
- Proteins (`ewald-protein` proof of concept on a plugins branch), only if the owner asks.

## Verify outside the cloud container

Only the container (Linux, llvmpipe, no GPU, no keychain, no outside servers) has run these.

- Windows at 125-200 %: file dialog with Frames (D141), focus ring and button order (D122,
  D123), narrow windows (D116), panel headers, resize handles, notebook cell layout, tab and cell
  drag, right-click then zoom, AI edits not scrolling the notebook.
- Windows behaviour: closing while cells or Ask AI run; notebooks locked by other programs;
  `credentials.json` ACL; D: drives and Korean text; Credential Manager; `ewald api` in cmd.
- Windows performance: `benchmarks/startup.py --profile` after the PySide hook change;
  `viewport.play_resolution` and `benchmarks/viewport.py` on Arc and RTX; Simple style rotation;
  Ball & stick playback; vector figure estimate; battery freeze with `freezes.log`.
- Windows packaging: frozen app install/render/quit, optional GPU install, online installer behind
  the company network, Plugins side bar in the exe, child Pythons via `ewald.exe`, keyring backend.
- Windows integration: `ewald://` links (D137), OpenCode provider (D92), SSH dump reading against
  the real cluster, remote reconnect after sleep, memory guard, numba threading layer.
- macOS: source install and full suite, 3D view on Retina, see-through atoms, trackpad, menu bar
  name, EWALD.app build (docs/developer/macos-release.md), start-up log, Open as text, view chips.
- Linux desktops: real `ssh -X` for the legacy viewport, Wayland and Fedora start checks, the
  `DISPLAY` hint.
- GPUs: CUDA kernels and `--device cuda` on NVIDIA; Preferences › GPU and PRIME offload.
- Real data: VASP DOS/bands/PDOS variants, vaspout.h5 of running and killed jobs, multi-GB OUTCAR
  and vasprun.xml, more VTST NEB runs, live reload on real jobs, `DislocationAnalysis` with ovito.
- Real services: AI with real keys for every provider, `ewald eval` on non-Claude providers with
  `--repeat`, OPTIMADE and Materials Project servers, sim-agent workflow search, a remote AiiDA,
  an HPC login node with ProxyJump/OTP, PLUMED 2.10 on macOS and Windows.
- Release workflows on a real tag; installing without a compiler on Windows.

## Code health and security

- GUI modules under 80 % coverage: `gui/application.py`, `window_view.py`, `console.py`,
  `remotes_panel.py`, `remote_dialog.py`.
- State machines to make explicit: notebook run, chat turn, pip job; legacy viewport LOD copy.
- `MainWindow.ask_claude` and the "Ask Claude" dock name (rename with the internal renames).
- Windows without OpenGL 3.2: an explicit `renderer="opengl"` raises instead of falling back.
- Forge verify subprocess can still read the key file by path; sandbox it.
- `ewald inventory --gui` hung for over 10 minutes under `xvfb-run` on 2027-01-02; find out why.

## Infrastructure

- CI runs only on manual dispatch (minutes exhausted); restore triggers per
  docs/developer/testing.md when minutes return; a self-hosted xvfb runner; VTK tests in a
  subprocess; manylinux wheels; a clean-venv job for `.[all]`.
- Public repository follow-ups: private vulnerability reporting, Sponsors, a Zenodo DOI.
- Release follow-ups: Windows version resource, aarch64 wheels, macOS signing and notarization.
- A "Retry" action for a step that failed on a missing package.
- JOSS paper: parked until the owner asks.

## Deferred until the owner asks

- Structure editing (supercell, slab, defects; `replicate=` is display only).
- Steps 2-4 of the layout review (GUI renames, internal renames, splitting the package root).
- A separate DXA implementation (use the optional `ovito` package).
