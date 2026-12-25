# Runs: what they are, whether to trust them, and comparing several

A trajectory file alone does not say how it was made. The time between frames, the ensemble, the
target temperature and whether the run converged are in the input and log files next to it.
EWALD reads them, checks the run, and lets one notebook hold a whole series of runs.

## What a run is: `run_info`

```python
from ewald import load, run_info

pipe = load("md/T600/XDATCAR")
run_info(pipe)
# <RunInfo VASP md NVT, 600 K, 2 fs steps, 0.01 ps per frame>
```

For VASP it reads `INCAR` in the same folder (or, without one, the parameters VASP echoes at the
top of `OUTCAR` or in `vasprun.xml`) and `KPOINTS`. For LAMMPS it reads `log.lammps`, which echoes
every input command, or an input file (`in.*`, `*.in`) when there is no log. Files on an SSH host
are read in place, the same as the trajectory. Quantum ESPRESSO, CP2K, GPAW and Gaussian runs are
read the same way once their plugin is installed (Plugins side bar: `qe`, `cp2k`, `gpaw`,
`gaussian`); Preferences › Codes lists the codes EWALD knows, and the AI's `list_codes` tool reads
the same list.

| Field | From |
|---|---|
| `kind` | `md`, `relax`, `static`, `neb` or `phonon`: VASP `IBRION`, `NSW`, `IMAGES`; LAMMPS `run`, `minimize`, `neb` |
| `ensemble` | VASP `MDALGO`, `SMASS`, `ISIF`, `ANDERSEN_PROB`; LAMMPS `fix nvt/npt/nph/nve` plus thermostat fixes (`langevin`, `temp/*`) |
| `temperature` | VASP `TEBEG`/`TEEND`; the LAMMPS thermostat's start and end |
| `thermostat` | `nose-hoover`, `langevin`, `andersen`, `csvr`, `berendsen`, `rescale` or `gld`: VASP `MDALGO` (and `SMASS`, `ANDERSEN_PROB`); the LAMMPS thermostat fix |
| `timestep` (fs) | VASP `POTIM`; LAMMPS `timestep` in its `units` style (default for the style when not set) |
| `time_per_frame` (ps) | the steps between stored frames (XDATCAR: `NBLOCK`; dump: the frames' timesteps, else the `dump` interval) times the time step; a LAMMPS dump's `ITEM: TIME` (`dump_modify time yes`) or the log's `Time` column wins over that |
| `frame_times` (ps) | each frame's time, when the frames are not evenly spaced in time (see below) |

`notes` lists every value that was assumed rather than read (a default `POTIM`, parameters taken
from OUTCAR). LAMMPS `lj` units have no time in ps: `time_per_frame` stays `None` and
`parameters["time_per_frame_tau"]` gives it in reduced units.

A variable time step (LAMMPS `fix dt/reset`, as in a collision cascade) with a dump every N
steps stores frames that are not evenly spaced in time. `run_info` then reads every frame's
`ITEM: TIME` (or the log's `Time` at each frame's step) into `frame_times`, leaves
`time_per_frame` at `None`, and `check_run` warns that lag analyses count frames unless they get
the frames' times. `msd(pipe)` and `vacf(pipe)` pass them on (`frame_times=`), so lags are times,
and the step's `.choices` says how: `msd` averages the pairs of stored frames by their time
difference, in bins of the mean spacing, and `vacf` resamples the velocities linearly onto even
times of that spacing. The other lag analyses take the times when you pass them, e.g.
`pipe.add(NonGaussianParameter(frame_times=run_info(pipe).frame_times))`:
`IonicConductivity`, `VanHoveCorrelation`, `SelfIntermediateScattering` and `NonGaussianParameter`
bin pairs of frames as `msd` does (interpolated positions would shrink the short displacements), and `SiteHopping` and
`LindemannIndex` use each frame's own time. Plot per-frame numbers against `frame_times`
(`show({"t (ps)": info.frame_times, ...})`).
`dump_modify every/time` writes frames evenly spaced in time instead, and their mean spacing
becomes `time_per_frame`. Without `ITEM: TIME` or a `Time` column such a run has no time per
frame at all (steps times the `timestep` command would be wrong), and a note says so.

`msd(pipe)` and `vacf(pipe)` use `time_per_frame` when you do not pass one, so the MSD is against
time in ps and the diffusion coefficient in Å²/ps without looking up `POTIM`. The VACF does this
only where velocities are in Å/ps (VASP, LAMMPS `metal`). When no time step is found (no input
files next to the trajectory, LAMMPS `lj`), the times are frame lags and the result says so:
`d.units["Time"]` is `"frames"`, the diffusion coefficient's unit
`d.units["MeanSquaredDisplacement.diffusion_coefficient"]` is `"Å$^2$/frame"`, the plot's axis
reads "Time (frames)", and `arrhenius()` labels D the same way.

## Can I trust it: `check_run`

```python
from ewald import check_run

check_run(pipe)
# Run check: VASP md NVT, 600 K, 2 fs steps, 0.01 ps per frame, 200 frame(s)
#   [ok  ] SCF converged at every ionic step: at most 12 of NELM = 40 iterations (OSZICAR)
#   [ok  ] Equilibrated from step 120 (frame 23): Energy: 12% of the run discarded, 410 independent samples
#   [ok  ] Temperature at the target: mean 598.2 ± 29.7 K over the equilibrated part, target 600 K
#   [ok  ] Energy drift small: Total Energy: -0.0002 meV/atom/ps (limit 1)
#   [ok  ] No close contacts at frame 0: ...
```

What it checks:

- files a running or killed job left half written;
- ionic steps whose SCF loop hit `NELM` (VASP, counted in OSZICAR);
- a relaxation that never printed "reached required accuracy" (VASP OUTCAR);
- where an MD run is equilibrated: the start that maximizes the number of independent samples of
  the potential energy (Chodera, *J. Chem. Theory Comput.* 12, 1799 (2016)); a warning when that
  start is past the middle of the run. `check.equilibrated` is the frame, ready for
  `start=` of the trajectory analyses;
- the mean temperature against the thermostat target (NVT, NPT);
- a stochastic thermostat (Langevin, Andersen, GLD): its friction or random kicks slow the atoms,
  so diffusion coefficients and other transport from the run come out too low (several times with
  strong coupling such as `LANGEVIN_GAMMA = 50`); an info line says so, since structure and
  energies are fine;
- energy drift where energy is conserved (VASP `E=`, which includes the thermostat; LAMMPS
  `TotEng` in NVE), in meV per atom per ps;
- LAMMPS `WARNING` and `ERROR` lines in the log;
- atoms closer than half the sum of their covalent radii in the first and last frame.

Each finding says what it rests on. `check.ok` is False when any is a warning or an error,
`check.to_dict()` is the same as JSON, and `ewald check FILE...` prints it on the command line
(exit status 1 when something is wrong). The AI chat has the same check as its `check_run` tool.

`check_run` also takes a per-step file on its own: the path of an OSZICAR or log.lammps, or the
table `load_table` made of it. Then the checks that need frames are left out, and the answer to
"from when is it equilibrated, at what temperature" is two attributes away:

```python
t = load_table("T500/OSZICAR")      # Time (ps) from POTIM in T500/INCAR
c = check_run(t)
c.equilibrated_from_time            # 1.27 (ps); also c.equilibrated_step
c.mean("Temperature"), c.std("Temperature")    # over the equilibrated part
show(t, y="Temperature", mark={"equilibrated": c.equilibrated_from_time})
```

`check_run(pipe)` gives `equilibrated_from_time`, `mean` and `std` as well. Energy drift is
fitted over the equilibrated part, so a hot start is not counted as drift. `show(..., mark=)`
draws dashed lines at x values (a number, a list or `{label: x}`), and `show(..., x=)` puts
another column on the x axis than the first: `show(load_table("log.lammps"), x="Temp",
y="Volume")` shows where a heated crystal melts by its volume jump.

## What a step chose: `.choices`

A number from an analysis rests on choices, and some of them a step makes by itself: the window
an MSD is fitted over, where a verb's time per frame came from, where SiteHopping's sites are and
what counts as a hop, the charges IonicConductivity guessed, which S(q) method `"auto"` ran, the
level an isosurface picked, the neighbor cutoff and blocks of LindemannIndex. The step says them in the text attribute `"<Step>.choices"`, and a
verb's table lists them as `table.choices`:

```python
t = msd(pipe)
t.choices
# ["MeanSquaredDisplacement: fit window 2-7.99 ps (lags 20%-80% of the run, fit_range);
#   time per frame 0.01 ps from the run's input files (5 MD step(s) of 2 fs between stored frames)"]
```

Ask AI is told to quote them with the numbers rather than guess what a default did.

In the GUI, opening an MD run or a relaxation whose input files say so adds a `check_run(pipe)`
cell under the load cell, run at once. Insert › Quick analysis › Run check adds one to any notebook.

## Several runs: `load_runs`

```python
from ewald import load_runs, msd, rdf, arrhenius
from ewald.modifiers import WrapAtoms

runs = load_runs("T*/XDATCAR", label=r"T(\d+)")   # <Runs 3: 300, 600, 900>
pipe = runs.pipe          # the run the 3D view shows

runs.add(WrapAtoms())     # a step on every run (a copy each)
g = rdf(runs, cutoff=5)   # one g(r) table per run, shown overlaid
d = msd(runs)             # time per frame from each run's INCAR
arrhenius(d)              # <Arrhenius Ea = 0.301 ± 0.004 eV, ...>
```

`load_runs` takes a wildcard (also on an SSH host) or a list of files. `label` is a regular
expression whose first group names each run, a function of the path, or a list; by default it is
the folder name that differs between the files. When every label holds a number the runs are
sorted by it. `runs["600"]` or `runs[1]` is one `Run` with its `label`, `value`, `path` and
`pipe`, an ordinary pipeline.

Every analysis verb (`rdf`, `msd`, `vacf`, `sq`, `xrd`, `cna`, ...) takes `runs` and returns a
`RunTables`: one table per run, drawn overlaid under the cell (`.plot(y=...)` for another column,
`.figure()` for the matplotlib figure, `.attribute(name)` for a global result per run).
`runs.attribute(name)` tabulates any attribute over the runs, `runs.check()` checks each one, and
`runs.temperatures()` gives each run's thermostat target (its label's number when the input does
not say).

`arrhenius(d)` fits `D = A exp(-Ea/kT)` to the diffusion coefficients of `msd(runs)` against each
run's temperature and shows ln D against 1000/T with the line; `arrhenius([300, 600], [d1, d2])`
fits any values you give it.

In the GUI, a notebook that holds a `Runs` shows a run picker above its cells. Picking a run binds
`pipe` to it, so the 3D view, the timeline and later `pipe.add(...)` cells follow that run;
`runs.add(...)` and verbs called on `runs` still cover all of them.
