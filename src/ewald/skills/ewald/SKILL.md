---
name: ewald
description: >-
  Analyze and visualize atomistic structures and MD trajectories with EWALD (the `ewald` Python
  package): VASP (POSCAR, XDATCAR, OUTCAR, vasprun.xml, CHGCAR) and LAMMPS (dump, data, log) first,
  plus extxyz, CIF and other formats. Use for RDF, MSD and diffusion, Arrhenius fits, coordination,
  structure identification (CNA, PTM), clusters, symmetry, XRD, DOS and bands, run checks
  (convergence, equilibration, thermostat), publication renders and movies, in a notebook or a
  script. Not for running simulations (VASP, LAMMPS, MLIP engines) or for building structures.
license: MIT
compatibility: >-
  Runs Python and the `ewald` command line to inspect the installed package and run small analyses.
  Needs no credentials. Reads the API reference with `ewald api`.
metadata:
  author: EWALD contributors
  tags: [ewald, atomistic, trajectory, vasp, lammps, analysis, visualization]
---

# EWALD

This skill helps you write and run analysis code with `ewald`, an OVITO-style pipeline
(file -> steps -> frame -> plots and pictures) driven from a Python notebook. It scopes the
request, checks the installed version, points to the API reference, and lists the mistakes
models make most often with it.

## Scope the request first

Before you write code, settle these. Ask about the ones marked *ask*; for the others state a
one-line assumption.

1. **Result.** Which number, figure or file the user wants at the end.
2. **Analysis choices** (*ask* or state each one; never pick silently): which species (Li, not
   every atom), the cutoff of a neighbor count or RDF, the fit window of an MSD (which part is
   linear), where equilibration ends, the frames used.
3. **Inputs.** Read the files first: `ewald check PATH` says what a run is (code, ensemble,
   thermostat, temperature, time step, time per frame) and whether it converged and equilibrated.
   Ask only for what the files do not say.
4. **Premise.** Does the run support the question? One temperature gives no activation energy,
   a solid with no hops gives no diffusion coefficient, a strong Langevin or Andersen thermostat
   slows transport. Say so instead of producing a number.
5. **Deliverables.** Notebook cells, a script, a figure file, a short report.

## Check the installed version

```bash
python -c "import ewald; print(ewald.__version__, ewald.__file__)"
ewald api > /tmp/ewald-api.txt   # the whole API reference for this version (about 70 KB)
```

Read the reference for the version that is installed (`ewald api`, or `search` it with grep)
rather than relying on memory: ewald reads like OVITO but differs in places. If `ewald` is not
installed, say so, write the code, and stop before running it. Ask before installing anything.

## How ewald code looks

```python
from ewald import load, rdf, msd, check_run, load_runs, arrhenius, show, view
from ewald.modifiers import *

pipe = load("XDATCAR")                          # any supported file; LAMMPS: type_map={1: "Cu"}
print(check_run(pipe))                          # what the run is, and whether to trust it
pipe.add(CoordinationAnalysis(cutoff=3.0))      # a step: one pipe.add(...) per cell
data = pipe.compute(0)                          # a DataCollection: data.positions, data["Coordination"]
d = msd(pipe)                                   # verbs add a step and return its Table
d.plot()                                        # or show(pipe, table=...)
runs = load_runs("T*/XDATCAR")                  # a temperature series
```

In an ewald notebook (`.py` with `# %%` cells, or `.ipynb`) the names above are imported and
`pipe` is the pipeline; write one change per cell so the notebook alone reproduces the analysis.
In Jupyter, `pipe` and `Table` objects draw themselves.

## Reuse first

1. **A step or verb.** Search the reference for what it computes (`grep -i "diffusion"
   /tmp/ewald-api.txt`) and use the step or verb it finds.
2. **A Python step** for what none does: a cell headed `# %% name [each frame]` (or
   `[all frames]`) whose body sees `data` (and `frame`) and stores its result in
   `data.tables[...]` or a particle property.
3. **Plain code** only to read and print results.

Draw figures with ewald (`show(pipe, table=...)`, `table.plot()`, `fit.figure()`); write
matplotlib code only when the user asks for a figure ewald cannot draw.

## Keep runs small until they work

On a large trajectory (about 100k atoms or 1000 frames and more) try a new step or piece of code
on a few frames first (`pipe.compute(k)` for a few `k`, or a frame range), then run it on all of
them. Do not compute a pipeline frame by frame in a Python loop when a verb or an `[all frames]`
step reads the frames once. `pipe.compute(i, device="cuda")` uses the GPU where supported.

## Common mistakes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `ParticleType == 2` selects nothing | types are element names | `ParticleType == 'Ti'`, `data.types` |
| `data.cell[0]` fails | the cell is an object | `data.cell.matrix` (rows are a, b, c), `data.cell.volume` |
| a property changes in every later frame | an array was written in place | copy, change, assign: `pos = data.positions.copy(); ...; data.positions = pos` |
| the second `CoordinationAnalysis` overwrote the first | same output names | give each step `output="name"` |
| D is off by a unit | time is in frames | pass `time_per_frame` (ps) or let `load` read it from the run; quote `table.units` |
| D far below experiment | Langevin/Andersen thermostat | `check_run` says so; use an NVE or weakly coupled Nose-Hoover run |
| a LAMMPS dump has numbers for elements | the dump has numeric types | `load(path, type_map={1: "Cu", 2: "Zr"})` |

## Report the result

Name the cells or script you wrote and the steps and verbs used. Report numbers with units only
for code that ran; for code that did not run, write "Not executed" and why. For each choice that
changes a number (cutoff, fit window, equilibration), say what you chose and how much the number
moves when you vary it (`sensitivity(pipe, step, parameter, values)`).

## More

- `ewald mcp` serves ewald's analysis tools over MCP, with the same rules as the app's Ask AI.
- The manual: https://github.com/frssp/ewald/tree/main/docs (user/scripting.md, user/notebooks.md,
  user/runs.md, user/modifiers.md).
