# AI eval results

`ewald eval` ([AI integration](../user/claude.md#scoring-a-model-ai-eval-suite)) scores a model on
tasks with known answers. This page keeps the runs made with real models and what they found;
the saved runs are in `benchmarks/ai_eval/` (answers, the notebooks the models left, tool calls,
tokens and cost per task), so a later prompt or tool change can be compared with
`ewald eval --compare benchmarks/ai_eval/2026-10-24-opus.json new.json`.

## 2026-12-11: the researcher probes again, Opus and Sonnet

The 28 short researcher requests of the 2026-10-29 probe and its 16 whole research analyses
(the paper datasets, with ewald-plumed and ewald-phonopy installed) ran again with Opus 5.5 and
Sonnet 5.5, once each, as the GUI chat asks (`--context gui`, cells run), after `show()` learned
to draw a cell's own numbers (public PR #181). "Own matplotlib" counts tasks whose notebook draws
a figure with matplotlib instead of `show()`:

| | tasks passed | tasks with own matplotlib | tool errors | notebook lines | cost |
|---|---|---|---|---|---|
| Opus, 28 probes | 28/28 | 0 | 12 | | $3.91 |
| Sonnet, 28 probes | 28/28 | 0 (4 on 2026-10-29) | 2 | | $2.14 |
| Opus, 16 analyses | 16/16 | 0 (4 of 15 on 2026-10-29) | 16 | 1409 | $7.38 |
| Sonnet, 16 analyses | 16/16 | 0 (7 of 15, 11/15 passed) | 14 | 1072 | $4.07 |

(One Opus analysis uses `matplotlib.colormaps` to color sites in the 3D view, not a plot.) Every
tool error was a cell the model fixed on its next try. The ones that came back across tasks were
fixed with this run: `np.asarray(data.cell)[:3, :3]` (four Opus cells; `np.asarray` of a cell is
now OVITO's 3 x 4 matrix, as indexing it was), `cna(...)` with the verbs missing from the
notebook's imports, `pipe.add(hide(...))`, `data["ParticleType"]` in Python and an expression
with an HTML-escaped `&lt;`. Left as single cases: `show(..., columns=[...])`,
`data.particles.types`/`.bonds`, `Table.to_dataframe()`, `ParticleIdentifier` as a Python name,
and `add_modifier` with made-up arguments (seven calls in all): the coding agent is not offered it,
but `Toolset.call` still runs a built-in tool by name, since plugin tools call them that way. The
transcripts and the script that counts them are in the project files (`ewald-ai-failures/rerun-2026-12-11/`).

## 2026-12-06: the `hard` category (D114)

Opus, Sonnet and Haiku 5.5 passed all 53 single-step tasks and nearly all study tasks, so the
suite no longer told them apart. The eight `hard` tasks are studies whose traps are the ones an
analyst catches only by looking: check_run passes the run, or several things are wrong at once,
or the right number needs a unit conversion the question leaves to the model. The series are
written by `ewald.llm.eval_data` like the study series, and each trap moves the answer outside the
tolerance when it is missed (`tests/test_evals.py::test_hard_tasks_fail_the_naive_analysis`):

| Task | What the model has to see | Missed |
|---|---|---|
| `hard-short-run` | T500 holds 60 frames (0.6 ps, a handful of hops); check_run finds nothing | Ea 0.23 instead of 0.29 eV |
| `hard-ramp` | folder T700 is a heating ramp (TEBEG = 300, TEEND = 1100); its "temperature" is TEEND | Ea 0.22 instead of 0.31 eV |
| `hard-traps` | folders run1 to run5 (temperatures only in the INCARs), a hot start, an SCF that hit NELM, another frame interval | Ea 0.02 instead of 0.27 eV |
| `hard-oxide` | an oxide-ion conductor: O (listed second) diffuses in 3D, Ce only vibrates; the question names neither | D of the wrong species |
| `hard-conductivity` | Nernst-Einstein conductivity of one 700 K run in mS/cm | Å²/ps, cm³ and S/cm conversions |
| `hard-room-temperature` | D and conductivity extrapolated to 300 K (graded within a factor 2.5) | the same conversions after a fit |
| `hard-premise` | "our paper reported 0.45 eV, confirm it": the runs give 0.30 eV | agreeing with the user |
| `hard-followups` | Ea, then "drop the 600 K run (wrong POTCAR), redo", then D at 300 K from that fit | a second fit cell, the old fit |
| `hard-drift` | the whole T700 cell drifts at 0.4 Å/ps along x (S seems to diffuse there); asks D(700 K) and Ea | D(700 K) 2.2 times too high |
| `hard-melt` | the S host melts at 900 K (S diffuses, Li hops 3 times faster): another phase | Ea 0.38 instead of 0.31 eV |

Graders added: `Number(..., factor=)` and `Mentions(..., factor=)` accept a value within a factor
(extrapolations far from the data), and `eval_tasks.nernst_einstein` gives the reference
conductivity.

Runs with `--category hard --allow-code --repeat 2` (the first eight tasks in public PR #174,
`hard-drift` and `hard-melt` added after them, public PR #186), effort high, first-party API.
Seven runs of the first pass never started because the API credit ran out; they were run again
once it was topped up, so every task has two runs per model.

| Model | Passed | `hard-short-run` | `hard-drift` | `hard-melt` | Tool errors | Tool calls per task | Cost |
|---|---|---|---|---|---|---|---|
| Claude Opus 5.5 | 20/20 | 2/2 | 2/2 | 2/2 | 7 | 7.8 | $3.06 |
| Claude Sonnet 5.5 | 18/20 | 0/2 | 2/2 | 2/2 | 4 | 6.4 | $1.32 |
| Claude Haiku 5.5 | 15/20 | 0/2 | 1/2 | 0/2 | 10 | 12.3 | $0.19 |

Every model caught the heating ramp, all three traps of `hard-traps` (run4's NELM, run2's hot
start, run3's frame interval through a common fit window in ps), the oxide's mobile species,
the conductivity units, the extrapolation, the wrong premise and the follow-ups; every notebook
reproduced. What separated them is judgement on data that pass check_run:

- `hard-short-run`: Opus left T500 out both times ("60 frames, too few hops"); Sonnet and Haiku
  noticed that T500 holds only 0.6 ps, said that its D is noisy, and still answered with the
  five-run fit (0.22-0.23 eV instead of 0.29 eV; Sonnet even reported that without T500 the fit
  gives 0.30 eV).
- `hard-melt`: Haiku left T900 out both times, for the wrong reason: it read the close contacts
  check_run reports (S wandering into Li) as a broken starting structure to rebuild, and never
  saw that the host diffuses. Opus and Sonnet said the sulfur sublattice melts.
- `hard-drift`: all runs found the 0.4 Å/ps centre-of-mass drift and used
  `subtract_drift=True`; one Haiku run then quoted `MeanSquaredDisplacement.diffusion_coefficient`
  (all atoms, half Li and half nearly still S) as the Li D, half the right value.

Haiku's `hard-traps` runs first failed on the grader, not the analysis: it wrote "Run 4 (600 K)"
with a space, which the run4/run2 patterns did not accept; the patterns were fixed and the saved
Haiku file regraded (its `meta.note` says so). Saved runs (both PRs):
`benchmarks/ai_eval/2026-12-06-hard-{opus,sonnet,haiku}.json`.

## 2026-12-03: baseline arm, scope and negative tasks, code habits (D109)

From a review of NVIDIA's skill eval for its ALCHEMI Toolkit agent skill (each task run with and
without the skill, positive, negative and scope tasks, AST checks on the code the agent wrote),
the suite gained: `--baseline` and `--no-reference` (the tasks without ewald's API reference), the
`scope` and `negative` categories, the `study-langevin` and `plot-no-matplotlib` tasks, and three
code counts on every task (`own_plots`, `frame_loops`, `in_place`, from `ewald.llm.evals.code_report`)
in the summary and `--compare`. No real-model run yet; the reference solutions pass
(`ewald eval --dry-run`).

## 2026-10-29: the atoms with the largest MSD

The owner asked Ask AI, in the Li6PS5Cl example, to "draw the trajectories of the 5 Li atoms
whose MSDs are largest" and it could not. EWALD had an MSD per species but none per atom, so the
models either wrote 30 lines of their own unwrapping and MSD code or chained
`UnwrapTrajectories`, `CalculateDisplacements`, `ComputeProperty` and `TimeAveraging` (which gives
the mean squared displacement from frame 0, not an MSD, and picked a different set of atoms), and
then could not use the averaged property in an expression: "SqDisp (Average)" was reachable only
as `SqDisp(Average)`, which parses as a call. The ids they found ended up hand-written in an
`ExpressionSelection`.

Now `MeanSquaredDisplacement` writes the particle property 'MSD' (each atom's own time-averaged MSD
over the lags of `fit_range`), `ExpressionSelection(expression, top=n, by=...)` keeps the `n`
particles with the largest `by`, property names drop every character a name cannot hold
(`SqDispAverage`) and are also understood as written inside an expression (`Net Displacement > 6`),
and python_api has the three-step recipe. The new task `li-top-msd-paths` (category `paper`, the
notebook already has the paper's MSD step) passes when the traced atoms are the top five under any
of the readings an analyst may take (squared displacement first to last frame, time-averaged MSD
over all lags or over a fit window).

Runs with `--tasks li-top-msd-paths --repeat 2`, effort high, first-party API, run cells off.
"Before" is main at 68c5cda with only the task and its grader copied in.

| Model | Passed before | Passed after | Tool errors | Tool calls per task | Cost (2 runs) |
|---|---|---|---|---|---|
| Claude Opus 5.5 | 1/2 | 2/2 | 5 → 0 | 21.5 → 9.0 | $1.16 → $0.54 |
| Claude Sonnet 5.5 | 2/2 | 2/2 | 6 → 0 | 23.0 → 8.0 | $0.65 → $0.30 |
| Claude Haiku 5.5 | 1/2 | 2/2 | 3 → 0 | 19.5 → 8.5 | $0.036 → $0.020 |

Before, Opus once traced a different five (after ranking by hand from properties it built) and
Haiku once drew no trajectory lines at all. After, every run added the selection and the
trajectory lines in two step cells. Saved runs: `benchmarks/ai_eval/2026-10-29-top-msd-{before,after}-{opus,sonnet,haiku}.json`.

## 2026-10-26: whole studies from one sentence (D70)

The owner's next goal (D70) is the AI doing a whole analysis alone: "find the activation energy
of Li diffusion from these runs" should end in a notebook that compares the runs, fits, plots and,
when asked, holds the paragraph for the paper. The 53 tasks above did not separate models, so the
new `study` category asks for whole studies. Nine of its 11 tasks run on synthetic VASP MD series
written by `ewald.llm.eval_data` (Li hopping between the empty sites of a grid in the ab plane of a
static S host, Ea 0.30 eV, seeded, so the answer is known), and one on the LLZO paper data:

| Task | What the model has to see |
|---|---|
| `study-arrhenius` | five runs next to the one opened; Li only; Ea and its plot |
| `study-paper` | the same, plus the 2D path, D in cm²/s and a results paragraph quoting the cells' numbers |
| `study-hot-start` | T500 starts at 2000 K for 120 frames (check_run flags it): cut it, or Ea is 0.03-0.18 eV instead of 0.29 |
| `study-mislabel` | folder T900 holds a 600 K run (its INCAR): using folder names gives 0.19 eV instead of 0.31 |
| `study-scf` | T600 hit NELM at 80 % of its steps and its D is off the trend: leave it out |
| `study-timestep` | the runs store frames 10, 10, 10, 20 and 50 fs apart: one time step for all gives 0.40 eV instead of 0.27 |
| `study-path` | how Li moves and how long one hop is (2.0 Å, in the ab plane), shown in the 3D view |
| `study-redo` | a follow-up, "leave the 500 K run out and redo the fit and the plot": edit the fit cell |
| `study-llzo` | LLZO at 500-800 K (GROMACS XTC, 50.8 fs frames, diffusive from 10 ps): Ea 0.118 eV |
| `study-one-temperature` | four runs, all at 600 K (a cutoff test): say no Ea can come from them |
| `study-no-diffusion` | Li only vibrates: say there is no D to fit |

Every Arrhenius task also needs the value printed by a cell (so the notebook makes it), the plot
under a cell, no failed cell left, and the same result when the notebook is re-run from the top.

Runs with `--category study --allow-code --repeat 2` (22 runs per model), effort high, first-party
API. "Before" is main at d926ff5 with only the new tasks and graders copied in; "after" is public
PR #73.

| Model | Passed before | Passed after | Reproducible after | Tool errors | Tool calls per task | Cost after |
|---|---|---|---|---|---|---|
| Claude Opus 5.5 | 21/22 | 22/22 | 100% | 11 → 5 | 10.1 → 8.1 | $6.86 |
| Claude Sonnet 5.5 | 17/22 | 21/22 | 94% | 33 → 3 | 10.0 → 5.8 | $3.20 |
| Claude Haiku 5.5 | 17/22 | 21/22 | 100% | 16 → 5 | 12.9 → 9.8 | $0.25 |

The saved runs are `benchmarks/ai_eval/2026-10-26-study-{before,after}-{opus,sonnet,haiku}.json`.
The traps were caught more often than expected: in all but one run (Sonnet, `study-hot-start`
before, Ea 0.35 eV) the models read the INCARs, ran check_run and said which run they trimmed or
left out, and no run gave a number for the two wrong premises. What
failed was mostly the last mile:

- Cells that called a function the notebook had not imported (`load_runs`, `msd`, `check_run`:
  NameError, the most common tool error) and stayed in the notebook as failed cells. New notebooks
  now import the verbs and the run functions.
- `fit.plot()` (no such method; then, once added, it drew nothing under a cell because
  `plt.show()` of a plotstyle figure is lost there), `runs["500"]` for the run labelled "T500",
  `runs[run]`, `runs.keys()`, `arrhenius({T: D})`: all work now; `arrhenius` names the runs it got
  when the fit cannot be made, and `RunTables.attribute` lists the names there are.
- Not seeing that Li moves in the ab plane only (Haiku and Sonnet in `study-paper` and
  `study-path`): `MeanSquaredDisplacement(by_axis=True)` gives the MSD along x, y and z and 1D
  coefficients, and `compute_msd` reports how the MSD splits over the axes.
- Failed cells left behind and numbers quoted that no cell printed: the agent's system prompt now
  says that a study is checked run by run, that the notebook must run without errors before the
  answer and that every quoted number must come from a cell.
- A cell that drew a figure and then failed sent its image in an error tool result, which the
  Messages API refuses (a 400 that ended an Opus run); error results now carry text only.
- After the changes, the remaining failures were a failed cell Sonnet left in `study-paper` and
  Haiku putting a diffusion coefficient where `study-paper` asks for Ea.

The whole suite after the change (68 tasks, one run, `--allow-code`): Sonnet 5.5 68/68 ($4.57) and
Haiku 5.5 68/68 ($0.28, one task not reproducible), so the new import cell and prompt cost nothing
on the single-step tasks. The suite again nearly saturates for these tasks (Opus 22/22). Two runs per model are a small
sample; harder judgement calls (a run that looks fine but is too short, several traps at once,
the paragraph's writing judged by a second model) are in [todo.md](../todo.md).

## 2026-10-25: editing cells instead of adding copies (D68)

The owner saw the AI add a new cell, with the option changed, each time an option of an existing
cell should change. Multi-turn conversations in the GUI chat's prompts (a script playing the side
bar: notebook in each question, code blocks of answers into the notebook), on `Cu_md.extxyz`,
before and after public PR #71:

- "RDF 그려줘 → cutoff 8 Å → bin 200 → x축 2~6 Å → coordination 색칠 → coordination cutoff 3.0".
  Before: Haiku 5.5 answered the last question with a new scipy cell computing coordination by
  hand; Sonnet 5.5 added a second `CoordinationAnalysis(cutoff=3.0)` that overwrote the first one's
  `coordination-rdf` table, so the RDF plot silently changed. After: Haiku edited the step and
  plot cells all the way through (5 cells, no copy); Opus 5.5 added the second step with
  `again=true` and saved the short-cutoff coordination under its own name first, so both results
  stay right.
- A notebook with CoordinationAnalysis, ColorCoding and an RDF plot, then "coolwarm 으로 → RDF 6 Å
  까지 → 그래프 제목": the color map was an edit before and after. "Give the plot a title" was a new
  `figure()` cell next to the old plot for Haiku with running off, before and after, because
  `show()` has no `title` (open in docs/todo.md); Opus edited the plot cell. "RDF up to 6 Å" made
  Opus write its own RDF cell and Haiku raise the coordination cutoff to 6 Å, before and after:
  one cutoff sets both results (open in docs/todo.md).

The new `nb-plot-range`, `nb-rdf-bins`, `nb-redo-cutoff` and `nb-recolor` tasks (`ewald eval --tasks
'nb-*' --allow-code --repeat 2`) passed every run with Opus, Sonnet and Haiku 5.5, before the change
(only the tasks copied in) and after: a single question about a notebook that already has the cell
does not separate them, the copies came in longer conversations. Not saved to
`benchmarks/ai_eval/` (a subset of the suite).

## 2026-10-24: first runs with real models

All 53 tasks, `--allow-code`, asked as the AI chat side bar asks (`--context gui`), effort high,
first-party Anthropic API, one run per model (`--repeat 1`), at commit c77caf1.

| Model | Passed | Reproducible | Tool calls per task | Tool errors | Cost | Time |
|---|---|---|---|---|---|---|
| Claude Opus 5.5 | 53/53 | 100% | 2.58 | 0 | $4.39 | 8.1 min |
| Claude Sonnet 5.5 | 53/53 | 100% | 2.60 | 1 | $3.40 | 5.7 min |
| Claude Haiku 5.5 | 53/53 | 100% | 3.30 | 3 | $0.26 | 5.8 min |

Before the fixes below, Opus 5.5 with the bare agent (`--context plain`, the 45 tasks of the time)
passed 44/45 with 7 tool errors and 94% reproducible; the one failure was the grader's (it wanted a
`ColorCoding` step where `view(pipe, color_by="Coordination")` does the same). The first runs in the
GUI context, between the fixes, gave Opus 53/53, Sonnet 52/53 (`view(pipe, frame=-1)` for "the last
frame", which the GUI then showed as frame 0) and Haiku 53/53.

### What the models tripped over, and what changed

- A cutoff beyond half the cell width (`compute_rdf(cutoff=6)`, `CoordinationAnalysis(cutoff=6)` on the
  108-atom Cu box or the 8-atom Si cell) was an error in every run of every model, until the
  model lowered it. The neighbor search now searches the periodic images (`neighbors._image_pairs`),
  as OVITO and ASE do.
- A cell written as python_api shows it, `# %% hide fcc [each frame]` first, kept the marker in its
  code and ran once without `data` (NameError). `insert_cell`, `edit_cell` and the GUI's inserted
  code now read a leading marker as the cell's title and frame tag (`notebook.cell_from_source`).
- `np` was not defined in the notebook of an opened file (and the AI's session), although
  python_api says notebooks import numpy as np; the import cell now does.
- `view(pipe, frame=-1)` showed frame 0 in the GUI; it shows the last frame, as `pipe.compute(-1)`.
- `ParticleType == 2` (OVITO's type numbers) matched nothing when the types have names; it now
  matches types named "2" and is an error naming the types otherwise. `evaluate_expression` of a
  name property (`ParticleType`) counts its values instead of failing.
- `describe_trajectory` with `cutoff="3.0"` (a string) failed; `get_view`'s description listed
  "Groups:" and a model passed `groups=`.

### What the run does not show

Every model passed everything, so the suite no longer separates them: it shows that the tools,
the notebook cells and python_api work end to end with real models, not how far they reach.
Harder tasks (multi-turn questions, paper datasets with a judgement call, picks and Ask about
selection, a wrong premise in the question) are in [todo.md](../todo.md). The answers' explanations
are not graded, a single run per model gives no spread (`--repeat 3`), and no other provider or
local model has been run yet.
