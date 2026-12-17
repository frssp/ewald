# AI eval results

`ewald eval` ([AI integration](../user/claude.md#scoring-a-model-ai-eval-suite)) scores a model on
tasks with known answers. This page keeps the runs made with real models and what they found;
the saved runs are in `benchmarks/ai_eval/` (answers, the notebooks the models left, tool calls,
tokens and cost per task), so a later prompt or tool change can be compared with
`ewald eval --compare benchmarks/ai_eval/2026-10-24-opus.json new.json`.

## 2026-12-17: answers in the language of the question (D139)

Sonnet answered the Korean cascade request of the paper probes in English (2026-12-13). The
eval appends its English `ANSWER:` hint to every task's question, so the last words of the
turn were English, and a Korean request full of English terms (PKA, Wigner-Seitz, Frenkel
pair) followed by tens of English tool results came back in English, although the system
prompt says to answer in the user's language. The GUI sends no such hint. A question in a
non-Latin script now ends with a line naming the language
(`ewald.llm.notebook_prompt.language_note`; the eval takes it from the task's own words, after
the hint), in the GUI chat, the eval, `ewald ask` and Ask about selection alike.

| Sonnet 5.5, paper probes on fresh LAMMPS runs | Korean answers | cost |
|---|---|---|
| before: p-cascade x3, p-cu-melt x1 | 1 / 4 | $0.51 |
| after: the same | 4 / 4 | $0.35 |

Every run passed its checks both times. The cascade runs after D139 took the frame times from
`run_info(pipe).frame_times` instead of reading every frame, and the melting run read melting
from the volume jump and the Lindemann index and set the PTM FCC fraction aside.

## 2026-12-13: frame helpers in the search, hints on rewritten code (D133)

Claude Sonnet 5.5 (effort high, first-party API, `--context gui`, cells run) on main (d8c979d)
against public PR #212, one run per task, so these are tendencies. A review of 95 saved runs
had shown where hand-written code still came from: things that are not steps were not in the
index (19 of 37 longer notebooks wrote their own minimum image), and models searched once at
the start. "Rewritten" below counts cells that `ewald.llm.reinvent` flags (own minimum image,
neighbor search, loop over frames or runs, type counts, peak of g(r), ...).

| Tasks | Arm | Passed | Hand-written lines | Rewritten cells | `search_api` (after the first cell) | `python_api` reads | Tool errors | Cost |
|---|---|---|---|---|---|---|---|---|
| 14 research | main | 13/14 | 874 | 12 | 19 (2) | 8 | 14 | $3.53 |
| 14 research | PR #212 | 14/14 | 705 | 2 | 34 (13) | 4 | 8 | $2.47 |
| 5 paper | main | 4/5 | 182 | 4 | 10 (4) | 1 | 5 | $0.88 |
| 5 paper | PR #212 | 3/5 | 198 | 7 | 9 (3) | 2 | 3 | $0.86 |

On the research tasks the helpers were found and used: the notebooks of the PR arm call
`data.neighbors` 8 times, `cell.minimum_image` 7 times, `data.type_counts` 6 times and
`data.density` once (main: none exist), own minimum-image code went from 5 cells to 0, own type
counts from 3 to 0, and the model searched again while writing. The largest notebooks shrank
most (NbO2F anion order 139 to 65 lines, alanine FES 125 to 90).

The five paper tasks did not improve: they need steps, not helpers, and the steps were found in
both arms. The failures (a-Si with the PR, LJ in both arms) are a missing figure. What the
hints show is their limit: 16 were given in 19 runs, and about half of the flagged code stayed,
because the hint arrives after the cell ran and gave its numbers. On a-Si the model kept a
hand-written all-pairs distance loop for a cutoff scan after three hints. A loop over fit ranges
that builds one pipeline each was flagged as a frame loop, which it is not. `TimeSeries` was
still used once per arm; loops over frames remain (10 to 5 on research, 3 to 5 on paper).
No search scored below the "no match" threshold in these runs, so that reply was only
exercised by the unit tests.

Left out: the 100k-atom a-Si S(q) task (out of memory in the 15 GB container in both arms) and
the ammonia borane walkers task (its dataset was not in the container).

## 2026-12-13: steps found, their numbers used (D132)

Claude Sonnet 5.5 (effort high, first-party API, `--context gui`, cells run) on main (e913b4e)
against public PR #211, both arms at the same time. The 183 `search_api` queries of the earlier
saved runs had shown that the search finds the right step; what models still wrote by hand were
numbers the step did not give. One run per paper task, so these are tendencies.

Five analyses from papers on fresh LAMMPS runs (LJ argon D* and alpha2 and g(r), Cu VACF phonon DOS
and XRD, Cu heating to melt, SW a-Si coordination, angles and rings, 1 keV Cu cascade):

| Arm | Passed | Hand-written lines | ewald steps | Requests | Cost |
|---|---|---|---|---|---|
| main | 4/5 | 269 | 22 | 57 | $1.24 |
| PR #211 | 5/5 | 205 | 25 | 43 | $0.83 |

The LJ task shows the change: on main the model integrated g(r) by hand for the first peak,
minimum and shell count; with the PR it read them from `TimeAveraging.first_*` of the averaged
g(r) (1.09 sigma, g 2.99, 12.5 neighbors). A first version took them from one frame with 3-bin
smoothing, found a noise spike at 3.36 A, and the model rightly did not use it; the finder now
smooths over 0.1 A and the time average carries the values. On a-Si the model used
`BondAngleDistribution.mean`/`.std` and ran `sensitivity()` on the bond cutoff with them, but
still wrote a loop for the angles at 4-fold atoms only. A second a-Si run passed its numbers
and left out the figure. `report_missing_step` was not called in these runs.

The eight `research` tasks, two runs each: main 14/16, 366 lines, 36 step calls, $1.46; PR
14/16, 350 lines, 36 step calls, $0.88 (the failures in both arms are a missing figure). These
tasks did not need the new numbers, so the difference in cost is mostly noise of prompt caching.

## 2026-12-11: what the API reference adds, analysis cells, the agent skill (D109 measured)

The D109 tools (below) measured with real models: `ewald eval --baseline --allow-code
--no-download` with Opus, Sonnet and Haiku 5.5 on commit 9de9cf5, before public PR #207 (effort high, first-party API, the 96 tasks whose
data the container had; `study-llzo` was skipped in both arms), then
`--category study,hard --analysis-cells`, then the agent skill in Claude Code.

### Without and with the API reference

The baseline arm has no `search_api`, `python_api` or related steps: the model knows ewald only
from its training and from what the tools return. Passed tasks:

| Model | Without | With | Reproducible notebooks | Tool errors | Tokens | Cost without / with |
|---|---|---|---|---|---|---|
| Claude Opus 5.5 | 91/96 (94.8%) | 96/96 | 95.3% -> 100% | 65 -> 32 | -23% | $9.02 / $7.61 |
| Claude Sonnet 5.5 | 85/96 (88.5%) | 95/96 (99.0%) | 82.8% -> 98.4% | 65 -> 15 | -23% | $4.39 / $4.17 |
| Claude Haiku 5.5 | 86/96 (89.6%) | 92/96 (95.8%) | 84.4% -> 96.9% | 79 -> 38 | -1% | $0.49 / $0.51 |

Per category (passed without / with; Opus, Sonnet, Haiku):

| Category | Tasks | Opus | Sonnet | Haiku |
|---|---|---|---|---|
| answer, notebook, step, negative, scope, code, paper | 51 | 51 / 51 | 51 / 51 | 51 / 51 |
| view | 7 | 7 / 7 | 6 / 7 | 7 / 7 |
| export | 2 | 1 / 2 | 2 / 2 | 2 / 2 |
| plugin | 2 | 2 / 2 | 2 / 2 | 1 / 2 |
| recipe | 8 | 5 / 8 | 5 / 8 | 5 / 8 |
| research | 5 | 5 / 5 | 5 / 5 | 3 / 3 |
| study | 11 | 10 / 11 | 9 / 11 | 9 / 10 |
| hard | 10 | 10 / 10 | 5 / 9 | 8 / 9 |

The code counts (own_plots / frame_loops / in_place, without -> with):

| Model | own_plots | frame_loops | in_place | Code lines |
|---|---|---|---|---|
| Opus | 0 -> 0 | 11 -> 20 | 0 -> 0 | 1365 -> 1391 |
| Sonnet | 7 -> 0 | 21 -> 8 | 0 -> 1 | 1416 -> 1096 |
| Haiku | 1 -> 0 | 6 -> 9 | 0 -> 1 | 2247 -> 1696 |

What the reference buys:

- The recipes. Without it every model failed `recipe-rdf-plot`, `recipe-msd-plot` and
  `recipe-compare-frames` the same way: the number was right but the plot was the model's own (or
  `figure()`), not a `show()` cell the GUI keeps live. It is also where Sonnet's seven own
  matplotlib cells come from (five in `hard`).
- Clean notebooks. Most baseline failures in `hard` and `study` are a probe cell left failing in the
  notebook (`MeanSquaredDisplacement(species=...)`, `select=`, `particles.types`, `Table.iloc`): the
  model guessed a name, read the error, worked around it in a new cell and kept the broken one.
  With the reference it looks the name up first, so tool errors halve and notebooks reproduce.
- Fewer tokens for Opus and Sonnet (-23%), so the reference pays for itself; Haiku spends the same.
- It does not change judgement: Opus passed every `hard` task in both arms, and `hard-short-run`
  stays the task that separates Sonnet and Haiku (both quote the five-run fit, 0.228 eV).
- `frame_loops` goes up for Opus (11 -> 20) because with the reference it checks more: most of the
  new loops read every frame of a run to look for close contacts or drift before fitting, which the
  `hard` traps reward. The count marks frame-by-frame Python, not a wrong analysis.

### Write analysis cells (`--analysis-cells`)

The 21 `study` and `hard` tasks again, with Preferences > AI > Write analysis cells on, against the
same tasks of the with-reference run above:

| Model | Passed off / on | Tasks with an analysis cell | Cost off / on |
|---|---|---|---|
| Opus | 21 / 21 | 21/21 | $3.13 / $3.95 (+26%) |
| Sonnet | 20 / 20 | 18/21 | $1.37 / $1.81 (+32%) |
| Haiku | 19 / 19 | 21/21 | $0.22 / $0.23 |

The same tasks pass and fail (Sonnet and Haiku `hard-short-run`, Haiku `study-paper`): writing the
verdict down does not change it. The cells themselves are good: each names the number, the fit
window, how far the window moves it and what was left out, and the mark follows the data. Sonnet
wrote one cell per task, ⚠️ on every task with a trap (`study-mislabel`, `-scf`, `-one-temperature`,
`-no-diffusion`, `hard-ramp`, `-traps`, `-melt`, `-premise`, `-short-run`: "T500 has only 60
frames") and 🟢 on the clean ones; in `hard-short-run` it warned in the cell and still answered with
the five-run fit. Opus often writes a ⚠️ cell for the problem and a 🟢 one for the result after
dealing with it. Haiku writes two or three cells per task and its marks are looser (both cells of `hard-drift`
🟢, as if nothing had been corrected).
So the cell is a readable record of the reasoning in the notebook, at a quarter to a third more
tokens for the larger models, not a way to more right answers.

### The agent skill in Claude Code (`ewald setup`)

The five `research` prompts (Korean, as written by a researcher) in Claude Code 2.1 with Sonnet 5.5,
`claude -p` in a folder holding only the data, ewald installed, once with the skill (`ewald setup
claude`, `.claude/skills/ewald/`) and once without; the prompt adds "the data is in this folder and
the Python package ewald is installed" in both arms. Graded by hand against the eval references.

| Task | With the skill | Without |
|---|---|---|
| `li-axes` (D_x, D_y, D_z) | 1.43, 1.43, 1.47 x 1e-5 cm²/s; fit window and its effect reported | 1.47, 1.40, 1.46; with bootstrap errors |
| `li-sites` | `SiteHopping`, 314 sites, 425 hops, 2.89 ps | `SiteHopping` too, 314 sites, 581 hops, 2.38 ps (other `min_stay`) |
| `oszicar` | from 1.27 ps (`ewald check`), 499.8 K | from 1.20 ps (hand-parsed OSZICAR), 499.8 K |
| `carbon-sp3` | 62% at 1.85 Å (C-C g(r) minimum) | 62% at 1.85 Å (gap in the pair distances) |
| `fe-neb` | 0.325 eV, -0.001 eV, energy(sigma->0) | the same, from OUTCAR parsed by hand |
| Cost, turns | $0.68, 50 turns | $0.84, 37 turns |

Both arms got every number within the eval tolerance, so for Sonnet the skill is not what makes
the analysis right. It changes how the work is done: with it the agent read ewald's recipes first
and used ewald for every step (`check_run`, `msd`, `SiteHopping`, NEB energies; 81 ewald calls in
the five transcripts against 26), so the analyses are the same steps the GUI and the eval grade,
and they cost 19% less. Without it the agent parsed OSZICAR and OUTCAR by hand in two of five
tasks. In print mode Claude Code writes scripts and PNGs, not a notebook, so the skill's notebook
advice only shows when it works in a notebook or through `ewald mcp`. Codex was not tried: it is not
installed in the container.

Saved runs: `benchmarks/ai_eval/2026-12-11-baseline-{opus,sonnet,haiku}{,.baseline}.json` and
`2026-12-11-analysis-cells-{opus,sonnet,haiku}.json`.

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
in the summary and `--compare`. The real-model runs are in the 2026-12-11 section above.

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
