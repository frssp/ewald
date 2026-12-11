# Simulation code plugins

Everything EWALD knows about one simulation program lives in one entry of the code registry,
`ewald.codes`: which files it writes, which readers read them, its settings, how to tell what a
run was from its input files, what to check in its output, which folders hold its runs and which
per-step result files sit next to its trajectories. VASP, LAMMPS and phonopy are the built-in
entries; Quantum ESPRESSO, CP2K, GPAW and Gaussian are first-party plugins in
[frssp/ewald-plugins](https://github.com/frssp/ewald-plugins) (`packages/ewald-qe`, `ewald-cp2k`,
`ewald-gpaw`, `ewald-gaussian`; install them from the Plugins side bar), and an in-house code is
added the same way. Those four are the fuller examples to copy from: content detection, inputs
found next to outputs, checks, workflow steps and a per-step table each.

Preferences › Codes draws one section per registered code (its description, files, formats, its
settings and an on/off switch), so a plugin code shows up there next to VASP and LAMMPS without GUI
code. The AI's read-only `list_codes` tool returns the same list.

```python
# <config dir>/plugins/qe_code.py
from ewald.plugin_api import Option, SimulationCode, simulation_code


def qe_run_info(info, path):
    """Fill info (ewald.runinfo.RunInfo) from the pw.x input next to path."""
    ...


@simulation_code
def quantum_espresso():
    return SimulationCode(
        "qe", "Quantum ESPRESSO", "Plane-wave DFT (pw.x).",
        files=("*.pwo", "pw.out"),            # file names it writes (case is ignored)
        markers=("pw.in",),                   # a file next to a trajectory that says "this code's run"
        formats=("espresso-out",),            # reader names, shown in Preferences
        options=[Option("codes.qe.pseudo_dir", "", "Pseudopotential folder")],
        run_info=qe_run_info)
```

A short single-file example is [`examples/plugins/qe_code.py`](https://github.com/frssp/ewald/blob/main/examples/plugins/qe_code.py)
(the `ewald-qe` package is the full one):
it reads `pw.in` for `run_info` (kind, ensemble, time step, temperature) and makes folders with
`pw.in` and `pw.out` steps of the [Workflows side bar](../user/workflows.md).

## Fields

| Field | What it does |
|---|---|
| `name`, `title`, `description` | one lower-case word (`"qe"`), the display name, one sentence |
| `files` | `fnmatch` patterns of the file names it writes; `ewald.codes.code_of(path)` matches them case-insensitively on every OS |
| `detect(path)` | for files known by content, not name (LAMMPS dumps called anything) |
| `markers` | file names whose presence next to a file says the run is this code's (`INCAR`, `log.lammps`) |
| `formats` | names of the readers of its formats |
| `options` | `Option` rows named `codes.<name>.<key>`; Preferences › Codes edits them, scripts read `settings.load()["codes.<name>.<key>"]` |
| `run_info(info, path)` | fills `ewald.runinfo.RunInfo` (code, kind, ensemble, timestep in fs, temperature, ...) from the input files |
| `frame_steps(info, path, steps)` | MD steps between stored frames when the frames do not say |
| `check(check, info, path)` | appends `ewald.runinfo.Finding`s to `check_run`'s result |
| `workflow_step(name, folder, entries)` | a `WorkflowStep` when `folder` holds one of its runs, else None |
| `thermo` | reader name -> per-step result file names next to such files (`{"xdatcar": ("OSZICAR",)}`; patterns such as `"*-1.ener"` match ignoring case, and of several matches the files named most like the trajectory are kept), joined to frames by the frames' `Timestep` in `import_file(..., thermo="auto")` |
| `read_thermo(path)` | reads one of those files, or one of the code's own files (by `files` or `detect`), into a table with a `Step` column; `load_table(path)` and `import_file(..., thermo=path)` use it. A file no code claims is not guessed at: `read_thermo` raises ValueError |
| `priority` | the order in which folders (`workflow_step`) and file contents (`detect`) are tried, lower first (default 100; phonopy is 10, so a phonopy folder with VASP runs in it is a phonon step) |
| `open_options(path, settings, ask)` | reader keyword arguments when the GUI opens a file; `ask(title, label, text)` asks the user (None = cancelled) |

Hooks are functions or lazy `"module:function"` strings, imported on first use. A plugin code
cannot take the name of a built-in one. Settings of a plugin code that is not installed (yet)
are kept in `settings.json` and checked once the plugin is loaded.

As a package, name the function in an entry point:

```toml
[project.entry-points."ewald.codes"]
qe = "ewald_qe:quantum_espresso"
```

## Built-in codes

`vasp` and `lammps` belong to the built-in plugin groups of the same names, and `phonopy` to
`phonons`, so `ewald plugins --disable lammps` (or the switch in the Plugins side bar) removes the
LAMMPS readers and the LAMMPS code entry together. VASP's `workflow_step` knows VASP NEB folders
(`00 .. NN`) before single runs, LAMMPS's a LAMMPS NEB run before a folder of dumps.

The switch in Preferences › Codes (or `codes.set_enabled(name, False)`, kept as `codes_off` in
`<config dir>/plugins.json`) turns only the code off, built-in or plugin: its files still open
with its readers, but no run info, checks, workflow steps, thermo tables or open options come from
it. From a notebook:

```python
from ewald import codes
codes.codes()                       # {'vasp': <SimulationCode vasp (built-in)>, 'lammps': ..., 'phonopy': ..., 'qe': ...}
codes.code_of("md/XDATCAR").title   # 'VASP'
codes.get("lammps").as_dict()       # files, markers, formats, options, hooks, enabled
codes.set_enabled("lammps", False)  # codes.codes(include_off=True) still lists it
```
