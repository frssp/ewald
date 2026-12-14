# Command line

`ewald` (or `python -m ewald`) has one subcommand per task. `--type-map 1=Cu,2=Zr` names
LAMMPS numeric types wherever a file is read.

| Command | Does |
|---|---|
| `ewald examples [--copy DIR]` | list the shipped [example files](quickstart.md#example-files) with their paths, or copy them into DIR |
| `ewald examples --papers`, `--fetch NAME` | list the [published datasets](papers.md) or download one (checksummed, cached) |
| `ewald info FILE` | frame count, particle count, properties and cell of frame 0 |
| `ewald render FILE OUT.png [--frame N] [--size W H] [--direction iso] [--bonds 2.8] [--color-by EXPR] [--cmap NAME] [--ao]` | render one frame |
| `ewald gui [FILE] [--device cuda]` | open the desktop viewer (also `ewald-gui`) |
| `ewald check FILE... [--json]` | what each run is (from INCAR / log.lammps) and whether it converged, equilibrated and kept its energy ([Runs](runs.md)); exit status 1 when something is wrong |
| `ewald describe FILE [--frame N] [--trajectory]` | JSON summary of a frame, or of the run with detected events |
| `ewald narrate FILE [--no-llm] [--render] [--json]` | event timeline of a trajectory |
| `ewald ask FILE "question" [--select EXPR \| --ids 1,2] [--frame N] [--allow-code] [--script out.py] [--model ID] [--provider NAME] [--profile NAME] [--base-url URL]` | ask AI (Claude by default, or the provider in Preferences › AI) about a structure, or about the selected particles; `--script` saves the resulting pipeline |
| `ewald eval [--list] [--dry-run] [--tasks IDS] [--category C] [--allow-code] [--context gui|plain] [--baseline] [--no-reference] [--analysis-cells] [--repeat N] [--out run.json] [--compare A.json B.json] [--model ID] [--effort E] [--provider NAME] [--profile NAME] [--price IN,OUT]` | score an AI model on tasks with known answers: accuracy, reproducibility, tool calls, tokens, cost and code habits; `--baseline` also runs without the API reference and shows what it adds ([AI integration](claude.md#scoring-a-model-ai-eval-suite)) |
| `ewald setup [claude] [codex] [pi] [all] [--global] [--project DIR] [--force]` | install ewald's agent skill (SKILL.md) where Claude Code, Codex or Pi read skills: the project's `.claude/skills/` or `.agents/skills/`, or the home folder's with `--global` ([AI integration](claude.md#for-agents-that-write-ewald-code)) |
| `ewald mcp [FILE] [--allow-code]` | serve the analysis tools over MCP (stdio) |
| `ewald remote list\|add\|remove\|test\|ls\|get` | [saved remote computers](formats.md#saved-remote-computers): `add NAME --host H --user U [--key FILE] [--password] [--passphrase] [--jump J] [--folder DIR]` (secrets asked and saved in the OS keychain), `ls NAME[:DIR]`, `get NAME:/file [DEST]` |
| `ewald optimade search QUERY [--db NAME] [--limit N] [--json]`, `ewald optimade databases` | [OPTIMADE structure databases](formats.md#structure-databases-optimade): list structures (a formula, `Li-P-S`, `Li P S` or a filter) and the known databases; open one with `load("optimade:DB/ID")` |
| `ewald gpu [--prefer auto\|high-performance\|power-saving]` | the GPUs in this computer, which one the 3D view uses on Windows and the CUDA/OpenCL devices; `--prefer` sets the Windows Graphics settings choice for this Python ([GPU compute](gpu.md#laptops-with-two-gpus)) |
| `ewald update [--check] [--channel auto\|main\|release] [-y]` | say whether a newer EWALD is on GitHub (main or the latest release) and update this install; the files are replaced once the command has exited ([Updating](install.md#updating)) |
| `ewald register-links [--remove]` | let `ewald://` links on web pages ("Open in EWALD" buttons) open this install's GUI; for a pip install on Windows or Linux (the installers and EWALD.app do it themselves) ([Links from web pages](gui.md#links-from-web-pages)) |
| `ewald api` | print the LLM API reference (`llms.txt`) |
| `ewald inventory [-o docs/features.md] [--gui]` | print or rewrite the [feature inventory](../features.md); `--gui` reads the menus from a live window |

Examples:

```bash
ewald info XDATCAR
ewald render dump.lammpstrj frame5.png --frame 5 --type-map 1=Cu,2=Zr --color-by "Position.Z"
ewald render POSCAR fig.pdf --renderer vector --theme VESTA --overlay "Coordinate tripod"
ewald ask OUTCAR "Is the final structure reasonable?" --script analysis.py
```
