# Notebooks

In the desktop GUI, your analysis is a notebook: Python cells that build the pipeline, plots of
its results, and notes. It works like Jupyter. It is saved as an `.ewd` file (code, results,
figures and data in one file, see [Notebook files](#notebook-files)), as a Jupyter `.ipynb`, or
as a plain `.py` script that `python analysis.py` runs without the GUI and VS Code, JupyterLab
with jupytext and Spyder open as a notebook.

```python
# %% [markdown]
# # Cu void annealing

# %%
from ewald import load
from ewald.modifiers import *
from ewald.views import show, view
from ewald.paint import paint, hide
pipe = load("cu_void.lammpstrj")

# %%
pipe.add(CoordinationAnalysis(cutoff=3.08))

# %%
pipe.add(ExpressionSelection(expression="Coordination < 12"))

# %%
show(pipe, table="coordination-rdf")
```

`# %%` starts a cell and `# %% [markdown]` a text cell (the percent format). Text after `# %%`
is the cell's title.

## Cells

All cells run in one Python namespace. The variable `pipe` is the notebook's pipeline, and the
viewport shows it. Run a cell with ▶ or Ctrl+Enter, or with Shift+Enter to run it and move to
the next one. Notebook › Run all (Ctrl+Shift+Enter) restarts the namespace and runs every cell
from the top; results of built-in steps that read the same files with the same settings as in
the last run are taken from then instead of computed again, so Run all after editing one cell
costs about what that cell and the ones below it compute ([Scripting](scripting.md)). If a cell fails, the error appears under it with what went wrong first: the exception
("KeyError: 'msd'") and the line of the cell it came from. The traceback is folded under
**Traceback (N lines)**; **Copy** copies the whole text and **Ask AI to fix** opens the AI chat
with the cell's code and the error. Run all stops there, marks the cells below as stale and
says so under the cell ("Run stopped at cell 3. 4 cells below did not run."), with **Run from
here** to go on once the cell is fixed. A `show(...)` that failed leaves no empty plot. Notebook › Restart (or the Restart button) clears the namespace
but keeps every cell's output, as in Jupyter; the cells are marked stale (`·`) until they run
again. Restart & clear outputs (the Restart button's arrow, or the Notebook menu) also removes them.

The number beside a cell's run button is its run count, as in Jupyter. It shows `*` while the cell runs,
`·` when an earlier cell changed and the cell is out of date (its card turns flat), and the cell gets a red
border with the error in a red-barred box when it fails.

The chevron under a cell's counter (shown when you hover over a cell or select it) folds the cell to one line (its title, step name or first line of
code); clicking it again or a double-click unfolds it. Folded cells stay folded in `.ipynb` and `.ewd` files,
as JupyterLab's hidden input and output, so they open folded in Jupyter too.

Running a cell again replaces the modifiers it added last time, in the same place, so you can
edit a cell and re-run it without stacking duplicates. A cell that assigns `pipe` again (a new
`load`) re-runs the cells below it on the new pipeline.

There are six kinds of cell.

**Step cells** are a single `pipe.add(Modifier(...))`, optionally preceded by imports
(`pipe.modifiers.append(...)` works too; `load` is another name for `import_file`). The notebook shows them as a step: the modifier's name, the arguments that differ from
its defaults (`time_per_frame=0.01 · 10 defaults`; hover for all of them), a checkbox to
switch it off, the time it took and what it produced as a row of chips (new properties, selected
atoms, values, tables, removed atoms). A small histogram or curve of the new property or table
sits under the chips. *Python* shows the code: edit the arguments there and run the cell again (Ctrl+Enter). **+ Step** next to Run all opens the list of steps to search (type `coord`
or `msd`), and Insert › Step or **+ Step** under the cells opens the same steps as a menu; each adds
a step with default parameters after the current cell and shows its code. Steps that cannot work on the current frame are
greyed out, and their tooltip says what is missing (a volumetric grid, a vector property, a
trajectory, a selection, PTM orientations). Bond analyses (bond angles, bond lengths, rings)
add `CreateBonds(mode="covalent")` first when the data has no bonds, and Coordination polyhedra
center on the smallest cation of a compound (Ti in SrTiO3) unless atoms are selected.

**View cells** are a single `show(pipe, ...)` call. Each is a live plot of a data table or a
particle-property histogram:

```python
show(pipe, table="coordination-rdf")         # g(r), XRD, S(q), DOS, Bands, Steps, NEB, ...
show(pipe, table="DOS", y="Ga d")            # one column
show(pipe, histogram="Coordination")         # histogram of a particle property
show(pipe, table="DOS", xlim=(-3, 2))        # the range shown (DOS energy window)
```

In the GUI the plot is linked to the Structure view, like the Plots tab. Dragging an x range selects
those atoms, or those frames on a per-frame plot. The atoms you pick appear on the plot. The DOS
and the band structure follow the picked atoms as projected DOS or fat bands, and clicking a
phonon band plays that mode. Choosing another table, column or histogram in the plot's bar
rewrites the cell, and so does zooming: the wheel, a drag on a DOS or band plot, or a pan
writes `xlim=`/`ylim=`, and a double-click removes them. Run as a script, `show` draws the same plot with matplotlib
(`save="rdf.pdf"` also writes it; it returns a `Plot` whose `.figure` is the Figure). Add one with
**+ Plot** or Insert › Plot, which list the tables and properties of the current frame.
`show(pipe)` with no table or histogram is a picture of the structure instead (a snapshot drawn
with the pipeline's view settings), not a plot.

To compare frames or columns, give `frame` or `y` a list. `layout` puts the curves on one axis
(`"overlay"`, the default), shifted one above the other (`"offset"`, a waterfall), or in panels
that share the x axis (`"stack"`):

```python
show(pipe, table="coordination-rdf", frame=[0, 5, -1])                   # g(r) of three frames
show(pipe, table="coordination-rdf", frame=[0, -1], layout="stack")
show(pipe, histogram="Coordination", frame=[0, -1])                      # same bins for both
show(pipe, table="coordination-rdf", y=["Cu-Cu", "Cu-Zr"], layout="offset")   # partials of one frame
```

Frames take colors along viridis (early dark, late light) and columns the plot style's colors.
A column is named as in the table or by its legend label (`"Cu-Cu"` for `"g(r) Cu-Cu"`). With
several frames, pick one column with `y=` when the table has more. In the GUI a comparison is a
live plot under the cell (or in the Plots panel with `panel=True`): its curves stay those of the
frames it names, the wheel and a drag zoom it, and the range goes into the call (`xlim=`,
`ylim=`). On a comparison of a linked table or histogram (g(r), `Coordination`), a dragged range
selects the atoms of the frame the 3D view shows, as on the plot of one frame.

Numbers a cell computed are drawn with `show` too, in the same plot style, so a notebook needs
no matplotlib code for them. Pass a dict of columns (the first one is x) or a pandas DataFrame;
`title=` puts a title over it:

```python
show({"density": rho, "sp3": f3, "sp3 err": e3}, title="Hybridization")    # markers, error bars
show({"run": ["Cl 0%", "Cl 50%", "Cl 100%"], "D": D, "D sem": sem})       # one bar per named run
show({"phi": phi, "psi": psi, "F (kJ/mol)": F})                          # F[i, j] at (phi[i], psi[j]): contours
show({"Cluster size": sizes}, histogram="Cluster size")                   # histogram of a column
```

A column named `"<name> err"` (or `error`, `std`, `sem`) is drawn as the error bars of `<name>`;
text in the first column names one bar per row; a 2D column over two 1D ones is drawn as filled
contours with a color bar (free energy surfaces, density maps). In the GUI such a plot is a live
plot under the cell: zooming and panning write `xlim=`/`ylim=` into the call. It is not linked to
the 3D view, since its numbers are the cell's own.

`show(pipe, ...)` anywhere else in a code cell (after other code, several in one cell, with
arguments from variables) is a live plot too, under the cell where it was called: it follows
the frame and is linked to the Structure view the same way. Zooming writes the range into that
`show` call when the cell's `show` calls and its plots match one to one (no `show` in a loop). A
`show` of something other than the notebook's pipeline (`show(pipe.compute(5), ...)`, another
pipeline) and figures you draw with matplotlib yourself stay images of the moment the cell ran.
Saved notebooks keep the image as well, so Jupyter and GitHub show the plot; a comparison or a
cell's own numbers opened from a file is that image until the cell runs again.

**Where a plot appears.** By default a plot sits under the cell that made it, as in Jupyter.
Plots that change with the frame or are linked to the Structure view open in the **Plots
panel** instead, each as its own tab next to *Plots*: everything on a trajectory, histograms,
g(r), bond lengths and angles, time series, the NEB energy profile (a click goes to the image),
DOS and bands (they follow the picked atoms) and phonon bands (a click plays the mode). The
cell keeps a thumbnail with *Open in Plots panel*, which brings the tab back after you close
it. A one-frame table that links to nothing, such as the XRD pattern of a single structure,
stays under the cell. `panel=` overrides the rule:

```python
show(pipe, table="diffraction", panel=True)     # always in the Plots panel
show(pipe, table="coordination-rdf", panel=False)   # always under the cell
```

Figures that Python steps draw follow the same idea through the cell's frame tag (see *What runs during playback* below). Right-click the plot or its thumbnail and choose *Show in Plots panel* or *Show under the cell*
to write the same `panel=` into the cell's `show(...)` call. Each notebook tab brings its own plots
into the panel, and running the cell again replaces the plot in the same tab. Outside the GUI,
`panel=` does nothing: Jupyter and scripts draw the image.

**What runs during playback.** Playing a trajectory never runs cells again: code cells run when
you run them. What runs at each frame is the pipeline, the steps the cells added. A built-in
step computes the frame (or, for MSD, VACF and other trajectory analyses, reads the trajectory
once and keeps the result). A code cell can be such a step itself: choose *Runs › Each frame*
or *Runs › All frames* in the cell's menu (or write the tag after `# %%`), and the cell's code
becomes the step's body, with `frame` and `data`, or `frames` and `data`, given:

```python
# %% height [each frame]
data.attributes["Mean z"] = data["Position"][:, 2].mean()

# %% [all frames]
z = [d["Position"][:, 2].mean() for d in frames]
data.tables["height"] = {"Frame": np.arange(len(z)), "Mean z": np.array(z)}
```

The tag shows as a badge in the cell's header (click it to change it back to *Once*, which takes
the step out). Running the cell only adds its step, under the cell's title (`height`) or
`each_frame_cell` / `all_frames_cell`; errors of the step at the current frame appear under the
cell. One cell is one step, so to mix kinds in one cell, or to write the same thing as plain
Python (Jupyter runs a tagged cell once, as ordinary code), use the decorators:

```python
from ewald import all_frames, each_frame   # new notebooks already import them

@each_frame                       # every frame: the function gets that frame
def height(frame, data):
    data.attributes["Mean z"] = data["Position"][:, 2].mean()
pipe.add(height)

@all_frames                       # once: the function gets every frame
def height_series(frames, data):
    z = [d["Position"][:, 2].mean() for d in frames]
    data.tables["height"] = {"Frame": np.arange(len(z)), "Mean z": np.array(z)}
pipe.add(height_series)
```

A table written as a plain dict reads back as a table: `pipe.compute().tables["height"]`
has `.x`, `.columns` and goes into `show(...)`, and a column it does not have names the ones
it has.

`frames` holds the data of every frame as it enters the step (all the steps above applied),
read one at a time: `len(frames)`, `frames[k]`, `frames[::10]`, `for d in frames`. What the
function sets on `data` (tables, attributes, per-particle properties) is kept and given to
every frame, until a step above it, a variable one of them reads or the file changes
([how that is told](scripting.md#function-modifiers)). `@each_frame` is what a plain function
step does anyway; it says so in the notebook. Plots whose data did not change between frames
(an `all_frames` table, MSD) are not redrawn during playback; time series move their frame
marker.

A step can draw its own figure with matplotlib (`plt.hist(...)`, `plt.plot(...)` in an
`@each_frame` / `@all_frames` function or a `[each frame]` / `[all frames]` cell). The step
keeps the figure with the frame as `data.attributes["Figure: <step name>"]` and closes it, so
it never shows up under some other cell. In the GUI an each-frame step's figure is drawn again
at every frame and opens in the Plots panel, with a thumbnail under its cell. An all-frames
step's figure is drawn once and stays under its cell. Right-click either one to move it for
this session (the cell's tag says when the code runs, so nothing is written into the code).

Every plot ewald draws (view cells, `show`, a verb table's picture, the figures saved into an
`.ewd`) uses one publication style from `ewald.plotstyle`: a 3.5 in single-column figure,
8 pt sans-serif text, inward ticks with minor ticks, axis labels with units and a
colorblind-safe color cycle. Use it for your own figures too:

```python
from ewald import plotstyle
from ewald.views import figure

fig = figure(pipe, table="coordination-rdf", size="2-column")   # a Figure, no pyplot
plotstyle.save(fig, "gr.pdf")                # editable text, tight box; PNG at 600 dpi
with plotstyle.context():                    # the style for your own matplotlib code
    plt.plot(r, g); plt.xlabel(plotstyle.axis_label("r"))
```

Plots your cells draw themselves with plain matplotlib (`plt.plot(x, np.sin(x))`, in notebook
cells, in a notebook's kernel and in the Python console) get the same style by default, with no
import. Each notebook keeps its own rcParams: whatever a cell sets (`plt.rcParams[...] = ...`,
`plt.style.use(...)`) stays for the next cells of that notebook and is never overridden, and
ewald's own renderers are not affected. `plotstyle.use("default")` in a cell goes back to
matplotlib's defaults for that notebook, and `plotstyle.use()` to the publication style.
Preferences › Plots › *Style of your own plots* chooses the default: *Publication* (print
colors, so `plt.savefig` writes what you see), *Publication in UI theme colors*, or
*Matplotlib default*. Restarting the notebook resets its rcParams.

Your own changes to the style live in one matplotlib style file, `user.mplstyle` in the
`plots` folder of the settings folder (`%APPDATA%\ewald\plots` on Windows,
`~/Library/Application Support/ewald/plots` on macOS, `~/.config/ewald/plots` on Linux). It
holds plain rcParams (`font.size: 9`, `lines.linewidth: 1.5`, ...) and is drawn over the
publication style everywhere in the GUI: the Plots panel, view cells, notebook cells, a
notebook's kernel and the console. The file is the source. Preferences › Plots › *Style file*
shows a preset and four keys (font, font size, line width, color cycle) as a form, read from
the file when Preferences opens, and Apply writes back only the rows you changed, keeping the
file's other lines and comments. The presets are starting points named after cities; all share a slide scale (14 pt
type, thick lines) and differ in look: *Seoul* (the default for a new file: open axes, ticks
outside, vivid colorblind-safe colors), *London* (serif text and math in a box, deep colors with
a line style per series), *Barcelona* (a warm sand plot area with a white grid and no frame
lines), *Boston* (a box with a dashed grid and a framed legend, crimson first), *Helsinki* (thin
gray axes on the left and bottom, cool blues with an orange accent), *Dongtan* (a dark plot
area with neon lines in saved figures) and *Samlangjin* (a box with ticks inside on four sides and
minor ticks, a dotted row grid, thicker lines, strawberry and leaf colors). *Save as
preset…* keeps the current file as a preset of your own (`plots/<name>.mplstyle`), listed after
the built-in ones; delete the file to remove it; choosing one sets its
keys in the file and names it on the file's `# preset:` line. *Open as text* opens the file in
your text editor. A new file lists the useful keys by topic (fonts, lines, colors, axes, ticks,
legend, figure and files, background colors), commented out with the publication values;
EWALD reads it again as soon as you save. Lines matplotlib does not accept are listed
under the button and left out. On screen the Plots panel keeps the UI theme's background and
text colors and its own font size; plots you save from it use everything in the file.

Scripts and notebooks run outside the GUI never read the file by themselves, so a script draws
the same plots on every computer. Ask for it in a cell or script: `plotstyle.use("user")` for
your file, `plotstyle.use("seoul")` for a preset, `plotstyle.use("thesis")` for any other
`thesis.mplstyle` you put in the same folder, or
`plotstyle.use("path/to/journal.mplstyle")`.

Spectra, diffraction patterns and time series are not separate panels. They are views in the
notebook, next to the steps that compute them.

**Code cells** are any other Python. Printed output appears under them, as does the value of the
last line (as in Jupyter). Matplotlib figures are shown as images, without `plt.show()`
opening a window, and so are a pipeline (`pipe` as the last line draws frame 0) and a verb
table (its curve); a frame (`pipe.compute(0)`) shows its summary.

**Long output scrolls.** Printed text, a value or a traceback longer than 50 lines scrolls in a
box 20 lines tall, as Jupyter's scrolled output (a traceback shows its end, a running cell's log
follows the newest line until you scroll up). The thin rule left of the output is Jupyter's
output prompt: click it (or press Shift+O on the selected cell) to show every line or scroll it
again, also for a shorter output; a click on an output shorter than the box, a double-click, or
O hides the outputs behind an *Output hidden* line, which a click brings back. Both are saved
with the cell in `.ipynb` and `.ewd` as Jupyter's `scrolled` and `collapsed` metadata, so the
notebook opens the same way here and in Jupyter (other cell metadata, such as tags, is kept as
it was). Preferences ›
Notebooks › Outputs sets both numbers (*Scroll outputs longer than* 0 scrolls nothing by itself).

Cells are IPython cells, as in Jupyter: magics (`%time`, `%%timeit`, `%env`, `%who`),
`!commands` (`!pip list`), `display(...)` and `display(..., display_id=True).update(...)`,
`_` and `Out[n]`, and IPython's tracebacks all work, and an object's `_repr_html_`,
`_repr_markdown_`, `_repr_latex_`, `_repr_svg_` or `_repr_png_` decides how it looks (a pandas
DataFrame is a table, a SymPy expression a formula). The app draws HTML with Qt's rich text
(tables, lists, styles; no JavaScript, so ipywidgets and interactive HTML plots show their text
instead), Markdown, LaTeX through matplotlib's mathtext, SVG and pictures. What a cell prints
appears while it runs, and a carriage return redraws the line, so text progress bars (`tqdm`)
work. `ewald.progress.progress` is tqdm drawn as a progress bar under the cell, with the rate
and the time left; downloads of example data use it:

```python
from ewald.progress import progress

for frame in progress(range(pipe.num_frames), desc="frames"):
    ...
```

In a script or a terminal the same bar is printed on stderr, and in a saved `.ipynb` it is an
HTML `<progress>` that Jupyter shows. The Python console under the 3D view runs in the current
notebook's namespace: a cell's variables are there, and what you define in the console the next
cell sees (for a notebook running in another kernel the console gets copies).

**Styling cells** color, resize or hide atoms by any property. A Python step runs on every
frame, so the style follows the trajectory:

```python
@pipe.add
def style(frame, data):
    paint(data, "Coordination < 12", "crimson")   # any color form: "#dc143c", (220, 20, 60), ...
    hide(data, "Position.X > 9")                  # cut the block open
    cn = data["Coordination"]
    resize(data, cn < 9, 1.3)                     # a boolean array or index list works too
```

Write conditions as expression strings where you can: the color legend of the view and of
rendered figures then names each condition (`Coordination < 12`), while for an array it can only
say "a mask in code". `label=` gives the legend row a name of its own:
`paint(data, "Coordination == 6", "red", label="corner")`.

`paint`, `hide`, `isolate` (hide the rest), `fade` and `resize` write new Color, Transparency
and Radius properties, which every renderer draws. A hidden atom takes its bonds with it, both
halves (no stubs on its visible neighbours), and a type whose atoms are all hidden leaves the type
legend; faded atoms keep both. Import them with
`from ewald.paint import paint, hide, isolate, fade, resize` (new notebooks already do).

**The view cell** holds the Structure view's display settings: one `view(pipe, ...)` call.

```python
view(pipe, style="Ball & stick", theme="VESTA", colors={"O": "red"}, radii={"Ti": 0.6},
     bonds=True, cell=False, background="white", direction="z", zoom=1.3)
```

Everything you can change in the viewport is a setting here: the style preset, theme, element
colors and radii, radius preset and oxidation states, bonds on or off and the bond table, the
cell, the background, the VESTA boundary, plugin visual elements and vector arrows, the camera
(direction, zoom, projection or an exact camera) and the frame, and the picture settings
(renderer, quality, size, text, legends, scale bar). See [Rendering › The view of a
pipeline](rendering.md#the-view-of-a-pipeline) for the list. Running the cell redraws the
viewport. Changing the style in the viewport, the View tab or the View menu writes the
change back into this cell (a new one appears at the end when there is none), so the notebook
always says how the picture was made. Insert › Write view settings to notebook also writes the
current camera and frame. `pipe.view` is the same thing one setting at a time
(`pipe.view.bonds = False`, `pipe.view.color("O", "red")`, `pipe.view.look("x").rotate(30, 15)`),
or one visual element at a time (`pipe.view.elements["Bonds"].radius = 0.12`,
`pipe.view.surface("coordination-polyhedra", color="teal")`), and Claude's `set_view` tool changes it too.

A view cell with `tab=` is a *view tab*: another 3D viewport tab of the same pipeline
([GUI › More structure tabs](gui.md#more-structure-tabs)). It takes the main view's settings and
keeps only its own, so `view(pipe, tab="Top", direction="z")` is the main picture seen from the
top; `None` for a setting follows the main view again. Each tab has its own cell, and running
it again updates the same tab. `pipe.views["Top"]` is that tab's view (`pipe.views.names()`,
`pipe.views.remove("Top")`).

**Analysis cells** use a verb: one call adds the analysis step and returns its table.

```python
from ewald import rdf, msd, sq, xrd, vacf, bond_angles, cna, ptm, voronoi, clusters
g = rdf(pipe, cutoff=6)          # CoordinationAnalysis; g.x is r, g["g(r)"] the curve
d = msd(pipe, time_per_frame=2)  # MeanSquaredDisplacement over the trajectory
g                                # shows the g(r) curve; repr(g) is <Table 'coordination-rdf': ...>
cna(pipe).counts                 # {'OTHER': 3, 'FCC': 497, 'HCP': 0, 'BCC': 0, 'ICO': 0}
voronoi(pipe)                    # bars: particles per Voronoi coordination number, per type
clusters(pipe, cutoff=3.2)       # cluster sizes, largest first; .counts is {id: size}
```

Counting tables (`cna`, `ptm`, `voronoi`, `clusters`) show as bar charts and have `.counts`.
Insert › Quick analysis adds any of these as a cell and runs it, with defaults that fit the current
frame (a g(r) cutoff below half a small cell, bonds created before bond angles); MSD and VACF
are greyed out for a single frame.

A table is a dict of numpy columns with `.x`, `.columns` and `.plot()`; `pandas.DataFrame(g)`
turns it into a data frame.
Running the cell (or calling the verb) again replaces the step it added, so changing
`cutoff=` never stacks duplicates. A verb's step never changes what your own steps before it
wrote: after `pipe.add(CoordinationAnalysis(cutoff=3.0))`, `rdf(pipe, cutoff=6)` keeps your
"Coordination" values and your `coordination-rdf` table, and its own table is
`coordination-rdf (rdf)`. `show(pipe, table="coordination-rdf")` puts the same table
in a live view cell.

`sensitivity` shows how much a result moves with an analysis choice: it tries each value of one
parameter of a step, puts the step back as it was, and returns a table of the step's results
per value, drawn as bars, with the relative spread of each result in its `attributes`:

```python
from ewald import sensitivity
s = sensitivity(pipe, "MeanSquaredDisplacement", "fit_time", [(1, 5), (2, 8), (4, 12)],
                "MeanSquaredDisplacement.diffusion_coefficient.Li")
s.attributes["sensitivity.spread.MeanSquaredDisplacement.diffusion_coefficient.Li"]   # 0.12: 12 %
```

**Text cells** are Markdown. Double-click one (or select it and press Enter) to edit it; Esc
shows it rendered again. Under the cells, **+ Code**, **+ Text**, **+ Step** and **+ Plot** add a
cell after the current one, in Jupyter's order.

**Cell type.** A cell turns between code and text like in Jupyter, keeping its text: the ⋯ menu's
*Cell type*, Notebook › Change cell to code / Change cell to text (Ctrl+M Y / Ctrl+M M), or the
command keys. Press Esc to leave the editor (the cell stays selected), then **Y** for code, **M**
for text, **A** / **B** to insert a cell above / below, Enter to edit again. A step or view cell
turned into text takes its steps out of the pipeline; turned back into code, it runs again when
you run it.

**Command keys.** With a cell selected (Esc), the rest of Jupyter's keys work too:

| Key | Does |
|---|---|
| Up / Down, K / J | select the cell above / below |
| Shift+Up / Shift+Down (Shift+K / J), Shift+click | select several cells |
| D, D | delete the selected cells |
| Z | bring back the cells deleted last |
| X / C | cut / copy the selected cells |
| V / Shift+V | paste them below / above (also into another notebook tab) |
| Shift+M | merge the selected cells (one cell: with the cell below) |
| O / Shift+O | hide or show the outputs / scroll them or show them whole |
| Ctrl+Enter / Shift+Enter | run the selected cells (Shift+Enter then moves on) |

The cell's ⋯ menu and the Notebook menu have the same commands; *Move up* / *Move down* move the
whole selection. Copied cells also go to the clipboard as Python. Pasted, merged or restored step
and view cells run at once, as Undo does; other code cells wait until you run them.

**Snapshot cells** keep a picture of the Structure view. Insert › 3D snapshot of the view adds one for
the viewport as it is (frame, camera, display style) and runs it:

```python
from ewald.views import snapshot
snapshot(pipe, frame=3, camera={...}, radius_scale=0.5)   # shows the picture; .save("fig.png") writes it
```

The ⋯ menu of a cell has Run and Run this and below (Edit for text), Cell type, Show as code cell (steps and
views), Runs, Clear output, *Ask AI about this cell* (opens the AI chat with the cell quoted), then Insert cell
above/below, Move up/down and Delete. Notebook › Clear cell output (Ctrl+Shift+Backspace) and Clear all outputs
(Ctrl+Alt+Shift+Backspace) remove printed text, values, figures and run counts, as Jupyter's Clear outputs; the
pipeline and its results stay, and the next save leaves the outputs out of the `.ipynb` or `.ewd`. Drag a cell by any spot that is not code, a button or an output (its left column with the run button and count, its margins or a step's title) to move it;
a line shows where it lands, and holding the drag near the top or bottom edge scrolls the notebook. When the
cell is part of a selection (Shift+click or Shift+Up/Down) the whole selection moves as one block, and one Undo
puts it back. Steps move with their cells in the pipeline. Held over another notebook's tab, the
drag opens that tab, so the cells can be dropped among its cells (dropped on the tab itself they
go to the end); they leave the first notebook (Z there brings them back) and land as pasted cells
do, one Undo in each notebook. Code cells keep their outputs, marked stale since they ran in the
other notebook; step and view cells run again there. Edit › **Find in notebook** (Ctrl+F) lists
the lines of every cell to search; picking one shows its cell with the line selected. The AI moves cells the same way, through its
`move_cell` tool (`count` moves a block). The `.py` button at the top shows the whole file.

A notebook that loads several runs (`runs = load_runs("T*/XDATCAR")`) shows a run picker above its cells;
picking a run binds `pipe` to it, so the 3D view follows ([Runs](runs.md)). Opening an MD run or a relaxation
whose input files say so adds a `check_run(pipe)` cell, run at once.

### Units of results

ewald never converts numbers: a table, an attribute or a property holds what the file and the
step give. What it adds is the unit, as a label. A verb's result and the table a view cell draws
carry `units`, a dict from column (and attribute) to unit, and the axes are labeled with it:

```python
d = msd(pipe)
d.units["Time"]                                           # 'ps', or 'frames' without a time step
d.units["MeanSquaredDisplacement.diffusion_coefficient"]  # 'Å$^2$/ps' or 'Å$^2$/frame'
plotstyle.axis_label("Time", d.units["Time"])             # 'Time (ps)'
```

Lengths and energies follow the frame's unit system, its `Units` attribute: a LAMMPS style from
the dump (`ITEM: UNITS`), from the `units` command a `log.lammps` next to it echoes, or from
`load(path, units="real")`. Without one they are Angstrom and eV. The per-step table
(`tables["Steps"]`: `PotEng`, `TotEng`, `Free Energy`, ...) is labeled the same way. The time
axes of the trajectory analyses (MSD, VACF, Fs, NGP, site hopping, conductivity) are in ps when
`time_per_frame` is known, in τ for a LAMMPS run in `lj` units and in frames when it is not;
a step records that in `data.units` (`data.units[("msd", "Time")]`,
`data.units["MeanSquaredDisplacement.diffusion_coefficient"]`). `run_info` takes the time
between frames from a dump's own `ITEM: TIME` when it has one.

A VACF from a `Velocity` property uses the velocities as read and labels the diffusion
coefficient in their units: Å$^2$/fs for `vaspout.h5` and ASE files (Å/fs), Å$^2$/ps for a
`metal` dump or MDAnalysis. Readers record a property's unit as
`data.units[(ewald.units.PROPERTY, "Velocity")]`; `ewald.units.property_unit(data, "Velocity")`
reads it, or the unit style's, or None when neither says.

## Notebook tabs

Each open notebook has a tab at the top of the notebook panel. **+** or
File › New notebook (Ctrl+T), or a double-click on the empty part of the tab row, opens an empty one.
Right-click a tab to rename or close it, or double-click it to rename. Drag a tab along the row to reorder
the notebooks (the tab stays inside the row and stops at its ends); drag the empty part of the row to move the whole Notebook panel to another side of the window,
as with any panel's title bar.
A dot marks unsaved changes. Closing such a tab, or the window, asks first: **Save** saves and
then closes (a notebook never saved asks for a file name), **Don't Save** closes without saving and
**Cancel** keeps everything open. With several unsaved notebooks the question lists them and offers
**Save All**; if a save fails or its file dialog is cancelled, nothing closes. Qt places the buttons
in the order each platform uses. Each notebook has its own namespace and pipeline, and switching to
a notebook that has a pipeline shows it in the viewport.

Opening a data file (File › Open, or `ewald gui file`) makes a notebook for it: the imports, a
`load` cell and one step per modifier the file needs (an untouched empty notebook makes way
for it). With no notebook open, at start or after closing the last tab, the notebook area shows
a welcome page: *New notebook* (Ctrl+T), *Open…*, *Open example*, the files opened lately and a short list of example files to open at once;
Notebook › ... is greyed out then, and Insert › ... starts a notebook. The 3D view says how to
open something and greys out its view controls and tools until there is a structure. File › Open on an `.ewd`, `.ipynb` or `.py` file opens it as a notebook. Opening
runs nothing: you see the cells and the results saved in the file, and a bar over the cells says
*Not run yet* with a *Run all* button (or Notebook › Run all). Preferences › Notebooks › *Run
notebooks when opened* changes that: *never* (the default), *ask* (asks every time) or *always*
(a notebook you saved or trusted before runs at once, as in Jupyter).

File › Save notebook (Ctrl+S) writes the notebook file; the first time it asks for a name and a
format, `.ewd` unless you pick another. Sessions (`.ewald`) still load and save from the File
menu.

## Notebook files

| Format | Keeps | Opens in |
|---|---|---|
| `.ewd` | code, outputs, figures, small data files, plugins, view state | ewald (unzipped: Jupyter, any CSV/SVG tool) |
| `.ipynb` | code, outputs, view state | ewald, Jupyter, VS Code, GitHub |
| `.py` | code, view state, kernel, data links | ewald, `python`, VS Code, jupytext; the one to keep in git |

A `.py` notebook keeps what ewald needs besides the code in a jupytext-style comment header,
which Python, VS Code and jupytext ignore or keep:

```python
# ---
# jupyter:
#   ewald:
#     version: "0.2.0"
#     kernel: {"python": "/opt/conda/envs/ml/bin/python", "display_name": "Python (ml)"}
#     state: {"frame": 3, "camera": {...}, "style": {...}, "render": {...}}
#     data: [{"path": "traj.dump", "size": 81234567, "fingerprint": "sha256-ends:..."}]
# ---
```

`version` is the ewald that saved the file (every format records it); a notebook saved by a
newer ewald than the one you run says so when it opens, because its cells may use names your
version does not have. Opening it restores the viewer and says when a linked data file changed or is missing, as for
an `.ewd`. Each notebook tab also keeps its own Render page settings (renderer, quality, size,
overlays): switching tabs switches them, and saving the notebook saves them.

An `.ewd` file is a zip archive:

```
analysis.ewd
├── notebook.ipynb   code and outputs (a standard Jupyter notebook)
├── manifest.json    ewald version, data files, plugins, style, camera and frame
├── chat.json        the notebook's AI chat (when it has one)
├── figures/         each view cell as SVG and PNG, and the plotted data as CSV
├── data/            data files up to 50 MB
└── plugins/         plugin files from your plugin folder that the steps use
```

Larger trajectories stay links: the manifest keeps their path (relative to the `.ewd` file),
size and a fingerprint of their first and last MiB. When you open the notebook, ewald finds
each file next to the notebook or in the copy the `.ewd` carries, and says when a file moved,
changed or is missing. `load("traj.dump")` in a cell looks in the same places, so a notebook
you send with its data, or one that carries it, runs on another computer. Preferences › Notebooks
sets the size limit (*Copy data files up to*, 0 for links only) and whether figures are saved.
The AI chat beside the notebook goes into the `.ewd` too (as text: messages and the names of the
tools used) and is back in the chat side bar when you open the file; `.py` and `.ipynb` files do
not keep it.

Trust works as in Jupyter. A notebook you saved yourself, or trusted before, opens trusted (it
runs when opened only if *Run notebooks when opened* is *always*, or you answer *Yes* with *ask*). Any other notebook file
(`.py`, `.ipynb` or `.ewd` someone sent, or one of yours edited elsewhere) opens **restricted**.
You see its code, outputs and figures, but no cell runs and an `.ewd`'s plugins are not imported
until you agree: opening asks when the setting is *ask* or *always*, and so do Run all and running a
single cell. A bar over the cells says the notebook is restricted, with *Trust* and *Trust and
run all*; Notebook › *Trust notebook…* does the same. Answering *Yes* when the file opens trusts
it too and hides the bar. ewald remembers each file you save or trust by the SHA-256 of its
bytes (in `trusted_notebooks.json` in the config folder), so it opens trusted next time wherever
it is, and asks again once its content changes; saving a restricted notebook does not trust it.
A plugin you already have installed under the
same id is used instead of the copy in the file. Plugins that came from a pip package are not
in the file, only their package and version: when you don't have one, a second bar names it with
the steps that need it, and *Install…* runs pip for them in the Plugins side bar after you
confirm the command (`Notebook.load(...).warnings` lists them in a script). A `.ipynb` written by Jupyter opens the same
way as a `.py`; `pipe.add(...)` cells become steps and its outputs are kept.

## Kernels

A notebook's cells run in the app's own Python unless you pick another one. There they run on a
worker thread and the window stays usable. The cell that runs now is tinted in the accent color
with a thicker accent border, its run button turns into a stop button with a turning ring and its counter counts the
seconds; cells still waiting their turn (Run all, Run below, a selection) get a dashed border
and `*`, like Jupyter's queue. A chip beside Interrupt names the running cell, how long it has run
and how many wait ("Cell 3 · 2.8 s · 2 waiting"); click it to go there (it shows an arrow when
the cell is off screen), and the notebook's tab shows a play icon while its cells run, so a run
in another tab is easy to spot. Preferences › Notebooks › **Follow the running cell**
(`python.follow_running`) scrolls to a cell that starts off screen until you scroll yourself
(`follow`, the default) or leaves the scroll alone (`never`); while the AI chat answers,
Preferences › AI › Follow the AI's cells decides instead. Cells the AI runs are marked the same
way. The stop button or
**Interrupt** in the notebook's bar stops the cell at its next Python line (a long numba or C call
finishes first) with a `CellInterrupted` error under the cell; Run all stops there. `plt.show()`
in a cell puts the figure under the cell. From a script, `nb.interrupt()` stops a cell running
on another thread. The kernel button (gear icon) in the
notebook's bar (or Notebook › Kernel) lists *This app's Python*, the Jupyter kernels installed
on the computer and *Other Python…*, which takes any interpreter, for example a conda
environment's `envs/ml/bin/python`. The cells then run in a kernel started from that Python, so
a notebook can use packages ewald's GUI cannot import there. That Python needs ewald and
ipykernel (`pip install ewald ipykernel`), not the GUI extras. The choice is saved with the
notebook (`.ipynb` and `.ewd`), and the kernel starts when a cell first runs; Restart and Run all
restart it, and closing the tab or the window stops it.

The rules are the same as in the app: re-running a cell replaces the steps it added, and a new
`pipe` re-runs the cells below (the kernel says as each of them starts, so the running mark
moves down the cells as it does in the app). `pipe` in the app is a pipeline over the kernel's one: the
kernel computes each frame and sends back its particles, cell, bonds, tables, attributes,
surfaces (polyhedra, isosurfaces), voxel grids, vector styles and the electronic structure
(and phonon modes) behind DOS and band plots, so the viewport, view cells, plots and Display
settings look and work as in the app. Plots the cells draw themselves get the notebook's plot
style there too. Step cells keep their header and on/off checkbox: the
app builds a local copy of each step from its cell, an edit runs the cell again in the kernel,
and the status, time and results of the kernel's steps come back with every frame (a failing
step is skipped and reports its error on its cell, as in the app). The window stays usable
while a cell runs; **Interrupt** in the notebook's bar stops it with a `KeyboardInterrupt`
shown under the cell. From Python:

```python
from ewald.kernel import Kernel, available
nb.set_kernel(Kernel(python="/opt/conda/envs/ml/bin/python"))   # or Kernel(name="ml") from available()
nb.run_all()
nb.pipeline.compute(0)                                           # computed in the kernel
nb.set_kernel(None)                                              # back to this Python
```

## Undo and redo

Edit › Undo (Ctrl+Z) and Redo (Ctrl+Shift+Z) step through the notebook's edits, one entry per
action: inserting, deleting or moving a cell, running cells (with what you typed into them), a
step switched on or off and pipeline changes made from elsewhere (console,
Ask AI, viewport tools). The menu names the entry it would undo. While the cursor is in a
cell, Ctrl+Z undoes typing in that cell instead.

Undo restores the cells' text. Step and view cells that come back or change run again, so the
pipeline and the viewport follow; other code cells are marked stale and run only when you run
them, since they may do anything (write files, read data). Each notebook tab has its own
history, which starts empty when the notebook is opened.

## Plugins and changes from elsewhere

![The Plugins side bar next to the notebook](../images/plugins.png)

The puzzle icon on the far left opens the **Plugins** side bar, next to the notebook (Window ›
Plugins, Ctrl+Shift+X). It lists the installed plugins, with where each comes from (plugin
folder, pip package or this session) and any error it raised, and the plugins you can install:
ewald's example plugins, the default plugin index and every catalog in Preferences › Plugins ›
*Plugin catalogs* (see
[Packaging and sharing](../plugins/packaging.md#plugin-catalogs)). Type to search, or filter with
`@installed`, `@updates`, `@available` or a kind such as `@modifier`. *Install* copies a plugin file into the
plugin folder and loads it at once; a `pip:` entry runs pip in the Python ewald runs in, after
you confirm the command (in the standalone Windows or macOS app, its own bundled pip, which installs into
the app's data folder; without git, GitHub plugins come as zip archives). *Update to …* appears on an installed plugin when a catalog has a
newer version (a plugin file without a version of its own counts as the catalog version it was
installed as, or as the entry whose `sha256` it matches; the Plugins icon on the activity bar then carries the number of updates, and
`@updates` lists them), and entries that need a newer ewald are greyed out. *Disable* switches a plugin off without removing it
([Switching a plugin off](../plugins/packaging.md#switching-a-plugin-off)); disabled,
incompatible and failed plugins say so in their row. *Remove* moves a file to the plugin
folder's `.removed` folder (its steps stay available until ewald restarts). Selecting a modifier plugin shows its documentation
and *Add as a step in the notebook*. *Create…* asks the AI to write a new plugin.

Plugin modifiers ([Writing plugins](../plugins/index.md)) are steps like the built-in ones.
Insert › Step › Plugins (or **+ Step** › Plugins) lists the installed ones and writes the import line for
you, for example `from ewald.modifiers import ShiftZ`. *Load plugin file…* adds a cell that
registers the modifiers of a `.py` file:

```python
from ewald.plugins import load_plugin_file
load_plugin_file("~/plugins/local_strain.py")
```

Modifiers added outside the cells become step cells in the right place. That covers the Python
console, Ask AI, a plot's *Keep as selection*, the bond tool and the phonon band plot. Steps
whose modifier was removed disappear. A setting changed there is written into its step cell in
place: only that argument changes, as a value, and the rest of the cell (variables, expressions,
comments) stays as you wrote it. The console sees the notebook's variables, and `notebook`
is the notebook object itself.

## From Python

```python
from ewald.notebook import Notebook

nb = Notebook.load("analysis.py")
nb.run_all()                      # False if a cell failed; errors are in cell.outputs
data = nb.pipeline.compute(0)
nb.add_view(histogram="Coordination")
nb.save()
nb.save("analysis.ewd")           # or .ipynb; save_ewd options: figures=, data_limit_mb=, plugins=

sent = Notebook.load("from_a_colleague.ewd")   # restricted unless you saved or trusted this file
print(sent.warnings)              # data files that moved or changed
sent.trust()                      # load its plugins, allow it to run, remember the file
sent.run_all()
```

A `.py` or `.ipynb` loaded from a script runs, since the script chose it (as `exec` would);
`Notebook.load(path, trusted=is_trusted_file(path))` (from `ewald.trust`) applies the app's rule,
and `trusted=False` opens any file restricted.

`Notebook.from_pipeline(pipe)` makes a notebook from a pipeline built in a script.

## Layout

The notebook layout is the only one (the OVITO-style "classic" layout was removed). Display
settings (particle radii and colors, bonds, cell and visual plugins) are in the **Display** panel
on the right; the AI chat opens left of the notebook from the activity bar, and code from its
answers can be inserted as cells. View › Focus on the structure view (Ctrl+\\)
hides the panels, and pressing it again brings them back. The chevron at the right of a panel's title bar (for the
Notebook panel, at the right of its tab row; or a double-click on the title) folds that panel: the Notebook, Plugins, Display and AI chat
panels fold to a thin strip with their name written down it, and the Data panel to its title
bar. Panels shown as tabs fold together, and their tabs turn sideways; click the strip, its chevron or a
tab to unfold. The button next to the chevron floats a panel in its own window. Every panel
header (Notebook, Structure, Display, the side bars) has the same height and buttons, so their
titles line up. View › *Minimal mode* (Ctrl+Shift+M) hides the menu bar, toolbars and status
bar, leaving the notebook and the viewport. Every command stays one search away in the command
palette (Ctrl+K) and menu shortcuts keep working. To get the menus back, press Ctrl+Shift+M
again or click **Menus** in the bottom left corner; a tap on Alt shows the menu bar for one
pick without leaving minimal mode. *UI theme* picks Paper (light, the
default), Graphite (dark) or a theme from a plugin ([UI themes](../plugins/styles.md#ui-themes)).

![Minimal mode: only the notebook, the viewport and the panel below it](../images/minimal-mode.png)
