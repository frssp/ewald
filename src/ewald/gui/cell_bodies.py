"""What a notebook cell of each kind shows right of its gutter: :class:`CodeBody`,
:class:`MarkdownBody`, :class:`StepBody` and :class:`ViewBody`, built into a
:class:`~ewald.gui.cell_widget.CellWidget` (which keeps what every cell has: the gutter, the
actions menu, folding, the run and selection marks, command-mode keys and dragging). A body
changes its cell only through the widget's ``edit_cell``, which the notebook view runs inside
``session.edit()``, so a step's checkbox or a plot setting is one undo step like any other edit.
"""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets

from ..notebook import step_call
from .cell_outputs import (
    FigureView,
    MiniPlot,
    OutputArea,
    PlotSlot,
    apply_view_args,
    step_figures,
)
from .code_editor import CodeEditor, OutputText, mono_font
from .palette import native_text


def _fmt(v) -> str:
    if isinstance(v, (float, np.floating)):
        return f"{v:.4g}"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    s = repr(v)
    return s if len(s) <= 24 else s[:22] + "…"


def written_params(mod) -> tuple[dict, int]:
    """The arguments of a step that differ from its constructor's defaults (what its code has to
    say), and how many are left at their default (D118: the cell shows only the first)."""
    import inspect

    sig = inspect.signature(type(mod).__init__).parameters
    written, defaults = {}, 0
    for k, v in mod.parameters().items():
        if k in ("source", "params"):
            continue
        default = sig[k].default if k in sig else None   # ``output`` is every step's keyword
        try:
            same = default is not inspect.Parameter.empty and bool(np.all(v == default)) and type(v) is type(default)
        except Exception:   # values that do not compare (arrays of other shapes, objects)
            same = False
        if same:
            defaults += 1
        else:
            written[k] = v
    return written, defaults


def result_chips(out: dict | None, data, name: str = "") -> list[str]:
    """Short texts for what a modifier did (from ``Modifier.last_output``); ``name``: the
    modifier's, left out of its own attributes ("MeanSquaredDisplacement.fit_start" reads
    "fit_start" on that step's cell)."""
    if not out:
        return []
    chips = []
    if out["count"] != out["count_before"]:
        d = out["count"] - out["count_before"]
        chips.append(f"{'+' if d > 0 else '−'}{abs(d):,} particles → {out['count']:,}")
    if out.get("selected") is not None:
        chips.append(f"{out['selected']:,} selected")
    chips += [f"+ {k}" for k in out["properties"] if k != "Selection"]
    # the choices a step made are a sentence, not a result: they stay in the attributes (ewald.choices)
    for k in [a for a in out["attributes"] if not a.endswith(".choices")][:3]:
        v = None if data is None else data.attributes.get(k)
        short = k[len(name) + 1:] if name and k.startswith(name + ".") else k
        chips.append(f"{short} = {_fmt(v)}" if np.isscalar(v) else short)
    chips += [f"table {k}" for k in out["tables"]]
    return chips


def result_plot(out: dict | None, data):
    """('bars', counts, label) for a new numeric property, ('line', x, y, label) for a new table, or None."""
    if not out or data is None:
        return None
    for k in out["properties"]:
        a = data.particles.get(k)
        if a is not None and a.ndim == 1 and a.dtype.kind in "iuf" and k != "Selection" and len(a):
            a = a[np.isfinite(a)] if a.dtype.kind == "f" else a
            if not len(a):
                continue
            if a.dtype.kind in "iu" and a.max() - min(a.min(), 0) <= 40:
                lo = min(int(a.min()), 0)  # counts from 0, so a single value is one bar among its peers
                counts = np.bincount((a - lo).astype(int))
                label = f"{k}: {a.min()} … {a.max()}"
            else:
                counts, edges = np.histogram(a, bins=24)
                label = f"{k}: {edges[0]:.3g} … {edges[-1]:.3g}"
            return ("bars", counts, label)
    for k in out["tables"]:
        t = data.tables.get(k)
        cols = [v for v in (t or {}).values() if isinstance(v, np.ndarray) and v.ndim == 1 and v.dtype.kind in "iuf"]
        if len(cols) >= 2:
            names = [n for n, v in t.items() if v is cols[0] or v is cols[1]]
            return ("line", cols[0], cols[1], f"{k}: {' vs '.join(names[::-1])}")
    return None


def _show_calls(source: str) -> int:
    """How many ``show(<name>, ...)`` calls ``source`` has (0 when it does not parse)."""
    import ast

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return 0
    return sum(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "show"
               and bool(n.args) for n in ast.walk(tree))


def _badge(mod) -> str:
    if mod is None:
        return ""
    from .. import modifiers as mods
    from ..pipeline import PythonModifier

    if isinstance(mod, (PythonModifier, mods.PythonScript)):
        return "Python"
    if type(mod).__name__ not in mods.__all__:
        return "plugin"
    return ""


def _call_name(source: str) -> str:
    arg = step_call(source)
    if arg is not None:
        import ast

        return ast.unparse(arg).split("(")[0]
    return "Step"


# ---------------------------------------------------------------- bodies
class CellBody:
    """What a cell of one kind shows right of the gutter, built into ``w.body`` (the cell's
    :class:`~ewald.gui.cell_widget.CellWidget`). A body never changes its cell by itself: a
    change goes through ``w.edit_cell(fn)``, which the notebook view runs as one undo step; ``fn``
    returns False when it changed nothing (typing in the editor is the exception: the view
    records it when you leave the cell)."""

    counter = True       # the gutter shows the run button and the counter
    plot_panel = None    # a view cell's live plot

    def __init__(self, w):
        self.w = w
        self.cell = w.cell

    def build(self):
        raise NotImplementedError

    def editor(self, *, run: bool = True, visible: bool = True) -> CodeEditor:
        """The cell's code editor, connected to the cell widget."""
        w = self.w
        e = CodeEditor(self.cell.source)
        e.escaped.connect(w.leave_editor)
        if not visible:
            e.setVisible(False)
        e.textChanged.connect(w.source_edited)
        if run:
            e.runRequested.connect(lambda adv: w.runRequested.emit(self.cell, adv))
            e.focused.connect(lambda: w.selected.emit(self.cell))
        w.editor = e
        return e

    def update_state(self, data):
        """Show the cell's results (``data``: the current frame); the counter is done."""

    def live_outputs(self) -> list:
        """The outputs to show while the cell runs."""
        return list(self.cell.outputs)

    def set_live_data(self, data, pipeline=None, force: bool = False):
        """The current frame for the live plots of ``show(pipe, ...)`` outputs (``force``: a new
        frame; else only plots that have none yet)."""
        outputs = self.w.outputs
        if not isinstance(outputs, OutputArea):
            return
        for slot in outputs.slots:
            slot.decide(data, pipeline)
        for p, args in outputs.panels:
            if getattr(p, "drawing", None) is not None and p.drawing.kind == "plot":
                continue   # a cell's own numbers: nothing of the frame in them
            if force or p.data is None:
                p._applied = apply_view_args(p, args, data, pipeline, getattr(p, "_applied", None))

    def enter(self):
        """Enter in command mode: into the editor."""
        e = self.w.editor
        if e is not None and e.isVisible():
            e.setFocus()

    def double_clicked(self):
        pass

    def left_editor(self):
        pass

    def rewritten(self):
        """The cell's source was rewritten for you (a plot setting): the editor follows, before
        the edit ends, so the widget still fits its cell when the notebook redraws."""
        e = self.w.editor
        if e is not None and e.toPlainText() != self.cell.source:
            e.blockSignals(True)
            e.setPlainText(self.cell.source)
            e.blockSignals(False)


class CodeBody(CellBody):
    """A code cell: title and ``[each frame]`` tag, the editor and the outputs, with the figures
    its Python steps draw at the current frame (``frames_badge`` only on a tagged cell)."""

    def build(self):
        w, cell = self.w, self.cell
        tagged = cell.frames in ("each", "all")
        if cell.title or tagged:
            row = QtWidgets.QHBoxLayout()
            if cell.title:
                row.addWidget(QtWidgets.QLabel(cell.title, objectName="cellTitle"))
            if tagged:
                self.frames_badge = w.frames_badge_button()
                row.addWidget(self.frames_badge)
            row.addStretch()
            w.body.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.editor(), 1)
        w.body.addLayout(row)
        w.outputs = OutputArea()
        w.outputs.source = lambda: w.cell.source
        w.outputs.bind(cell)
        w.outputs.fixRequested.connect(lambda _text: w.actionRequested.emit(w.cell, "askfix"))
        w.outputs.key = cell.id
        w.outputs.plotCreated.connect(w.plotCreated.emit)
        w.outputs.placeRequested.connect(self.place_output)
        w.outputs.viewChanged.connect(self.zoom_output)
        w.body.addWidget(w.outputs)
        w.outputs.set_outputs(cell.outputs)
        self._figure_slots = {}
        self._status_output = None

    def update_state(self, data):
        self.w.outputs.set_outputs(self.cell.outputs + self.step_errors())

    def step_errors(self) -> list:
        """The error of the step an ``[each frame]`` / ``[all frames]`` cell added, at this frame
        (the same Output object while the message stays, so the output is not rebuilt per frame)."""
        c = self.cell
        if not c.frames:
            return []
        status = next((m.status for m in c.added if getattr(m, "status", None)), None) or \
            next((s.get("status") for s in c.steps if s.get("status")), None)
        if not status:
            return []
        if self._status_output is None or self._status_output.data != status:
            from ..notebook import Output

            self._status_output = Output("error", status)
        return [self._status_output]

    def set_live_data(self, data, pipeline=None, force: bool = False):
        self.update_figures(data)
        super().set_live_data(data, pipeline, force)

    def update_figures(self, data):
        """The figures this cell's Python steps drew at this frame: an each-frame step's in the
        Plots panel (a thumbnail here), following the frame; an all-frames step's under the cell."""
        found = step_figures(self.cell, data)
        slots = self._figure_slots
        if not found and not slots:
            return
        for key in [k for k in slots if k not in found]:
            slot = slots.pop(key)
            slot.release()
            slot.deleteLater()
        for key, (fig, each) in found.items():
            slot = slots.get(key)
            if slot is None:
                view_id = f"{self.cell.id}-" + "".join(c if c.isalnum() else "-" for c in key)
                slot = PlotSlot({}, fig.png, view_id, panel=FigureView(), title=key[len("Figure: "):])
                slot.placeRequested.connect(slot.place)   # the code says when it runs, not where: kept here
                self.w.body.addWidget(slot)
                slots[key] = slot
                slot.place(each)
            elif slot._pending:
                slot.place(each)
            slot.panel.set_png(fig.png)
            if slot.docked:
                slot.card.set_png(fig.png)

    def zoom_output(self, k: int, xlim, ylim):
        """The k-th ``show()`` plot under the cell was zoomed or panned (None: back to the full
        range): ``xlim=``/``ylim=`` go into that call, as in a view cell, when the cell's calls and
        plots match one to one."""
        from ..views import set_keyword

        cell = self.cell
        live = [o for o in cell.outputs if o.kind == "image" and o.view is not None]
        if _show_calls(cell.source) != len(live) or k >= len(live):
            return
        new = cell.source
        for key, lim in (("xlim", xlim), ("ylim", ylim)):
            value = None if lim is None else tuple(float(f"{v:.4g}") for v in lim)
            if value is None:
                live[k].view.pop(key, None)
            else:
                live[k].view[key] = list(value)     # kept with the outputs (.ipynb, .ewd)
            new = set_keyword(new, key, value, index=k) or new
        if new != cell.source:
            def write():
                cell.source = new
                self.rewritten()
            self.w.edit_cell(write)

    def place_output(self, k: int, docked: bool):
        """The k-th live plot under the cell moves: ``panel=`` goes into the k-th ``show(...)``
        call when the cell's calls and plots match one to one (else only this run's plot moves)."""
        from ..views import set_keyword

        cell = self.cell
        slot = next(s for s in self.w.outputs.slots if s.index == k)
        slot.args["panel"] = docked
        live = [o for o in cell.outputs if o.kind == "image" and o.view is not None]
        if k < len(live):
            live[k].view["panel"] = docked     # kept with the outputs (.ipynb, .ewd)
        calls = _show_calls(cell.source)
        new = set_keyword(cell.source, "panel", docked, index=k) if calls == len(live) else None
        if new is not None and new != cell.source:
            def write():
                cell.source = new
                self.rewritten()
            self.w.edit_cell(write)
        slot.place(docked)


class MarkdownBody(CellBody):
    """A text cell: the rendered Markdown, or its editor while you edit it."""

    counter = False

    def build(self):
        w = self.w
        self.view = QtWidgets.QLabel(objectName="cellMarkdown")
        self.view.setTextFormat(QtCore.Qt.MarkdownText)
        self.view.setWordWrap(True)
        self.view.setText(self.cell.source or "*Empty text cell; double-click to edit*")
        self.view.setToolTip(native_text("Double-click to edit; Ctrl+Enter shows the text"))
        e = self.editor(run=False, visible=False)
        e.highlighter.setDocument(None)
        e.runRequested.connect(lambda adv: self.render())
        row = QtWidgets.QHBoxLayout()
        col = QtWidgets.QVBoxLayout()
        col.addWidget(self.view)
        col.addWidget(e)
        row.addLayout(col, 1)
        w.body.addLayout(row)
        w.outputs = None

    def live_outputs(self) -> list:
        return []

    def edit(self):
        self.view.setVisible(False)
        self.w.editor.setVisible(True)
        self.w.editor.setFocus()

    def render(self):
        self.view.setText(self.cell.source or "*Empty text cell; double-click to edit*")
        self.w.editor.setVisible(False)
        self.view.setVisible(True)

    enter = double_clicked = edit
    left_editor = render


class StepBody(CellBody):
    """A step cell (one ``pipe.add(...)``): enabled box, name, timing, its parameters in one line,
    what it did (result chips and a small plot) and its Python on request."""

    def build(self):
        w, cell = self.w, self.cell
        mod = cell.modifier
        head = QtWidgets.QHBoxLayout()
        head.setSpacing(6)
        self.enabled_box = QtWidgets.QCheckBox(toolTip="Enabled")
        self.enabled_box.setChecked(mod is None or mod.enabled)
        self.enabled_box.toggled.connect(self.toggle_enabled)
        self.enabled_box.setEnabled(mod is not None)
        head.addWidget(self.enabled_box)
        name = mod.name if mod is not None else _call_name(cell.source)
        self.title = QtWidgets.QLabel(name, objectName="stepTitle")
        head.addWidget(self.title)
        badge = _badge(mod)
        if badge:
            head.addWidget(QtWidgets.QLabel(badge, objectName="stepBadge"))
        head.addStretch()
        self.timing = QtWidgets.QLabel(objectName="muted")
        head.addWidget(self.timing)
        self.code_button = QtWidgets.QToolButton(text="Python", checkable=True, objectName="segment")
        self.code_button.toggled.connect(self.show_code)
        head.addWidget(self.code_button)
        w.body.addLayout(head)
        # fitted text and a row of chips, not wrapping labels: a wrapping label made the card's
        # height follow a stale width, which cut the result text off (D118)
        self.summary = OutputText("", "text")
        self.summary.setObjectName("stepSummary")
        self.summary.scroll_after = 0
        w.body.addWidget(self.summary)
        w.body.addWidget(self.editor(visible=False))
        self.chips = ChipRow()
        w.body.addWidget(self.chips)
        self.step_error = OutputText("", "error")
        self.step_error.setObjectName("stepError")
        self.step_error.scroll_after = 0
        self.step_error.hide()
        w.body.addWidget(self.step_error)
        res = QtWidgets.QHBoxLayout()
        res.setSpacing(8)
        self.plot = MiniPlot()
        self.plot_label = QtWidgets.QLabel(objectName="muted")
        self.plot_label.setMinimumWidth(0)
        self.plot_label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        res.addWidget(self.plot)
        res.addWidget(self.plot_label, 1)
        w.body.addLayout(res)
        w.outputs = OutputArea()  # errors of the step's own code
        w.outputs.source = lambda: w.cell.source
        w.outputs.bind(cell)
        w.outputs.fixRequested.connect(lambda _text: w.actionRequested.emit(w.cell, "askfix"))
        w.body.addWidget(w.outputs)
        w.outputs.set_outputs([o for o in cell.outputs if o.kind == "error"])
        if mod is None and cell.state in ("new", "stale"):
            self.code_button.setChecked(True)

    def live_outputs(self) -> list:
        return [o for o in self.cell.outputs if o.kind in ("text", "error") or (o.kind == "rich" and o.display_id)]

    def show_code(self, on: bool = True):
        """Show or hide the step's Python (+ Step and View › Edit step open it)."""
        e = self.w.editor
        self.code_button.blockSignals(True)
        self.code_button.setChecked(on)
        self.code_button.blockSignals(False)
        if on and not e.isVisible():
            e.setPlainText(self.cell.source)
        e.setVisible(on)
        self.summary.setVisible(not on)   # the one-line summary would repeat the code shown under it

    def toggle_enabled(self, on):
        mod = self.cell.modifier
        if mod is not None and mod.enabled != on:
            def write():
                mod.enabled = on
                self.w.notebook.update_step(self.cell)
            self.w.edit_cell(write)

    def update_state(self, data):
        c, w = self.cell, self.w
        mod = c.modifier
        if mod is not None:
            written, defaults = written_params(mod)
            params = ", ".join(f"{k}={_fmt(v)}" for k, v in written.items())
            rest = f"{defaults} default{'s' if defaults != 1 else ''}" if defaults else ""
            self.summary.setPlainText("  ·  ".join(t for t in (params, rest) if t) or "no parameters")
            self.summary.setToolTip("\n".join(f"{k} = {_fmt(v)}" for k, v in mod.parameters().items()
                                              if k not in ("source", "params")))
            if mod.status:
                self.timing.setText("error")
                self.chips.set_texts([])
                self.step_error.setPlainText(mod.status)
            else:
                t = mod.last_time
                self.timing.setText("" if t is None or not mod.enabled else (f"{t * 1000:.0f} ms" if t >= 0.001 else "<1 ms"))
                self.chips.set_texts(result_chips(mod.last_output, data, mod.name) if mod.enabled else ["disabled"])
            self.step_error.setVisible(bool(mod.status))
            plot = result_plot(mod.last_output, data) if mod.enabled and not mod.status else None
            if plot and plot[0] == "bars":
                self.plot.set_bars(plot[1], plot[2])
            elif plot:
                self.plot.set_line(plot[1], plot[2], plot[3])
            self.plot.setVisible(plot is not None)
            self.plot_label.setText(self.plot.label if plot is not None else "")
            self.plot_label.setVisible(plot is not None)
            if w.editor is not None and not w.editor.isVisible() and w.editor.toPlainText() != c.source:
                w.editor.blockSignals(True)
                w.editor.setPlainText(c.source)
                w.editor.blockSignals(False)
        else:
            self.summary.setPlainText(c.source.splitlines()[-1] if c.source else "")
            self.chips.set_texts([])
            self.step_error.hide()
            self.plot.setVisible(False)
            self.plot_label.setVisible(False)
        self.chips.setVisible(bool(self.chips.text()))   # an empty result line would leave a gap
        w.outputs.set_outputs([o for o in c.outputs if o.kind == "error"])


class ChipRow(QtWidgets.QWidget):
    """What a step did as a row of chips that wraps ("+ MSD", "fit_start = 0.02", "table msd")."""

    def __init__(self, parent=None):
        super().__init__(parent)
        from .pipeline_panel import FlowLayout

        self._flow = FlowLayout(self, spacing=6)
        self._flow.setContentsMargins(0, 0, 0, 0)
        self._texts = []

    def set_texts(self, texts):
        texts = list(texts)
        if texts == self._texts:
            return
        self._texts = texts
        while self._flow.count():
            w = self._flow.takeAt(0).widget()
            if w is not None:
                w.hide()
                w.deleteLater()
        for text in texts:
            chip = QtWidgets.QLabel(text, objectName="stepChip")
            chip.setTextFormat(QtCore.Qt.PlainText)
            chip.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            self._flow.addWidget(chip)
        self.updateGeometry()

    def _fit(self):
        """As tall as the wrapped rows (a step that writes many names wraps to a second row)."""
        h = self._flow.heightForWidth(self.width())
        if h > 0 and h != self.minimumHeight():
            self.setMinimumHeight(h)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def event(self, event):
        done = super().event(event)
        if event.type() == QtCore.QEvent.LayoutRequest:
            self._fit()
        return done

    def texts(self) -> list:
        return list(self._texts)

    def text(self) -> str:
        return "   ".join(self._texts)


class ViewBody(CellBody):
    """A view cell (one ``show(pipe, ...)``): its live plot, linked to the 3D view, whose table,
    column and limits write themselves back into the call."""

    def build(self):
        w, cell = self.w, self.cell
        head = QtWidgets.QHBoxLayout()
        head.addWidget(QtWidgets.QLabel("View", objectName="stepTitle"))
        head.addWidget(QtWidgets.QLabel("linked to the 3D view", objectName="muted"))
        head.addStretch()
        self.code_button = QtWidgets.QToolButton(text="Python", checkable=True, objectName="segment")
        self.code_button.toggled.connect(lambda on: w.editor.setVisible(on))
        head.addWidget(self.code_button)
        w.body.addLayout(head)
        w.body.addWidget(self.editor(visible=False))
        png = next((o.data for o in cell.outputs if o.kind == "image" and o.view is not None), None)
        self.plot_slot = PlotSlot(cell.view or {}, png, cell.id)
        self.plot_slot.placeRequested.connect(self.place_view)
        self.plot_panel = self.plot_slot.panel
        for combo in (self.plot_panel.table, self.plot_panel.column, self.plot_panel.hist):
            combo.currentTextChanged.connect(self.view_changed)
        self.plot_panel.viewChanged.connect(self.view_changed)
        w.body.addWidget(self.plot_slot)
        w.outputs = OutputArea(live=False)  # errors (and a saved image until run): the plot replaces it
        w.outputs.source = lambda: w.cell.source
        w.outputs.bind(cell)
        w.outputs.fixRequested.connect(lambda _text: w.actionRequested.emit(w.cell, "askfix"))
        w.body.addWidget(w.outputs)
        self._applying = False
        self._applied_view = None

    live_outputs = StepBody.live_outputs

    def update_state(self, data):
        c = self.cell
        # the plot replaces show()'s image, except for results saved in the file
        self.plot_slot.card.set_png(next((o.data for o in c.outputs if o.kind == "image" and o.view is not None), None))
        # a show() that failed drew nothing: no empty plot card under the cell and no tab in the
        # Plots panel, only the error (D117)
        failed = c.state == "error"
        if failed and not getattr(self, "_failed", False):
            if self.plot_slot.docked:
                self.plot_slot.place(False, show=False)   # out of the Plots panel
            self.plot_slot.docked = None   # placed again when the cell runs
        self._failed = failed
        self.plot_slot.setVisible(not failed)
        self.w.outputs.set_outputs(c.outputs if c.state == "new" else [o for o in c.outputs if o.kind == "error"])

    def set_view_data(self, data, pipeline=None):
        """Give the plot the current frame and select what its ``show(...)`` names."""
        if self.cell.state == "error":
            return
        args = dict(self.cell.view or {})
        if args.get("panel") != self.plot_slot.args.get("panel"):   # panel= edited in the code
            self.plot_slot.args = args
            self.plot_slot.decide(data, pipeline, force=True)
        else:
            self.plot_slot.decide(data, pipeline)
        self._applying = True
        try:
            self._applied_view = apply_view_args(self.plot_panel, self.cell.view or {}, data, pipeline,
                                                 self._applied_view)
        finally:
            self._applying = False

    def view_changed(self, *_):
        if self._applying:
            return
        p = self.plot_panel
        hist = p.hist.currentText() or None
        y = p.column.currentText()
        kw = {"histogram": hist, "table": None if hist else (p.table.currentText() or None),
              "y": None if hist or y in ("", "(all)") or not p.column.isEnabled() else y}
        kw["xlim"], kw["ylim"] = (None if lim is None else tuple(float(f"{v:.4g}") for v in lim)
                                  for lim in p.view_limits())
        self._applied_view = (kw["xlim"], kw["ylim"])
        old = self.cell.source

        def write():   # other arguments (frame, bins) stay; a call left as it was is no edit
            self.w.notebook.update_view(self.cell, **kw)
            if self.cell.source == old:
                return False
            self.rewritten()
        self.w.edit_cell(write)

    def place_view(self, docked: bool):
        """The plot moves (its menu): ``panel=`` goes into the ``show(...)`` call."""
        def write():
            self.w.notebook.update_view(self.cell, panel=docked)
            self.rewritten()
        self.w.edit_cell(write)
        self.plot_slot.args = dict(self.cell.view or {})
        self.plot_slot.place(docked)


def body_for(cell) -> type[CellBody]:
    if cell.kind == "markdown":
        return MarkdownBody
    if cell.is_step:
        return StepBody
    if cell.is_view:
        return ViewBody
    return CodeBody
