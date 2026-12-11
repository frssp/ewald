"""What a notebook cell shows under its code: :class:`OutputArea` (text, images, rich and
error outputs, progress bars), the step result :class:`MiniPlot`, and a view cell's or
``show(...)`` output's live plot (:class:`PlotSlot`, :class:`PlotCard`) or figure
(:class:`FigureView`). The cell itself is :class:`ewald.gui.cell_widget.CellWidget`."""

from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..notebook import Cell
from .code_editor import OutputText, mono_font
from .theme import TOKENS


class OutputArea(QtWidgets.QWidget):
    """Printed text, values, errors and images under a code cell. An image ``show(pipe, ...)``
    drew is a live plot here (``live``): it follows the frame and is linked to the 3D view, under
    the cell or in the Plots panel (a :class:`PlotSlot`)."""

    MAX_IMAGE_HEIGHT = 360   # a figure or snapshot never takes the whole panel
    plotCreated = QtCore.Signal(object)   # a live PlotsPanel: the main window links it
    fixRequested = QtCore.Signal(str)     # Ask AI to fix: the error's text
    placeRequested = QtCore.Signal(int, bool)   # the k-th show() plot moved: True = Plots panel
    viewChanged = QtCore.Signal(int, object, object)   # the k-th show() plot zoomed: (xlim, ylim), None = full

    def __init__(self, parent=None, live: bool = True):
        super().__init__(parent)
        self.setObjectName("cellOutput")
        self.setAttribute(QtCore.Qt.WA_StyledBackground)
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self.rule = OutputRule()   # the rule beside the outputs: click scrolls or folds, double-click hides
        self.rule.clicked.connect(self.click_rule)
        self.rule.doubleClicked.connect(self.toggle_hidden)
        row.addWidget(self.rule)
        column = QtWidgets.QVBoxLayout()
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        row.addLayout(column, 1)
        self.hidden_note = QtWidgets.QPushButton(objectName="cellOutputHidden", flat=True)
        self.hidden_note.setCursor(QtCore.Qt.PointingHandCursor)
        self.hidden_note.clicked.connect(lambda: self.set_hidden(False))
        self.hidden_note.hide()
        column.addWidget(self.hidden_note, 0, QtCore.Qt.AlignLeft)
        self.lay = QtWidgets.QVBoxLayout()
        self.lay.setContentsMargins(0, 2, 0, 2)
        self.lay.setSpacing(4)
        column.addLayout(self.lay)
        self.scrolled = None    # long text outputs: None by their length, True / False set by hand
        self.hidden = False     # every output folded away (Jupyter's collapsed output)
        self.live = live
        self.key = ""        # the cell's id: names the Plots panel tabs of its plots
        self.source = lambda: ""   # the cell's code, for the line an error names
        self._images = []    # (label, full-size pixmap): rescaled when the cell's width changes
        self.panels = []     # (PlotsPanel, show() arguments) of the live plots
        self.slots = []      # PlotSlot of each live plot
        self._widgets = []   # one per output, so a running cell's outputs update in place
        self.cell = None     # the Cell whose ``scrolled`` / ``outputs_hidden`` this area shows and keeps

    def bind(self, cell):
        """Show and keep how ``cell``'s outputs are shown (scrolled, hidden: saved in .ipynb as
        Jupyter's ``scrolled`` and ``collapsed``); call before :meth:`set_outputs`."""
        self.cell = cell
        self.scrolled = getattr(cell, "scrolled", None)
        self.hidden = bool(getattr(cell, "outputs_hidden", False))

    def set_outputs(self, outputs):
        outputs = list(outputs)
        old = getattr(self, "outputs", None)
        if old is not None and len(old) == len(outputs) and all(a is b for a, b in zip(old, outputs)):
            return   # the same outputs (every frame of playback): rebuilding them made the cell flicker
        if old is not None and len(self._widgets) == len(old) and len(old) <= len(outputs) and \
                all(a is b or _same_widget(a, b) for a, b in zip(old, outputs)):
            # a running cell's text grew, a progress bar moved or an output was added: only those change
            for k, (a, b) in enumerate(zip(old, outputs)):
                if a is not b:
                    _update_widget(self._widgets[k], b)
            self.outputs = outputs
            for out in outputs[len(old):]:
                self._add(out)
            self._fit_images()
            self.setVisible(bool(outputs))
            self._update_rule()
            return
        self.outputs = outputs
        for slot in self.slots:
            slot.release()
        while self.lay.count():
            w = self.lay.takeAt(0).widget()
            if w is not None:
                w.hide()          # gone now, not at the next event loop pass (no stale copy drawn)
                w.deleteLater()
        self._images, self.panels, self.slots, self._widgets = [], [], [], []
        for out in outputs:
            self._add(out)
        self._fit_images()
        self.setVisible(bool(outputs))
        self._update_rule()

    def _add(self, out):
        if out.kind == "image" and is_live(out) and self.live:
            # k: which show() of the cell drew it (outputs with a view, in order; a saved
            # comparison is a picture now but still counts), for writing settings into that call
            at = next((i for i, o in enumerate(self.outputs) if o is out), len(self.outputs))
            k = sum(o.kind == "image" and o.view is not None for o in self.outputs[:at])
            w = PlotSlot(out.view, out.data, f"{self.key}-{k}", drawing=out.drawing)
            w.placeRequested.connect(lambda on, k=k: self.placeRequested.emit(k, on))
            w.panel.viewChanged.connect(lambda x, y, k=k: self.viewChanged.emit(k, x, y))
            w.index = k
            self.slots.append(w)
            self.panels.append((w.panel, out.view))
            self.plotCreated.emit(w.panel)
        elif out.kind == "image":
            w = self._picture(out.data)
        elif out.kind == "rich":
            w = self._rich(out)
        elif out.kind == "error":
            w = ErrorOutput(str(out.data), self.source())
            w.fixRequested.connect(self.fixRequested.emit)
            w.trace.set_scrolled(self.scrolled)
            w.trace.fitted.connect(self._update_rule)
            w.toggled.connect(self._update_rule)
        else:
            w = _text_label(out)
        if isinstance(w, OutputText):
            w.set_scrolled(self.scrolled)
            w.fitted.connect(self._update_rule)
        self._widgets.append(w)
        self.lay.addWidget(w)
        w.setVisible(not self.hidden)
        self._update_rule()

    def _picture(self, data: bytes, fmt=None):
        pix = QtGui.QPixmap()
        pix.loadFromData(data, fmt)
        w = QtWidgets.QLabel(objectName="cellImage")
        w.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self._images.append((w, pix))
        return w

    def _rich(self, out):
        """The richest representation Qt can show: a progress bar, HTML, Markdown, LaTeX (drawn by
        matplotlib's mathtext), SVG, JPEG or JSON; the plain text if that fails."""
        from ..shell import PROGRESS_MIME

        mime = out.mime or {}
        if PROGRESS_MIME in mime:
            return ProgressOutput(mime[PROGRESS_MIME])
        html = mime.get("text/html")
        if isinstance(html, str) and "<script" not in html.lower():
            return _rich_label(html, QtCore.Qt.RichText)
        if isinstance(mime.get("text/markdown"), str):
            return _rich_label(mime["text/markdown"], QtCore.Qt.MarkdownText)
        if isinstance(mime.get("text/latex"), str):
            png = latex_png(mime["text/latex"], TOKENS["text"])
            if png:
                return self._picture(png, "PNG")
        if isinstance(mime.get("image/svg+xml"), str):
            png = svg_png(mime["image/svg+xml"])
            if png:
                return self._picture(png, "PNG")
        if isinstance(mime.get("image/jpeg"), bytes):
            return self._picture(mime["image/jpeg"], "JPG")
        if "application/json" in mime and "text/plain" not in mime:
            import json

            return _text_label(type(out)("value", json.dumps(mime["application/json"], indent=1, default=str)))
        return _text_label(out)

    def texts(self) -> list:
        shown = [w.trace if isinstance(w, ErrorOutput) and w.expanded else w for w in self._widgets]
        return [w for w in shown if isinstance(w, OutputText)]

    def can_scroll(self) -> bool:
        """A text output is taller than the scrolled box (so the rule can scroll or expand it)."""
        return any(w.can_scroll() for w in self.texts())

    def is_scrolled(self) -> bool:
        return any(w.is_scrolled() for w in self.texts())

    def click_rule(self):
        """A click on the rule, as on Jupyter's output prompt: a hidden output comes back, a long
        one scrolls in its box or shows every line, a short one folds away."""
        if self.hidden:
            self.set_hidden(False)
        elif self.can_scroll():
            self.toggle_scrolled()
        else:
            self.set_hidden(True)

    def toggle_scrolled(self):
        """Jupyter's Shift+O: the text outputs in a box of ``python.output_box_lines`` lines, or
        every line, whatever their length."""
        if self.can_scroll():
            self.set_scrolled(not self.is_scrolled())

    def set_scrolled(self, on):
        self.scrolled = on
        if self.cell is not None:
            self.cell.scrolled = None if on is None else bool(on)
        for w in self.texts():
            w.set_scrolled(on)
        self._update_rule()

    def toggle_hidden(self):
        """Jupyter's O (and a double-click on the rule): fold every output away, or show it again."""
        self.set_hidden(not self.hidden)

    def set_hidden(self, on: bool):
        self.hidden = bool(on) and bool(self._widgets)
        if self.cell is not None:
            self.cell.outputs_hidden = self.hidden
        for w in self._widgets:
            w.setVisible(not self.hidden)
        self._update_rule()

    def _update_rule(self):
        texts, hidden = self.texts(), self.hidden and bool(self._widgets)
        lines = sum(w.line_count() for w in texts)
        if hidden:
            n = len(self._widgets)
            what = f"{lines} line" + ("s" if lines != 1 else "") if len(texts) == n else f"{n} output" + ("s" if n > 1 else "")
            self.hidden_note.setText(f"Output hidden ({what}), click to show")
        self.hidden_note.setVisible(hidden)
        state = ("hidden" if hidden else "" if not self._widgets else
                 ("scrolled" if self.is_scrolled() else "expanded") if self.can_scroll() else "short")
        self.rule.set_state(state, lines)

    def _fit_images(self):
        width = max(120, self.width() - self.rule.width() - 6)
        for label, pix in self._images:
            if pix.isNull():
                continue
            scale = min(1.0, width / pix.width(), self.MAX_IMAGE_HEIGHT / pix.height())
            shown = pix if scale >= 1.0 else pix.scaled(int(pix.width() * scale), int(pix.height() * scale),
                                                       QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
            label.setPixmap(shown)
            label.setFixedHeight(shown.height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._images and event.oldSize().width() != event.size().width():
            self._fit_images()


class OutputRule(QtWidgets.QWidget):
    """The thin rule left of a cell's outputs, Jupyter's output prompt: a click scrolls a long
    output or shows it whole (a short one folds away), a double-click hides every output."""

    clicked = QtCore.Signal()
    doubleClicked = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("cellOutputRule")
        self.setAttribute(QtCore.Qt.WA_StyledBackground)
        self.setAttribute(QtCore.Qt.WA_Hover)
        self.setFixedWidth(8)    # 2 px drawn, the rest is room to hit it
        self.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Preferred)
        self._click = QtCore.QTimer(self, singleShot=True)   # a click waits to see if it was a double-click
        self._click.timeout.connect(self.clicked.emit)
        self.set_state("", 0)

    TIPS = {"scrolled": "Show all {} lines (Shift+O); double-click hides the output (O)",
            "expanded": "Scroll the output (Shift+O); double-click hides it (O)",
            "short": "Hide the output (O)",
            "hidden": "Show the output (O)"}

    def set_state(self, state: str, lines: int):
        """``scrolled``, ``expanded``, ``short`` (nothing to scroll), ``hidden`` or "" (no output)."""
        if self.property("state") != state:
            self.setProperty("state", state)
            self.style().unpolish(self)
            self.style().polish(self)
        self.setCursor(QtCore.Qt.PointingHandCursor if state else QtCore.Qt.ArrowCursor)
        self.setToolTip(self.TIPS.get(state, "").format(lines))

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and self.property("state"):
            if not self._click.isActive():
                self._click.start(QtWidgets.QApplication.doubleClickInterval())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and self.property("state"):
            self._click.stop()
            self.doubleClicked.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


def _text_label(out):
    return OutputText(str(out.data).rstrip("\n"), out.kind)


def _rich_label(text: str, fmt):
    """The output as rich text; an HTML table (a ``workflow_table``, a pandas frame) keeps its
    width and scrolls sideways instead of being cut off or wrapped."""
    w = QtWidgets.QLabel(objectName="cellRich")
    w.setTextFormat(fmt)
    w.setText(text)
    w.setOpenExternalLinks(True)
    w.setTextInteractionFlags(QtCore.Qt.TextBrowserInteraction)
    if fmt != QtCore.Qt.RichText or "<table" not in text.lower():
        w.setWordWrap(True)
        return w
    w.adjustSize()
    area = QtWidgets.QScrollArea(objectName="cellRichScroll")
    area.setFrameShape(QtWidgets.QFrame.NoFrame)
    area.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
    area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
    area.setWidget(w)
    area.setFixedHeight(w.sizeHint().height() + area.horizontalScrollBar().sizeHint().height())
    area.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
    return area


class ErrorOutput(QtWidgets.QFrame):
    """An error under a cell (D117): what went wrong first (the exception, which a traceback
    puts last) and the cell's line it came from; the traceback is folded under a button, with
    Copy and Ask AI to fix beside it."""

    fixRequested = QtCore.Signal(str)
    toggled = QtCore.Signal()

    def __init__(self, text: str, source: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("cellErrorBox")
        self.source = source
        self.expanded = False
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(10, 4, 0, 4)
        lay.setSpacing(4)
        # fitted text, not labels: a wrapped label's height came out several lines too tall here
        self.cause = OutputText("", "error")
        self.cause.setObjectName("cellErrorCause")
        self.where = OutputText("", "text")
        self.where.setObjectName("cellErrorLine")
        for w in (self.cause, self.where):
            w.scroll_after = 0   # never a scrolled box: a few lines at most
        self.trace_button = QtWidgets.QToolButton(objectName="cellErrorButton", checkable=True)
        self.trace_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.trace_button.setArrowType(QtCore.Qt.RightArrow)
        self.trace_button.toggled.connect(self.set_expanded)
        self.copy_button = QtWidgets.QToolButton(text="Copy", objectName="cellErrorButton",
                                                 toolTip="Copy the whole error text")
        self.copy_button.clicked.connect(self.copy)
        self.fix_button = QtWidgets.QToolButton(text="Ask AI to fix", objectName="cellErrorButton",
                                                toolTip="Open the AI chat with this cell and its error")
        self.fix_button.clicked.connect(lambda: self.fixRequested.emit(self.text()))
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        for b in (self.trace_button, self.copy_button, self.fix_button):
            row.addWidget(b)
        row.addStretch(1)
        self.trace = OutputText("", "error")
        self.trace.hide()
        lay.addWidget(self.cause)
        lay.addWidget(self.where)
        lay.addLayout(row)
        lay.addWidget(self.trace)
        self.setText(text)

    def text(self) -> str:
        return self._text

    def setText(self, text: str):
        from ..notebook import error_summary

        self._text = str(text).rstrip("\n")
        s = error_summary(self._text, self.source)
        self.cause.setPlainText(s["cause"] or "Error")
        self.where.setPlainText(f"line {s['line']}    {s['code']}".rstrip() if s["line"] else "")
        self.where.setVisible(bool(s["line"]))
        self.trace.setPlainText(self._text)
        self.trace_button.setText(f"Traceback ({s['lines']} line{'s' if s['lines'] != 1 else ''})")
        self.trace_button.setVisible(s["lines"] > 1)   # one line: the cause is all of it

    def set_expanded(self, on: bool):
        self.expanded = bool(on)
        self.trace_button.setChecked(self.expanded)
        self.trace_button.setArrowType(QtCore.Qt.DownArrow if on else QtCore.Qt.RightArrow)
        self.trace.setVisible(self.expanded)
        self.toggled.emit()

    def copy(self):
        QtWidgets.QApplication.clipboard().setText(self._text)
        self.copy_button.setText("Copied")
        QtCore.QTimer.singleShot(1500, self.copy_button, lambda: self.copy_button.setText("Copy"))


def _same_widget(a, b) -> bool:
    """Whether output ``b`` can be shown by updating the widget of ``a`` (text, values, a progress bar)."""
    from ..shell import PROGRESS_MIME

    if a.kind in ("text", "value", "error") and b.kind == a.kind:
        return True
    return a.kind == b.kind == "rich" and PROGRESS_MIME in (a.mime or {}) and PROGRESS_MIME in (b.mime or {})


def _update_widget(w, out):
    from ..shell import PROGRESS_MIME

    if isinstance(w, ProgressOutput):
        w.set_state(out.mime[PROGRESS_MIME])
    else:
        w.setText(str(out.data).rstrip("\n"))


class ProgressOutput(QtWidgets.QWidget):
    """A progress bar under a cell (:mod:`ewald.progress`): the bar, then what, how far and how fast."""

    STEPS = 1000

    def __init__(self, state: dict, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setSpacing(2)
        self.bar = QtWidgets.QProgressBar(objectName="cellProgress", textVisible=False)
        self.label = QtWidgets.QLabel(objectName="cellText")
        self.label.setFont(mono_font())
        lay.addWidget(self.bar)
        lay.addWidget(self.label)
        self.set_state(state)

    def set_state(self, state: dict):
        total, n = state.get("total"), state.get("n") or 0
        if total:
            self.bar.setRange(0, self.STEPS)
            self.bar.setValue(int(self.STEPS * min(1.0, n / total)))
        else:
            self.bar.setRange(0, 0 if not state.get("closed") else 1)   # unknown length: busy
        self.label.setText(progress_label(state))
        self.state = state


def progress_label(state: dict) -> str:
    """``XDATCAR  45%  120/260 MB  [00:27 left, 5.1 MB/s]`` from a progress bar's values."""
    from tqdm.std import tqdm

    total, n, unit = state.get("total"), state.get("n") or 0, state.get("unit") or "it"
    scale = unit == "B"
    fmt = (lambda v: tqdm.format_sizeof(v, "B", 1024)) if scale else (lambda v: f"{v:g}")
    parts = [str(state.get("desc") or "").rstrip(": ")]
    rate, elapsed = state.get("rate"), state.get("elapsed") or 0
    if total:
        parts.append(f"{100 * n / total:3.0f}%")
        parts.append(f"{fmt(n)}/{fmt(total)}" + ("" if scale else f" {unit}"))
    else:
        parts.append(fmt(n) + ("" if scale else f" {unit}"))
    if state.get("closed"):
        parts.append(f"[{tqdm.format_interval(elapsed)}]")
    elif rate:
        left = f"{tqdm.format_interval((total - n) / rate)} left, " if total and n <= total else ""
        speed = tqdm.format_sizeof(rate, "B/s", 1024) if scale else f"{rate:.3g} {unit}/s"
        parts.append(f"[{left}{speed}]")
    return "  ".join(p for p in parts if p)


def latex_png(text: str, color: str = "black") -> bytes | None:
    """``$...$`` LaTeX drawn by matplotlib's mathtext (no TeX install needed), or None."""
    import io

    body = text.strip()
    for a, b in (("$$", "$$"), ("\\[", "\\]"), ("$", "$")):
        if body.startswith(a) and body.endswith(b) and len(body) > len(a) + len(b):
            body = body[len(a):-len(b)].strip()
            break
    body = body.replace("\\displaystyle", "").strip()   # IPython's Math(); mathtext has no display style
    try:
        from matplotlib import mathtext

        buf = io.BytesIO()
        mathtext.math_to_image(f"${body}$", buf, dpi=110, format="png", color=color)
        return buf.getvalue()
    except Exception:  # noqa: BLE001 - not mathtext (a whole LaTeX document): the text is shown
        return None


def svg_png(svg: str, max_width: int = 900) -> bytes | None:
    """An SVG output as PNG bytes (Qt's SVG renderer), or None."""
    try:
        from PySide6 import QtSvg
    except ImportError:
        return None
    r = QtSvg.QSvgRenderer(QtCore.QByteArray(svg.encode("utf-8")))
    if not r.isValid():
        return None
    size = r.defaultSize()
    if size.width() <= 0 or size.height() <= 0:
        return None
    scale = min(2.0, max_width / size.width())
    img = QtGui.QImage(int(size.width() * scale), int(size.height() * scale), QtGui.QImage.Format_ARGB32)
    img.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(img)
    r.render(p)
    p.end()
    buf = QtCore.QBuffer()
    buf.open(QtCore.QIODevice.WriteOnly)
    img.save(buf, "PNG")
    return bytes(buf.data())


class MiniPlot(QtWidgets.QWidget):
    """A small histogram (``bars``) or line (``line``) drawn in the data color."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(150, 44)
        self.bars = None
        self.line = None
        self.label = ""

    def set_bars(self, counts, label=""):
        self.bars, self.line, self.label = np.asarray(counts, float), None, label
        self.setToolTip(label)
        self.update()

    def set_line(self, x, y, label=""):
        self.line, self.bars, self.label = (np.asarray(x, float), np.asarray(y, float)), None, label
        self.setToolTip(label)
        self.update()

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        w, h = self.width(), self.height() - 2
        color = QtGui.QColor(TOKENS["data"])
        if self.bars is not None and len(self.bars) and self.bars.max() > 0:
            n = len(self.bars)
            bw = min(w / n, 16.0)
            scale = np.log1p(self.bars) / np.log1p(self.bars.max())  # log: one tall bar does not flatten the rest
            for i, s in enumerate(scale):
                bh = max(1.0, s * (h - 2))
                p.fillRect(QtCore.QRectF(i * bw + 1, h - bh, max(1.0, bw - 2), bh), color)
        elif self.line is not None and len(self.line[0]) > 1:
            x, y = self.line
            ok = np.isfinite(x) & np.isfinite(y)
            x, y = x[ok], y[ok]
            if len(x) > 1 and np.ptp(x) > 0:
                yr = np.ptp(y) or 1.0
                pts = [QtCore.QPointF((xi - x.min()) / np.ptp(x) * (w - 2) + 1, h - 1 - (yi - y.min()) / yr * (h - 4))
                       for xi, yi in zip(x, y)]
                p.setPen(QtGui.QPen(color, 1.6))
                p.drawPolyline(pts)
        p.setPen(QtGui.QColor(TOKENS["border"]))
        p.drawLine(0, h, w, h)
        p.end()


LIVE_PLOT_HEIGHT = (220, 320)   # px of a live plot under a cell


def is_live(out) -> bool:
    """Whether the GUI draws output ``out`` (an image) as a live plot: a ``show()`` of the
    notebook's pipeline, or a comparison or a cell's own numbers while their numbers are at hand
    (:attr:`ewald.notebook.Output.drawing`; opened from a file they are the saved picture)."""
    from ..views import is_comparison

    view = out.view
    if view is None:
        return False
    return out.drawing is not None or not (view.get("own") or is_comparison(view))


def live_plot():
    """The live plot of a view cell or a ``show(pipe, ...)`` output."""
    from .plots import PlotsPanel

    p = PlotsPanel()
    p.setMinimumHeight(LIVE_PLOT_HEIGHT[0])
    p.setMaximumHeight(LIVE_PLOT_HEIGHT[1])
    p.compact()
    return p


def _num_frames(pipeline):
    try:
        return int(pipeline.num_frames) if pipeline is not None else None
    except Exception:  # noqa: BLE001 - a source that cannot tell: one frame
        return None


class PlotCard(QtWidgets.QFrame):
    """What stays under a cell when its plot is in the Plots panel: a thumbnail of the plot and
    a link that brings the panel's tab to the front."""

    opened = QtCore.Signal()
    THUMB_HEIGHT = 72

    def __init__(self, title: str, png: bytes | None = None, parent=None):
        super().__init__(parent, objectName="plotCard")
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setToolTip("Shown in the Plots panel (it changes with the frame or is linked to the 3D view). "
                        "Click to open it there; right-click to show it under the cell")
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(10)
        self.thumb = QtWidgets.QLabel(objectName="cellImage")
        self.png = None
        self.set_png(png)
        lay.addWidget(self.thumb)
        col = QtWidgets.QVBoxLayout()
        col.setSpacing(2)
        col.addStretch()
        col.addWidget(QtWidgets.QLabel(title, objectName="plotCardTitle"))
        self.link = QtWidgets.QPushButton("Open in Plots panel", objectName="plotCardLink", flat=True)
        self.link.setCursor(QtCore.Qt.PointingHandCursor)
        self.link.clicked.connect(self.opened.emit)
        col.addWidget(self.link, 0, QtCore.Qt.AlignLeft)
        col.addStretch()
        lay.addLayout(col)
        lay.addStretch()

    def set_png(self, png: bytes | None):
        """The thumbnail: the image the plot's ``show()`` drew when the cell ran (none: no thumbnail)."""
        if png is self.png:
            return
        self.png = png
        pix = QtGui.QPixmap()
        if png and pix.loadFromData(png, "PNG") and not pix.isNull():
            self.thumb.setPixmap(pix.scaledToHeight(self.THUMB_HEIGHT, QtCore.Qt.SmoothTransformation))
            self.thumb.show()
        else:
            self.thumb.hide()

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self.opened.emit()
        super().mouseReleaseEvent(event)


class PlotSlot(QtWidgets.QWidget):
    """The place of one live plot in a cell (a view cell's or a ``show(pipe, ...)`` output's).
    The plot sits here, under the cell, or in the Plots panel (:func:`ewald.views.in_panel`:
    plots that change with the frame or are linked to the 3D view, or ``panel=True``), and then
    a :class:`PlotCard` takes its place. :meth:`place` decides once data is there; the right-click
    menu of either asks the cell to move it (``placeRequested``, written into the code)."""

    placeRequested = QtCore.Signal(bool)   # True: to the Plots panel, False: under the cell

    def __init__(self, args: dict, png: bytes | None = None, view_id: str = "", parent=None,
                 panel=None, title: str | None = None, drawing=None):
        super().__init__(parent, objectName="plotSlot")
        self.args = dict(args or {})
        self.index = 0                 # which show() call of its cell drew it
        title = title or getattr(drawing, "name", None)
        self.view_id = "plot:cell-" + (view_id or f"{id(self):x}")
        self.title = title or self.args.get("histogram") or self.args.get("table") or "Plot"
        self.docked = None             # None until placed: True = in the Plots panel
        self.host = None               # the main window holding it there
        self._pending = False          # belongs in the Plots panel, but no window yet: placed again later
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.panel = live_plot() if panel is None else panel   # a FigureView for a step's figure
        self.panel.extra_menu = self._menu_entries
        if drawing is not None:   # a comparison or a cell's numbers: drawn from what the cell kept
            self.panel.set_drawing(drawing)
            if drawing.kind == "plot":   # nothing of the frame in it: the cell's range now
                self.panel.set_view(self.args.get("xlim"), self.args.get("ylim"), emit=False)
        self.panel.hide()
        lay.addWidget(self.panel)
        self.card = PlotCard(self.title, png)
        self.card.opened.connect(self.open)
        self.card.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.card.customContextMenuRequested.connect(self._card_menu)
        self.card.hide()
        lay.addWidget(self.card)

    def _menu_entries(self):
        if self.docked:
            return [("Show under the cell", lambda: self.placeRequested.emit(False))]
        return [("Show in Plots panel", lambda: self.placeRequested.emit(True))]

    def _card_menu(self, pos):
        m = QtWidgets.QMenu(self.card)
        m.addAction("Open in Plots panel", self.open)
        m.addAction("Show under the cell", lambda: self.placeRequested.emit(False))
        m.exec(self.card.mapToGlobal(pos))

    def decide(self, data, pipeline=None, force: bool = False):
        """Place the plot by :func:`ewald.views.in_panel` (once; ``force``: again)."""
        if self.docked is not None and not force and not self._pending:
            return
        if getattr(self.panel, "drawing", None) is not None:
            # fixed numbers do not follow the frame: under the cell unless panel=True
            self.place(bool(self.args.get("panel")), show=self.docked is None or self._pending or force)
            return
        if data is None and self.args.get("panel") is None:
            return   # no frame yet (it comes next): placed then, so the plot does not jump
        from ..views import in_panel

        try:
            docked = in_panel(data, self.args, _num_frames(pipeline))
        except Exception:  # noqa: BLE001 - a plot that cannot be judged stays under the cell
            docked = False
        self.place(docked, show=self.docked is None or self._pending or force)

    def place(self, docked: bool, show: bool = True):
        """Show the plot under the cell (False) or in the Plots panel (True; ``show`` brings its tab
        to the front). Without a main window it stays under the cell."""
        from .window_plugins import plugin_host

        host = plugin_host(self)
        host = host if host is not None and hasattr(host, "dock_plot") else None
        self._pending = docked and host is None
        if self._pending:
            docked = False
        if docked == self.docked:
            return
        self.docked = docked
        if docked:
            self.layout().removeWidget(self.panel)
            self.panel.setMinimumHeight(0)          # a tab of the panel: as tall as the panel
            self.panel.setMaximumHeight(16777215)   # QWIDGETSIZE_MAX
            self.host = host
            host.dock_plot(self, show=show)
            self.card.show()
        else:
            if self.host is not None:
                self.host.undock_plot(self)
                self.host = None
            self.panel.setMinimumHeight(LIVE_PLOT_HEIGHT[0])
            self.panel.setMaximumHeight(LIVE_PLOT_HEIGHT[1])
            self.layout().insertWidget(0, self.panel)
            self.panel.show()
            self.card.hide()

    def open(self):
        """Bring the plot's tab in the Plots panel to the front (again, after it was closed)."""
        if self.docked and self.host is not None:
            self.host.dock_plot(self, show=True)

    def release(self):
        """The cell drops this plot (it ran again or is gone): out of the Plots panel too."""
        if self.docked and self.host is not None:
            self.host.undock_plot(self)
            self.host = None
            self.panel.deleteLater()


class FigureView(QtWidgets.QLabel):
    """A figure a Python step drew (:class:`ewald.pipeline.StepFigure`), scaled to fit: the
    current frame's image of an each-frame step, or the one image of an all-frames step."""

    def __init__(self, parent=None):
        super().__init__(parent, objectName="cellImage")
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.setMinimumSize(120, 90)
        self.png = None
        self._pix = None
        self.extra_menu = None   # () -> [(label, callable)]: where the figure is shown

    def set_png(self, png: bytes | None):
        if png is self.png:
            return   # the same frame's figure (or an all-frames step's one figure): nothing to redraw
        self.png = png
        pix = QtGui.QPixmap()
        self._pix = pix if png and pix.loadFromData(png, "PNG") and not pix.isNull() else None
        self._fit()

    def _fit(self):
        if self._pix is None:
            self.clear()
            return
        scale = min(1.5, self.width() / self._pix.width(), self.height() / self._pix.height())
        self.setPixmap(self._pix.scaled(max(1, int(self._pix.width() * scale)), max(1, int(self._pix.height() * scale)),
                                        QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def contextMenuEvent(self, event):
        entries = self.extra_menu() if self.extra_menu else []
        if entries:
            m = QtWidgets.QMenu(self)
            for label, fn in entries:
                m.addAction(label, fn)
            m.exec(event.globalPos())


def step_figures(cell: Cell, data) -> dict:
    """``{attribute key: (StepFigure, each frame?)}`` of the figures the Python steps ``cell``
    added drew at this frame (``data.attributes["Figure: <step>"]``)."""
    from ..pipeline import AllFramesModifier, PythonModifier

    if data is None:
        return {}
    found = {}
    for m in cell.added:
        if not isinstance(m, PythonModifier):
            continue
        prefix = f"Figure: {m.name}"
        for k, v in data.attributes.items():
            if (k == prefix or k.startswith(prefix + " (")) and hasattr(v, "png"):
                found[k] = (v, not isinstance(m, AllFramesModifier))
    return found


def apply_view_args(p, args: dict, data, pipeline=None, applied=None):
    """Give plot ``p`` the current frame and select what ``show(...)``'s ``args`` name; the
    range (``xlim``/``ylim``) only when it differs from ``applied``, the range applied last.
    Returns the range applied."""
    p.pipeline = pipeline
    p.set_data(data)
    if args.get("histogram"):
        p.hist.setCurrentText(args["histogram"])
    elif args.get("table"):
        p.hist.setCurrentText("")
        p.table.setCurrentText(args["table"])
    if isinstance(args.get("y"), str):   # (a list compares columns: a drawing of its own)
        p.column.setCurrentText(args["y"])
    view = tuple(None if args.get(k) is None else tuple(args[k]) for k in ("xlim", "ylim"))
    if view != p.view_limits() and view != applied:
        if view == (None, None):
            p.reset_view(emit=False)
        else:
            p.set_view(*view, emit=False)
    return view
