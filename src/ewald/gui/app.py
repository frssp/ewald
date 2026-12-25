"""ewald main window: Analyze and Render workspaces (layout per docs/design)."""
from __future__ import annotations

import importlib.util
import os
import contextlib
import sys
import threading
import time

import numpy as np

from . import check_qt_binding, skip_pyside_feature_scan

check_qt_binding()  # before PySide6: a clear error when another Qt binding is loaded

from PySide6 import QtCore, QtGui, QtWidgets

skip_pyside_feature_scan()  # before the heavy imports below and the 3D view's

from .. import modifiers as mods
from ..deeplink import is_deep_link
from ..render import camera_state, opengl_available, render
from .busy import busy, finish_orphans
from .ask_panel import AskPanel, agent_from_settings, code_cells_mode, related_steps, run_cells
from .collapsible import make_collapsible
from .compute import BUSY_MESSAGE, LOCK_WAIT, ComputeRunner, pipeline_free, warm_up_jit
from .console import LazyConsole
from .application import EwaldApplication, _app, _set_windows_app_id  # noqa: F401  (re-exported)
from .icons import app_icon
from .inspector import DataInspector
from .macos import set_app_name, strip_psn
from .notebook_panel import NotebookPanel
from .pipeline_panel import DisplayPanel
from .plots import PlotsPanel
from . import preferences as prefs
from . import workers
from .remotes_panel import install as install_remotes
from .render_page import RenderPage
from .style import ViewStyle
from .live_reload import LiveReload
from .timeline import Timeline
from .viewport import Viewport
from .viewport_menu import ViewportMenuMixin
from .workbench import Workbench
from .window_files import SESSION_FILTER, FilesMixin, file_filter, save_filters  # noqa: F401 (public)
from .window_links import LinksMixin, NotebookBridge
from .window_menus import MenusMixin
from .window_plugins import PluginPanelsMixin
from .window_view import ViewSyncMixin

RENDER_IN_BACKGROUND = True   # the Render page ray traces on a worker thread (tests may turn it off)


def raster_renderer() -> str:
    """The renderer a 'Render PNG instead' uses: OpenGL (fast, also for many atoms) where it runs."""
    return "opengl" if opengl_available() else "raytrace"


class _RenderWorker(QtCore.QThread):
    """Runs one ``render(..., progress=...)`` call off the GUI thread; :meth:`cancel` stops it
    after the batch of rows being traced."""

    done = QtCore.Signal(object, object)   # image (None on failure), error (None or the exception)
    progressed = QtCore.Signal(int)        # percent of rows traced

    def __init__(self, call, parent=None):
        super().__init__(parent)
        self.call = call
        self.cancelled = threading.Event()

    def cancel(self):
        self.cancelled.set()

    def _progress(self, done, total):
        self.progressed.emit(int(100 * done / max(total, 1)))
        return not self.cancelled.is_set()

    def run(self):
        try:
            self.done.emit(self.call(self._progress), None)
        except Exception as exc:
            self.done.emit(None, exc)


class MainWindow(MenusMixin, PluginPanelsMixin, FilesMixin, ViewportMenuMixin, LinksMixin, ViewSyncMixin, QtWidgets.QMainWindow):
    def __init__(self, pipeline=None, device=None, settings=None):
        super().__init__()
        workers.set_closing(False)   # a window closed before (tests, show() from a script) is gone
        from .. import settings as settings_mod

        self.settings = settings if settings is not None else settings_mod.load()
        from ..io import remote as remote_mod

        remote_mod.gui_thread = threading.current_thread()   # SSH connects here warn (GuiThreadWarning)
        self.setWindowTitle("EWALD")
        self.setWindowIcon(app_icon())
        self.resize(1600, 1000)
        self.pipeline = None
        self.data = None
        self.device = device
        self.frame = 0
        self._frame_pending = False
        self._render_worker = None
        self.runner = ComputeRunner(self)  # pipeline evaluation on a worker thread
        self.runner.finished.connect(self._computed)
        self.runner.busyChanged.connect(self._compute_busy)
        self.style = ViewStyle()
        self.session_path = None

        # --- central: the workbench (tab groups: 3D view and timeline above, the panel below;
        # tabs drag between groups as in VS Code), whose first page is swapped for Render
        self.viewport = make_viewport(self.style, self.settings["viewport.backend"])
        self.viewport.picked.connect(self._on_pick)
        self.viewport.cameraMoved.connect(self._view_moved)
        self._aligned_plot = None  # the plot the 3D view is aligned to (Align 3D view), see window_links
        self.viewport.hovered.connect(lambda text: self.hover_label.setText(text))
        self.viewport.bondEdit.connect(self.toggle_bond)
        self.viewport.bondsDropped.connect(self._bonds_dropped)
        self.viewport.styleChanged.connect(self._style_changed)
        self.viewport.contextMenuRequested.connect(self._show_viewport_menu)
        self.timeline = Timeline()
        self.timeline.frameChanged.connect(self.set_frame)
        self.timeline.play.toggled.connect(lambda on: self.viewport.set_playing(on))
        self.live_reload = LiveReload.attach(self)
        self.workbench = Workbench(self.timeline)
        self.workbench.register("viewport", self.viewport, "Structure", home="editor", native=True)
        self.render_page = RenderPage(self)
        self.render_page.renderRequested.connect(self.render_from_page)
        self.render_page.type_legend.toggled.connect(self._type_legend_toggled)
        self.render_page.cancelRequested.connect(self.cancel_render)
        self.workspaces = self.workbench.pages
        self.workspaces.addWidget(self.render_page)
        # the Render page shows the 3D view itself, with the picture's frame on it
        self.workbench.lend("viewport", self.render_page, self.render_page.live_slot)
        self.render_frame = None
        self.viewport.viewBuilt.connect(self._view_built)  # the 3D widget comes after the first paint
        if self.viewport.view_built:
            self._view_built()
        self.render_page.regionWritten.connect(lambda: self.write_view(region=True))
        self.setCentralWidget(self.workbench)

        bridge = NotebookBridge(self)
        self.ask_panel = AskPanel(self._ask_context, agent_from_settings(lambda: self.settings, notebook=True,
                                                                         confirm_host=bridge.confirm_host),
                                  notebook=self._notebook_code, notebook_access=lambda nb: NotebookBridge(self, nb),
                                  auto_insert=lambda: code_cells_mode(self.settings) == "insert",
                                  errors=self._notebook_errors, view=self._view_summary,
                                  current=lambda: getattr(getattr(self, "panel", None), "notebook", None),
                                  run_inserted=lambda: run_cells(self.settings),
                                  related=lambda: related_steps(self.settings))
        self.ask_panel.pipelineChanged.connect(self._after_claude)
        self.ask_panel.insertRequested.connect(self._insert_claude_cell)
        self.ask_panel.cellRequested.connect(self._show_ai_cell)
        self.ask_panel.answerStarted.connect(lambda nb: self._ai_answer(nb, True))
        self.ask_panel.answerFinished.connect(lambda nb: self._ai_answer(nb, False))
        self.ask_panel.answerCodeRequested.connect(lambda code, run: self._insert_claude_cell(code, run, replace=True))
        # --- left: notebook tabs (the pipeline as Python cells); right: display settings
        self.panel = NotebookPanel()
        self.panel.save_view = self.save_notebook   # Save in the "unsaved changes" question
        self.panel.openRequested.connect(self.open_dialog)
        self.panel.exampleRequested.connect(self.open_example)
        self.panel.recentRequested.connect(self.open_any)
        self.panel.changed.connect(self.recompute)
        self.panel.pipelineReplaced.connect(self.set_pipeline)
        self.panel.askRequested.connect(self.ask_claude)
        self.panel.askAboutRequested.connect(self.ask_about_cell)
        self.panel.plotCreated.connect(self._connect_plot)
        self.notebook_dock = self._dock(self.panel, "Notebook", QtCore.Qt.LeftDockWidgetArea, 560)
        # the notebook tab row is the panel's title bar: drag its empty part to move the panel
        self.notebook_dock.titleBarWidget().embed(self.panel.tabs.row)
        if not prefs.layout_path(self.settings).exists():  # first start: a wide notebook
            QtCore.QTimer.singleShot(0, lambda: self.resizeDocks([self.notebook_dock], [640], QtCore.Qt.Horizontal))
        # VS Code-like activity bar: the Plugins side bar opens beside the notebook
        from .plugins_panel import PluginsPanel

        self.plugins_panel = PluginsPanel(self.settings)
        self.plugins_panel.stepRequested.connect(lambda m: self.panel.add_modifier(m))
        self.plugins_panel.changed.connect(lambda: self.message("Plugins changed"))
        self.plugins_panel.changed.connect(self.panel.refresh_packages)
        self.plugins_panel.themeRequested.connect(self.use_ui_theme)
        self.plugins_panel.restartRequested.connect(self.restart_app)
        self.panel.pipRequested.connect(self.install_packages)
        self.panel.switched.connect(self._notebook_switched)
        self._plot_docks = {}  # view id -> (PlotSlot, id, PlotsPanel): cells' plots in the Plots panel
        self._closed_docks = set()  # ... whose tab the user closed (the cell's thumbnail opens it again)
        self.panel.switched.connect(self._sync_plot_docks)
        self.plugins_panel.createRequested.connect(self._create_plugin)
        self.plugins_dock = self._dock(self.plugins_panel, "Plugins", QtCore.Qt.LeftDockWidgetArea, 300)
        self.splitDockWidget(self.plugins_dock, self.notebook_dock, QtCore.Qt.Horizontal)
        self.plugins_dock.hide()
        self.remotes_dock = install_remotes(self)
        # the AI chat side bar opens left of the notebook, like the other side bars
        self.ask_dock = self._dock(self.ask_panel, "AI chat", QtCore.Qt.LeftDockWidgetArea, None)
        self.splitDockWidget(self.ask_dock, self.notebook_dock, QtCore.Qt.Horizontal)
        self.ask_dock.hide()
        # its title bar is a tab row with the notebook tabs: either row switches both (D94)
        self.ask_dock.titleBarWidget().embed(self.ask_panel.tabs)
        self.ask_panel.tabs.notebookRequested.connect(self._show_chat_notebook)
        self.panel.tabs.tabsChanged.connect(self._mirror_chat_tabs)
        self._mirror_chat_tabs()
        self._build_activity_bar()
        # the View tab (below the 3D view, beside the console): how the structure is drawn
        self.display = DisplayPanel(self.style)
        self.display.styleChanged.connect(self._style_changed)
        self.display.modifierRequested.connect(lambda m: self.panel.add_modifier(m))
        self.display.stepRequested.connect(lambda m: self.panel.show_step(m))
        self.display.cameraRequested.connect(self.write_camera)
        # its cards are built once, by apply_settings below (each build takes about 0.1 s)

        # --- panel (below the 3D view): console / inspector / plots / log
        self.inspector = DataInspector()
        self.console = LazyConsole(self._console_namespace, self._after_console, self, on_built=self._push_console)
        self.plots = PlotsPanel()
        self._connect_plot(self.plots)
        self.extra_plots = {}  # view id -> PlotsPanel made with "New plot tab"
        self._plot_picking = False
        self.log = QtWidgets.QPlainTextEdit(readOnly=True)
        # the last name is the tab's in a narrow group, before any tab is hidden
        for view, widget, title, short in (("console", self.console, "Python console", "Console"),
                                           ("view", self.display, "View", ""),
                                           ("inspector", self.inspector, "Data inspector", "Data"),
                                           ("plot:1", self.plots, "Plots", ""), ("log", self.log, "Log", "")):
            self.workbench.register(view, widget, title, short=short)
        if importlib.util.find_spec("ewald._native") is None:
            self.log.appendPlainText("ewald._native (C++ extension) is not installed: PTM, Voronoi, CSP matching "
                                     "and interval CNA are unavailable. See Preferences › Compute.")
        self.workbench.viewShown.connect(self._update_bottom_tab)
        self.workbench.layoutChanged.connect(self._update_bottom_tab)
        self.workbench.viewClosed.connect(self._plot_view_closed)
        self.workbench.viewClosed.connect(self._view_tab_closed)
        self.workbench.viewShown.connect(self._view_tab_shown)
        self.workbench.factory = self._make_view
        self.workbench.extra_view_actions = self._extra_view_actions
        self._stale_tabs = set()  # panel tabs not yet showing the current frame
        # notebook and side panels run the full height
        self.setCorner(QtCore.Qt.BottomLeftCorner, QtCore.Qt.LeftDockWidgetArea)
        self.setCorner(QtCore.Qt.BottomRightCorner, QtCore.Qt.RightDockWidgetArea)

        self._build_menus()
        self._build_toolbar()
        self._build_plugin_panels()  # activity-bar buttons of @panel plugins, after the built-in ones
        self.plugins_panel.changed.connect(self.refresh_plugin_panels)
        self.setAcceptDrops(True)  # files and folders dropped on the window (FilesMixin.dropEvent)
        self.status = QtWidgets.QLabel()
        self.pick_label = QtWidgets.QLabel(objectName="pickLabel")
        self.hover_label = QtWidgets.QLabel(objectName="muted")
        self.statusBar().addWidget(self.pick_label, 1)
        self.statusBar().addPermanentWidget(self.hover_label)
        self.statusBar().addPermanentWidget(self.status)
        QtGui.QShortcut(QtGui.QKeySequence("Space"), self.viewport, activated=self.timeline.play.toggle)
        QtGui.QShortcut(QtGui.QKeySequence("Alt+Right"), self, activated=self.timeline.next.click)
        QtGui.QShortcut(QtGui.QKeySequence("Alt+Left"), self, activated=self.timeline.prev.click)
        prefs.apply_settings(self, self.settings, startup=True)
        prefs.restore_layout(self, self.settings)
        if self.settings["general.startup_workspace"] == "Render":
            self.set_workspace(1)
        prefs.run_startup_script(self, self.settings)
        from .remote_dialog import install_prompts

        install_prompts(self)  # SSH password / host-key dialogs for remote files
        if pipeline is not None:
            self.set_pipeline(pipeline)
        app = QtWidgets.QApplication.instance()
        if isinstance(app, EwaldApplication):  # files from Finder (Open With, Dock icon, double-click)
            app.set_file_open_target(self.open_from_os)

    # ---------------------------------------------------------------- chrome
    def _dock(self, widget, title, area, width):
        d = QtWidgets.QDockWidget(title, self)
        d.setObjectName(title)
        d.setWidget(widget)
        d.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable | QtWidgets.QDockWidget.DockWidgetFloatable)
        make_collapsible(d)  # ▾ in the title bar folds the panel to a strip
        self.addDockWidget(area, d)
        if width:
            self.resizeDocks([d], [width], QtCore.Qt.Horizontal)
        return d

    def _view_built(self):
        """The 3D widget exists: hang the Render page's picture frame on it."""
        if self.render_frame is None:   # the VTK view and the OpenGL 1.x one
            from .render_frame import RenderFrame

            self.render_frame = RenderFrame(self.viewport, self)
            self.render_page.attach_frame(self.render_frame)
        self.render_page.update_code()
        self._check_opengl_once()

    def showEvent(self, event):
        super().showEvent(event)
        self._check_opengl_once()
        if not getattr(self, "_jit_scheduled", False):
            # numba kernels load before the first file, but only once the window, the 3D view
            # and the console are up: the warm-up thread holds the GIL for most of its run
            # (seconds when numba's cache is cold) and would hold back the window's first paint
            self._jit_scheduled = True
            QtCore.QTimer.singleShot(1500, warm_up_jit)
            QtCore.QTimer.singleShot(0, self.report_update)              # one stat unless an update just ran
            QtCore.QTimer.singleShot(20000, self.check_updates_quietly)   # opt-in (general.check_updates)
            QtCore.QTimer.singleShot(3000, self.register_links_quietly)   # general.register_links

    def _check_opengl_once(self):
        # the GL context exists once the window shows and the 3D view is built
        if not getattr(self, "_gl_checked", False) and self.isVisible() and self.viewport.view_built:
            self._gl_checked = True
            QtCore.QTimer.singleShot(0, self.check_opengl)

    def check_opengl(self):
        """Warn once in the status bar when the viewport runs on a software OpenGL driver."""
        gl = self.viewport.opengl_info()
        if gl["software"]:
            self.message(f"Viewport uses software OpenGL ({gl['renderer']}): no GPU acceleration, "
                         "so large scenes are slow. Check the graphics driver (Help › About EWALD).")
        else:
            from ..gpu_select import wanted_gpu_missing

            note = wanted_gpu_missing(gl["renderer"] or "", self.settings["viewport.gpu"])
            if note:
                self.message(note, warning=True)
        return gl

    def set_workspace(self, index):
        self.workspaces.setCurrentIndex(index)
        for i, b in enumerate(self.ws_buttons):
            b.setChecked(i == index)
        if index == 1:
            self.render_page.update_code()
        self._render_frame_visibility()

    def _render_frame_visibility(self):
        """The frame shows on the Render page's 3D view, and everywhere with Preferences' render frame."""
        if self.render_frame is None:
            return
        page = self.render_page
        on = (self.workspaces.currentIndex() == 1 and page.left_stack.currentIndex() == 0) \
            or bool(self.settings["viewport.render_frame"])
        self.render_frame.set_visible(on)

    def _toggle_live_reload(self, on):
        """File › Live reload: on or off for this session (the default is in Preferences › General)."""
        self.live_reload.configure(on, self.settings["general.live_reload_interval"])
        self.message(f"Live reload {'on' if on else 'off'}")

    def preferences(self, page: str | None = None):
        """Edit › Preferences, at ``page`` (a page title such as "3D view" or a plugin's page)."""
        dlg = prefs.PreferencesDialog(self.settings, self, page=page)
        dlg.applied.connect(lambda s: prefs.apply_settings(self, s))
        dlg.applied.connect(lambda s: self._plugin_event("settings", s))
        dlg.installRequested.connect(self.install_packages)   # Compute › Optional components › Install
        dlg.exec()
        return dlg

    def set_device(self, dev: str):
        """Compute on ``dev`` ("cpu", "cuda", "opencl", "auto"; Preferences › Compute › Device). The
        notebook's ``pipe`` follows unless its code chose a device itself, so a cell's
        ``pipe.compute()`` runs where the window computes."""
        old = self.device
        self.device = dev
        if self.pipeline is not None and self.pipeline.device in (None, old):
            self.pipeline.device = dev
        if old is not None and dev != old:
            self.recompute()

    def _set_background(self, color):
        self.style.background = color
        self.style.cell_color = None
        self._style_changed()

    def apply_theme(self, name: str):
        """Apply a theme (element colors, background, cell color, radius preset) to the view."""
        self.style.apply_theme(name, self.data.types if self.data is not None else ())
        self.message(f"Theme: {name}")
        self._style_changed()

    def message(self, text, error=False, warning=False):
        self.statusBar().showMessage(text, 20000 if warning else 10000)
        self.log.appendPlainText(time.strftime("%H:%M:%S ") + ("ERROR " if error else "WARNING " if warning else "")
                                 + text)

    def set_pipeline(self, pipeline):
        self.pipeline = pipeline
        if pipeline.device is None:  # cell code computing on pipe uses the window's device
            pipeline.device = self.device
        pipeline.cache_memory = self.settings["performance.cache_memory"] * 2**20
        self.viewport.reset_view()
        self.viewport.clear_picks()
        for p in [self.plots, *self.extra_plots.values()]:
            p.pipeline = pipeline
            p.forget_selection()
        self.panel.set_pipeline(pipeline)
        self.display.set_pipeline(pipeline)
        self.inspector.set_pipeline(pipeline)
        self.timeline.set_num_frames(pipeline.num_frames)
        self.live_reload.set_pipeline(pipeline)
        self._push_console()
        self.frame = 0
        self.timeline._set(0) if self.timeline.frame != 0 else self.recompute()
        self.live_reload.report_incomplete()
        self.ask_panel.update_selection()
        self._plugin_event("pipeline", pipeline)

    def clear_pipeline(self):
        """No notebook open (the last tab closed): an empty 3D view, inspector and plots."""
        if self.pipeline is None:
            return
        self.runner.cancel()
        self.pipeline = self.data = None
        self.viewport.clear_picks()
        self.viewport.set_data(None)
        self.follow_view_tabs(None)
        for p in [self.plots, *self.extra_plots.values()]:
            p.pipeline = None
            p.set_data(None)
        self.display.set_pipeline(None)
        self.inspector.set_pipeline(None)
        self.inspector.set_data(None)
        self.live_reload.set_pipeline(None)
        self.timeline.set_num_frames(1)
        self.frame = 0
        self.status.setText("")
        self.setWindowTitle("EWALD")
        self.ask_panel.update_selection()
        self._push_console()

    def set_frame(self, frame):
        self.frame = frame
        tl = self.timeline
        if tl.slider.isSliderDown() or tl.play.isChecked():
            # Scrubbing/playback: frames arriving while one is computed collapse into the
            # latest, which is drawn coarse and refined when the timeline comes to rest.
            if not self._frame_pending:
                self._frame_pending = True
                QtCore.QTimer.singleShot(0, self._apply_pending_frame)
        else:
            self.recompute()

    def _apply_pending_frame(self):
        self._frame_pending = False
        self.recompute(interactive=True)

    def recompute(self, interactive: bool = False, wait: bool = False):
        """Evaluate the pipeline at the current frame and show it. The work runs on a worker
        thread (``performance.background_compute``); a result that takes longer than the
        budget is shown when it arrives, and any newer request cancels it. ``wait`` blocks
        until the frame is shown (callers that read ``self.data`` right after)."""
        if self.pipeline is None:
            return
        if not self.settings["performance.background_compute"]:
            wait = True
        budget = ...
        if wait:
            self.runner.cancel()   # an older frame lets go of the pipeline at once
            with pipeline_free(self.pipeline) as free:
                pass
            # a running cell holds the pipeline: the frame is shown when it is done
            budget = None if free else LOCK_WAIT
        playing = self.timeline.play.isChecked()
        job = self.runner.request(self.pipeline, self.frame, self.device, interactive,
                                  budget=budget, prepare=self._view_prepare(interactive),
                                  prefetch=self.timeline.next_frame() if playing else None)
        if job is not None:
            self._computed(job)

    def _bonds_dropped(self, count: int):
        if self.__dict__.get("_dropped_for") is self.pipeline:  # once per structure, not on every frame
            return
        self._dropped_for = self.pipeline
        limit = self.settings["viewport.max_bond_sticks"]
        self.message(f"Bonds left out of the 3D view: {count:,} cylinders is above {limit:,} "
                     "(Preferences › 3D view › Performance › Bond cylinders at most). Pictures still draw them.",
                     warning=True)

    def _view_prepare(self, interactive: bool = False):
        """What the compute worker does for the 3D view after a frame (see ``ComputeRunner``):
        build the scene it will draw (``Viewport.scene_prebuilder``), else at least search the
        bonds, so a big frame's bonds and geometry do not hold up the window."""
        prebuild = getattr(self.viewport, "scene_prebuilder", None)
        prebuild = prebuild(interactive) if prebuild is not None else None
        if prebuild is not None:
            return prebuild
        kw = self.style.scene_kwargs()
        pairs = kw.get("bond_pairs")
        if not pairs or kw.get("boundary") or kw.get("replicate"):  # those draw other atoms
            return None

        def prepare(data):
            from ..render import scene_bonds

            if data.count and data.bonds is None:
                scene_bonds(data, None, pairs)

        return prepare

    def undo(self):
        label = self.panel.undo()
        self.message(f"Undid {label}" if label else "Nothing to undo")

    def redo(self):
        label = self.panel.redo()
        self.message(f"Redid {label}" if label else "Nothing to redo")

    def _update_undo_actions(self):
        view = self.panel.view
        hist = view.history if view is not None else None
        for act, verb, label, can in (
                (self.undo_action, "Undo", hist and hist.undo_label, hist is not None and hist.can_undo),
                (self.redo_action, "Redo", hist and hist.redo_label, hist is not None and hist.can_redo)):
            act.setText(f"&{verb} {label}" if label else f"&{verb}")
            act.setEnabled(bool(can))

    def _compute_busy(self, busy: bool):
        if busy and self.pipeline is not None:
            self.status.setText(f"Computing frame {self.frame}…   (the view shows the previous result)")

    def _computed(self, job):
        """Show a finished computation (on the GUI thread)."""
        if job.pipeline is not self.pipeline:
            return  # a pipeline that was replaced meanwhile
        if job.error is not None:
            if str(job.error) != self.__dict__.get("_last_job_error"):  # the same error on every frame: say it once
                self._last_job_error = str(job.error)
                self.message(f"Error: {job.error}", error=True)
            return
        self._last_job_error = None
        self.data, dt, interactive = job.data, job.seconds, job.interactive
        view_changed = self.follow_view(self.data)  # a view cell, Claude or the console changed pipe.view
        n = self.pipeline.num_frames  # LoadTrajectory changes the frame count
        if self.timeline.slider.maximum() != max(0, n - 1):
            self.timeline.set_num_frames(n)
        reported = self.__dict__.setdefault("_reported_errors", {})
        for m in self.pipeline.modifiers:
            if m.enabled and m.status:
                if reported.get(id(m)) != m.status:  # once per step and error, not on every frame
                    reported[id(m)] = m.status
                    self.message(f"{m.name}: {m.status}", error=True)
            else:
                reported.pop(id(m), None)
        if getattr(self, "_check_bond_limit", False):
            self._check_bond_limit = False
            limit = self.settings["bonds.auto_limit"]
            if getattr(self, "_bonds_auto_off", False) and self.data.count <= limit:
                self.style.bonds_enabled = True  # the previous file was too big; this one gets its bonds back
            self._bonds_auto_off = False
            if self.style.bonds_enabled and self.data.count > limit:
                # bond search and sticks would make a big system slow
                self.style.bonds_enabled, self._bonds_auto_off = False, True
                self.message(f"Bonds off: {self.data.count:,} atoms is above the automatic-bonds limit "
                             f"({limit:,}, Preferences › Atoms & bonds). Turn them on under Bonds.")
        if self.style.bonds_enabled:
            self.style.ensure_bond_pairs(self.data.types)
        self._apply_element_defaults()
        self.panel.set_data(self.data)
        self.display.set_data(self.data, refresh=view_changed)
        self.timeline.set_info(self.data.attributes)   # timestep and time beside the frame number (D63)
        self.viewport.set_data(self.data, interactive=interactive)
        self.follow_view_camera()
        self.follow_view_tabs(self.data)
        self._stale_tabs = {self.inspector, self.plots, *self.extra_plots.values()}
        self._update_bottom_tab()
        for p in self.plot_panels()[1:]:  # view cells: their data comes with the notebook's
            p.set_highlight(self._selected_indices())
        self._push_console()
        dev = (self.device or "cpu").upper()
        if dev == "AUTO":  # show what auto resolved to
            dev = "AUTO (CUDA)" if self._gpu_available() else "AUTO (CPU)"
        self.status.setText(f"N = {self.data.count}   frame {job.frame}/{self.pipeline.num_frames - 1}   "
                            f"pipeline {dt * 1000:.0f} ms   {dev}")
        if self.workspaces.currentIndex() == 1:
            self.render_page.update_code()
        self._plugin_event("data", self.data)

    def _update_bottom_tab(self, *_):
        """Fill the inspector or a plot view with the current frame, only while it is on screen
        (a plot range linked to the viewport follows the frame either way): a hidden histogram
        or particle table cost a redraw on every frame of playback."""
        if self.data is None:
            return
        for tab in list(self._stale_tabs):
            plot = tab is not self.inspector
            if not self.workbench.is_shown(tab) and not (plot and tab._range is not None):
                continue
            self._stale_tabs.discard(tab)
            tab.set_data(self.data)
            if plot:
                tab.set_highlight(self._selected_indices())

    def play_phonon_mode(self, qpoint: int, band: int):
        """Show phonon mode (qpoint, band), e.g. clicked in the band plot, and start playback."""
        if self.pipeline is None:
            return
        mod = next((m for m in self.pipeline.modifiers if isinstance(m, mods.PhononMode)), None)
        if mod is None:
            mod = mods.PhononMode()
            self.pipeline.modifiers.append(mod)
        mod.enabled = True
        mod.qpoint, mod.band = int(qpoint), int(band)
        before = self.data.attributes.get("PhononMode.Supercell") if self.data is not None else None
        self.panel.refresh(select=("mod", mod))
        self.runner.cancel()  # this computes on the GUI thread; don't wait for an older frame
        with pipeline_free(self.pipeline) as free:
            if not free:   # a running cell computes this pipeline: don't freeze until it ends
                self.message(BUSY_MESSAGE, warning=True)
                return
            supercell = self.pipeline.compute(self.frame, errors="skip").attributes.get("PhononMode.Supercell")
        if supercell != before:
            self.viewport.reset_view()  # a new q-point may need a bigger supercell: refit the camera
        self.recompute(wait=True)
        if not self.timeline.play.isChecked() and self.pipeline.num_frames > 1:
            self.timeline.play.setChecked(True)
        a = self.data.attributes if self.data is not None else {}
        if "PhononMode.Frequency" in a:
            q = ", ".join(f"{x:g}" for x in a["PhononMode.q"])
            self.message(f"Phonon mode q = ({q}), band {a['PhononMode.Band']}: {a['PhononMode.Frequency']:.4g} THz "
                         f"({a['PhononMode.Wavenumber']:.4g} cm-1)")

    def _apply_element_defaults(self):
        table = prefs.apply_element_defaults(self.style, self.data, self.settings)
        if table is not None and table.fallback and table.summary() != getattr(self, "_radius_note", None):
            self._radius_note = table.summary()  # say once which types fell back, not on every frame
            self.message(f"{self._radius_note}. Set oxidation states under Particles.")

    def _type_legend_toggled(self, on: bool):
        """The view's type legend shows in the 3D view too, not only in a saved picture (D-entry
        "type legend")."""
        if self.viewport.show_type_legend != on:
            self.viewport.show_type_legend = on
            if self.data is not None:
                self.viewport.redraw()

    def _style_changed(self, write: bool = True):
        """Redraw after the style changed; ``write`` (a user's edit) also writes it into ``pipe.view``
        and the notebook's view cell."""
        if write is True:
            self.write_view()
        if self.data is not None:
            self._apply_element_defaults()  # a new radius preset or oxidation states refill the type radii
        self.viewport.style_combo.blockSignals(True)
        self.viewport.style_combo.setCurrentText(self.style.preset)
        self.viewport.style_combo.blockSignals(False)
        self.viewport.redraw()
        self.display.refresh()  # an edit made in the View tab itself only updates its marks

    # ---------------------------------------------------------------- output
    def _render_call(self, filename, overrides):
        """``render(...)`` of the current frame as the Render page sets it up, as a call that may
        run on another thread (camera and data are taken now)."""
        kw = dict(self.style.scene_kwargs())
        kw.update(self.render_page.render_kwargs())
        kw.update(overrides)
        kw.setdefault("device", self.device)   # the ray tracer runs where analysis does
        text = self.render_page.label_text(self.frame, self.data)
        data, camera = self.data, camera_state(self.viewport.plotter)
        return kw, lambda progress=None: render(data, filename, camera=camera, text=text or None,
                                                progress=progress, **kw)

    def render_image(self, filename=None, return_image=False, **overrides):
        if self.data is None:
            return None
        if not filename:
            filename, chosen = QtWidgets.QFileDialog.getSaveFileName(
                self, "Render image", "render.png", "Images (*.png *.jpg *.tif);;Vector (*.svg *.pdf *.eps)")
            if not filename:
                return None
            from .file_dialogs import suffixed

            filename = suffixed(filename, chosen)
        from ..vector import LargeVectorError

        # a large vector figure stops before drawing and asks (overrides may say 'ignore')
        overrides = {"large_vector": "raise", **overrides}
        while True:
            _kw, call = self._render_call(filename, overrides)
            try:
                with busy(self.message, f"Rendering {os.path.basename(str(filename))}…"):
                    img = call()
                break
            except LargeVectorError as big:
                choice = self.ask_large_vector(big)
            except Exception as exc:
                return self._render_failed(exc)
            if choice is None:
                self.message("Render cancelled")
                return None
            overrides = {**overrides, "large_vector": "ignore"}
            if choice == "raster":
                filename = os.path.splitext(str(filename))[0] + ".png"
                overrides["renderer"] = raster_renderer()
                if self.render_page.renderer_name == "vector":  # the Render page follows the choice
                    self.render_page.set_renderer(overrides["renderer"])
                    self.render_page.output.setText(filename)
        self.message(f"Rendered {filename}")
        return img if return_image else filename

    def ask_large_vector(self, big) -> str | None:
        """Ask before drawing a vector figure of many shapes (``big``: a
        :class:`ewald.vector.LargeVectorError`): 'raster' (render a PNG instead), 'vector' (draw it
        anyway) or None (cancel)."""
        est = big.estimate
        size = f"a {est['bytes'] / 1e6:.0f} MB {est['format'].upper()} file and " if est["bytes"] else ""
        box = QtWidgets.QMessageBox(self)
        box.setObjectName("LargeVectorDialog")
        box.setIcon(QtWidgets.QMessageBox.Warning)
        box.setWindowTitle("Large vector figure")
        box.setText(f"This vector figure draws {est['shapes']:,} shapes.")
        box.setInformativeText(f"Expect {size}about {max(1, round(est['seconds'])):,} s (estimate). "
                               "A PNG of the same view is much smaller and faster.")
        box.setDetailedText(str(big))
        png = box.addButton("Render PNG instead", QtWidgets.QMessageBox.AcceptRole)
        vec = box.addButton(f"Render {est['format'].upper() if est['format'] else 'vector'} anyway",
                            QtWidgets.QMessageBox.DestructiveRole)
        box.addButton(QtWidgets.QMessageBox.Cancel)
        box.setDefaultButton(png)
        box.exec()
        return {png: "raster", vec: "vector"}.get(box.clickedButton())

    def _render_failed(self, exc):
        self.message(f"Render failed: {exc}", error=True)
        QtWidgets.QMessageBox.critical(self, "Render failed", str(exc))
        return None

    @property
    def rendering(self) -> bool:
        """A Render page picture is being ray traced in the background."""
        return self._render_worker is not None

    def wait_render(self, ms: int = 600000):
        """Block until a background render is done (tests, scripts)."""
        if self._render_worker is not None:
            self._render_worker.wait(ms)
            QtWidgets.QApplication.processEvents()

    def render_from_page(self):
        """The Render page's Render button. The ray tracer runs on a worker thread (seconds to
        minutes) while the button shows a spinner; OpenGL and vector output render right here."""
        page = self.render_page
        if self.rendering:
            return
        out = page.output.text() or "render.png"
        if page.is_movie:
            self.export_movie(out)
            return
        if self.data is None:
            return
        kw, call = self._render_call(out, {})
        name = os.path.basename(out)
        if kw.get("renderer") == "raytrace" and RENDER_IN_BACKGROUND:
            page.set_busy("Ray tracing…", cancellable=True)
            self.message(f"Ray tracing {name}…")
            worker = self._render_worker = workers.detach(_RenderWorker(call))  # the window may close first
            worker.progressed.connect(lambda pct: self._render_progress(worker, pct))
            worker.done.connect(lambda img, error: self._page_rendered(out, img, error))
            worker.start()
            return
        page.set_busy("Rendering…")
        try:
            img = self.render_image(out, return_image=True)
        finally:
            page.set_busy("")
        self._show_rendered(img)

    def _render_progress(self, worker, pct):
        if worker is self._render_worker and not worker.cancelled.is_set():
            self.render_page.set_busy(f"Ray tracing… {pct}%", cancellable=True)

    def cancel_render(self):
        """Stop the background ray trace (the Render page's Cancel button)."""
        if self._render_worker is not None:
            self._render_worker.cancel()
            self.render_page.set_busy("Cancelling…")

    def _page_rendered(self, out, img, error):
        if self._render_worker is not None:
            self._render_worker.wait()
        self._render_worker = None
        self.render_page.set_busy("")
        from ..raytrace import RenderCancelled   # here: the ray tracer's module imports numba

        if isinstance(error, RenderCancelled):
            self.message("Ray trace cancelled")
            return
        if error:
            self._render_failed(error)
            return
        self.message(f"Rendered {out}")
        self._show_rendered(img)

    def _show_rendered(self, img):
        page = self.render_page
        if img is not None:
            self.show_preview(img)
            page.show_live(False)
        page.update_code()

    def show_preview(self, img):
        page = self.render_page
        img = np.ascontiguousarray(img)
        fmt = QtGui.QImage.Format_RGBA8888 if img.shape[-1] == 4 else QtGui.QImage.Format_RGB888
        qimg = QtGui.QImage(img.data, img.shape[1], img.shape[0], img.strides[0], fmt).copy()
        page.preview.setPixmap(QtGui.QPixmap.fromImage(qimg).scaled(
            page.preview.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

    def stop_cells(self, timeout: float = 5.0) -> bool:
        """Interrupt the cells running in this window's notebooks and wait up to ``timeout``
        seconds for them to stop (closing the window). False when one still runs (a long call
        into compiled code finishes first)."""
        running = [v for v in self.panel.views() if v.running]
        for view in running:
            view.interrupt()
        return all(view.wait(timeout) for view in running)

    def closeEvent(self, event):
        if self.isVisible() and not self.panel.confirm_discard(title="Quit"):
            event.ignore()
            return
        if self.isVisible() and not self.confirm_stop_pip():
            event.ignore()
            return
        workers.set_closing()              # AI tools on worker threads stop calling into this window
        self.ask_panel.stop_all()          # answers on their way end at their next step
        self.plugins_panel.stop_pip()      # Qt must not destroy a QProcess whose pip/uv still runs
        self.cancel_render()               # a ray trace still running stops after its current rows
        self.wait_render()
        self.stop_cells()                  # a running cell holds the pipeline the compute worker waits for
        finish_orphans()                   # an open or SSH call the user cancelled
        prefs.save_layout(self, self.settings)
        for view in self.panel.views():
            if view.notebook.kernel is not None:
                view.notebook.kernel.shutdown()
        self.timeline.timer.stop()
        self.live_reload.timer.stop()
        self.runner.shutdown()
        if self.viewport.view_built:
            self.viewport.plotter.close()  # release the VTK/OpenGL context before Qt tears down
            getattr(self.viewport, "release_gl", lambda: None)()  # and pyvistaqt's wrappers of it
        km = getattr(self.console, "kernel_manager", None) if self.console.built else None
        if km is not None:
            with contextlib.suppress(ValueError):
                self.console.shell.events.unregister("post_execute", self.console.on_execute)
            self.console.kernel_client.stop_channels()
            km.shutdown_kernel()
        super().closeEvent(event)

def make_viewport(style, choice: str | None = None) -> Viewport:
    """The VTK viewport, or the OpenGL 1.x one for SSH X11 forwarding (see ``viewport_backend``)."""
    from . import viewport_backend

    if viewport_backend(choice) == "legacy-gl":
        from .legacy_viewport import LegacyViewport

        return LegacyViewport(style)
    return Viewport(style)


def show(pipeline=None, device=None, block: bool = True):
    """Open the viewer on an existing Pipeline (from a script or Jupyter with %gui qt)."""
    app = _app()
    win = MainWindow(pipeline, device=device)
    win.show()
    if block and not _in_ipython_qt_loop():
        app.exec()
    return win


def _in_ipython_qt_loop():
    try:
        ip = get_ipython()  # noqa: F821
        return getattr(ip, "active_eventloop", None) in ("qt", "qt5", "qt6")
    except NameError:
        return False


def start_freeze_watch(win):
    """Write a freeze's thread stacks to freezes.log (Preferences › General › Report freezes after)."""
    from .freeze_watch import FreezeWatch, machine_context

    try:
        watch = FreezeWatch(win.settings["general.freeze_report"], context=lambda: machine_context(win), parent=win)
        watch.froze.connect(lambda s, path: win.message(
            f"EWALD did not respond for {s:.0f} s; what it was doing is in {path} (Help › Freeze log)", warning=True))
        return watch.start()
    except Exception as exc:  # an unwritable settings folder must not stop the GUI
        print(f"ewald-gui: freeze report off ({exc})", file=sys.stderr)
        return None


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="ewald-gui", description="EWALD desktop GUI (Extensible Workbench for Atomic Lattices & Dynamics)")
    ap.add_argument("file", nargs="*", help="files, notebooks or sessions to open")
    ap.add_argument("--type-map", default=None, help="LAMMPS types, e.g. 1=Cu,2=Zr")
    ap.add_argument("--device", default=None, help="cpu, cuda or auto")
    args = ap.parse_args(strip_psn(sys.argv[1:] if argv is None else argv))
    app = _app()
    from . import first_run

    if first_run.cold:   # after an install or update: numba compiles in another Python meanwhile
        from .compute import start_child_compile

        start_child_compile()
    from . import viewport_backend
    from .. import settings as settings_mod

    if viewport_backend(settings_mod.load()["viewport.backend"]) == "vtk":
        from .viewport import preload_view_modules

        preload_view_modules()   # while the main window is built (seconds on a cold Windows start)
    win = MainWindow(device=args.device)
    kw = {"type_map": dict(p.split("=") for p in args.type_map.split(","))} if args.type_map else {}
    from . import links

    for path in args.file:
        if not is_deep_link(path):
            win.open_any(path, ask_types=False, **kw)
    win.show()
    win._link_server = links.LinkServer(win.open_from_os, win)   # links from later ewald-gui starts
    for path in args.file:
        if is_deep_link(path):
            QtCore.QTimer.singleShot(0, lambda path=path: win.open_from_os(path))
    from . import first_run

    first_run.finish(win)
    watch = start_freeze_watch(win)
    code = app.exec()
    if watch is not None:
        watch.stop()
    from . import workers

    if not workers.wait_all():   # a catalog read or file load still running would crash the exit
        # a thread still running (an SSH connect that cannot be interrupted, a cell in compiled
        # code) would be destroyed under its feet at interpreter exit, which crashes on Windows:
        # leave without tearing anything down; settings and layout were saved on close
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    return code


if __name__ == "__main__":
    sys.exit(main())
