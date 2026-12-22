"""Opening files and examples, export, movies and sessions in the main window."""
from __future__ import annotations

import os

from PySide6 import QtCore, QtWidgets

from .. import examples
from .. import modifiers as mods
from .. import plugins
from ..deeplink import is_deep_link
from ..fileops import describe_error
from ..io import import_file
from ..io.remote import is_remote
from ..render import camera_state
from .busy import Cancelled, busy, wait_for
from .file_dialogs import suffixed
from .welcome import add_recent


def _format_label(plugin) -> str:
    """Short name of a reader for its open-dialog filter: the description up to its details."""
    if plugin.name == "ase":
        return "POSCAR/CONTCAR and other formats via ASE"
    text = plugin.description or plugin.name
    for stop in (":", ";", " (", ", lazy", ", needs", ", one row", ", fixed"):
        text = text.split(stop)[0]
    return text.strip() or plugin.name


def _any_case(patterns) -> list[str]:
    """Each pattern as written plus lower- and upper-case copies: Qt's dialog matches case on
    Linux but not on Windows or macOS, so ``*.cif`` alone would hide ``X.CIF`` on Linux only."""
    return list(dict.fromkeys(v for p in patterns for v in (p, p.lower(), p.upper())))


def open_filters() -> list[str]:
    """Open-dialog filters from the reader registry (built-in formats and plugins): first every
    supported file at once (extensionless VASP names such as POSCAR or XDATCAR included), then
    the groups, one filter per format, and all files."""
    from .. import plugins

    notebooks = ["*.ewd", "*.ipynb", "*.py", "*.ewald"]
    data = _any_case(plugins.file_patterns())
    out = [f"All supported files ({' '.join(data + [p for p in notebooks if p not in data])})"]
    for label, category in (("Simulation files", "structure"), ("Volumetric data", "volumetric")):
        if patterns := plugins.file_patterns(category):
            out.append(f"{label} ({' '.join(_any_case(patterns))})")
    out += ["Notebooks (*.ewd *.ipynb *.py)", "Sessions (*.ewald)"]
    per_format = {}
    for plugin in sorted(plugins.readers().values(), key=lambda p: (p.priority is None, p.priority or 0)):
        if plugin.patterns and not plugin.schemes:
            patterns = per_format.setdefault(_format_label(plugin), [])
            patterns += [p for p in plugin.patterns if p not in patterns]
    out += [f"{label} ({' '.join(_any_case(patterns))})" for label, patterns in
            sorted(per_format.items(), key=lambda item: (item[0].startswith("POSCAR"), item[0].lower()))]
    return out + ["All files (*)"]


def file_filter() -> str:
    """The open-dialog filter string; "All supported files" comes first and is the default."""
    return ";;".join(open_filters())


SESSION_FILTER = "ewald session (*.ewald)"
NOTEBOOK_FILTERS = {".ewd": "EWALD notebook with results and data (*.ewd)",
                    ".ipynb": "Jupyter notebook (*.ipynb)", ".py": "Python script, code only (*.py)"}
NOTEBOOK_FILTER = ";;".join(NOTEBOOK_FILTERS.values())
NOTEBOOK_EXTENSIONS = tuple(NOTEBOOK_FILTERS)


def save_filters() -> list[tuple[str, str | None]]:
    """Save-dialog filters from the writer registry: (filter text, writer name or None)."""
    from .. import plugins

    out = []
    for plugin in sorted(plugins.writers().values(), key=lambda p: (p.priority is None, p.priority or 0)):
        if plugin.patterns:
            out.append((f"{plugin.description} ({' '.join(plugin.patterns)})", plugin.name))
    return out + [("All files, format from the name (*)", None)]


def _is_neb(path) -> bool:
    from ..io import is_neb

    return is_neb(path)


def _has_phonon_modes(pipe) -> bool:
    try:
        return "Phonon Modes" in pipe.source_frame(0).attributes
    except Exception:
        return False


def _join_note(source) -> str:
    """What joining on Timestep left out, for the status bar: restarts inside a dump and frames
    of earlier runs that a later file or run replaced."""
    restarts = getattr(source, "restarts", None) or []
    dropped = sum(total - used for _, used, total in getattr(source, "segments", None) or [])
    if not dropped:
        return ""
    where = f", {len(restarts)} restart(s) inside a file" if restarts else ""
    return (f" (joined on Timestep{where}: {dropped} frame(s) of earlier runs replaced by later ones; "
            "join='concat' keeps them)")


class FilesMixin:
    """Part of :class:`ewald.gui.app.MainWindow`."""

    # ---------------------------------------------------------------- pipeline / data
    def open_file(self, path, **kwargs):
        """Open a data file, or a list of files as one trajectory (``import_file([...])``)."""
        several = isinstance(path, (list, tuple))
        first = str(path[0]) if several else str(path)
        name = os.path.basename(first) + (f" + {len(path) - 1} more" if several and len(path) > 1 else "")
        remote = is_remote(first)     # host:/path, ssh:// (never a C:\ drive)
        text = f"{'Downloading' if remote else 'Opening'} {name}…"
        try:
            pipe = wait_for(lambda: import_file(path, **kwargs), text, self, say=self.message)
        except Cancelled:
            self.message(f"Cancelled opening {path}")
            return None
        except Exception as exc:
            text = describe_error(exc, path)
            self.message(f"Load failed: {path}: {text}", error=True)
            QtWidgets.QMessageBox.critical(self, "Load failed", f"{path}\n\n{text}")
            return None
        if not remote:
            self._read_run_info(pipe, name)
        if _has_phonon_modes(pipe) and not any(isinstance(m, mods.PhononMode) for m in pipe.modifiers):
            pipe.modifiers.append(mods.PhononMode())  # a phonon file opens playing a mode
        self._check_bond_limit = True
        self.style.bond_pairs.clear()  # a new structure gets its own VESTA bond table
        self.set_pipeline(pipe)
        self.setWindowTitle(f"EWALD — {name}")
        self.message(f"Loaded {name if several else path}: {pipe.num_frames} frame(s){_join_note(pipe.source)}")
        if not several:   # the recent list reopens one path
            add_recent(path)
        return pipe

    def _read_run_info(self, pipe, name: str):
        """Read a local run's input files (INCAR, in.lammps, logs) and frame timing on a worker, so
        the new notebook's check_run cell finds them cached instead of reading on the GUI thread.
        Files on an SSH host get no such cell (``notebook_panel._may_check_here``). Cancel opens
        the file without it."""
        from ..runinfo import RunInfo, run_info

        def read():
            try:
                run_info(pipe)
            except Exception:  # noqa: BLE001 - never stop a file from opening
                pipe._run_info = RunInfo()

        try:
            wait_for(read, f"Reading the run files of {name}…", self, say=self.message)
        except Cancelled:
            pipe._run_info = RunInfo()   # no check cell; check_run(pipe, refresh=True) reads them later
            self.message(f"Skipped reading the run files of {name}")

    def open_dialog(self):
        """File › Open: one file, or several (notebooks open in tabs, data files as one trajectory).
        The dialog's Frames field opens only some frames of a trajectory (``load(frames=)``)."""
        from . import open_dialog

        chosen = open_dialog.ask_open(self, file_filter())
        if not chosen:
            return
        paths, frames = chosen
        if len(paths) == 1:
            self.open_any(paths[0], frames=frames)
        elif paths:
            self.open_dropped(paths, frames=frames)

    def open_any(self, path, ask_types: bool = True, frames=None, **kwargs):
        """A session, a notebook (.ewd, .ipynb, .py) or a data file; ``frames`` (``load(frames=)``)
        keeps some frames of a data file and is ignored for sessions and notebooks."""
        from ..session import is_session_file
        if frames is not None:
            kwargs["frames"] = frames
        if is_session_file(path):
            self.load_session(path)
        elif str(path).lower().endswith(NOTEBOOK_EXTENSIONS) and os.path.isfile(path):
            self.open_notebook(path)
        elif not kwargs and (run := self._neb_run_to_open(path)):
            self.open_neb(run)
        elif not ask_types or set(kwargs) - {"frames"}:
            self.open_file(path, **kwargs)
        else:
            self._open_asking_types(path, **kwargs)

    def _neb_run_to_open(self, path) -> str | None:
        """The NEB run folder to open instead of ``path`` when it is one image of a NEB
        (``03/OUTCAR``, ``dump.neb.3``) and the user wants the whole band."""
        from ..io import neb_run_of

        run = neb_run_of(path) if "://" not in str(path) else None
        if run is None:
            return None
        answer = QtWidgets.QMessageBox.question(
            self, "NEB run", f"{os.path.basename(str(path))} is one image of the NEB run in\n{run}\n\n"
            "Open the whole band (one frame per image, with the energy profile)?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.Yes)
        return run if answer == QtWidgets.QMessageBox.Yes else None

    # ---------------------------------------------------------------- drag and drop
    def dragEnterEvent(self, event):
        """Files and folders (a NEB run folder, for one) can be dropped on the window."""
        if any(u.isLocalFile() for u in event.mimeData().urls()):
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event):
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if not paths:
            return super().dropEvent(event)
        event.acceptProposedAction()
        # open after the drop returns, so the source app is not blocked by dialogs
        QtCore.QTimer.singleShot(0, self, lambda: self.open_dropped(paths))

    def open_dropped(self, paths, frames=None):
        """Open dropped (or several chosen) paths: notebooks each in a tab; several data files
        as one trajectory (``load([...], join=...)``), after a dialog that shows them in natural
        order (``dump.200`` before ``dump.1000``) to reorder and asks how to join them
        (segments of a restarted run on their Timestep, or every frame); otherwise the first
        data file or folder."""
        from ..io.base import natural_key
        from ..session import is_session_file

        notebooks = [p for p in paths if str(p).lower().endswith(NOTEBOOK_EXTENSIONS) and os.path.isfile(p)]
        for p in notebooks:
            self.open_notebook(p)
        rest = [p for p in paths if p not in notebooks]
        files = [p for p in rest if os.path.isfile(p) and not is_session_file(p)]
        if len(files) > 1 and len(files) == len(rest):
            from .join_dialog import ask_join

            chosen = ask_join(self, sorted(files, key=natural_key))
            if chosen is not None:
                self._open_asking_types(chosen[0], join=chosen[1],
                                        **({} if frames is None else {"frames": frames}))
        elif rest:
            if os.path.isdir(rest[0]) and _is_neb(rest[0]):
                self.open_neb(rest[0])
            elif os.path.isdir(rest[0]):   # a folder of calculations: one notebook, a load() per step
                self.open_workflow(rest[0])
            else:
                self.open_any(rest[0], frames=frames)

    # ---------------------------------------------------------------- notebooks
    def open_notebook(self, path, run: bool | None = None):
        """Open a notebook (``.ewd``, ``.ipynb`` or ``.py``) in a new tab. By default nothing runs
        (``python.run_notebooks`` "never"): the tab shows the cells and the results saved in the
        file, with a Run all bar. "ask" asks every time; "always" runs a notebook you saved or
        trusted before (the same bytes, :func:`ewald.trust.is_trusted_file`) at once. A file you
        have not trusted never runs without asking, and otherwise opens restricted; an ``.ewd``'s
        plugins load only once it is trusted."""
        from ..trust import is_trusted_file

        trusted = is_trusted_file(path)
        if run is None:
            policy = self.settings["python.run_notebooks"]
            run = (False if policy == "never" else True if trusted and policy == "always"
                   else self._ask_trust(path, trusted))
        try:
            view = self.panel.open_notebook(path, run=run, trusted=trusted)
        except Exception as exc:
            text = describe_error(exc, path)
            self.message(f"Open failed: {path}: {text}", error=True)
            QtWidgets.QMessageBox.critical(self, "Open failed", f"{path}\n\n{text}")
            return None
        nb = view.notebook
        for w in nb.warnings:
            self.message(w, error=True)
        self._apply_notebook_state(nb.state)
        self.notebook_dock.show()
        self.setWindowTitle(f"EWALD — {os.path.basename(str(path))}")
        note = "" if run else (" (restricted: shows saved results; Run all asks to trust it)" if nb.restricted
                               else " (not run: Notebook › Run all)")
        self.message(f"Opened notebook {path}{note}")
        add_recent(path)
        return view

    def _ask_trust(self, path, trusted: bool = False) -> bool:
        """Ask before running a notebook; for an ``.ewd`` also name the plugins it carries."""
        if trusted:
            return QtWidgets.QMessageBox.question(
                self, "Run notebook", f"Run the cells of {os.path.basename(str(path))} now?\n\n"
                "No shows the results saved in the file; Run all runs it later.") == QtWidgets.QMessageBox.Yes
        extra = ""
        if str(path).lower().endswith(".ewd"):
            from ..notebook_io import read_manifest

            try:
                carried = [p.get("name") or p.get("id") for p in read_manifest(path).get("plugins", []) if p.get("file")]
            except Exception:  # noqa: BLE001 - the open itself reports a broken file
                carried = []
            if carried:
                extra = "\n\nIt carries plugins, which load when you agree: " + ", ".join(carried)
        return QtWidgets.QMessageBox.question(
            self, "Run notebook", f"Run the cells of {os.path.basename(str(path))} now?\n\n"
            "A notebook is Python code: run it only if you trust it." + extra) == QtWidgets.QMessageBox.Yes

    def _apply_notebook_state(self, state: dict):
        """The viewer state a notebook file saved: style, frame, camera and render settings."""
        if not state:
            return
        if state.get("render"):
            self.render_page.set_state(state["render"])
        for k, v in (state.get("style") or {}).items():
            if k in self.style.__dataclass_fields__:
                setattr(self.style, k, list(map(list, v)) if k == "bond_pairs" else v)
        if self.pipeline is not None and state.get("frame"):
            self.timeline._set(min(int(state["frame"]), self.pipeline.num_frames - 1))
        if state.get("camera") and self.pipeline is not None:
            from ..render import apply_camera_state

            apply_camera_state(self.viewport.plotter, state["camera"])
            self.viewport.render()
        self._style_changed(write=False)

    def notebook_state(self) -> dict:
        """What a notebook file keeps of the viewer: style, frame, camera and render settings."""
        state = {"style": self.style.to_dict(), "frame": int(self.frame), "render": self.render_page.state()}
        if self.pipeline is not None:
            state["camera"] = camera_state(self.viewport.plotter)
        return state

    def _notebook_switched(self, old, new):
        """Each notebook tab keeps its own render settings and AI chat: the page and the chat side bar
        follow the current tab."""
        if getattr(self, "ask_panel", None) is not None:
            self.ask_panel.sync(alive=[v.notebook for v in self.panel.views()])
        if getattr(self, "render_page", None) is None:
            return
        if old is not None:
            old.state["render"] = self.render_page.state()
        if new is not None and new.state.get("render"):
            self.render_page.set_state(new.state["render"])
        if new is None and not self.panel.views():
            self.clear_pipeline()

    def save_notebook(self, ask: bool = False):
        """Save the current notebook (asks for a name the first time). The extension picks the
        format: ``.ewd`` (default: code, results, figures, small data files and plugins), ``.ipynb``
        (code and results) or ``.py`` (code)."""
        nb = self.panel.notebook
        if nb is None:
            return None
        path = nb.path
        if ask or not path:
            ext = os.path.splitext(path or "")[1].lower() if path else ".ewd"
            stem = os.path.splitext(path)[0] if path else os.path.join(
                os.path.dirname(self.session_path or "") or os.getcwd(), nb.name.replace(" ", "_"))
            path, chosen = QtWidgets.QFileDialog.getSaveFileName(
                self, "Save notebook", stem + ext, NOTEBOOK_FILTER, NOTEBOOK_FILTERS.get(ext, ""))
            if not path:
                return None
            if not path.lower().endswith(NOTEBOOK_EXTENSIONS):
                path += next((e for e, f in NOTEBOOK_FILTERS.items() if f == chosen), ".ewd")
        nb.state = self.notebook_state()
        options = {}
        if path.lower().endswith(".ewd"):
            options = {"figures": bool(self.settings["python.save_figures"]),
                       "data_limit_mb": float(self.settings["python.bundle_data_mb"])}
        try:
            self.panel.save(path, **options)
        except OSError as exc:
            QtWidgets.QMessageBox.critical(self, "Save failed", f"{path}\n\n{describe_error(exc, path, 'save')}")
            return None
        self.message(f"Saved notebook {path}")
        return path

    def open_neb_dialog(self):
        """A VASP NEB folder (00 .. NN) or a LAMMPS NEB run folder, one frame per image."""
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Load NEB folder")
        if path:
            self.open_neb(path)

    def open_workflow_dialog(self):
        """A folder of calculations (relax, NEB, MD restarts, phonopy...) as one notebook."""
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Open workflow folder")
        if path:
            self.open_workflow(path)

    def open_neb(self, path):
        """Open a NEB run folder and show its energy profile in the Plots tab."""
        pipe = self.open_file(path)
        if pipe is not None:
            self.workbench.show(self.plots)
        return pipe

    def open_example(self, name):
        """Open one of the shipped example files (File › Open example)."""
        return self.open_file(str(examples.path(name)))

    def location_schemes(self) -> list[str]:
        """URI schemes the installed readers serve (``aiida``, ``simagent``, ...), for Open location."""
        return sorted({s for p in plugins.readers().values() for s in p.schemes})

    def open_location_dialog(self, text: str | None = None):
        """File › Open from › Location: a path or address typed in, ``host:/path`` over SSH or a plugin
        scheme such as ``simagent:1234`` (the same strings ``load()`` takes)."""
        if text is None:
            schemes = self.location_schemes()
            hint = ("A file path, host:/path over SSH"
                    + (", or " + ", ".join(f"{s}:…" for s in schemes) if schemes else "")
                    + "\n(the same text load() takes in a notebook cell)")
            text, ok = QtWidgets.QInputDialog.getText(self, "Open location", hint,
                                                      text=getattr(self, "_last_location", ""))
            if not ok:
                return None
        text = text.strip()
        if not text:
            return None
        self._last_location = text
        if plugins.path_scheme(text) in self.location_schemes():
            wf = self._workflow_at(text)
            if wf is Cancelled:
                return None
            if wf is not None:               # a WorkGraph: every step, as the Workflows side bar opens it
                return self.open_workflow(wf)
            return self.open_file(text)      # not a file: no type questions, no NEB lookup
        self.open_any(text)
        return self.pipeline

    def _workflow_at(self, text: str):
        """The workflow an installed workflow source describes at ``text`` (``simagent:1234``),
        so a link or Open location gives the whole run rather than the one result the reader
        loads (a work-function WorkGraph opened as its bulk step). ``None`` when no source has the
        scheme, ``text`` names a step or file inside a run (``simagent:1234/scf``), or the source
        does not describe it as steps (a single calculation); :class:`Cancelled` when the user
        cancelled the read."""
        from .. import workflow as wf_module

        ident = text.split(":", 1)[1] if ":" in text else ""
        if not ident or "/" in ident or wf_module.source_for(text) is None:
            return None              # nothing to ask a server about
        try:
            return wait_for(lambda: wf_module.workflow_at(text), "Reading the workflow…", self, say=self.message)
        except Cancelled:
            self.message(f"Cancelled opening {text}")
            return Cancelled

    def open_from_os(self, path):
        """A file or ``ewald://`` link the OS hands over (argv, Finder, a browser, a later
        ``ewald-gui`` start): links ask first and open only reader locations (:mod:`.links`)."""
        if is_deep_link(path):
            from .links import open_link

            return open_link(self, path)
        return self.open_any(path)

    def open_workflow(self, workflow):
        """Open a workflow (a :class:`ewald.workflow.Workflow`, or a path such as
        ``simagent:1234`` that an installed workflow source describes) as one notebook: one
        cell loads every step (a variable each) and sets ``pipe`` to its main result (:func:`ewald.workflow.notebook_text`).
        The notebook is ewald's own text, so it runs at once."""
        from .. import workflow as wf_module
        from ..notebook import Notebook

        def read():
            wf = workflow if isinstance(workflow, wf_module.Workflow) else wf_module.describe(str(workflow))
            return wf, wf_module.notebook_text(wf)

        try:   # a workflow source asks a server or an SSH host: on a worker, with Cancel
            wf, text = wait_for(read, "Reading the workflow…", self, say=self.message)
        except Cancelled:
            self.message(f"Cancelled opening {workflow}")
            return None
        except Exception as exc:
            self.message(f"Open failed: {workflow}: {exc}", error=True)
            QtWidgets.QMessageBox.critical(self, "Open failed", f"{workflow}\n\n{exc}")
            return None
        if wf.source == "folders":
            from ..workflow_folder import add_recent_folder

            add_recent_folder(wf.work_dir or wf.id)
        nb = Notebook.from_py(text, name=wf.label or wf.kind or wf.name or "Workflow")
        panel = self.panel
        blank = panel.view if panel.view is not None and panel._is_blank(panel.view) else None
        view = panel.add_notebook(nb)
        if blank is not None:       # an untouched empty tab gives way, as when a file opens
            panel.tabs.removeTab(panel.tabs.indexOf(blank))
            blank.deleteLater()
        view.trust(ask=False)
        with busy(self.message, f"Loading {sum(1 for c in nb.cells if 'load(' in c.source)} result(s)…"):
            view.run_all()
        self.notebook_dock.show()
        self.message(f"Opened {wf.title} as a notebook")
        return view

    def open_remote_dialog(self):
        from .remote_dialog import RemoteFileDialog

        dlg = RemoteFileDialog(self)
        if dlg.exec() and dlg.url:
            self._open_asking_types(dlg.url)
        return dlg

    def show_remotes(self):
        """Show the Remotes side bar (saved SSH computers and their files)."""
        self._show_side_bar(self.remotes_dock)
        self.remotes_panel.list.setFocus()

    def _open_asking_types(self, path, **kwargs):
        """Open ``path`` after each simulation code's ``open_options`` (:mod:`ewald.codes`) had its
        say, e.g. LAMMPS asking for a type -> element map."""
        from .. import codes

        first = path[0] if isinstance(path, list) else path

        def ask(title, label, text):
            got, ok = QtWidgets.QInputDialog.getText(self, title, label, text=text)
            return got if ok else None

        for code in codes.codes().values():
            hook = code.hook("open_options")
            if hook is None:
                continue
            try:
                extra = hook(first, self.settings, ask) or {}
            except ValueError as exc:   # e.g. a type map typed wrong
                QtWidgets.QMessageBox.warning(self, code.title, str(exc))
                extra = {}
            for k, v in extra.items():
                kwargs.setdefault(k, v)
        self.open_file(path, **kwargs)

    def export_dialog(self):
        if self.pipeline is None:
            return
        from .. import plugins
        from ..io import export_file

        filters = save_filters()
        path, chosen = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export data", "export.extxyz", ";;".join(f for f, _ in filters))
        if not path:
            return
        path = suffixed(path, chosen)
        fmt = dict(filters).get(chosen)
        writer = plugins.find_writer(path, fmt)
        all_frames = False
        n = self.pipeline.num_frames
        if writer.multi_frame and n > 1:
            answer = QtWidgets.QMessageBox.question(
                self, "Export trajectory", f"{writer.description}\n\nExport all {n} frames? "
                "(No exports only the current frame.)",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No | QtWidgets.QMessageBox.Cancel)
            if answer == QtWidgets.QMessageBox.Cancel:
                return
            all_frames = answer == QtWidgets.QMessageBox.Yes
        source = self.pipeline if all_frames else self.data
        try:
            # on a worker with Cancel: all frames of a big trajectory take a while, and a running
            # cell holds the pipeline until it ends
            wait_for(lambda: export_file(source, path, format=fmt), f"Writing {os.path.basename(path)}…",
                     self, say=self.message)
        except Cancelled:
            self.message(f"Stopped waiting for {path}; it is still written in the background", warning=True)
            return
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Export failed", f"{path}\n\n{exc}")
            return
        self.message(f"Exported {path} ({writer.name})")

    def export_movie(self, path=None):
        if self.pipeline is None:
            return
        if not path:
            from .render_page import MOVIE_FORMATS

            ext = MOVIE_FORMATS.get(self.render_page.movie_format.currentText(), ".mp4")
            path, chosen = QtWidgets.QFileDialog.getSaveFileName(
                self, "Export movie", "movie" + ext, "Movies (*.mp4 *.gif *.avi *.mov);;PNG sequence (*.png)")
            if not path:
                return
            path = suffixed(path, chosen)
        path = self._movie_encoder_ready(path)
        if not path:
            return None
        from ..render import render_animation

        page = self.render_page
        kw = dict(self.style.scene_kwargs())
        kw.update(page.render_kwargs(movie=True))
        w, h = kw.pop("size")
        frames = range(0, self.pipeline.num_frames, self.timeline.stride.value())
        from .compute import BUSY_MESSAGE, pipeline_free

        with pipeline_free(self.pipeline) as free:   # frames are computed here, on the GUI thread
            if not free:
                self.message(BUSY_MESSAGE, warning=True)
                return None
        dlg = QtWidgets.QProgressDialog(f"Rendering {os.path.basename(path)}…", "Cancel", 0, len(frames), self)
        dlg.setWindowModality(QtCore.Qt.WindowModal)
        dlg.setMinimumDuration(0)

        def progress(i, n):
            dlg.setValue(i)
            QtWidgets.QApplication.processEvents()
            return not dlg.wasCanceled()

        try:
            n = render_animation(self.pipeline, path, frames=frames, fps=self.timeline.fps.value(),
                                 device=self.device, size=(w // 2 * 2, h // 2 * 2),
                                 camera=camera_state(self.viewport.plotter), text=page.text.text() or None,
                                 time_per_frame=page.time_per_frame.value(), progress=progress, **kw)
        except Exception as exc:
            self.message(f"Movie export failed: {exc}", error=True)
            QtWidgets.QMessageBox.critical(self, "Movie export failed", str(exc))
            return None
        finally:
            dlg.close()
        self.message(f"Wrote {path} ({n} frames)")
        return path

    def _movie_encoder_ready(self, path):
        """``path``, or a .gif instead, or None: video containers need ffmpeg, which the standalone
        app installs on demand (an optional component, like GPU compute); offer that here."""
        from .. import movie, settings as settings_mod

        ext = os.path.splitext(path)[1].lower()
        if ext not in movie.VIDEO_CODECS or movie.ffmpeg_executable() is not None:
            return path
        reqs = settings_mod.installable("imageio_ffmpeg")
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Question, "Movie export needs ffmpeg",
                                    f"{ext[1:].upper()} movies are encoded with ffmpeg, which is not installed here. "
                                    "Install it now (an optional component, about 40 MB to download), or save a GIF instead?",
                                    parent=self)
        install = box.addButton("Install ffmpeg", QtWidgets.QMessageBox.AcceptRole) if reqs else None
        gif = box.addButton("Save as GIF", QtWidgets.QMessageBox.ActionRole)
        box.addButton(QtWidgets.QMessageBox.Cancel)
        box.exec()
        if install is not None and box.clickedButton() is install:
            self.install_packages(reqs)
            self.message("Installing ffmpeg; export the movie again when pip is done")
            return None
        if box.clickedButton() is gif:
            return os.path.splitext(path)[0] + ".gif"
        return None

    # ---------------------------------------------------------------- sessions
    def save_session(self, path=None, ask=False):
        """Save pipeline, style, camera and Render settings to an .ewald file."""
        if self.pipeline is None:
            return None
        path = path or (None if ask else self.session_path)
        if not path:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save session", "session.ewald", SESSION_FILTER)
            if not path:
                return None
            path = suffixed(path, SESSION_FILTER)
        from ..session import save_session

        try:
            save_session(path, self.pipeline, frame=self.frame, camera=camera_state(self.viewport.plotter),
                         style=self.style, render=self.render_page.state(), device=self.device)
        except (TypeError, OSError) as exc:
            self.message(f"Save failed: {exc}", error=True)
            QtWidgets.QMessageBox.critical(self, "Save session failed", str(exc))
            return None
        self.session_path = path
        self.setWindowTitle(f"EWALD — {os.path.basename(path)}")
        self.message(f"Saved session {path}")
        return path

    def load_session_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load session", "", SESSION_FILTER + ";;All files (*)")
        if path:
            self.load_session(path)

    def load_session(self, path, allow_code=None):
        """Restore a session. Python modifiers run only after the user agrees (or ``allow_code=True``)."""
        import warnings

        from ..session import code_warnings, load_session

        if allow_code is None:
            try:
                code = code_warnings(path)   # nested steps too, and PLUMED inputs that load a library
            except (OSError, ValueError):
                code = []
            shown = "\n".join("• " + w.replace(" (allow_code=False)", "").replace("; modifier disabled", "")
                              for w in code[:8])
            allow_code = bool(code) and QtWidgets.QMessageBox.question(
                self, "Python code in session",
                "This session contains steps that run code or load libraries:\n\n" + shown
                + ("\n…" if len(code) > 8 else "") + "\n\nRun them? Only answer Yes for sessions you "
                "trust; otherwise they are loaded disabled.") == QtWidgets.QMessageBox.Yes
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s = load_session(path, allow_code=bool(allow_code))
        except Exception as exc:
            text = describe_error(exc, path)
            self.message(f"Session load failed: {path}: {text}", error=True)
            QtWidgets.QMessageBox.critical(self, "Load session failed", f"{path}\n\n{text}")
            return None
        for w in s.warnings:
            self.message(w, error=True)
        if s.style:
            self.style._pref_filled = {}
            for k, v in s.style.items():  # in place: viewport, panel and console share this object
                if k in self.style.__dataclass_fields__:
                    setattr(self.style, k, list(map(list, v)) if k == "bond_pairs" else v)
            self._keep_style = True   # the session's style, not the defaults a new notebook starts from
        if s.device:
            self.device = s.device
        self.set_pipeline(s.pipeline)
        if s.frame:
            self.timeline._set(min(s.frame, s.pipeline.num_frames - 1))
        if s.camera:
            from ..render import apply_camera_state

            apply_camera_state(self.viewport.plotter, s.camera)
            self.viewport.render()
        self.render_page.set_state(s.render)
        self._style_changed(write=False)
        self.session_path = path
        self.setWindowTitle(f"ewald — {os.path.basename(path)}")
        self.message(f"Loaded session {path}")
        return s
