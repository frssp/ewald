"""Preferences dialog (Edit › Preferences, Ctrl+,): OVITO-style page list + VESTA element table.

Design: /design/settings-menu.md. Rows are generated from ``ewald.settings.OPTIONS`` and
grouped into sections by ``LAYOUT``; the Codes page has one section per simulation code of
:mod:`ewald.codes` (VASP, LAMMPS and plugins' codes) with that code's own options; ``apply_settings`` pushes a Settings object into a
running MainWindow.
"""
from __future__ import annotations

import os

from PySide6 import QtCore, QtGui, QtWidgets

from .. import settings as settings_mod
from ..settings import PAGE_ALIASES, PAGES, Settings, all_options, option
from . import header, theme
from .element_table import ElementTable  # noqa: F401 (imported from here by callers)
from .pref_widgets import Toggle, _ColorButton, _PathEdit, _ProfileBox, _chevron, _icon, _restyle
from .pref_ai import AIPage
from .pref_codes import CodesPage
from .pref_plotstyle import PlotStylePage
from .prefs_apply import (apply_element_defaults, apply_settings, layout_path, restore_layout,  # noqa: F401
                          run_startup_script, save_layout)
from .theme import TOKENS

_CHOICE_LABELS = {"auto": "Auto", "coarse": "Always coarse", "full": "Always full", "ortho": "Orthographic", "persp": "Perspective", "raytrace": "Ray tracing (AO + shadows)",
                  "opengl": "OpenGL (fast preview)", "iso": "Isometric", "x": "Along +x", "y": "Along +y",
                  "z": "Along +z (top)", "front": "Front (−y)", "ask": "Ask when opening", "never": "Never",
                  "covalent": "Covalent", "vdW": "van der Waals", "white": "White", "black": "Black",
                  "transparent": "Transparent", "viewport": "Same as viewport",
                  "claude-opus-5-5": "Claude Opus 5.5", "claude-sonnet-5-5": "Claude Sonnet 5.5 (faster)",
                  "claude-haiku-5-5": "Claude Haiku 5.5 (fastest)",
                  "claude-fable-5-1": "Claude Fable 5.1 (most capable)", "low": "Low", "medium": "Medium",
                  "high": "High", "xhigh": "Extra high", "max": "Max"}

# page -> (subtitle, [(section, [option keys])])
LAYOUT = {
    "General": ("Startup behaviour and file handling.", [
        ("Startup", ["general.startup_workspace", "general.restore_layout"]),
        ("Appearance", ["general.ui_theme", "general.font_size", "general.toolbar_style", "general.activity_hidden"]),
        ("Running jobs", ["general.live_reload", "general.live_reload_interval"]),
        ("Links from web pages", ["general.confirm_links", "general.register_links"]),
        ("Help", ["general.docs_url", "general.freeze_report"]),
        ("Updates", ["general.update_channel", "general.check_updates"])]),
    "Codes": ("Simulation codes EWALD reads: their files, formats and settings. Plugins add more codes.", []),
    "3D view": ("Defaults for the interactive structure view.", [
        ("View", ["viewport.follow_theme", "viewport.background", "viewport.projection", "viewport.initial_view", "viewport.style_preset"]),
        ("Navigation", ["viewport.rotation_step"]),
        ("Overlays", ["viewport.show_axes", "viewport.show_overlay", "viewport.render_frame"]),
        ("Hover", ["viewport.hover_info", "viewport.hover_delay"]),
        ("Performance", ["viewport.backend", "viewport.gpu", "viewport.interactive_detail", "viewport.target_fps", "viewport.interactive_atoms", "viewport.max_bond_sticks",
                         "viewport.refine_delay", "viewport.play_resolution", "viewport.sphere_drawing", "viewport.anti_aliasing",
                         "viewport.sphere_resolution", "viewport.arrow_resolution",
                         "viewport.mesh_limit"])]),
    "Atoms & bonds": ("Default atom colors, radii and bond search, like VESTA's elements.ini.", [
        ("Atoms", ["elements.color_scheme", "elements.radius_source", "elements.radius_scale"]),
        ("Bonds", ["bonds.length_factor", "bonds.radius", "bonds.auto_limit"]),
        ("Element table", ["elements.overrides"])]),
    "Rendering": ("Starting values for the Render workspace.", [
        ("Renderer", ["render.renderer", "render.quality", "render.movie_quality", "render.samples",
                      "render.ao_samples", "render.noise_threshold", "render.shadows"]),
        ("Output", ["render.size_preset", "render.dpi", "render.background", "render.output_dir"]),
        ("Overlays and movies", ["render.type_legend", "render.scale_bar", "render.movie_format"])]),
    "Plots": ("How plots look on screen and in saved files.", [
        ("Style", ["python.plot_style"]),
        ("Saved plots", ["plots.size"])]),
    "Notebooks": ("Opening, running and saving notebooks.", [
        ("Opening", ["python.run_notebooks"]),
        ("Running", ["python.follow_running"]),
        ("Outputs", ["python.output_scroll_after", "python.output_box_lines"]),
        ("Saving", ["python.save_figures", "python.bundle_data_mb"])]),
    "Compute": ("Where pipelines run, and which optional packages are available.", [
        ("Device", ["compute.device", "compute.threads", "performance.background_compute"]),
        ("Memory", ["performance.cache_memory", "performance.result_memory"])]),
    "Python": ("The Python console and the module search path.", [
        ("Console", ["python.startup_script"]),
        ("Modules", ["python.extra_paths"])]),
    "AI": ("The AI service behind Ask AI and the AI chat, its API key, model and connection.", [
        ("Saved connections", ["llm.profiles"]),
        ("Provider", ["llm.provider"]),
        ("Connection", ["llm.command", "llm.base_url", "llm.route_prefix", "llm.key_header", "llm.headers",
                        "llm.timeout"]),
        ("Model", ["llm.model", "llm.effort"]),
        ("Chat", ["llm.stream"]),
        ("Notebook", ["llm.code_cells", "llm.run_cells", "llm.follow_cells", "llm.related_steps", "llm.analysis_cells"]),
        ("Files", ["llm.read_folders", "llm.confirm_hosts"])]),
    "Plugins": ("Where the Plugins side bar finds plugins; each plugin's own settings follow as pages.", [
        ("Catalogs", ["python.plugin_catalogs"]),
        ("Side bar", ["python.installed_plugin_order"])]),
}

QSS = """
QDialog#prefs {{ background: {bg}; }}
QFrame#sidebar {{ background: {panel}; border: none; border-right: 1px solid {border}; }}
QLineEdit#search {{ background: {bg}; border: 1px solid {border}; border-radius: 6px; padding: 6px 8px; }}
QLineEdit#search:focus {{ border-color: {accent}; }}
QListWidget#nav {{ background: transparent; border: none; outline: none; }}
QListWidget#nav::item {{ color: {secondary}; padding: 7px 8px; margin: 1px 0; border-radius: 6px; border: none; }}
QListWidget#nav::item:hover {{ background: {raised}; color: {text}; }}
QListWidget#nav::item:selected {{ background: {raised}; color: {text}; border-left: 2px solid {accent}; }}
QScrollArea#content, QWidget#contentInner {{ background: {bg}; border: none; }}
QWidget#contentInner QLabel, QWidget#contentInner QWidget#noteHolder {{ background: transparent; }}
QFrame#card QAbstractSpinBox::up-button, QFrame#card QAbstractSpinBox::down-button {{ width: 0px; border: none; }}
QFrame#card QAbstractSpinBox::up-arrow, QFrame#card QAbstractSpinBox::down-arrow {{ image: none; width: 0px; }}
QFrame#card QComboBox::drop-down {{ border: none; width: 22px; }}
QFrame#card QComboBox::down-arrow {{ image: url("{chevron}"); width: 10px; height: 10px; margin-right: 8px; }}
QLabel#pageTitle {{ font-size: 20px; font-weight: 600; color: {text}; }}
QLabel#pageSubtitle {{ font-size: 12px; color: {muted}; }}
QLabel#sectionTitle {{ font-size: 11px; font-weight: 600; color: {muted}; letter-spacing: 0.6px; }}
QFrame#card {{ background: {panel}; border: 1px solid {border}; border-radius: 8px; }}
QFrame#row {{ background: transparent; border: none; border-top: 1px solid {border}; }}
QFrame#rowFirst {{ background: transparent; border: none; }}
QLabel#rowLabel {{ font-size: 13px; color: {text}; background: transparent; }}
QLabel#rowLabelChanged {{ font-size: 13px; color: {text}; font-weight: 600; background: transparent; }}
QLabel#rowHelp {{ font-size: 11px; color: {muted}; background: transparent; }}
QLabel#dot {{ color: {accent}; font-size: 10px; background: transparent; }}
QToolButton#rowReset {{ border: none; background: transparent; padding: 0; }}
QToolButton#rowReset:hover {{ background: {hover}; }}
QFrame#card QComboBox, QFrame#card QSpinBox, QFrame#card QDoubleSpinBox, QFrame#card QLineEdit#field {{
    background: {bg}; border: 1px solid {border}; border-radius: 6px; padding: 4px 8px; min-height: 18px; }}
QFrame#card QComboBox:hover, QFrame#card QSpinBox:hover, QFrame#card QDoubleSpinBox:hover,
QFrame#card QLineEdit#field:hover {{ border-color: {muted}; }}
QFrame#card QComboBox:focus, QFrame#card QSpinBox:focus, QFrame#card QDoubleSpinBox:focus,
QFrame#card QLineEdit#field:focus {{ border-color: {accent}; }}
QPushButton#swatch {{ background: {bg}; border: 1px solid {border}; border-radius: 6px; padding: 4px 8px;
    text-align: left; font-family: "IBM Plex Mono", "Menlo", "Consolas", monospace; }}
QPushButton#swatch:hover {{ border-color: {muted}; }}
QPushButton#secondary {{ background: {raised}; border: 1px solid {border}; border-radius: 6px; padding: 5px 12px; }}
QPushButton#secondary:hover {{ border-color: {muted}; }}
QFrame#footer {{ background: {panel}; border: none; border-top: 1px solid {border}; }}
QPushButton#footerButton {{ background: {raised}; border: 1px solid {border}; border-radius: 6px; padding: 6px 16px;
    min-width: 64px; }}
QPushButton#footerButton:hover {{ border-color: {muted}; }}
QPushButton#footerPrimary {{ background: {accent}; color: {on_accent}; border: none; border-radius: 6px; padding: 6px 18px;
    min-width: 64px; font-weight: 600; }}
QPushButton#footerPrimary:hover {{ background: {accent}; }}
QPushButton#link {{ background: transparent; border: none; color: {secondary}; padding: 4px 6px; }}
QPushButton#link:hover {{ color: {accent}; }}
QLabel#path {{ color: {muted}; font-size: 11px; font-family: "IBM Plex Mono", "Menlo", "Consolas", monospace; }}
QLabel#badgeOk {{ color: {ok}; background: rgba(91, 208, 138, 0.12); border-radius: 9px; padding: 2px 9px;
    font-size: 11px; font-weight: 600; }}
QLabel#badgeOff {{ color: {muted}; background: {raised}; border-radius: 9px; padding: 2px 9px; font-size: 11px; }}
QLabel#mono {{ color: {secondary}; font-size: 11px; background: transparent;
    font-family: "IBM Plex Mono", "Menlo", "Consolas", monospace; }}
QTableWidget#elements {{ background: {bg}; border: 1px solid {border}; border-radius: 6px; gridline-color: transparent; }}
QWidget#cell {{ background: transparent; }}
QTableWidget#elements::item {{ border-bottom: 1px solid {panel}; padding: 0 6px; }}
"""


class PreferencesDialog(PlotStylePage, CodesPage, AIPage, QtWidgets.QDialog):
    """Edits a copy of ``settings``; Apply/OK copy it back and emit ``applied``."""

    applied = QtCore.Signal(object)
    installRequested = QtCore.Signal(object)   # pip requirements of an optional component (Install button)
    EDITOR_WIDTH = 240

    def __init__(self, settings: Settings, parent=None, page: str | None = None):
        super().__init__(parent)
        self.setObjectName("prefs")
        self.setWindowTitle("Preferences")
        self.setStyleSheet(theme.dialog_stylesheet(QSS, chevron=_chevron()))
        self.resize(940, 680)
        self.setMinimumSize(760, 520)
        self.settings = settings
        self.work = settings.copy()
        self.editors: dict[str, tuple] = {}   # key -> (editor, label, row)
        self.row_parts: dict[str, tuple] = {}  # key -> (dot, reset button)
        self.cards: list[tuple] = []           # (section title, card, [keys])
        self._loading = False
        self._pending_note = None
        self._key_ok = None

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        body = QtWidgets.QHBoxLayout()
        body.setSpacing(0)
        outer.addLayout(body, 1)

        sidebar = QtWidgets.QFrame(objectName="sidebar")
        sidebar.setFixedWidth(220)
        side = QtWidgets.QVBoxLayout(sidebar)
        side.setContentsMargins(12, 14, 12, 12)
        side.setSpacing(10)
        self.search = QtWidgets.QLineEdit(placeholderText="Search settings", objectName="search")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._search)
        side.addWidget(self.search)
        self.pages = QtWidgets.QListWidget(objectName="nav")
        self.pages.setIconSize(QtCore.QSize(18, 18))
        self.pages.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        side.addWidget(self.pages, 1)
        body.addWidget(sidebar)

        self.stack = QtWidgets.QStackedWidget()
        body.addWidget(self.stack, 1)
        for name in PAGES:
            self._build_page(name)
        # one page per plugin settings page (ewald.plugins.settings_page), after ewald's own
        self.page_names = list(PAGES)
        self.plugin_pages: dict[str, dict] = {}   # page title -> {"page", "widgets", "loaded", "status", ...}
        for plugin_page in _plugin_pages().values():
            if plugin_page.title not in self.page_names:
                self._build_plugin_page(plugin_page)
        self.pages.currentRowChanged.connect(self.stack.setCurrentIndex)
        page = PAGE_ALIASES.get(page, page)
        self.pages.setCurrentRow(self.page_names.index(page) if page in self.page_names else 0)
        outer.addWidget(self._footer())
        self._load()

    # ---------------------------------------------------------------- building
    def _footer(self):
        bar = QtWidgets.QFrame(objectName="footer")
        lay = QtWidgets.QHBoxLayout(bar)
        lay.setContentsMargins(16, 10, 16, 10)
        lay.setSpacing(8)
        for text, tip, fn in (("Import…", "Load settings from a JSON file", self._import),
                              ("Export…", "Save these settings to a JSON file", self._export),
                              ("Reset page", "Restore this page to its defaults", self.restore_page)):
            b = QtWidgets.QPushButton(text, objectName="link", toolTip=tip)
            b.setCursor(QtCore.Qt.PointingHandCursor)
            b.clicked.connect(fn)
            lay.addWidget(b)
        self.path_label = QtWidgets.QLabel(objectName="path")
        self.path_label.setText(str(self.settings.path))
        self.path_label.setToolTip("Settings file")
        self.path_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.path_label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        lay.addSpacing(8)
        lay.addWidget(self.path_label, 1)
        # a button box puts OK, Cancel and Apply in the order of the platform (OK first on Windows,
        # last on macOS and GNOME)
        Box = QtWidgets.QDialogButtonBox
        self.buttons = Box(Box.Ok | Box.Cancel | Box.Apply)
        for which, text, name, fn in ((Box.Cancel, "Cancel", "footerButton", self.reject),
                                      (Box.Apply, "Apply", "footerButton", self.apply),
                                      (Box.Ok, "OK", "footerPrimary", self.accept)):
            b = self.buttons.button(which)
            b.setText(text)
            b.setIcon(QtGui.QIcon())
            b.setObjectName(name)
            b.clicked.connect(fn)
            b.setAutoDefault(name == "footerPrimary")
            b.setDefault(name == "footerPrimary")
        lay.addWidget(self.buttons)
        return bar

    def _build_page(self, name):
        subtitle, sections = LAYOUT[name]
        inner = QtWidgets.QWidget(objectName="contentInner")
        col = QtWidgets.QVBoxLayout(inner)
        col.setContentsMargins(32, 24, 32, 32)
        col.setSpacing(6)
        col.addWidget(QtWidgets.QLabel(name, objectName="pageTitle"))
        col.addWidget(QtWidgets.QLabel(subtitle, objectName="pageSubtitle"))
        for title, keys in sections:
            col.addSpacing(16)
            heading = QtWidgets.QLabel(title.upper(), objectName="sectionTitle")
            col.addWidget(heading)
            card, rows = self._card()
            for key in keys:
                editor = self._device_combo() if key == "compute.device" else self._editor(option(key))
                self._add_row(rows, option(key), editor)
            col.addWidget(card)
            self.cards.append((heading, card, keys))
            if keys == ["llm.provider"]:  # the key of the chosen provider comes right after it
                col.addSpacing(16)
                heading = QtWidgets.QLabel("API KEY", objectName="sectionTitle")
                col.addWidget(heading)
                card, rows = self._card()
                self._api_key_rows(rows)
                col.addWidget(card)
                self.api_key_card = (heading, card)
        if name == "Plots":
            col.addSpacing(16)
            heading = QtWidgets.QLabel("STYLE FILE", objectName="sectionTitle")
            col.addWidget(heading)
            card, rows = self._card()
            self._style_rows(rows)
            col.addWidget(card)
            self.style_card = (heading, card)
        if name == "Codes":
            self._code_sections(col)
        if name == "Compute":
            col.addSpacing(16)
            heading = QtWidgets.QLabel("OPTIONAL COMPONENTS", objectName="sectionTitle")
            col.addWidget(heading)
            card, rows = self._card()
            self._components(rows)
            col.addWidget(card)
            self.components_card = (heading, card)
        col.addStretch()
        scroll = QtWidgets.QScrollArea(objectName="content")
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.stack.addWidget(scroll)
        item = QtWidgets.QListWidgetItem(name)
        item.setIcon(self._page_icon(name))
        self.pages.addItem(item)

    @staticmethod
    def _page_icon(name, plugin_page=None) -> QtGui.QIcon:
        """The page list icon of page ``name`` in the active theme (muted; accent when selected)."""
        icon = QtGui.QIcon()
        if plugin_page is None:
            icon.addPixmap(_icon(name, TOKENS["secondary"]), QtGui.QIcon.Normal)
            icon.addPixmap(_icon(name, TOKENS["accent"]), QtGui.QIcon.Selected)
            return icon
        from .window_plugins import plugin_icon

        themed = plugin_icon(_plugin_page_icon(plugin_page))
        icon.addPixmap(themed.pixmap(36, 36, QtGui.QIcon.Normal, QtGui.QIcon.Off), QtGui.QIcon.Normal)
        icon.addPixmap(themed.pixmap(36, 36, QtGui.QIcon.Normal, QtGui.QIcon.On), QtGui.QIcon.Selected)  # accent
        return icon

    def retheme(self):
        """Redraw in the active UI theme: :func:`theme.apply` calls this on an open dialog, so a
        theme picked here and applied shows in Preferences too, not only in the main window."""
        self.setStyleSheet(theme.dialog_stylesheet(QSS, chevron=_chevron()))
        for i, name in enumerate(self.page_names):
            entry = self.plugin_pages.get(name)
            self.pages.item(i).setIcon(self._page_icon(name, entry["page"] if entry else None))
        for table in self.findChildren(ElementTable):
            table.retheme()
        key_result = getattr(self, "key_result", None)
        if key_result is not None and key_result.styleSheet():   # a key test's green or red note
            self._key_note(key_result.text(), self._key_ok)
        for w in self.findChildren(QtWidgets.QWidget):   # toggles and swatches paint theme colors
            w.update()

    def show_page(self, name: str):
        """Turn to the page ``name`` (General, ..., or a plugin page's title)."""
        self.pages.setCurrentRow(self.page_names.index(PAGE_ALIASES.get(name, name)))

    def _build_plugin_page(self, page):
        """A plugin's settings page: its fields as rows, its actions as buttons and a status line;
        Apply and OK call its ``save(values)`` when a field changed."""
        from .plugin_settings import field_widget

        inner = QtWidgets.QWidget(objectName="contentInner")
        col = QtWidgets.QVBoxLayout(inner)
        col.setContentsMargins(32, 24, 32, 32)
        col.setSpacing(6)
        col.addWidget(QtWidgets.QLabel(page.title, objectName="pageTitle"))
        col.addWidget(QtWidgets.QLabel(page.description or f"Settings of the {page.origin} plugin.",
                                       objectName="pageSubtitle", wordWrap=True))
        try:
            values, problem = page.values(), ""
        except Exception as exc:   # a broken plugin must not keep Preferences from opening
            values, problem = {f.name: f.empty() for f in page.fields}, f"Could not read the settings: {exc}"
        col.addSpacing(16)
        card, rows = self._card()
        adv_card, adv_rows = self._card()      # rarely changed fields, folded under Advanced
        widgets, row_frames = {}, {}
        for f in page.fields:
            row = self._row_frame(adv_rows if getattr(f, "advanced", False) else rows)
            grid = QtWidgets.QGridLayout(row)
            grid.setContentsMargins(16, 12, 16, 12)
            grid.setHorizontalSpacing(16)
            text = QtWidgets.QVBoxLayout()
            text.setSpacing(2)
            text.addWidget(QtWidgets.QLabel(f.label, objectName="rowLabel", toolTip=f"{page.name}.{f.name}"))
            if f.help:
                text.addWidget(QtWidgets.QLabel(f.help, objectName="rowHelp", wordWrap=True))
            grid.addLayout(text, 0, 0)
            w = field_widget(f, values.get(f.name), toggle=Toggle)
            if isinstance(w, QtWidgets.QLineEdit):
                w.setObjectName("field")
            if f.kind == "multiline":
                grid.addWidget(w, 1, 0, 1, 2)
            else:
                if not isinstance(w, Toggle):
                    w.setFixedWidth(140 if f.kind == "int" else self.EDITOR_WIDTH)
                grid.addWidget(w, 0, 1, QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            grid.setColumnStretch(0, 1)
            widgets[f.name], row_frames[f.name] = w, row
        col.addWidget(card)
        if adv_rows.count():
            from .icons import icon

            fold = QtWidgets.QToolButton(text="Advanced", checkable=True, autoRaise=True)
            fold.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)

            def show_advanced(shown, fold=fold, adv_card=adv_card):
                adv_card.setVisible(shown)
                fold.setIcon(icon("chevron_down" if shown else "chevron_right"))

            fold.toggled.connect(show_advanced)
            used = sum(values.get(f.name) not in (None, "", False, f.empty())
                       for f in page.fields if getattr(f, "advanced", False))
            if used:
                fold.setText(f"Advanced ({used} set)")
            show_advanced(False)
            col.addSpacing(6)
            col.addWidget(fold)
            col.addWidget(adv_card)
        else:
            adv_card.deleteLater()
        status = QtWidgets.QLabel(problem, wordWrap=True, objectName="cellError" if problem else "rowHelp")
        status.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        status.setVisible(bool(problem))
        entry = {"page": page, "widgets": widgets, "rows": row_frames, "loaded": None, "status": status,
                 "card": card}
        if page.actions:
            bar = QtWidgets.QHBoxLayout()
            for label, act in page.actions.items():
                b = QtWidgets.QPushButton(label, objectName="footerButton")
                b.clicked.connect(lambda _=False, a=act, lab=label, e=entry: self._plugin_action(e, a, lab))
                bar.addWidget(b)
            bar.addStretch()
            col.addSpacing(10)
            col.addLayout(bar)
        col.addSpacing(6)
        col.addWidget(status)
        col.addStretch()
        scroll = QtWidgets.QScrollArea(objectName="content")
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.stack.addWidget(scroll)
        item = QtWidgets.QListWidgetItem(page.title)
        item.setIcon(self._page_icon(page.title, page))
        self.pages.addItem(item)
        self.page_names.append(page.title)
        entry["loaded"] = self._plugin_values(entry)
        self.plugin_pages[page.title] = entry

    @staticmethod
    def _plugin_values(entry) -> dict:
        from .plugin_settings import field_value

        return {f.name: field_value(f, entry["widgets"][f.name]) for f in entry["page"].fields}

    def _plugin_say(self, entry, message, error=False):
        status = entry["status"]
        status.setText(str(message))
        _restyle(status, "cellError" if error else "rowHelp")
        status.setVisible(bool(message))

    def _plugin_action(self, entry, function, label, save=False) -> bool:
        """Run a page's action or ``save`` on the values shown; a ValueError is the user's to fix."""
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            message, ok = function(self._plugin_values(entry)) or "", True
        except ValueError as exc:
            message, ok = str(exc), False
        except Exception as exc:
            message, ok = f"{label} failed: {exc}", False
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self._plugin_say(entry, message, error=not ok)
        if ok and save:
            for f in entry["page"].fields:   # a saved secret is not shown again
                w = entry["widgets"][f.name]
                if f.kind == "secret" and w.text():
                    w.clear()
                    w.setPlaceholderText("saved; type to replace")
            entry["loaded"] = self._plugin_values(entry)
        return ok

    def _save_plugin_pages(self) -> bool:
        """``save(values)`` of every plugin page whose fields changed; False (and that page shown)
        when one refused its values."""
        ok = True
        for title, entry in self.plugin_pages.items():
            if self._plugin_values(entry) == entry["loaded"]:
                continue
            if not self._plugin_action(entry, entry["page"].save, "Save", save=True):
                if ok:
                    self.show_page(title)
                ok = False
        return ok

    @staticmethod
    def _card():
        card = QtWidgets.QFrame(objectName="card")
        rows = QtWidgets.QVBoxLayout(card)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(0)
        return card, rows

    def _row_frame(self, rows):
        row = QtWidgets.QFrame(objectName="rowFirst" if rows.count() == 0 else "row")
        rows.addWidget(row)
        return row

    def _add_row(self, rows, opt, editor):
        row = self._row_frame(rows)
        wide = opt.kind in ("table", "ai_profiles")
        grid = QtWidgets.QGridLayout(row)
        grid.setContentsMargins(16, 12, 16, 12)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(10)
        text = QtWidgets.QVBoxLayout()
        text.setSpacing(2)
        head = QtWidgets.QHBoxLayout()
        head.setSpacing(6)
        dot = QtWidgets.QLabel("●", objectName="dot", toolTip="Changed from the default")
        label = QtWidgets.QLabel(opt.label, objectName="rowLabel")
        label.setToolTip(opt.key)
        reset = header.button("reset", "Reset to default", name="rowReset")
        reset.setFixedSize(20, 20)
        reset.setIconSize(QtCore.QSize(14, 14))
        reset.setCursor(QtCore.Qt.PointingHandCursor)
        reset.clicked.connect(lambda _=False, k=opt.key: self.reset_key(k))
        head.addWidget(dot)
        head.addWidget(label)
        head.addWidget(reset)
        head.addStretch()
        text.addLayout(head)
        if opt.help:
            h = QtWidgets.QLabel(opt.help, objectName="rowHelp", wordWrap=True)
            text.addWidget(h)
        if key_note := getattr(self, "_pending_note", None):
            text.addWidget(key_note)
            self._pending_note = None
        grid.addLayout(text, 0, 0)
        if wide:
            grid.addWidget(editor, 1, 0, 1, 2)
        else:
            if isinstance(editor, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
                editor.setFixedWidth(140)
            elif not isinstance(editor, (Toggle, _ColorButton)):
                editor.setFixedWidth(self.EDITOR_WIDTH if not isinstance(editor, _PathEdit) else 320)
            grid.addWidget(editor, 0, 1, QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        grid.setColumnStretch(0, 1)
        self.editors[opt.key] = (editor, label, row)
        self.row_parts[opt.key] = (dot, reset)

    def _editor(self, opt):
        d = opt.default
        if opt.kind == "table":
            w = ElementTable()
            w.changed.connect(lambda k=opt.key: self._changed(k))
        elif opt.kind == "color":
            w = _ColorButton(d)
            w.changed.connect(lambda k=opt.key: self._changed(k))
        elif opt.kind in ("file", "dir"):
            w = _PathEdit(opt.kind)
            w.edit.textChanged.connect(lambda _, k=opt.key: self._changed(k))
        elif opt.kind == "ai_provider":
            from ..llm.providers import providers

            w = QtWidgets.QComboBox()
            for name, p in providers().items():
                w.addItem(p.label, name)
                w.setItemData(w.count() - 1, p.description, QtCore.Qt.ToolTipRole)
            w.currentIndexChanged.connect(lambda _, k=opt.key: (self._changed(k), self._provider_changed()))
        elif opt.kind == "ai_profiles":
            w = _ProfileBox()
            w.changed.connect(lambda k=opt.key: self._changed(k))
            w.chosen.connect(self.load_profile)
            w.save_requested.connect(self.save_profile)
        elif opt.kind == "ai_model":
            w = QtWidgets.QComboBox(editable=True)
            w.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
            w.currentTextChanged.connect(lambda _, k=opt.key: self._changed(k))
        elif opt.choices or opt.kind == "ui_theme":
            w = QtWidgets.QComboBox()
            for c in opt.choices or _ui_theme_names(d):
                w.addItem(_CHOICE_LABELS.get(c, c), c)
            w.currentIndexChanged.connect(lambda _, k=opt.key: self._changed(k))
        elif isinstance(d, bool):
            w = Toggle()
            w.toggled.connect(lambda _, k=opt.key: self._changed(k))
        elif isinstance(d, int):
            w = QtWidgets.QSpinBox(minimum=int(opt.minimum or 0), maximum=int(opt.maximum or 10**9))
            w.setGroupSeparatorShown(d >= 1000)
            if opt.key == "compute.threads":
                w.setSpecialValueText(f"All cores ({os.cpu_count()})")
            w.valueChanged.connect(lambda _, k=opt.key: self._changed(k))
        elif isinstance(d, float):
            w = QtWidgets.QDoubleSpinBox(minimum=opt.minimum or 0, maximum=opt.maximum or 1e9,
                                         decimals=1 if opt.key == "viewport.rotation_step" else 2,
                                         singleStep=0.05 if (opt.maximum or 10) <= 5 else 1)
            if opt.key == "render.noise_threshold":
                w.setDecimals(3); w.setSingleStep(0.005); w.setSpecialValueText("Off")
            w.valueChanged.connect(lambda _, k=opt.key: self._changed(k))
        else:
            w = QtWidgets.QLineEdit(placeholderText="Not set", objectName="field")
            w.textChanged.connect(lambda _, k=opt.key: self._changed(k))
        if isinstance(w, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
            w.setAlignment(QtCore.Qt.AlignRight)
            suffix = {"general.font_size": " px", "viewport.rotation_step": "°", "bonds.radius": " Å",
                      "render.dpi": " dpi", "viewport.mesh_limit": " atoms",
                      "viewport.interactive_atoms": " atoms", "viewport.max_bond_sticks": " cylinders", "viewport.target_fps": " fps",
                      "viewport.refine_delay": " s", "performance.cache_memory": " MB",
                      "performance.result_memory": " MB"}.get(opt.key)
            if suffix:
                w.setSuffix(suffix)
        return w

    def event(self, e):
        # back from the editor: show what the file says now, unless the form has unsaved edits
        if e.type() == QtCore.QEvent.WindowActivate and getattr(self, "style_widgets", None) \
                and self._style_mtime() != self.style_loaded_mtime and self._style_form() == self.style_loaded \
                and self.style_preset.currentData() == self.style_loaded_preset:
            self._load_style_form()
        return super().event(e)

    # ---------------------------------------------------------------- values
    def _load(self):
        self._loading = True
        try:
            for key, (w, _l, _r) in self.editors.items():
                self._set_editor(w, option(key), self.work[key])
        finally:   # an editor that raised must not leave every later edit ignored
            self._loading = False
        self._device_note()
        self._provider_changed(reset_model=False)
        self._mark_all()

    def _set_editor(self, w, opt, value):
        if isinstance(w, _ProfileBox):
            w.set(value)
        elif isinstance(w, ElementTable):
            w.set_overrides(value, self.work)
        elif isinstance(w, _ColorButton):
            w.set(value)
        elif isinstance(w, _PathEdit):
            w.edit.setText(value)
        elif isinstance(w, QtWidgets.QComboBox) and w.isEditable():
            w.setEditText(value)
        elif isinstance(w, QtWidgets.QComboBox):
            w.setCurrentIndex(max(0, w.findData(value)))
        elif isinstance(w, QtWidgets.QCheckBox):
            w.setChecked(value)
        elif isinstance(w, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
            w.setValue(value)
        else:
            w.setText(value)

    @staticmethod
    def _value(w):
        if isinstance(w, _ProfileBox):
            return w.profiles
        if isinstance(w, ElementTable):
            return w.overrides
        if isinstance(w, _ColorButton):
            return w.color
        if isinstance(w, _PathEdit):
            return w.edit.text()
        if isinstance(w, QtWidgets.QComboBox) and w.isEditable():
            return w.currentText().strip()
        if isinstance(w, QtWidgets.QComboBox):
            return w.currentData()
        if isinstance(w, QtWidgets.QCheckBox):
            return w.isChecked()
        if isinstance(w, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
            return w.value()
        return w.text()

    def _changed(self, key):
        if self._loading:
            return
        w = self.editors[key][0]
        try:
            self.work[key] = self._value(w)
        except ValueError:
            return
        if key.startswith("elements.") and key != "elements.overrides":
            self._refresh_table()
        self._mark(key)

    def _refresh_table(self):
        table = self.editors["elements.overrides"][0]
        self._loading = True
        try:
            table.set_overrides(table.overrides, self.work)
        finally:
            self._loading = False

    def _mark(self, key):
        changed = not self.work.is_default(key)
        dot, reset = self.row_parts[key]
        label = self.editors[key][1]
        dot.setVisible(changed)
        reset.setVisible(changed)
        if label.objectName() != ("rowLabelChanged" if changed else "rowLabel"):
            _restyle(label, "rowLabelChanged" if changed else "rowLabel")

    def _mark_all(self):
        for key in self.editors:
            self._mark(key)

    def set_value(self, key, value):
        """Programmatic edit (tests, command palette): updates the editor and the working copy."""
        self._set_editor(self.editors[key][0], option(key), value)
        self.work[key] = value
        self._mark(key)

    def reset_key(self, key):
        self.work.reset([key])
        self._loading = True
        try:
            self._set_editor(self.editors[key][0], option(key), self.work[key])
        finally:
            self._loading = False
        if key.startswith("elements."):
            self._refresh_table()
        if key == "compute.device":
            self._device_note()
        self._mark(key)

    def restore_page(self):
        page = self.page_names[self.stack.currentIndex()]
        if page in self.plugin_pages:
            from .plugin_settings import set_field

            entry = self.plugin_pages[page]
            for f in entry["page"].fields:
                set_field(f, entry["widgets"][f.name], f.empty())
            return
        self.work.reset([o.key for o in all_options() if o.page == page])
        self._load()
        if page == "Plots":   # Apply comments the form's keys out of the style file
            from ..plotstyle import DEFAULT_PRESET, FORM

            for f in FORM:
                self._set_style_value(f, None)
            self.style_preset.setCurrentIndex(self.style_preset.findData(DEFAULT_PRESET))
            self._preview_preset()

    def _search(self, text):
        text = text.strip().lower()
        matched_pages = set()
        for heading, card, keys in self.cards:
            first = True
            for key in keys:
                opt = option(key)
                hit = (not text or any(text in s.lower() for s in (opt.label, opt.key, opt.help, opt.page))) \
                    and self._row_applies(key)
                row = self.editors[key][2]
                row.setVisible(hit)
                if hit:
                    matched_pages.add(opt.page)
                    want = "rowFirst" if first else "row"
                    if row.objectName() != want:
                        _restyle(row, want)
                    first = False
            heading.setVisible(not first)
            card.setVisible(not first)
        key_hit = not text or any(text in s for s in ("api key", "anthropic", "claude", "openai", "gemini",
                                                      "ollama", "token", "keychain", "gateway", "credential"))
        self.api_key_card[0].setVisible(key_hit)
        self.api_key_card[1].setVisible(key_hit)
        if key_hit:
            matched_pages.add("AI")
        style = not text or any(text in s for s in ("matplotlib", "rcparams", "mplstyle", "style", "font", "line",
                                                    "tick", "legend", "color", "cycle", "plot"))
        self.style_card[0].setVisible(style)
        self.style_card[1].setVisible(style)
        if style:
            matched_pages.add("Plots")
        comp = not text or any(text in s for s in ("component", "install", "package", "ovito", "dxa", "cupy"))
        self.components_card[0].setVisible(comp)
        self.components_card[1].setVisible(comp)
        if comp:
            matched_pages.add("Compute")
        for title, entry in self.plugin_pages.items():
            shown = False
            for f in entry["page"].fields:
                hit = not text or any(text in t.lower() for t in (f.label, f.name, f.help, title))
                entry["rows"][f.name].setVisible(hit)
                shown = shown or hit
            if shown:
                matched_pages.add(title)
        self._search_codes(text, matched_pages)
        first_page = None
        for i, name in enumerate(self.page_names):
            hidden = name not in matched_pages
            self.pages.item(i).setHidden(hidden)
            if not hidden and first_page is None:
                first_page = i
        if first_page is not None and self.pages.item(self.pages.currentRow()).isHidden():
            self.pages.setCurrentRow(first_page)

    def _import(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Import settings", "", "JSON (*.json)")
        if path:
            self.work.update(settings_mod.load(path))
            self._load()

    def _export(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export settings", "ewald-settings.json", "JSON (*.json)")
        if path:
            from .file_dialogs import suffixed

            path = suffixed(path, "JSON (*.json)")
            self.work.save(path)

    def apply(self) -> bool:
        """Save everything; False when a plugin page refused its values (the dialog stays open on it)."""
        ok = self._save_plugin_pages()
        ok = self._save_style_form() and ok
        self._apply_api_key()
        self._apply_code_switches()
        self.settings.update(self.work)
        try:
            self.settings.save()
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "Preferences", f"Could not save {self.settings.path}:\n{exc}")
        self.applied.emit(self.settings)
        return ok

    def accept(self):
        if self.apply():
            super().accept()


def _plugin_pages() -> dict:
    """Plugin settings pages (none when plugins fail to load: Preferences must still open)."""
    from .. import plugins

    try:
        return plugins.settings_pages()
    except Exception:
        return {}


def _plugin_page_icon(page) -> str:
    """The icon of a plugin page: the icon of a side bar (``@panel``) of the same plugin, if any."""
    from .. import plugins

    for panel in plugins.panels().values():
        if panel.origin == page.origin:
            return panel.icon
    return "plugins"


def _ui_theme_names(default: str) -> list[str]:
    """Built-in and plugin UI themes for the combo box (the built-ins when plugins fail)."""
    from .. import plugins

    try:
        return list(plugins.ui_themes())
    except Exception:
        from .theme import PALETTES

        return list(PALETTES)
