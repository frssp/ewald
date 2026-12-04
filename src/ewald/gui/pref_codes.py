"""The Codes and compute rows of Preferences: device, simulation codes, optional components."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from .. import settings as settings_mod
from ..settings import DEVICES, option
from .pref_widgets import _restyle


class CodesPage:
    """Preferences › Codes and the compute device rows (mixin of PreferencesDialog)."""

    def _device_combo(self):
        combo = QtWidgets.QComboBox()
        self.device_detail = {}
        for key, label, probe in DEVICES:
            ok, detail = probe()
            combo.addItem(label, key)
            idx = combo.count() - 1
            combo.setItemData(idx, detail, QtCore.Qt.ToolTipRole)
            if not ok:
                combo.model().item(idx).setEnabled(False)
            self.device_detail[key] = (ok, detail)
        combo.currentIndexChanged.connect(lambda _: (self._changed("compute.device"), self._device_note()))
        note = QtWidgets.QHBoxLayout()
        self.device_badge = QtWidgets.QLabel()
        self.device_note_label = QtWidgets.QLabel(objectName="rowHelp")
        holder = QtWidgets.QWidget(objectName="noteHolder")
        note.setContentsMargins(0, 4, 0, 0)
        note.addWidget(self.device_badge)
        note.addWidget(self.device_note_label, 1)
        holder.setLayout(note)
        self._pending_note = holder
        return combo

    def _device_note(self):
        combo = self.editors["compute.device"][0]
        ok, detail = self.device_detail.get(combo.currentData(), (True, ""))
        self.device_badge.setText("Available" if ok else "Unavailable")
        _restyle(self.device_badge, "badgeOk" if ok else "badgeOff")
        self.device_note_label.setText(detail)

    def _code_sections(self, col):
        """One section per registered simulation code: what it reads, then its options."""
        from .. import codes as codes_mod
        from .. import plugins

        self.code_cards = []   # (heading, card, about row, keys, search text)
        state = plugins.installed()
        for code in codes_mod.codes().values():
            col.addSpacing(16)
            heading = QtWidgets.QLabel(code.title.upper(), objectName="sectionTitle")
            col.addWidget(heading)
            card, rows = self._card()
            about = self._row_frame(rows)
            lay = QtWidgets.QHBoxLayout(about)
            lay.setContentsMargins(16, 12, 16, 12)
            lay.setSpacing(12)
            text = QtWidgets.QVBoxLayout()
            text.setSpacing(3)
            if code.description:
                text.addWidget(QtWidgets.QLabel(code.description, objectName="rowHelp", wordWrap=True))
            files = ", ".join(code.files + tuple(m for m in code.markers if m not in code.files))
            if files:
                text.addWidget(QtWidgets.QLabel(f"Files: {files}", objectName="mono", wordWrap=True))
            if code.formats:
                text.addWidget(QtWidgets.QLabel(f"Formats: {', '.join(code.formats)}", objectName="mono",
                                                wordWrap=True))
            lay.addLayout(text, 1)
            builtin = code.origin == "built-in"
            badge = QtWidgets.QLabel("Built-in" if builtin else "Plugin",
                                     objectName="badgeOk" if builtin else "badgeOff")
            badge.setToolTip(code.origin if not builtin else
                             f"Part of EWALD; switch it off in the Plugins side bar ({code.plugin})")
            lay.addWidget(badge, 0, QtCore.Qt.AlignTop)
            keys = []
            for opt in code.options:
                self._add_row(rows, opt, self._editor(opt))
                keys.append(opt.key)
            col.addWidget(card)
            haystack = " ".join([code.name, code.title, code.description, files, *code.formats]).lower()
            self.code_cards.append((heading, card, about, keys, haystack))
        disabled = [p.name for pid, p in state.items() if p.kind == "built-in" and not p.enabled
                    and any(c.plugin == pid for c in codes_mod.builtin_codes().values())]
        if disabled:
            col.addSpacing(10)
            col.addWidget(QtWidgets.QLabel(f"Switched off in the Plugins side bar: {', '.join(disabled)}.",
                                           objectName="rowHelp", wordWrap=True))

    def _search_codes(self, text, matched_pages):
        for heading, card, about, keys, haystack in getattr(self, "code_cards", []):
            code_hit = not text or text in haystack or text in "codes simulation"
            about.setVisible(code_hit)
            shown = code_hit
            for key in keys:
                opt = option(key)
                hit = code_hit or any(text in s.lower() for s in (opt.label, opt.key, opt.help))
                self.editors[key][2].setVisible(hit)
                shown = shown or hit
            first = True
            for w in [about, *(self.editors[k][2] for k in keys)]:
                if not w.isHidden():
                    want = "rowFirst" if first else "row"
                    if w.objectName() != want:
                        _restyle(w, want)
                    first = False
            heading.setVisible(shown)
            card.setVisible(shown)
            if shown:
                matched_pages.add("Codes")

    def _components(self, rows):
        self.component_rows = {}
        for mod, purpose, found, version, cmd in settings_mod.component_status():
            row = self._row_frame(rows)
            lay = QtWidgets.QHBoxLayout(row)
            lay.setContentsMargins(16, 10, 16, 10)
            text = QtWidgets.QVBoxLayout()
            text.setSpacing(2)
            text.addWidget(QtWidgets.QLabel(purpose, objectName="rowLabel"))
            text.addWidget(QtWidgets.QLabel(mod, objectName="mono"))
            lay.addLayout(text, 1)
            if found:
                lay.addWidget(QtWidgets.QLabel(f"Installed {version}".strip(), objectName="badgeOk"))
            elif reqs := settings_mod.installable(mod):
                # pip in the Plugins side bar, also in the standalone app (its add-on folder)
                install = QtWidgets.QPushButton("Install", objectName="secondary",
                                                toolTip="pip install " + " ".join(reqs))
                install.clicked.connect(lambda _=False, r=reqs: self._install_component(r))
                lay.addWidget(install)
                lay.addWidget(QtWidgets.QLabel("Not installed", objectName="badgeOff"))
            else:
                lay.addWidget(QtWidgets.QLabel(cmd, objectName="mono"))
                copy = QtWidgets.QPushButton("Copy", objectName="secondary", toolTip="Copy the install command")
                copy.clicked.connect(lambda _=False, c=cmd: QtWidgets.QApplication.clipboard().setText(c))
                lay.addWidget(copy)
                lay.addWidget(QtWidgets.QLabel("Not installed", objectName="badgeOff"))
            self.component_rows[mod] = row

    def _install_component(self, requirements):
        """Install: keep the edits (Apply), close, then pip runs in the Plugins side bar, which asks first."""
        if self.apply():
            self.done(QtWidgets.QDialog.Accepted)
            QtCore.QTimer.singleShot(0, lambda: self.installRequested.emit(list(requirements)))
