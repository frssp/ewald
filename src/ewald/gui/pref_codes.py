"""The Codes and compute rows of Preferences: device, simulation codes, optional components."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from .. import settings as settings_mod
from ..settings import DEVICES, option
from .pref_widgets import Toggle, _restyle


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
        self.code_switches = {}   # name -> (Toggle, on when the page opened); saved by apply()
        state = plugins.installed()
        off = codes_mod.switched_off()
        for code in codes_mod.codes(include_off=True).values():
            col.addSpacing(16)
            heading = QtWidgets.QLabel(code.title.upper() + ("" if code.name not in off else "  ·  OFF"),
                                       objectName="sectionTitle")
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
            badge.setToolTip(f"Part of EWALD; its file formats are the {code.plugin} group of the Plugins side bar"
                             if builtin else code.origin)
            lay.addWidget(badge, 0, QtCore.Qt.AlignTop)
            on = code.name not in off
            switch = Toggle()
            switch.setObjectName(f"codeSwitch_{code.name}")
            switch.setChecked(on)
            switch.setAccessibleName(f"{code.title} on")
            switch.setToolTip(f"Use {code.title}'s run info, checks, workflow folders and thermo tables. Off keeps "
                              "its files opening (the readers stay; the Plugins side bar switches those).")
            switch.toggled.connect(lambda checked, h=heading, t=code.title: self._code_switched(h, t, checked))
            lay.addWidget(switch, 0, QtCore.Qt.AlignTop)
            self.code_switches[code.name] = (switch, on)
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

    def _code_switched(self, heading, title, on):
        """Show the new state in the heading; the switch is saved with OK/Apply (``_apply_code_switches``)."""
        heading.setText(title.upper() + ("" if on else "  ·  OFF"))

    def _apply_code_switches(self):
        """Save the code switches that changed (``<config dir>/plugins.json``, :func:`ewald.codes.set_enabled`)."""
        from .. import codes as codes_mod

        for name, (w, was) in list(getattr(self, "code_switches", {}).items()):
            if w.isChecked() != was:
                codes_mod.set_enabled(name, w.isChecked())
                self.code_switches[name] = (w, w.isChecked())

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
