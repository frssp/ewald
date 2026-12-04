"""The AI page of Preferences: provider, saved connections and API keys.

Keys go to the OS keychain through ``llm.credentials``, never into settings.json.
"""
from __future__ import annotations

import os

from PySide6 import QtCore, QtWidgets

from ..settings import option
from . import workers
from .theme import TOKENS


class AIPage:
    """Preferences › AI: provider, saved connections and API keys (mixin of PreferencesDialog)."""

    # rows the chosen provider uses: llm.<field> -> the Provider.options entry it needs
    _PROVIDER_ROWS = {"llm.route_prefix": "route_prefix", "llm.key_header": "key_header",
                      "llm.command": "command"}
    # rows an agent started as a program (an ACP agent such as OpenCode) has no use for
    _HTTP_ROWS = ("llm.base_url", "llm.headers")

    def _api_key_rows(self, rows):
        """Masked key field, where the key comes from, Test connection and Remove.

        The saved key is never loaded into the field; Apply/OK save what was typed into the
        keychain (``ewald.llm.credentials``), never into settings.json.
        """
        from ..llm import credentials

        self._key_removed = False
        self._key_worker = None
        self._loaded_key = self._loaded_from = None      # a saved connection's key, not applied yet
        self._profile_keys: dict = {}                    # name -> (provider, key) saved on this page
        self._profiles_seen = {n: v.get("provider") for n, v in (self.work["llm.profiles"] or {}).items()}
        row = self._row_frame(rows)
        grid = QtWidgets.QGridLayout(row)
        grid.setContentsMargins(16, 12, 16, 12)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(8)
        text = QtWidgets.QVBoxLayout()
        text.setSpacing(2)
        self.key_label = QtWidgets.QLabel("API key", objectName="rowLabel")
        text.addWidget(self.key_label)
        where = credentials.keyring_name()
        text.addWidget(QtWidgets.QLabel(
            f"Saved in {where}, never in the settings file." if where else
            "No system keychain here: saved to credentials.json in the settings folder, readable "
            "only by you.", objectName="rowHelp", wordWrap=True))
        self.key_status = QtWidgets.QLabel(objectName="rowHelp", wordWrap=True)
        text.addWidget(self.key_status)
        grid.addLayout(text, 0, 0)
        grid.setColumnStretch(0, 1)
        self.key_edit = QtWidgets.QLineEdit(objectName="field")
        self.key_edit.setEchoMode(QtWidgets.QLineEdit.Password)
        self.key_edit.setFixedWidth(self.EDITOR_WIDTH)
        self.key_edit.textChanged.connect(lambda _: self._key_note(""))
        grid.addWidget(self.key_edit, 0, 1, QtCore.Qt.AlignRight | QtCore.Qt.AlignTop)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addStretch()
        show = QtWidgets.QPushButton("Show", objectName="secondary", checkable=True, toolTip="Show the typed key")
        show.toggled.connect(lambda on: self.key_edit.setEchoMode(
            QtWidgets.QLineEdit.Normal if on else QtWidgets.QLineEdit.Password))
        buttons.addWidget(show)
        self.key_test = QtWidgets.QPushButton("Test connection", objectName="secondary",
                                              toolTip="Ask the API whether the key and model work (no tokens used)")
        self.key_test.clicked.connect(self.test_api_key)
        self.key_remove = QtWidgets.QPushButton("Remove", objectName="secondary",
                                                toolTip="Forget the saved key when you press Apply or OK")
        self.key_remove.clicked.connect(self.remove_api_key)
        buttons.addWidget(self.key_test)
        buttons.addWidget(self.key_remove)
        grid.addLayout(buttons, 1, 0, 1, 2)
        self.key_result = QtWidgets.QLabel(objectName="rowHelp", wordWrap=True)
        grid.addWidget(self.key_result, 2, 0, 1, 2)
        self.key_result.hide()
        self._key_status()

    def _provider(self):
        """The provider chosen on the AI page (Anthropic when the setting names an unknown one)."""
        from ..llm import providers

        try:
            return providers.get(self.work["llm.provider"])
        except KeyError:
            return providers.get()

    def _provider_changed(self, reset_model: bool = True):
        """Show the chosen provider's key, model suggestions and server address."""
        p = self._provider()
        if reset_model and not self._loading:
            self.key_edit.clear()
            self._key_removed = False
            self._loaded_key = self._loaded_from = None
            self._key_note("")
            if "llm.model" in self.editors:
                self.set_value("llm.model", "")   # a model id of the old provider means nothing to the new one
        self.key_label.setText(f"{p.label} {p.key_title}" + ("" if p.key_required else " (optional)"))
        self.key_edit.setPlaceholderText(p.key_hint)
        self.key_edit.setEnabled(bool(p.key_name))
        if "llm.model" in self.editors:
            combo = self.editors["llm.model"][0]
            loading, self._loading = self._loading, True
            text = combo.currentText()
            combo.clear()
            # an ACP agent's models come from the agent (Test connection lists them)
            models = p.models or (p.env_models() if p.sdk == "acp" and p.env_models else {})
            for model_id, label in models.items():
                combo.addItem(model_id)
                combo.setItemData(combo.count() - 1, label, QtCore.Qt.ToolTipRole)
            combo.setEditText(text)
            combo.lineEdit().setPlaceholderText(f"Default: {p.default_model}" if p.default_model else "Model id")
            self._loading = loading
        self._connection_rows(p)
        self._key_status()

    def _row_applies(self, key) -> bool:
        p = self._provider()
        if key == "llm.effort":
            return p.effort
        if key in self._HTTP_ROWS and p.sdk == "acp":
            return False
        return key not in self._PROVIDER_ROWS or self._PROVIDER_ROWS[key] in p.options

    def _connection_rows(self, p):
        """Placeholders saying what an empty field falls back to; hide rows the provider ignores."""
        if "llm.base_url" not in self.editors:
            return
        url = p.base_url or (p.model_url(self.work["llm.model"] or p.default_model) if p.model_url else "")
        self.editors["llm.base_url"][0].setPlaceholderText(
            url or ("Required: the server address" if p.model_url else "The provider's own address"))
        self.editors["llm.route_prefix"][0].setPlaceholderText(p.model_prefix() or "None")
        self.editors["llm.key_header"][0].setPlaceholderText("Authorization: Bearer")
        self.editors["llm.headers"][0].setPlaceholderText("Name: value; Request-Id: {uuid}")
        self.editors["llm.timeout"][0].setSpecialValueText("Provider default")
        if "llm.command" in self.editors:
            self.editors["llm.command"][0].setPlaceholderText("opencode (on PATH)")
        if hasattr(self, "search"):
            self._search(self.search.text())

    def save_profile(self, name: str):
        """Save the provider, model and connection shown now as ``name`` (Apply/OK keep it), with
        a copy of the key typed or saved for the provider (into the keychain on Apply)."""
        from ..llm import credentials
        from ..llm.providers import profile_from_settings

        p = self._provider()
        key = None
        if p.key_name and not self._key_removed:
            key = self.key_edit.text().strip() or self._loaded_key or credentials.stored_api_key(p)[0]
        self._profile_keys[name] = (p.name, key)
        box = self.editors["llm.profiles"][0]
        profiles = {**box.profiles, name: profile_from_settings(self.work)}
        box.set(profiles, name)
        self.work["llm.profiles"] = profiles
        self._mark("llm.profiles")

    def load_profile(self, name: str):
        """Fill the AI rows from the saved connection ``name``."""
        from ..llm.providers import PROFILE_FIELDS

        from ..llm import credentials

        saved = self.work["llm.profiles"].get(name)
        if not saved:
            return
        for field in PROFILE_FIELDS:   # provider first: switching it clears the model
            key = f"llm.{field}"
            self.set_value(key, saved.get(field, option(key).default))
        self.editors["llm.profiles"][0].set(self.work["llm.profiles"], name)
        # the connection's own key (saved with it), used for its provider when you press Apply
        p = self._provider()
        pending = self._profile_keys.get(name)
        if pending is not None and pending[0] == p.name:
            key = pending[1]
        else:
            try:
                key = credentials.profile_key(name, p) if p.key_name else None
            except Exception:
                key = None
        self.key_edit.clear()
        self._key_removed = False
        self._loaded_key = key or None
        self._loaded_from = name if key else None
        self._key_status()

    def _key_status(self):
        from ..llm import credentials

        p = self._provider()
        key, source = (None, None) if self._key_removed else credentials.stored_api_key(p)
        var, env = next(((v, os.environ[v].strip()) for v in p.env_vars if os.environ.get(v, "").strip()),
                        (p.env_var, ""))
        if self._key_removed:
            text = "Will be removed when you press Apply."
        elif self._loaded_key:
            text = (f"Key of the saved connection {self._loaded_from} ({credentials.mask(self._loaded_key)}); "
                    f"used for {p.label} when you press Apply.")
        elif key:
            text = f"Saved key {credentials.mask(key)}."
            if env:
                text += f" It is used instead of ${var}."
        elif env:
            text = f"Using ${var} from the environment ({credentials.mask(env)})."
        else:
            text = "Not set. " + (p.key_help or (f"Or set ${p.env_var}." if p.env_var else ""))
        self.key_status.setText(text.strip())
        self.key_remove.setEnabled(bool(key) and not self._key_removed)

    def _key_note(self, text, ok=None):
        self.key_result.setVisible(bool(text))
        self.key_result.setText(text)
        self._key_ok = ok
        self.key_result.setStyleSheet("" if ok is None else f"color: {TOKENS['ok' if ok else 'error']};")

    def remove_api_key(self):
        self._key_removed = True
        self._loaded_key = self._loaded_from = None
        self.key_edit.clear()
        self._key_status()

    def test_api_key(self, wait: bool = False):
        """Check the typed key (or the current one) against the Models API in a worker thread."""
        from ..llm import credentials

        if self._key_worker is not None and self._key_worker.isRunning():
            return
        key = self.key_edit.text().strip() or None
        from ..llm.providers import from_settings

        try:
            p = from_settings(self.work)["provider"]   # with the address, headers and options shown
        except KeyError:
            p = self._provider()
        model = self.work["llm.model"] or None
        self.key_test.setEnabled(False)
        self._key_note("Testing…")
        worker = workers.detach(QtCore.QThread())  # the dialog may close first
        result = {}
        worker.run = lambda: result.update(r=credentials.check(key, model, provider=p))

        def done():
            if not workers.alive(self.key_test):   # the dialog closed meanwhile
                return
            ok, msg = result.get("r", (False, "no result"))
            if ok and p.sdk == "acp":
                self._provider_changed(reset_model=False)   # the models the agent offers
            self._key_note(msg, ok)
            self.key_test.setEnabled(True)

        worker.finished.connect(done)
        self._key_worker = worker
        worker.start()
        if wait:
            worker.wait()
            QtWidgets.QApplication.processEvents()

    def _apply_api_key(self):
        from ..llm import credentials

        typed = self.key_edit.text().strip()
        p = self._provider()
        try:
            if typed and p.key_name:
                credentials.save_api_key(typed, p)
                self.key_edit.clear()
            elif self._loaded_key and p.key_name:
                if self._loaded_key != credentials.stored_api_key(p)[0]:
                    credentials.save_api_key(self._loaded_key, p)
            elif self._key_removed:
                credentials.delete_api_key(p)
            self._apply_profile_keys(credentials)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "Preferences", f"Could not save the API key:\n{exc}")
        self._key_removed = False
        self._loaded_key = self._loaded_from = None
        self._key_status()

    def _apply_profile_keys(self, credentials):
        """Keys of connections saved or deleted on this page, into or out of the keychain."""
        profiles = self.work["llm.profiles"]
        for name, (provider, key) in list(self._profile_keys.items()):
            if name in profiles:
                if key:
                    credentials.save_profile_key(name, key, provider)
                else:
                    credentials.delete_profile_key(name, provider)
        for name, provider in list(self._profiles_seen.items()):
            if name not in profiles and provider:
                credentials.delete_profile_key(name, provider)
        self._profile_keys.clear()
        self._profiles_seen = {n: v.get("provider") for n, v in profiles.items()}
