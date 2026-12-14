"""Help › Check for updates: compare this EWALD with GitHub and update it (:mod:`ewald.updates`)."""
from __future__ import annotations

import os

from PySide6 import QtCore, QtGui, QtWidgets

from .. import updates
from . import workers

CHANNEL_LABELS = {"auto": "Automatic", "main": "main (newest commit)", "release": "Latest release"}


class UpdateDialog(QtWidgets.QDialog):
    """Shows what is installed, what GitHub has and what changed; "Update and restart" runs the
    preparing steps here (downloads and builds, with their output), then closes the window and
    leaves the file replacing to :mod:`ewald.update_helper`, which starts EWALD again."""

    def __init__(self, window, check=None):
        super().__init__(window)
        self.window_ = window
        self._check = check or updates.check
        self.status: updates.Status | None = None
        self.plan: updates.Plan | None = None
        self._step = 0
        self._process: QtCore.QProcess | None = None
        self.setWindowTitle("Check for updates")
        self.setObjectName("updateDialog")
        self.resize(620, 440)
        lay = QtWidgets.QVBoxLayout(self)
        self.installed = QtWidgets.QLabel(wordWrap=True, textInteractionFlags=QtCore.Qt.TextSelectableByMouse)
        self.latest = QtWidgets.QLabel(wordWrap=True)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Update from:"))
        self.channel = QtWidgets.QComboBox()
        for key, label in CHANNEL_LABELS.items():
            self.channel.addItem(label, key)
        current = self._settings().get("general.update_channel")
        self.channel.setCurrentIndex(max(0, self.channel.findData(current)))
        self.channel.currentIndexChanged.connect(self._channel_changed)
        row.addWidget(self.channel)
        row.addStretch(1)
        self.notes = QtWidgets.QPlainTextEdit(readOnly=True)
        self.notes.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        self.plan_label = QtWidgets.QLabel(wordWrap=True)
        buttons = QtWidgets.QDialogButtonBox()
        self.update_button = buttons.addButton("Update and restart", QtWidgets.QDialogButtonBox.AcceptRole)
        self.page_button = buttons.addButton("Open on GitHub", QtWidgets.QDialogButtonBox.ActionRole)
        self.close_button = buttons.addButton(QtWidgets.QDialogButtonBox.Close)
        self.update_button.clicked.connect(self.start_update)
        self.page_button.clicked.connect(self.open_page)
        self.close_button.clicked.connect(self.reject)
        for w in (self.installed, self.latest):
            lay.addWidget(w)
        lay.addLayout(row)
        lay.addWidget(self.notes, 1)
        lay.addWidget(self.plan_label)
        lay.addWidget(buttons)
        self.refresh()

    def _settings(self):
        settings = getattr(self.window_, "settings", None) or getattr(self, "_own_settings", None)
        if settings is None:
            from ..settings import load

            settings = self._own_settings = load()
        return settings

    # ------------------------------------------------------------ checking
    def _channel_changed(self):
        settings = self._settings()
        settings["general.update_channel"] = self.channel.currentData()
        settings.save()
        self.refresh()

    def refresh(self):
        self.status = self.plan = None
        self.update_button.setEnabled(False)
        self.page_button.setEnabled(False)
        self.latest.setText("Asking GitHub…")
        self.notes.clear()
        self.plan_label.clear()
        channel = self.channel.currentData()
        workers.start(lambda: self._check(channel=channel), self._checked)

    def _checked(self, status, error):
        if not workers.alive(self):
            return
        if error:
            self.latest.setText(f"Could not check: {error}")
            return
        self.status = status
        self.installed.setText("Installed: " + status.install.describe())
        self.latest.setText(status.describe() + (f" {status.message}" if status.message and status.newer else ""))
        self.notes.setPlainText("\n".join(status.notes))
        self.page_button.setEnabled(bool(status.url))
        self.plan = updates.plan(status)
        if self.plan.blocked:
            self.plan_label.setText(self.plan.blocked if status.newer else "")
        else:
            self.plan_label.setText(self.plan.summary)
            self.update_button.setText("Open download page" if self.plan.open_url else "Update and restart")
            self.update_button.setEnabled(True)
        updates.mark_checked(status)

    def open_page(self):
        if self.status and self.status.url:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl(self.status.url))

    # ------------------------------------------------------------ updating
    def start_update(self):
        p = self.plan
        if p is None or p.blocked:
            return
        if p.open_url:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl(p.open_url))
            return
        self.update_button.setEnabled(False)
        self.channel.setEnabled(False)
        self.notes.clear()
        self._step = 0
        self._next_step()

    def _say(self, text: str):
        self.notes.appendPlainText(text)

    def _next_step(self):
        p = self.plan
        if self._step >= len(p.steps):
            self._prepared()
            return
        step = p.steps[self._step]
        self._step += 1
        self.plan_label.setText(f"{step.label}… (step {self._step} of {len(p.steps)})")
        self._say(f"— {step.label}")
        if step.call is not None:
            workers.start(lambda: step.call(p), self._call_done)
            return
        cmd = step.command() if callable(step.command) else step.command
        if not cmd:
            self._next_step()
            return
        self._say("$ " + " ".join(cmd))
        proc = self._process = QtCore.QProcess(self)
        proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        for k, v in updates._install_env().items():
            env.insert(k, v)
        proc.setProcessEnvironment(env)
        if step.cwd:
            proc.setWorkingDirectory(step.cwd)
        proc.readyReadStandardOutput.connect(
            lambda: self._say(bytes(proc.readAllStandardOutput()).decode("utf-8", "replace").rstrip()))
        proc.finished.connect(lambda code, status: self._process_done(proc, -1 if status == QtCore.QProcess.CrashExit else code))
        proc.errorOccurred.connect(lambda err: err == QtCore.QProcess.FailedToStart and self._process_done(proc, -1))
        proc.start(cmd[0], cmd[1:])

    def _process_done(self, proc, code):
        if proc is not self._process:
            return
        self._process = None
        if code:
            self._failed(f"exit code {code}")
        else:
            self._next_step()

    def _call_done(self, _result, error):
        if not workers.alive(self) or self.plan is None:
            return
        if error:
            self._failed(error)
        else:
            self._next_step()

    def _failed(self, error: str):
        self._say(f"Failed: {error}")
        self.plan_label.setText(f"The update stopped: {error}. EWALD was not changed.")
        self.channel.setEnabled(True)

    def _prepared(self):
        """Everything is downloaded and built: close the window (asking to save notebooks) and
        hand over to the helper, or to the installer."""
        p = self.plan
        try:
            p.finish()                    # a missing wheel shows here, not after the window closed
        except updates.UpdateError as e:
            self._failed(str(e))
            return

        def start(cmd):
            if p.installer:
                return _start_detached([p.installer])          # setup.exe starts EWALD again itself
            return _start_detached(updates.helper_command(p, cmd))

        self.plan_label.setText("Ready. EWALD closes, finishes the update and opens again.")
        self.accept()
        restart = getattr(self.window_, "restart_app", None)
        if restart is None or not restart(start=start):
            self.window_.message("Update ready; it is installed when you choose Update and restart again.")

    def reject(self):
        self.stop()
        super().reject()

    def stop(self):
        """Kill a running download or build before the dialog goes away."""
        p, self._process = self._process, None
        if p is not None and p.state() != QtCore.QProcess.NotRunning:
            p.kill()
            p.waitForFinished(3000)

    def closeEvent(self, event):
        self.stop()
        super().closeEvent(event)


def _start_detached(cmd) -> bool:
    started = QtCore.QProcess.startDetached(cmd[0], cmd[1:], os.getcwd())
    return started[0] if isinstance(started, tuple) else bool(started)
