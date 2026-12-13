"""GUI tests: Help › Check for updates (gui/update_dialog.py) with GitHub faked."""
import json
import os
import sys

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "xcb" if os.environ.get("DISPLAY") else "offscreen")
from PySide6 import QtCore, QtWidgets  # noqa: E402

from ewald import settings as settings_mod  # noqa: E402
from ewald import updates as u  # noqa: E402


class FakeWindow(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.settings = settings_mod.load()
        self.messages, self.restarts = [], []

    def message(self, text, error=False):
        self.messages.append(text)

    def restart_app(self, start=None):
        self.restarts.append(start([sys.executable, "-m", "ewald", "gui"]))
        return True


def wait(app, cond, ms=5000):
    timer = QtCore.QElapsedTimer()
    timer.start()
    while not cond() and timer.elapsed() < ms:
        app.processEvents()
    assert cond()


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("EWALD_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(u, "_uv", lambda: None)
    return tmp_path


def test_dialog_shows_the_gap_and_updates_through_the_helper(app, config, monkeypatch):
    from ewald.gui import update_dialog

    wheel_dir = config / "wheels"

    def fake_check(channel=None):
        st = u.Status(u.Install("wheel", "0.2.0"), "main", "c" * 40, date="2026-12-13T00:00:00Z",
                      newer=True, behind=2, notes=["newest", "older"], url="https://github.com/x")
        return st

    def fake_plan(status):
        p = u.Plan(status, wheel_dir=str(wheel_dir), target_commit=status.target, summary="Build and install.")
        p.steps = [u.Step("Making the wheel", call=lambda plan: (wheel_dir.mkdir(),
                                                                (wheel_dir / "ewald-0.2.0-py3-none-any.whl").write_bytes(b""))),
                   u.Step("Talking", command=[sys.executable, "-c", "print('built it')"])]
        return p

    monkeypatch.setattr(u, "plan", fake_plan)
    started = []
    monkeypatch.setattr(update_dialog, "_start_detached", lambda cmd: started.append(cmd) or True)
    win = FakeWindow()
    dialog = update_dialog.UpdateDialog(win, check=fake_check)
    wait(app, lambda: dialog.update_button.isEnabled())
    assert "2 commits newer" in dialog.latest.text() and dialog.notes.toPlainText() == "newest\nolder"
    assert dialog.plan_label.text() == "Build and install."
    dialog.update_button.click()
    wait(app, lambda: win.restarts)
    assert "built it" in dialog.notes.toPlainText()
    cmd = started[0]
    assert cmd[:2] == [sys.executable, "-I"] and cmd[2].endswith("update_helper.py")
    job = json.loads(open(cmd[3], encoding="utf-8").read())
    assert job["relaunch"] == [sys.executable, "-m", "ewald", "gui"] and os.getpid() in job["pids"]
    assert job["commands"][0][-1].endswith("ewald-0.2.0-py3-none-any.whl")
    assert job["state"]["commit"] == "c" * 40


def test_failed_step_keeps_ewald_open(app, config, monkeypatch):
    from ewald.gui import update_dialog

    st = u.Status(u.Install("wheel", "0.2.0"), "main", "c" * 40, newer=True)

    def fake_plan(status):
        p = u.Plan(status, summary="x")
        p.steps = [u.Step("Building", command=[sys.executable, "-c", "import sys; sys.exit(2)"])]
        return p

    monkeypatch.setattr(u, "plan", fake_plan)
    win = FakeWindow()
    dialog = update_dialog.UpdateDialog(win, check=lambda channel=None: st)
    wait(app, lambda: dialog.update_button.isEnabled())
    dialog.update_button.click()
    wait(app, lambda: "stopped" in dialog.plan_label.text())
    assert not win.restarts and "exit code 2" in dialog.plan_label.text()


def test_channel_choice_is_saved_and_rechecked(app, config):
    from ewald.gui import update_dialog

    asked = []
    win = FakeWindow()

    def fake_check(channel=None):
        asked.append(channel)
        return u.Status(u.Install("wheel", "0.2.0"), "release", "v0.2.0", "0.2.0", "2026-10-28")

    dialog = update_dialog.UpdateDialog(win, check=fake_check)
    wait(app, lambda: asked and dialog.latest.text().startswith("Up to date"))
    dialog.channel.setCurrentIndex(dialog.channel.findData("main"))
    wait(app, lambda: len(asked) == 2)
    assert asked == ["auto", "main"] and settings_mod.load()["general.update_channel"] == "main"
    assert not dialog.update_button.isEnabled()


def test_check_error_is_shown(app, config):
    from ewald.gui import update_dialog

    def fail(channel=None):
        raise u.UpdateError("could not read main from GitHub: offline")

    dialog = update_dialog.UpdateDialog(FakeWindow(), check=fail)
    wait(app, lambda: "Could not check" in dialog.latest.text())
    assert "offline" in dialog.latest.text()
