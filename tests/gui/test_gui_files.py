"""GUI tests: File menu paths that had no test of their own: Export data, failed opens and sessions,
the NEB and workflow folder dialogs. Shared fixtures are in ``tests/gui/conftest.py``."""
import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "xcb" if os.environ.get("DISPLAY") else "offscreen")
from PySide6 import QtWidgets  # noqa: E402

pytestmark = pytest.mark.skipif(not os.environ.get("DISPLAY"),
                                reason="main window needs an X display with OpenGL (xvfb-run)")


class _Boxes:
    """Records the message boxes a window opens and answers its questions."""

    def __init__(self, monkeypatch, answer=QtWidgets.QMessageBox.Yes):
        self.answer, self.asked, self.errors = answer, [], []
        monkeypatch.setattr(QtWidgets.QMessageBox, "question", self._question)
        monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *a, **k: self.errors.append(a[1:]))

    def _question(self, parent, title, text, *args, **kwargs):
        self.asked.append(title)
        return self.answer


def _save_as(monkeypatch, path, chosen=""):
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(path), chosen)))


def test_export_dialog_writes_one_or_all_frames(app, pipe, tmp_path, monkeypatch):
    """File › Export data: the chosen filter's extension is added to a bare name, a multi-frame
    format asks for all frames (Yes), the current one (No) or nothing (Cancel)."""
    from ewald import import_file
    from ewald.gui.app import MainWindow
    from ewald.gui.window_files import save_filters

    w = MainWindow(pipe)
    boxes = _Boxes(monkeypatch)
    chosen = next(f for f, name in save_filters() if name == "extxyz")
    _save_as(monkeypatch, tmp_path / "all", chosen)
    w.export_dialog()
    assert boxes.asked == ["Export trajectory"] and import_file(str(tmp_path / "all.extxyz")).num_frames == 2

    boxes.answer = QtWidgets.QMessageBox.No
    _save_as(monkeypatch, tmp_path / "one.extxyz", chosen)
    w.export_dialog()
    assert import_file(str(tmp_path / "one.extxyz")).num_frames == 1

    boxes.answer = QtWidgets.QMessageBox.Cancel
    _save_as(monkeypatch, tmp_path / "none.extxyz", chosen)
    w.export_dialog()
    assert not (tmp_path / "none.extxyz").exists()

    _save_as(monkeypatch, "")                       # the dialog closed
    w.export_dialog()
    assert len(boxes.asked) == 3 and not boxes.errors

    import ewald.io

    def broken(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(ewald.io, "export_file", broken)
    boxes.answer = QtWidgets.QMessageBox.Yes
    _save_as(monkeypatch, tmp_path / "x.extxyz", chosen)
    w.export_dialog()
    assert boxes.errors and boxes.errors[-1][0] == "Export failed" and "disk full" in boxes.errors[-1][1]
    w.close()


def test_failed_opens_report_and_keep_the_window(app, pipe, tmp_path, monkeypatch):
    """A file no reader can read, a broken session and a workflow no source knows each show one
    error box and leave the open pipeline as it was; closed dialogs do nothing."""
    from ewald.gui.app import MainWindow

    w = MainWindow(pipe)
    boxes = _Boxes(monkeypatch)
    bad = tmp_path / "bad.xyz"
    bad.write_text("this is not\nan xyz file\n", encoding="utf-8", newline="\n")
    assert w.open_file(str(bad)) is None
    assert boxes.errors[-1][0] == "Load failed" and w.pipeline is pipe
    session = tmp_path / "broken.ewald"
    session.write_text("{not json", encoding="utf-8", newline="\n")
    assert w.load_session(str(session)) is None
    assert boxes.errors[-1][0] == "Load session failed" and w.pipeline is pipe
    assert w.open_workflow("no-such-scheme:42") is None
    assert boxes.errors[-1][0] == "Open failed" and len(boxes.errors) == 3

    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: ""))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: ("", "")))
    w.open_neb_dialog()
    w.open_workflow_dialog()
    w.load_session_dialog()
    assert w.pipeline is pipe and len(boxes.errors) == 3 and not boxes.asked
    w.close()


def test_open_neb_dialog_opens_the_band_with_its_plot(app, vasp_dir, monkeypatch):
    from ewald.gui.app import MainWindow

    w = MainWindow()
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(vasp_dir / "neb")))
    w.open_neb_dialog()
    assert w.pipeline.num_frames == 5 and "NEB" in w.plots.table.currentText()
    w.close()


def test_session_dialogs_save_with_the_extension_and_reload(app, pipe, tmp_path, monkeypatch):
    """Save session as… adds .ewald to a bare name (Qt's own dialog on Linux does not) and the
    title names the file; Load session… restores the steps."""
    from ewald import modifiers as mods
    from ewald.gui.app import MainWindow
    from ewald.gui.window_files import SESSION_FILTER

    w = MainWindow(pipe)
    w.panel.add_modifier(mods.ColorCoding("Position.Z"))
    _save_as(monkeypatch, tmp_path / "work", SESSION_FILTER)
    path = w.save_session(ask=True)
    assert path == str(tmp_path / "work.ewald") and os.path.isfile(path) and w.windowTitle().endswith("work.ewald")
    assert w.save_session() == path                                 # later saves reuse the path
    w2 = MainWindow()
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (path, "")))
    w2.load_session_dialog()
    assert [m.name for m in w2.pipeline.modifiers] == ["ColorCoding"]
    w.close()
    w2.close()


def test_movie_export_offers_to_install_ffmpeg(app, pipe, tmp_path, monkeypatch):
    """Export movie to .mp4 without ffmpeg (the standalone app installs it on demand): the window
    offers Install ffmpeg (pip in the Plugins side bar), Save as GIF or Cancel."""
    from ewald import movie
    from ewald.gui.app import MainWindow

    w = MainWindow(pipe)
    monkeypatch.setattr(movie, "ffmpeg_executable", lambda: None)
    pick = {"text": "Install ffmpeg"}
    asked = []

    def exec_(box):
        asked.append(box.text())
        box._picked = next((b for b in box.buttons() if b.text() == pick["text"]), None)
        return 0

    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", exec_)
    monkeypatch.setattr(QtWidgets.QMessageBox, "clickedButton", lambda box: box._picked)
    installs = []
    monkeypatch.setattr(w, "install_packages", installs.append)
    assert w.export_movie(str(tmp_path / "m.mp4")) is None
    assert installs == [["imageio-ffmpeg"]] and "ffmpeg" in asked[0] and not (tmp_path / "m.mp4").exists()

    pick["text"] = "Save as GIF"
    out = w.export_movie(str(tmp_path / "m.mp4"))
    assert out == str(tmp_path / "m.gif") and os.path.getsize(out) > 100

    pick["text"] = "Cancel"
    assert w.export_movie(str(tmp_path / "c.mp4")) is None and len(installs) == 1 and len(asked) == 3
    assert w._movie_encoder_ready(str(tmp_path / "x.gif")) == str(tmp_path / "x.gif") and len(asked) == 3
