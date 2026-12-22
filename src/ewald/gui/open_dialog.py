"""File › Open: the file dialog with a Frames field, so a long trajectory can be opened in part
(``load(path, frames="::10")``) without reading every frame first."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

FRAMES_HINT = "all  (::10 every 10th, 100: from frame 100, -1 the last)"
FRAMES_TIP = ("Which frames to open, as ASE's index or Python's slice: start:stop:step, counted from 0. "
              "Empty opens every frame. The notebook's load() cell gets the same frames=.")


def parse_frames(text: str):
    """The Frames field as ``frames=`` of :func:`ewald.load`: None for every frame, else the
    ``"start:stop:step"`` text (``"5"`` is frame 5 alone). Raises ValueError for anything else."""
    from ..io import frame_selection

    text = (text or "").strip()
    if not text or text.lower() == "all":
        return None
    if "," in text:      # "0, 5, 10": a list of frame numbers
        try:
            return frame_selection([int(p) for p in text.split(",") if p.strip()])
        except (TypeError, ValueError):
            raise ValueError(f"frames {text!r}: give start:stop:step (::10) or frame numbers (0, 5, 10)") from None
    return frame_selection(text)


class OpenDialog(QtWidgets.QFileDialog):
    """A file dialog for one file or several, with a Frames field under the file type.

    The OS's own dialog cannot hold an extra field, so this is Qt's, on every platform alike. Its
    side bar lists the home folder, the desktop, documents, downloads and the drives."""

    def __init__(self, parent=None, name_filter: str = "", directory: str = ""):
        super().__init__(parent, "Open", directory, name_filter)
        self.setObjectName("openDialog")
        self.setOption(QtWidgets.QFileDialog.DontUseNativeDialog, True)
        self.setFileMode(QtWidgets.QFileDialog.ExistingFiles)
        self.setAcceptMode(QtWidgets.QFileDialog.AcceptOpen)
        self._side_bar()
        self.frames_edit = QtWidgets.QLineEdit(self)
        self.frames_edit.setObjectName("openFrames")
        self.frames_edit.setPlaceholderText(FRAMES_HINT)
        self.frames_edit.setToolTip(FRAMES_TIP)
        self.frames_edit.setClearButtonEnabled(True)
        self.frames_edit.textChanged.connect(self._check)
        label = QtWidgets.QLabel("&Frames:", self)
        label.setBuddy(self.frames_edit)
        label.setToolTip(FRAMES_TIP)
        self.frames_error = QtWidgets.QLabel(self)
        self.frames_error.setObjectName("openFramesError")
        self.frames_error.setVisible(False)
        grid = self.layout()
        if isinstance(grid, QtWidgets.QGridLayout):   # Qt's dialog: file name, file type, then ours
            row = grid.rowCount()
            grid.addWidget(label, row, 0)
            grid.addWidget(self.frames_edit, row, 1)
            grid.addWidget(self.frames_error, row + 1, 1)
        self.resize(820, 520)

    def _side_bar(self):
        places = [QtCore.QStandardPaths.HomeLocation, QtCore.QStandardPaths.DesktopLocation,
                  QtCore.QStandardPaths.DocumentsLocation, QtCore.QStandardPaths.DownloadLocation]
        urls = []
        for place in places:
            path = QtCore.QStandardPaths.writableLocation(place)
            if path and QtCore.QDir(path).exists():
                url = QtCore.QUrl.fromLocalFile(path)
                if url not in urls:
                    urls.append(url)
        urls += [QtCore.QUrl.fromLocalFile(d.absolutePath()) for d in QtCore.QDir.drives()]   # C:\, D:\ or /
        self.setSidebarUrls(urls)

    def _check(self, text):
        try:
            parse_frames(text)
            error = ""
        except (TypeError, ValueError) as exc:
            error = str(exc)
        self.frames_error.setText(error)
        self.frames_error.setVisible(bool(error))
        self.frames_edit.setProperty("invalid", bool(error))   # theme.py: QLineEdit[invalid="true"]
        self.frames_edit.style().unpolish(self.frames_edit)
        self.frames_edit.style().polish(self.frames_edit)

    def frames(self):
        return parse_frames(self.frames_edit.text())

    def accept(self):
        try:
            self.frames()
        except (TypeError, ValueError) as exc:
            self._check(self.frames_edit.text())
            self.frames_edit.setFocus()
            self.frames_error.setText(str(exc))
            return
        super().accept()


_last_dir = ""


def ask_open(parent, name_filter: str = ""):
    """Show File › Open. Returns ``(paths, frames)`` (``frames`` as ``load(frames=)`` takes it) or
    None when cancelled. Tests replace this function."""
    global _last_dir
    dlg = OpenDialog(parent, name_filter, _last_dir)
    try:
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return None
        paths = dlg.selectedFiles()
        _last_dir = dlg.directory().absolutePath()
        return paths, dlg.frames()
    finally:
        dlg.deleteLater()
