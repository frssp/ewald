"""The View tab's Camera and Light cards."""
from __future__ import annotations

from PySide6 import QtWidgets

from .display_widgets import _short


class CameraLightCards:
    """The View tab's Camera and Light cards."""

    def _camera_editor(self):
        """What the notebook's view says about the camera and frame; Save writes the current one."""
        w = QtWidgets.QWidget()
        f = self._form_layout(w)
        view = getattr(self.pipeline, "view", None) if self.pipeline is not None else None
        values = self._set_keys()

        def shown(key, default):
            return _short(values[key]) if key in values else default

        if view is not None and "camera" in values:
            self._row(f, "Camera", QtWidgets.QLabel("saved exactly", objectName="viewValue"), "camera")
        else:
            self._row(f, "Direction", QtWidgets.QLabel(shown("direction", "iso"), objectName="viewValue"), "direction")
            self._row(f, "Zoom", QtWidgets.QLabel(shown("zoom", "1.0"), objectName="viewValue"), "zoom")
        ortho = values.get("orthographic", True)
        self._row(f, "Projection", QtWidgets.QLabel("orthographic" if ortho else "perspective",
                                                    objectName="viewValue"), "orthographic")
        self._row(f, "Frame", QtWidgets.QLabel(shown("frame", "the timeline's"), objectName="viewValue"), "frame")
        box = self._light_editor()
        self._marks.append((box, ("light",)))
        f.addRow(box)
        save = QtWidgets.QPushButton("Save camera", toolTip="Write the current camera and frame into the "
                                                            "notebook's view(pipe, ...) cell")
        save.clicked.connect(self.cameraRequested.emit)
        f.addRow(self._buttons(save))
        return w

    def _light_editor(self):
        """The key light (the view's ``light``) as azimuth/elevation from the viewer and intensity; unchecked,
        each renderer lights the scene its own default way."""
        import math

        from ..render import light_params

        d, k = light_params(self.style.light)
        box, g = self._group("Light", self.style.light is not None,
                             "Key light for the viewport and every renderer, relative to the viewer: azimuth turns "
                             "it right, elevation up. Unchecked: the default light (upper left).")
        az = QtWidgets.QDoubleSpinBox(minimum=-180, maximum=180, singleStep=15, decimals=0, suffix="°",
                                      value=round(math.degrees(math.atan2(d[0], d[2]))))
        el = QtWidgets.QDoubleSpinBox(minimum=-90, maximum=90, singleStep=15, decimals=0, suffix="°",
                                      value=round(math.degrees(math.asin(max(-1.0, min(1.0, d[1]))))))
        strength = QtWidgets.QDoubleSpinBox(minimum=0, maximum=3, singleStep=0.1, decimals=2, value=k)
        self.light_widgets = {"box": box, "azimuth": az, "elevation": el, "intensity": strength}

        def apply(*_):
            self.style.light = {"azimuth": az.value(), "elevation": el.value(), "intensity": strength.value()} \
                if box.isChecked() else None
            self._emit()

        box.toggled.connect(apply)
        for spin in (az, el, strength):
            spin.valueChanged.connect(apply)
        self._row(g, "Azimuth", az)
        self._row(g, "Elevation", el)
        self._row(g, "Intensity", strength)
        return box
