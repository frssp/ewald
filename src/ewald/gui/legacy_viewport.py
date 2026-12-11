"""The viewport on OpenGL 1.x (:mod:`ewald.gui.legacy_gl`), for SSH X11 forwarding.

Same toolbar, tools, picking and camera API as :class:`~ewald.gui.viewport.Viewport`; the 3D view
is a ``QOpenGLWindow`` drawing display lists instead of a VTK render window. It has no impostors,
FXAA or depth peeling, which forwarded GLX could not do anyway. The legends, color bar cards, atom
labels and measurement values are RGBA pictures drawn with ``glDrawPixels``, as the VTK view shows them.
"""
from __future__ import annotations

import time

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtOpenGL import QOpenGLWindow

from ..picking import ray_spheres
from ..render import default_radii
from .legacy_gl import FLAT_SPHERE_RESOLUTION, CameraPlotter, LegacyRenderer, pick_ray
from .theme import TOKENS
from .viewport import EMPTY_HINT, Viewport, _is_dark, control_click


def text_picture(text: str, size: float, color, *, shadow: bool = False, box=None) -> np.ndarray:
    """``text`` in bold DejaVu Sans of ``size`` px as an (H, W, 4) uint8 picture: with a dark drop
    shadow (VTK's point labels) or on a rounded ``box`` ``(rgb, alpha)`` (its measurement values)."""
    from PIL import Image, ImageDraw

    from ..colorbars import _font
    from ..colors import to_rgb

    font = _font(size, True)
    x0, y0, x1, y1 = font.getbbox(text)
    pad = max(2, round(size * 0.3)) if box is not None else 1
    w, h = int(x1 - x0) + 2 * pad + 1, int(y1 - y0) + 2 * pad + 1
    rgb = tuple(round(255 * c) for c in to_rgb(color))
    im = Image.new("RGBA", (w, h), rgb + (0,))
    d = ImageDraw.Draw(im)
    if box is not None:
        fill, alpha = box
        d.rounded_rectangle((0, 0, w - 1, h - 1), radius=pad,
                            fill=tuple(round(255 * c) for c in to_rgb(fill)) + (round(255 * alpha),))
    if shadow:
        d.text((pad - x0 + 1, pad - y0 + 1), text, font=font, fill=(0, 0, 0, 160))
    d.text((pad - x0, pad - y0), text, font=font, fill=rgb + (255,))
    return np.asarray(im)


class GLView(QOpenGLWindow):
    """Draws the renderer's display lists; mouse input goes to the owning viewport."""

    def __init__(self, viewport: LegacyViewport):
        super().__init__(QOpenGLWindow.NoPartialUpdate)
        fmt = QtGui.QSurfaceFormat()
        fmt.setDepthBufferSize(24)
        fmt.setProfile(QtGui.QSurfaceFormat.NoProfile)
        fmt.setVersion(1, 1)       # fixed function only: what indirect GLX offers
        self.setFormat(fmt)
        self.viewport = viewport
        self.renderer: LegacyRenderer | None = None
        self.pending = None         # (scene, kwargs) waiting for the context
        self.pending_overlay = None
        self.pending_images = None   # [(rgba, corner, dx, dy)] for LegacyRenderer.set_images
        self.pending_labels = None   # (points, keys, pictures) for LegacyRenderer.set_labels
        self.pending_marks = None    # (plane, slab, rgb) for LegacyRenderer.set_marks
        self.info = {"version": "", "renderer": "", "vendor": ""}

    def initializeGL(self):
        self.renderer = LegacyRenderer()
        self.renderer.setup_state()
        self.info = self.renderer.gl.info()

    def paintGL(self):
        r, vp = self.renderer, self.viewport
        if self.pending is not None:
            scene, kw = self.pending
            self.pending = None
            r.compile(scene, **kw)
            vp.plotter.bounds = r.bounds
            if vp._first_pending:
                vp._first_pending = False
                vp._reset_camera_now()
        if self.pending_overlay is not None:
            r.set_overlay(*self.pending_overlay)
            self.pending_overlay = None
        if self.pending_images is not None:
            r.set_images(self.pending_images)
            self.pending_images = None
        if self.pending_labels is not None:
            r.set_labels(*self.pending_labels)
            self.pending_labels = None
        if self.pending_marks is not None:
            r.set_marks(*self.pending_marks)
            self.pending_marks = None
        t = time.perf_counter()
        ratio = self.devicePixelRatio()
        frame = vp.frame_overlay.geometry(ratio) if vp.frame_overlay is not None else None
        r.draw(vp.plotter, round(self.width() * ratio), round(self.height() * ratio), axes=vp.show_axes, frame=frame)
        vp._render_time = time.perf_counter() - t
        vp._camera_check()

    # mouse: VTK trackball-camera conventions (left rotate, middle/Shift+left pan, right/wheel zoom)
    def mousePressEvent(self, e):
        self.viewport._dragging = True
        self.viewport.hover_leave()
        self._last = self._press = e.position()
        self._button = e.button()
        self._shift = bool(e.modifiers() & QtCore.Qt.ShiftModifier)

    def mouseMoveEvent(self, e):
        if getattr(self, "_press", None) is None:  # no button down: the hover readout
            if self.viewport.on_colorbar(e.position().x(), e.position().y()):
                self.setCursor(QtCore.Qt.PointingHandCursor)   # a click folds the color bar cards
                self._hand = True
                self.viewport.hover_leave()
                return
            if getattr(self, "_hand", False):   # not a cursor the Render frame set over its edges
                self._hand = False
                self.unsetCursor()
            self.viewport.hover_move(e.position().x(), e.position().y(), self.width(), self.height())
            return
        pos = e.position()
        dx, dy = pos.x() - self._last.x(), pos.y() - self._last.y()
        self._last = pos
        cam, h = self.viewport.plotter.camera, max(self.height(), 1)
        if self._button == QtCore.Qt.LeftButton and not self._shift:
            cam.Azimuth(-dx * 0.4)
            cam.Elevation(dy * 0.4)
            cam.OrthogonalizeViewUp()
        elif self._button in (QtCore.Qt.MiddleButton, QtCore.Qt.LeftButton):
            self.viewport.pan(dx / h, dy / h)
        elif self._button == QtCore.Qt.RightButton:
            self.viewport.zoom(1.01 ** -dy)
        self.update()

    def mouseReleaseEvent(self, e):
        press, button = getattr(self, "_press", None), getattr(self, "_button", None)
        self._press = None
        self.viewport._dragging = False
        if press is None:
            return
        pos = e.position()
        click = abs(pos.x() - press.x()) + abs(pos.y() - press.y()) <= 4
        if click and (button == QtCore.Qt.RightButton
                      or button == QtCore.Qt.LeftButton and control_click(e.modifiers())):
            self.viewport.contextMenuRequested.emit()
        elif click and button == QtCore.Qt.LeftButton:
            self.viewport.click(pos.x(), pos.y(), self.width(), self.height(),
                                extend=bool(e.modifiers() & QtCore.Qt.ShiftModifier))

    def keyPressEvent(self, e):
        # key events go to this native window, not to the widgets around it: Esc clears the picks
        if e.key() == QtCore.Qt.Key_Escape:
            self.viewport._escape()
        else:
            super().keyPressEvent(e)

    def leaveEvent(self, e):
        self.viewport.hover_leave()

    def wheelEvent(self, e):
        self.viewport.zoom(1.1 ** (e.angleDelta().y() / 120))
        self.update()


class LegacyViewport(Viewport):
    """:class:`Viewport` drawing with OpenGL 1.x display lists (``Preferences › 3D view``)."""

    backend = "legacy-gl"
    uses_vtk = False   # its GLView asks for its own OpenGL 1.x format
    lazy_view = False  # cheap to build, and its GL window and caption are used right away
    hud_overlay = False  # widgets can't be drawn over its native GL window: the chips sit around it
    frame_overlay = None  # the Render frame (gui.render_frame.RenderFrame) it draws, set by the frame

    @property
    def frame_window(self):
        """The window the Render frame takes its mouse events from: the native GL window."""
        return self.view

    def _create_view(self) -> QtWidgets.QWidget:
        self.anti_aliasing = False
        self._paint_driven = False  # render() -> plotter.render() -> one QOpenGLWindow update
        self._first_pending = True
        self.view = GLView(self)
        self.plotter = CameraPlotter(self.view.update)
        self.plotter.enable_parallel_projection()
        container = self._container = QtWidgets.QWidget.createWindowContainer(self.view, self)
        container.setFocusPolicy(QtCore.Qt.StrongFocus)
        container.setMinimumSize(200, 150)
        # a native GL window can't have widgets drawn over it: the frame text goes above it
        self.caption = QtWidgets.QLabel(objectName="muted")
        self.caption.setContentsMargins(6, 2, 6, 2)
        box = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.caption)
        lay.addWidget(container, 1)
        return box

    def _gl_widget(self):
        return self._container

    def _gl_image(self):
        return self.view.grabFramebuffer()

    # ------------------------------------------------------------------ scene
    def scene_prebuilder(self, interactive: bool = False):
        return None   # draws its own display lists from the data (bonds are still searched ahead)

    def redraw_from_scratch(self):
        """Every redraw compiles the whole scene again here: just redraw."""
        self.redraw()

    def redraw(self, coarse: bool = False):
        from ..scene import SceneContext, build

        t0 = time.perf_counter()
        light, flat, explicit = None, False, None
        if self.data is None:
            from ..scene import Scene

            scene = Scene()
        else:
            from ..color_rule import take

            kw = dict(self.style.scene_kwargs())
            light = kw.pop("light", None)
            flat = kw.get("atom_style") == "flat"
            explicit = kw.pop("sphere_resolution", None)
            shown = take(self.data, kw)   # the view's color_by (display only)
            scene = build(shown, ctx=SceneContext(), visuals=kw.pop("visuals", None), **kw)
        dark = _is_dark(self.style.background)
        from ..colors import to_rgb

        ink = to_rgb(self.style.cell_color or ("#AEB4BE" if dark else "black"))
        if not explicit:   # flat discs show only their outline: a coarse mesh looks like a polygon
            explicit = max(self.sphere_resolution, FLAT_SPHERE_RESOLUTION) if flat else min(self.sphere_resolution, 12)
        self.view.pending = (scene, {"sphere_resolution": explicit,
                                     "background": to_rgb(self.style.background), "ink": ink, "light": light,
                                     "flat": flat})
        if self._first and self.data is not None:
            self._first = False
            self._first_pending = True
        self._set_controls(self.data is not None)
        self.caption.setText(EMPTY_HINT if self.data is None else self.overlay_text if self.show_overlay else "")
        self.caption.setVisible(bool(self.caption.text()))
        self.view.pending_images = self._cards(None if self.data is None else shown, scene.legends)
        self.view.pending_labels = self._label_pictures(kw.get("labels") if self.data is not None else None,
                                                        kw.get("measurements") if self.data is not None else None,
                                                        dark)
        self._draw_picks()
        self.coarse = False
        self.view.update()
        self._build_time = time.perf_counter() - t0

    def _cards(self, data, legends) -> list:
        """The color bar cards (top right), the color rule swatches and the type legend (top left) as
        pictures for :meth:`LegacyRenderer.set_images`: the same images and places as the VTK view's
        ``_draw_colorbars``, ``_draw_color_legend`` and ``_draw_type_legend``."""
        self._has_colorbar = False
        self._colorbar_box = None
        if data is None:
            return []
        from ..colorbars import colorbar_items, items_rgba
        from ..overlays import color_legends, color_rule_items, ink_color, type_legend_rgba

        ratio = self.view.devicePixelRatio()
        W, H = max(1, round(self.view.width() * ratio)), max(1, round(self.view.height() * ratio))
        ink = ink_color(self.style.background, False)
        unit = self.COLORBAR_FONT * ratio
        cards, below = [], 4 * ratio
        if self.show_legend:
            bars = color_legends(data, legends)
            if bars:
                items = colorbar_items(bars, (W, H), unit=unit, ink=ink, background=self.style.background,
                                       collapsed=bool(getattr(self.style, "colorbar_collapsed", False)), chevrons=True)
                rgba, x0, y0 = items_rgba(items, ink)
                cards.append((rgba, "tr", x0 - W, y0))
                self._colorbar_box = ((x0 - W) / ratio, y0 / ratio, (x0 + rgba.shape[1] - W) / ratio,
                                      (y0 + rgba.shape[0]) / ratio)
                self._has_colorbar = True
        if self.show_type_legend:
            rgba = type_legend_rgba(data, int(round(unit)), self.style.background,
                                    getattr(self.style, "type_colors", None) or None,
                                    getattr(self.style, "type_transparency", None) or None)
            if rgba is not None:
                cards.append((rgba, "tl", 4 * ratio, 4 * ratio))
                below = 4 * ratio + rgba.shape[0] + 8 * ratio
        if self.show_legend:
            right = not self._has_colorbar
            items = color_rule_items(data, self.style.type_colors, {"small": int(round(unit))}, (W, H),
                                     right=right, y=0)
            if items:
                rgba, x0, y0 = items_rgba(items, ink)
                cards.append((rgba, "tr", x0 - W, y0) if right else (rgba, "tl", 12 * ratio, below))
        return cards

    def _label_pictures(self, labels, measurements, dark: bool):
        """Atom labels and the values of the view's ``measurements`` as pictures at 3D points, like the
        VTK view's ``_draw_labels`` and ``_draw_measurements``: (points, keys, pictures)."""
        from .. import measure
        from ..overlays import atom_label_mask, atom_label_texts, label_params
        from ..scene import MEASUREMENT_COLOR

        ratio = self.view.devicePixelRatio()
        points, keys, pictures = [], [], {}
        if labels:
            try:
                params = label_params(labels)
                idx = np.flatnonzero(atom_label_mask(self.data, params.get("types")))[
                    : int(params.get("max_labels", 2000))]
                texts = atom_label_texts(self.data, idx, params.get("text", "{type}"))
            except (KeyError, TypeError, ValueError) as exc:
                self.picked.emit(f"Labels: {exc}")
                idx, texts, params = [], [], {}
            color = params.get("color") or ("#E7E9EC" if dark else "black")
            size = int(params.get("size") or 12) * ratio
            pos = np.asarray(self.data.positions, float)
            for i, text in zip(idx, texts):
                key = ("label", text)
                if key not in pictures:
                    pictures[key] = text_picture(str(text), size, color, shadow=True)
                points.append(pos[i])
                keys.append(key)
        if measurements:
            try:
                items = [m for m in measure.check(measurements) if max(m) < self.data.count]
            except (TypeError, ValueError, IndexError) as exc:
                self.picked.emit(f"Measurements: {exc}")
                items = []
            for m in items:
                text = measure.text(self.data, m)
                key = ("measure", text)
                if key not in pictures:
                    pictures[key] = text_picture(text, 14 * ratio, MEASUREMENT_COLOR, box=("#14161A", 0.6))
                points.append(measure.anchor(self.data, m))
                keys.append(key)
        return (np.array(points, float), keys, pictures) if points else (None,)

    def on_colorbar(self, x, y) -> bool:
        """Window position (x, y from the top left, Qt px) is on the color bar cards."""
        box = self._colorbar_box
        if box is None:
            return False
        dx = x - self.view.width()
        return box[0] <= dx <= box[2] and box[1] <= y <= box[3]

    def _reset_camera_now(self):
        from ..render import setup_camera

        if self.data is not None:
            setup_camera(self.plotter, self.data, self.initial_view, self.ortho)

    def reset_view(self):
        self._first = True

    def refine(self):
        self.coarse = False

    def _go_coarse_for_motion(self):
        pass

    def opengl_info(self) -> dict:
        info = dict(self.view.info)
        info["software"] = "llvmpipe" in info["renderer"].lower() or "softpipe" in info["renderer"].lower()
        info["backend"] = self.backend
        return info

    def set_anti_aliasing(self, on: bool):
        self.anti_aliasing = False  # not available on OpenGL 1.x

    def set_axes_visible(self, on):
        self.show_axes = on
        self.view.update()

    # ------------------------------------------------------------------ camera
    def pan(self, fx: float, fy: float):
        """Move the view by fractions of the window height."""
        cam = self.plotter.camera
        pos, focal = np.asarray(cam.position), np.asarray(cam.focal_point)
        up = np.asarray(cam.up)
        d = focal - pos
        dist = np.linalg.norm(d)
        right = np.cross(d / dist, up)
        span = 2 * cam.parallel_scale if cam.parallel_projection else 2 * dist * np.tan(np.radians(cam.view_angle) / 2)
        shift = (-fx * right + fy * up) * span
        cam.position = tuple(pos + shift)
        cam.focal_point = tuple(focal + shift)

    def zoom(self, factor: float):
        cam = self.plotter.camera
        if cam.parallel_projection:
            cam.parallel_scale = cam.parallel_scale / factor
        else:
            cam.Dolly(factor)

    def view_along(self, axis: str):
        super().view_along(axis)

    def set_axis_plane(self, corners):
        """A see-through plane at a profile position (4 x 3 ``corners``), None to remove it."""
        self._marks = (corners, getattr(self, "_marks", (None, None))[1])
        self._send_marks()

    def set_axis_slab(self, corners):
        """A see-through slab of a profile's selected range (8 x 3 ``corners``), None to remove it."""
        self._marks = (getattr(self, "_marks", (None, None))[0], corners)
        self._send_marks()

    def _send_marks(self):
        from ..colors import to_rgb

        plane, slab = self._marks
        self.view.pending_marks = (None if plane is None else np.asarray(plane, float),
                                   None if slab is None else np.asarray(slab, float), to_rgb(TOKENS["pick"]))
        self.view.update()

    # ------------------------------------------------------------------ picking
    def click(self, x, y, width, height, extend=False):
        if self.on_colorbar(x, y):
            self.toggle_colorbars()   # a click on a color bar card folds or unfolds them, never picks behind
            return
        if self.data is not None:
            self._click(x, y, extend, lambda x, y: self.pick_at(x, y, width, height))

    def pick_at(self, x, y, width=None, height=None):
        """Particle under window position (x, y from the top-left), by ray casting the spheres."""
        r = self.view.renderer
        if r is None or not len(r.centers):
            return None
        width = width or self.view.width()
        height = height or self.view.height()
        origin, direction = pick_ray(self.plotter, x, y, width, height)
        i = ray_spheres(origin, direction, r.centers, r.radii)
        return None if i is None else int(r.index[i])

    def _draw_picks(self):
        if self.data is None or not self._picks or max(self._picks) >= self.data.count:
            self._picks = []
            self.view.pending_overlay = (None,)
            return
        pos = self.data.positions[self._picks]
        rad = default_radii(self.data, **self.style.radius_kwargs())[self._picks] * self.style.radius_scale
        line = pos if len(self._picks) >= 2 and self.tool in ("distance", "angle") else None
        from ..colors import to_rgb

        self.view.pending_overlay = (pos, rad, line, to_rgb(TOKENS["pick"]))
