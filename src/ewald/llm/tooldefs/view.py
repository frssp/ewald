"""Tools for the picture: rendering, the view cell's settings, visual elements, overlays, styles.

Part of :class:`ewald.llm.tools.Toolset`: ``register(toolset)`` adds these tools to it, in the
order the model sees them (the order is part of the cached prompt)."""
from __future__ import annotations

import os

from ... import plugins
from .. import tools as _tools
from ..tools import FRAME_P, ToolResult, _obj, _signature, atom_colors


def register(self) -> None:
    """Add this group's tools to the :class:`~ewald.llm.tools.Toolset` ``self``."""
    T = self.tool
    frame_p = FRAME_P

    @T("render_image",
       "Render a frame of the pipeline to PNG and return the image so you can inspect it. It draws with the "
       "pipeline's view settings (set_view: style, theme, colors, radii, bonds, cell, camera, visuals, "
       "overlays, ...); the arguments here override them for this picture only and change nothing else. "
       "direction: 'x','y','z','-x',...,'iso' or a view vector [x,y,z].",
       _obj({"frame": frame_p, "direction": {"type": ["string", "array"]},
             "bonds": {"type": ["number", "null"], "description": "draw bonds shorter than this (A)"},
             "zoom": {"type": "number"}, "width": {"type": "integer"}, "height": {"type": "integer"},
             "theme": {"type": ["string", "null"],
                       "description": "theme for this picture (see list_styles); set_view theme keeps one"},
             "filename": {"type": "string", "description": "also save under this name in the work dir"}}))
    def render_image(frame=None, direction=None, bonds=None, zoom=None, width=None, height=None, filename=None,
                     theme=None):
        pipe = self._need_pipeline()
        f = self._frame(frame)
        size = (width or self.render_size[0], height or self.render_size[1])
        name = filename or f"frame{f:05d}_{len(self.figures):03d}.png"
        path = os.path.join(self.workdir, os.path.basename(name))
        if theme is not None:
            from ...themes import get_theme

            get_theme(theme)  # unknown names fail here, before rendering
        data = pipe.compute(f)
        kw = pipe.view.render_kwargs(data, f)
        for key in ("size", "renderer", "quality"):
            kw.pop(key, None)
        if direction is not None:
            kw.pop("camera", None)
            kw["direction"] = direction
        if zoom is not None:
            kw.pop("camera", None)
            kw["zoom"] = zoom
        if bonds is not None:
            kw.pop("bond_pairs", None)
            kw["bonds"] = bonds
        if theme is not None:
            kw["theme"] = theme
        _tools.render_png(data, path, size=size, **kw)
        self.figures.append(path)
        with open(path, "rb") as fh:
            png = fh.read()
        return ToolResult({"path": path, "frame": f, "size": list(size)}, images=[png])

    from ...view3d import GROUPS, SETTINGS

    view_props = {k: {**st.schema, "description": st.doc} for k, st in SETTINGS.items()}
    groups = "; ".join(f"{g}: {', '.join(k for k, st in SETTINGS.items() if st.group == g)}" for g in GROUPS)

    @T("get_view",
       "The 3D structure view's settings (the same ones the user's notebook sets with view(pipe, ...) and the "
       "GUI viewport shows): 'changed' lists what differs from the defaults, 'settings' every current value, "
       "'elements' the same values by visual element (Particles, Bonds, Surfaces, Simulation cell, ...), "
       "'atom_colors' what colors the atoms now (a step's structure-type colors, a color map, paint "
       "conditions or the type colors, with each color), "
       "'measured' the values of its distance/angle measurements, "
       f"'help' what each means, 'tabs' the names of the view tabs (more 3D viewport tabs, each the main view "
       f"with its own changes; 'tab' reads one: its 'changed' are its own settings). It returns every "
       f"setting; by group: {groups}.",
       _obj({"tab": {"type": "string", "description": "a view tab's name (see 'tabs'); default: the main view"}}))
    def get_view(tab=None):
        pipe = self._need_pipeline()
        v = pipe.view if tab is None else pipe.views[tab]
        out = {"changed": v.changed(), "settings": v.settings(), "elements": v.elements.describe(),
               "help": {k: st.doc for k, st in SETTINGS.items()}, "code": v.source(self.pipeline_name),
               "tabs": pipe.views.names()}
        try:
            out["atom_colors"] = atom_colors(v, v.pipeline.compute(v.frame), v.frame)
        except Exception as exc:  # noqa: BLE001 - the view settings are still worth returning
            out["atom_colors"] = {"text": f"unknown ({type(exc).__name__}: {exc})"}
        if v.measurements:
            out["measured"] = v.measured()   # their values on the view's frame
        return out

    @T("set_view",
       "Change how the structure is drawn in the GUI viewport, notebook pictures and render_image: style "
       "preset, theme, element colors and radii, atoms on/off, bonds on/off, bond table, cell, background, VESTA "
       "boundary, polyhedra/isosurface look by surface name (surfaces), distance/angle measurements, key light, "
       "atom labels, plugin visuals, vectors, the look of trajectory lines (trajectory_*: the lines "
       "themselves come from a GenerateTrajectoryLines step, so add_modifier it first), camera "
       "(direction, zoom, rotate), frame, and picture options (renderer, "
       "quality, legends, scale bar, text). Only the settings given change; null resets one to its default. "
       "'rotate' turns the current view by [azimuth, elevation] degrees; 'reset' (true or a list of names) "
       "goes back to defaults first. color_by recolors the atoms for display ('type', or a property through "
       "colormap/color_range); per-atom colors by condition are steps instead (add_modifier "
       "ColorCoding / expression selection). The settings go into the notebook's view cell "
       "(view(pipe, ...)), which runs at once. 'tab' sets a view tab instead (view(pipe, tab=..., ...), made on "
       "first use): another 3D viewport tab of the same pipeline and frame that takes the main view's settings "
       "except its own (null follows the main view again), e.g. a top view next to the main one. Returns the "
       "changed settings and that code; 'unchanged' lists settings asked for that already had that value (the cell "
       "keeps only non-default settings, so a default value never shows in it).",
       _obj({**view_props,
             "tab": {"type": "string", "description": "name of a view tab to set (made if new); "
                                                      "default: the main view"},
             "rotate": {"type": "array", "items": {"type": "number"},
                        "description": "[azimuth, elevation] in degrees, applied after the other settings"},
             "reset": {"type": ["boolean", "array"], "items": {"type": "string"},
                       "description": "true: every setting back to its default first; or a list of names"}}))
    def set_view(rotate=None, reset=None, tab=None, **settings):
        out = self._apply_view(settings, reset, rotate, tab)
        if "frame" in settings:
            self.frame = self._frame(self._need_pipeline().view.frame)
        return out

    @T("list_visuals",
       "Visual elements: the built-in ones (Particles, Bonds, Surfaces, Vectors, Trajectory lines, Simulation "
       "cell; configured through set_view and modifiers) and installed plugins, which add_visual draws "
       "on top in every renderer. Lists each with its parameters, plus the ones currently added.",
       _obj({}))
    def list_visuals():
        out = {p.name: {"builtin": p.builtin, "category": p.category, "doc": p.description,
                        "params": _signature(p.cls)} for p in plugins.visuals().values()}
        return {"available": out, "added": self._view_list("visuals")}

    @T("add_visual",
       "Draw a plugin visual element (see list_visuals) in the view, with optional constructor "
       "parameters: the view setting 'visuals', written to the view cell like set_view. Returns the "
       "visuals now added.",
       _obj({"name": {"type": "string"}, "params": {"type": "object"}}, ["name"]))
    def add_visual(name, params=None):
        from ...scene import coerce_visuals, visual_to_dict

        reg = plugins.visuals()
        if name not in reg:
            raise ValueError(f"unknown visual element {name!r}; available: {', '.join(reg)}")
        if reg[name].builtin:
            raise ValueError(f"{name!r} is built in and always drawn; set it up through set_view or "
                             "a modifier (CreateBonds, VectorVis, ...)")
        (el,) = coerce_visuals([{"name": name, "params": params or {}}])
        added = self._view_list("visuals") + [visual_to_dict(el)]
        self._apply_view({"visuals": added})
        return {"visuals": self._view_list("visuals")}

    @T("remove_visual", "Stop drawing the visual element at 'index' of the added list (the view cell changes).",
       _obj({"index": {"type": "integer"}}, ["index"]))
    def remove_visual(index):
        added = self._view_list("visuals")
        removed = added.pop(index)
        self._apply_view({"visuals": added or None})
        return {"removed": removed, "visuals": self._view_list("visuals")}

    @T("list_overlays",
       "Overlay elements drawn on top of rendered images (built-in: Coordinate tripod, Attributes; plus "
       "plugins), with their parameters, and the ones currently added. The text label, color legend, "
       "type legend and scale bar are separate render options.",
       _obj({}))
    def list_overlays():
        out = {p.name: {"builtin": p.builtin, "category": p.category, "doc": p.description,
                        "params": _signature(p.cls)} for p in plugins.overlays().values()}
        return {"available": out, "added": self._view_list("overlays")}

    @T("add_overlay",
       "Draw an overlay element (see list_overlays) on the view's pictures, with optional constructor "
       "parameters: the view setting 'overlays', written to the view cell like set_view. Returns the "
       "overlays now added.",
       _obj({"name": {"type": "string"}, "params": {"type": "object"}}, ["name"]))
    def add_overlay(name, params=None):
        from ...overlays import coerce_overlays, overlay_to_dict

        (el,) = coerce_overlays([{"name": name, "params": params or {}}])
        added = self._view_list("overlays") + [overlay_to_dict(el)]
        self._apply_view({"overlays": added})
        return {"overlays": self._view_list("overlays")}

    @T("remove_overlay", "Stop drawing the overlay at 'index' of the added list (the view cell changes).",
       _obj({"index": {"type": "integer"}}, ["index"]))
    def remove_overlay(index):
        added = self._view_list("overlays")
        removed = added.pop(index)
        self._apply_view({"overlays": added or None})
        return {"removed": removed, "overlays": self._view_list("overlays")}

    @T("list_styles",
       "Themes (element colors, background, cell color, radius preset; set_view theme, or render_image "
       "for one picture) and the "
       "color maps usable as 'cmap' in ColorCoding, GridSlice and VectorVis: common matplotlib names and "
       "plugins, each marked whether it reads in grayscale.",
       _obj({}))
    def list_styles():
        from ...colormaps import is_perceptual, names

        kinds = {k: p.kind for k, p in plugins.colormaps().items()}
        maps = {}
        for n in names():
            maps[n] = {"kind": kinds.get(n, "matplotlib"), "plugin": n in kinds,
                       "grayscale_safe": is_perceptual(n, kinds.get(n))}
        return {"themes": {k: p.description for k, p in plugins.themes().items()}, "current_theme": self.pipeline.view.theme if self.pipeline is not None else None,
                "colormaps": maps, "note": "any other matplotlib colormap name also works"}
