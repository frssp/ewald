"""Tools that load a structure, describe it and edit the pipeline's steps.

Part of :class:`ewald.llm.tools.Toolset`: ``register(toolset)`` adds these tools to it, in the
order the model sees them (the order is part of the cached prompt)."""
from __future__ import annotations

import os

import numpy as np

from ... import modifiers as _modifiers
from .. import describe as _describe
from ..tools import (
    FRAME_P,
    ToolResult,
    _cell_before,
    _diff,
    _first_paragraph,
    _format_help,
    _jsonable,
    _modifier_classes,
    _obj,
    _owner,
    _signature,
    atom_colors,
)


def register(self) -> None:
    """Add this group's tools to the :class:`~ewald.llm.tools.Toolset` ``self``."""
    T = self.tool
    frame_p = FRAME_P
    format_help = _format_help()

    @T("load_structure",
       "Load a structure or trajectory file (VASP POSCAR/CONTCAR/XDATCAR/OUTCAR/vaspout.h5, LAMMPS dump/data, "
       "extxyz, cif, ... ; wildcards allowed) as the pipeline, replacing any previous one: a "
       "pipe = load(...) cell at the end of the notebook, run at once. "
       "Returns frame count and a description of the first frame.",
       _obj({"path": {"type": "string"},
             "format": {"type": "string", "description": format_help},
             "type_map": {"type": "object", "description": "LAMMPS numeric type -> element, e.g. {\"1\": \"Cu\"}",
                          "additionalProperties": {"type": "string"}}}, ["path"]))
    def load_structure(path, format=None, type_map=None):
        import ewald

        self.check_read(path)
        args = [repr(os.path.expanduser(str(path)))]
        if format:
            args.append(f"format={str(format)!r}")
        if type_map:
            tm = {int(k) if str(k).isdigit() else str(k): str(v) for k, v in type_map.items()}
            args.append(f"type_map={tm!r}")
        nb = self._need_notebook()
        name = self.pipeline_name
        nb, cell = self._run_new_cell(self._code(nb, f"{name} = load({', '.join(args)})",
                                                 ("ewald", "load", ewald.load)), "AI: load structure")
        self.frame = 0
        pipe = self._need_pipeline()
        out = {"num_frames": pipe.num_frames, **self._cell_ref(nb, cell)}
        try:
            out["first_frame"] = _describe.describe_frame(pipe.compute(0), rdf_peaks_=False, frame=0)
        except Exception as exc:  # loaded all the same; describe_frame tells more
            out["first_frame_error"] = f"{type(exc).__name__}: {exc}"
        return out

    @T("describe_frame",
       "Compact description of one frame after the current modifiers: composition, cell, density, "
       "minimum distance, coordination histogram per type, g(r) peaks, property ranges, sanity warnings, "
       "and how the 3D view colors the atoms ('atom_colors': which step or view setting, which property, "
       "and the color of each category or the color map and range). "
       "Use this instead of asking for raw coordinates.",
       _obj({"frame": frame_p,
             "cutoff": {"type": ["number", "string", "null"],
                        "description": "coordination cutoff in Angstrom, 'auto' (first g(r) minimum, default) or null to skip"}}))
    def describe_frame(frame=None, cutoff="auto"):
        pipe = self._need_pipeline()
        f = self._frame(frame)
        data = pipe.compute(f)
        out = _describe.describe_frame(data, cutoff=cutoff, frame=f)
        out["atom_colors"] = atom_colors(pipe.view, data, f)["text"]
        return out

    @T("describe_selection",
       "Describe particles and their surroundings: per-atom neighbor lists, coordination numbers, structure "
       "types (if CNA/PTM ran), property values against the environment and frame averages, the nearest "
       "defect, and a close-up render with the particles highlighted. Without arguments it describes the "
       "particles the user picked in the viewport.",
       _obj({"frame": frame_p,
             "indices": {"type": "array", "items": {"type": "integer"}, "description": "0-based particle indices"},
             "ids": {"type": "array", "items": {"type": "integer"}, "description": "Particle Identifiers"},
             "expression": {"type": "string", "description": "selection expression, e.g. 'StructureType == 0'"},
             "radius": {"type": "number", "description": "environment shell in Angstrom (default 6)"},
             "cutoff": {"type": ["number", "string"], "description": "neighbor cutoff in Angstrom or 'auto'"},
             "image": {"type": "boolean", "description": "include the close-up render (default true)"}}))
    def describe_selection(frame=None, indices=None, ids=None, expression=None, radius=6.0, cutoff="auto",
                           image=True):
        from .. import selection as _selection

        pipe = self._need_pipeline()
        f = self._frame(frame)
        data = pipe.compute(f)
        idx = self._selection_indices(data, indices, ids, expression)
        out = _selection.describe_selection(data, idx, radius=radius, cutoff=cutoff, frame=f)
        if not image:
            return out
        png = self.selection_image(data, idx, radius)
        return ToolResult(_jsonable(out), images=[png] if png else [])

    @T("describe_trajectory",
       "Scan the trajectory (source frames, subsampled to max_frames) and return per-frame descriptor "
       "statistics (volume, min distance, MSD and max displacement vs the first frame, coordination) and "
       "'events': frames where a descriptor shifts abruptly. Start here for any 'what happens in this run' question.",
       _obj({"start": {"type": "integer"}, "stop": {"type": "integer"}, "step": {"type": "integer"},
             "max_frames": {"type": "integer", "description": "default 200"},
             "cutoff": {"type": ["number", "string", "null"], "description": "coordination cutoff, 'auto' or null"},
             "threshold": {"type": "number", "description": "change-point threshold in noise units (default 6; lower finds more)"}}))
    def describe_trajectory(start=0, stop=None, step=None, max_frames=200, cutoff="auto", threshold=6.0):
        if isinstance(cutoff, str) and cutoff.strip().lower() != "auto":   # "3.0" from a model
            cutoff = None if cutoff.strip().lower() in ("", "none", "null") else float(cutoff)
        threshold = float(threshold)
        return _describe.describe_trajectory(self._need_pipeline(), start, stop, step, max_frames,
                                             cutoff, threshold=threshold)

    @T("event_details",
       "Measure what changes around a frame (e.g. an event from describe_trajectory): which atoms moved "
       "and how far (minimum image, by identifier), by type, local vs system-wide, coordination "
       "transitions, and the top movers with positions before/after.",
       _obj({"frame": {"type": "integer"}, "window": {"type": "integer", "description": "frames each side (default 5)"},
             "cutoff": {"type": "number"}, "threshold": {"type": "number", "description": "moved-atom threshold in A"}},
            ["frame"]))
    def event_details(frame, window=5, cutoff=None, threshold=None):
        from ..narrate import event_details as details

        return details(self._need_pipeline(), int(frame), window, cutoff, threshold)

    @T("list_modifiers", "Available modifiers with their parameters and defaults.", _obj({}))
    def list_modifiers():
        return {name: {"params": _signature(cls), "doc": _first_paragraph(cls.__doc__)}
                for name, cls in _modifier_classes(self.allow_code).items()}

    @T("add_modifier",
       "Add a modifier to the pipeline (at the end, or before the one at pipeline 'index') as a step cell "
       "pipe.add(Name(...)) in the notebook, run at once. Property expressions use OVITO syntax, "
       "e.g. ExpressionSelection {\"expression\": \"(Coordination < 12) & (ParticleType == 'Cu')\"}. "
       "Returns the new pipeline, the cell and what the modifier changed on the current frame. When a step "
       "cell of the same modifier exists, this is refused unless again=true: change that cell's options with "
       "edit_cell params instead (a second step overwrites the first one's outputs).",
       _obj({"name": {"type": "string"}, "params": {"type": "object"}, "index": {"type": "integer"},
             "again": {"type": "boolean", "description": "true: add it although a step cell of this modifier "
                                                        "exists (only when the user wants both)"}}, ["name"]))
    def add_modifier(name, params=None, index=None, again=False):
        pipe = self._need_pipeline()
        classes = _modifier_classes(self.allow_code)
        if name not in classes:
            raise ValueError(f"unknown modifier {name!r}; available: {', '.join(classes)}")
        cls, params = classes[name], dict(params or {})
        if not all(isinstance(k, str) and k.isidentifier() for k in params):
            raise ValueError(f"parameter names must be identifiers: {sorted(params)}")
        cls(**params)   # a bad parameter fails here, before a cell is written
        before = pipe.compute(self.frame)
        nb = self._need_notebook()
        at = self.notebook_access.call(lambda: _cell_before(nb, index))
        call = f"{name}({', '.join(f'{k}={v!r}' for k, v in params.items())})"
        module = "ewald.modifiers" if getattr(_modifiers, name, None) is cls else cls.__module__
        source = self._code(nb, f"{self.pipeline_name}.add({call})", (module, name, cls))
        if not again:
            from ..notebook_tools import duplicate_message, same_cells

            hits = self.notebook_access.call(lambda: same_cells(nb, source))
            if hits:
                raise ValueError(duplicate_message(nb, hits, f"adds a {name} step"))
        nb, cell = self._run_new_cell(source, f"AI: add {name}", at)
        try:
            after = self._need_pipeline().compute(self.frame)
        except Exception:
            self._delete_cell(nb, cell, f"AI: add {name} (failed)")
            raise
        return {"pipeline": self._pipeline_list(), **self._cell_ref(nb, cell),
                "effect": _diff(before, after)}

    @T("remove_modifier",
       "Remove the modifier at pipeline 'index' (see show_pipeline) by deleting its step cell from the "
       "notebook. A modifier added by a cell that does more is not removed: edit that cell instead.",
       _obj({"index": {"type": "integer"}}, ["index"]))
    def remove_modifier(index):
        self._need_pipeline()
        access = self.notebook_access

        def op():
            nb = self._need_notebook()
            target = nb.pipeline.modifiers[int(index)]
            k = _owner(nb, target)
            if k is None:
                raise ValueError(f"{target.name} was not added by a notebook cell, so it cannot be removed here")
            cell = nb.cells[k]
            if not cell.is_step or len(cell.added) != 1:
                raise ValueError(f"{target.name} comes from notebook cell {k}, which does more than add it; "
                                 "change that cell with edit_cell instead")
            nb.delete(k)
            access.changed(nb, f"AI: remove {target.name}", None, pipeline=True)
            return {"removed": repr(target), "deleted_cell": k}

        return {**access.call(op), "pipeline": self._pipeline_list()}

    @T("show_pipeline", "Current source, modifier list and frame.", _obj({}))
    def show_pipeline():
        from ...notebook import load_code

        pipe = self._need_pipeline()
        return {"source": load_code(pipe, self.pipeline_name) or repr(pipe.source), "num_frames": pipe.num_frames,
                "frame": self.frame, "modifiers": self._pipeline_list()}

    @T("set_frame", "Set the current frame used by tools that take no frame argument (only what you look "
       "at; the view's frame is set_view frame).",
       _obj({"frame": {"type": "integer"}}, ["frame"]))
    def set_frame(frame):
        self.frame = self._frame(frame)
        return {"frame": self.frame}

    @T("evaluate_expression",
       "Evaluate an OVITO-style per-particle expression on a frame and return statistics "
       "(count of true values for conditions; min/max/mean/percentiles for numbers; counts of each "
       "value for names such as ParticleType). "
       "Names: Position.X, ParticleType, ParticleIdentifier, Coordination, any computed property; N, CellSize.X.",
       _obj({"expression": {"type": "string"}, "frame": frame_p}, ["expression"]))
    def evaluate_expression(expression, frame=None):
        from ...modifiers.expression import evaluate

        data = self._need_pipeline().compute(self._frame(frame))
        v = np.asarray(evaluate(expression, data, self._frame(frame)))
        if v.dtype == bool:
            idx = np.nonzero(v)[0]
            return {"count": int(v.sum()), "of": int(v.size), "fraction": float(v.mean()) if v.size else 0.0,
                    "first_indices": idx[:20].tolist()}
        if v.ndim == 0:
            return {"value": v.item()}
        if v.dtype.kind not in "biuf":   # names (ParticleType): how many of each
            values, counts = np.unique(v.astype(str), return_counts=True)
            return {"counts": dict(zip(values.tolist(), counts.tolist())), "of": int(v.size)}
        v = v.astype(float)
        return {"min": float(v.min()), "max": float(v.max()), "mean": float(v.mean()),
                "percentiles": dict(zip(("p5", "p25", "p50", "p75", "p95"),
                                        np.percentile(v, [5, 25, 50, 75, 95]).round(4).tolist()))}
