"""Tools over workflow sources (folders of calculations, plugins).

Part of :class:`ewald.llm.tools.Toolset`: ``register(toolset)`` adds these tools to it, in the
order the model sees them (the order is part of the cached prompt)."""
from __future__ import annotations

from ... import plugins, workflow
from ..tools import _obj


def register(self) -> None:
    """Add this group's tools to the :class:`~ewald.llm.tools.Toolset` ``self``."""
    T = self.tool

    @T("list_workflows",
       "Recent workflows (calculations that ran in steps, e.g. AiiDA WorkGraphs, or folders of VASP/LAMMPS/"
       "NEB/phonopy calculations: source 'folders') of a workflow source, newest first: id, kind, formula, "
       "state and the path that opens each, and today's date. The filters are decided in code, so use them "
       "instead of guessing from rows: 'formula' matches exactly those elements in any ratio (TiN finds "
       "N4Ti4, a TiN slab or a defect cell); 'elements' all of these among others; 'kind' the template "
       "(vasp_relax, vasp_bands, ...); 'status' succeeded/failed/running; 'since'/'until' days, both "
       "inclusive: 'today', 'yesterday', '3d' (3 days ago) or 2026-10-22, the day it was created (no "
       "finish time is recorded): 'finished yesterday' is status='succeeded', since=until='yesterday'. "
       "'search' is the source's own text search (labels). Then open_workflow(path) loads one, "
       "describe_workflow(path) lists its steps and outputs.",
       _obj({"source": {"type": "string", "description": "source name (default: the only one a plugin "
                                                       "installed, else 'folders')"},
             "formula": {"type": "string", "description": "e.g. TiN, SrTiO3: exactly these elements"},
             "elements": {"type": "array", "items": {"type": "string"},
                          "description": "element symbols it must contain, e.g. [\"Ti\"]"},
             "kind": {"type": "string", "description": "template or kind, e.g. vasp_bands"},
             "status": {"type": "string", "enum": list(workflow.STATUSES), "description": "default any"},
             "since": {"type": "string", "description": "first day: today, yesterday, 3d or YYYY-MM-DD"},
             "until": {"type": "string", "description": "last day, same forms"},
             "search": {"type": "string"},
             "limit": {"type": "integer", "description": "workflows to return, 1-50 (default 20)"}}))
    def list_workflows(source=None, search=None, formula=None, elements=None, kind=None, status="any",
                       since=None, until=None, limit=20):
        sources = plugins.workflow_sources()
        if source is None:
            added = [n for n, p in sources.items() if p.origin != "built-in"]
            source = added[0] if len(added) == 1 else "folders" if not added else None
        if source not in sources:
            raise ValueError(f"name a source: one of {sorted(sources)}")
        found = workflow.find(source, formula=formula, elements_=elements, kind=kind,
                              status_=status or "any", since=since, until=until, search=search,
                              limit=max(1, min(int(limit or 20), 50)))
        rows = [{k: v for k, v in (("id", w.id), ("kind", w.kind), ("formula", w.formula),
                                   ("status", workflow.status(w)), ("state", w.mark()), ("label", w.label),
                                   ("ctime", w.ctime), ("path", w.path)) if v} for w in found["workflows"]]
        return {"source": source, "today": found["today"], "workflows": rows, "more": found["more"],
                **({"note": found["note"]} if "note" in found else {})}

    @T("open_workflow",
       "Open a workflow, one of its steps or one of its outputs as the pipeline (like load_structure: a "
       "pipe = load(...) cell at the end of the notebook, run at once). 'path' as list_workflows gives it "
       "(simagent:..., aiida:1234, a folder). Without 'step' it opens the workflow's main result; 'step' "
       "names a step (relax, scf, bands; bands/scf down the tree); 'output' a file or structure of that "
       "step (CHGCAR, OUTCAR), or of the workflow without a step (relaxed_structure). A name that is not "
       "there is refused with the ones that are. Returns what load_structure returns, the path and the "
       "workflow's steps.",
       _obj({"path": {"type": "string"}, "step": {"type": "string"}, "output": {"type": "string"}}, ["path"]))
    def open_workflow(path, step=None, output=None):
        self.check_read(path)
        wf = workflow.describe(str(path))
        target = workflow.target(wf, step, output)
        loaded = self.call("load_structure", {"path": target})
        if loaded.is_error:
            raise RuntimeError(loaded.content)
        return {"path": target, "workflow": f"{wf.title}  {wf.label}".strip(), "status": workflow.status(wf),
                "steps": ["/".join(workflow._chain(wf, s)) for _, s in wf.walk()],
                "loaded": loaded.content}

    @T("describe_workflow",
       "Steps of a workflow (nested; restarts joined), their states, numbers (energies, gaps) and outputs, "
       "each with the path load_structure opens, and the analyses its plugin offers (add_analysis). 'path' "
       "is a workflow path such as simagent:1234 or aiida:1234, or a folder of calculations (local or "
       "host:/path).",
       _obj({"path": {"type": "string"}}, ["path"]))
    def describe_workflow(path):
        self.check_read(path)
        return workflow.describe(str(path)).as_dict()

    @T("add_analysis",
       "Add one of a workflow's analyses (listed under 'analyses' by describe_workflow, e.g. the potential "
       "lineup of a band-offset workflow: potential, VBM, CBM and Fermi level on one axis) to the notebook "
       "and run it. The cells are written by the workflow's plugin, not by you; quote the numbers this "
       "returns instead of computing or aligning energies yourself.",
       _obj({"path": {"type": "string", "description": "workflow path, e.g. simagent:1234"},
             "name": {"type": "string", "description": "analysis name from describe_workflow"}},
            ["path", "name"]))
    def add_analysis(path, name):
        from ... import workflow

        self.check_read(path)
        a = workflow.describe(str(path)).analysis(str(name))
        if not a.available:
            raise ValueError(f"{a.title or a.name} cannot run on {path}: {a.reason}")
        nb, cell = None, None
        for k, source in enumerate(a.cells):
            nb, cell = self._run_new_cell(source.strip(), f"AI: {a.title or a.name} ({k + 1}/{len(a.cells)})")
        out = {"analysis": a.name, "cells": len(a.cells), **self._cell_ref(nb, cell)}
        table = nb.namespace.get(a.result) if a.result else None
        if table is not None and a.view_cell:   # the plot, as opening the workflow draws it
            try:
                self._run_new_cell(a.view_cell, f"AI: {a.title or a.name} (plot)")
            except Exception as exc:   # the numbers stand without the picture
                out["plot_error"] = str(exc)
        if table is not None:
            attrs = getattr(table, "attributes", {}) or {}
            out.update({"table": getattr(table, "name", a.result), "variable": a.result,
                        **{k: attrs[k] for k in ("energy_axis", "result", "levels") if k in attrs}})
        return out

    @T("list_codes",
       "The simulation codes EWALD knows here (VASP, LAMMPS, phonopy built in; Quantum ESPRESSO, CP2K, GPAW, "
       "Gaussian and others from plugins): for each its files and marker files, the reader formats, what it "
       "adds (hooks: run_info = time step, ensemble, temperature from the inputs for check_run; workflow_step "
       "= its folders in list_workflows/describe_workflow; read_thermo = per-step tables joined to frames), "
       "its Preferences > Codes settings and whether it is switched on. Use it before saying a code's files "
       "or run parameters cannot be read; a code that is missing needs its plugin (Plugins side bar). "
       "Read-only.",
       _obj({"name": {"type": "string", "description": "one code (e.g. cp2k); default all"}}))
    def list_codes(name=None):
        from ... import codes

        found = codes.codes(include_off=True)
        if name:
            key = str(name).strip().lower()
            if key not in found:
                raise ValueError(f"no simulation code {name!r} here; known: {', '.join(found)} (others come "
                                 "as plugins: the Plugins side bar lists ewald-qe, ewald-cp2k, ewald-gpaw, "
                                 "ewald-gaussian)")
            found = {key: found[key]}
        return {"codes": [c.as_dict() for c in found.values()]}

    for name in ("list_workflows", "describe_workflow", "open_workflow", "add_analysis"):
        self.tools[name].available = lambda: bool(plugins.workflow_sources())
