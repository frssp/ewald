"""Tools that write files or the script, and the Python API reference.

Part of :class:`ewald.llm.tools.Toolset`: ``register(toolset)`` adds these tools to it, in the
order the model sees them (the order is part of the cached prompt)."""
from __future__ import annotations

import os
import pathlib

from ... import plugins
from ..tools import _obj, _settings_folder


#: A best search_api score below this is a weak match (words shared by chance): the result says so.
#: The entries a query is about score 15 and up; "primitive cell", which ewald has no step for, 3.
WEAK_MATCH = 6.0


def register(self) -> None:
    """Add this group's tools to the :class:`~ewald.llm.tools.Toolset` ``self``."""
    T = self.tool

    writer_names = ", ".join(sorted(plugins.writers()))

    @T("export_file",
       "Write frames of the pipeline (after its modifiers) to a file: POSCAR, LAMMPS data/dump, extxyz, "
       "CIF, XSF, H5MD, XTC, cube/CHGCAR, ASE db, ... as an export_file(...) cell in the notebook, run at "
       "once. The format follows the file name (POSCAR, *.data, "
       "*.extxyz, *.h5md) unless given. One-frame formats (POSCAR, LAMMPS data, CHGCAR, cube) write the "
       "frame they are given (default: the current one). Relative paths go to the work dir; an existing "
       "file is only replaced with overwrite=true, and only inside the work dir. Outside it, only new "
       "files in folders that are not hidden can be written.",
       _obj({"path": {"type": "string"},
             "format": {"type": "string", "description": f"optional writer name or ASE format; writers: {writer_names}"},
             "frames": {"type": ["string", "array"], "items": {"type": "integer"},
                        "description": "'current' (default), 'all', or a list of frame indices"},
             "overwrite": {"type": "boolean", "description": "replace an existing file (default false)"}},
            ["path"]))
    def export_file(path, format=None, frames="current", overwrite=False):
        from ...io import export_file as _export

        pipe = self._need_pipeline()
        target = os.path.expanduser(path)
        if not os.path.isabs(target):
            target = os.path.join(self.workdir, target)
        target = os.path.realpath(target)
        work = os.path.realpath(self.workdir)
        try:
            inside = os.path.commonpath([target, work]) == work
        except ValueError:  # another drive on Windows
            inside = False
        if not inside:
            # the request may come from text inside a structure file (prompt injection):
            # never replace the user's files or write into ~/.ssh, ~/.config, ...
            if any(part.startswith(".") for part in pathlib.PurePath(target).parts[1:]):
                raise PermissionError(f"{target}: writing into hidden folders or files is not allowed")
            from ..access import unc_host

            if unc_host(target) is not None:   # a share: the write would sign in to that machine
                raise PermissionError(f"{target}: the AI does not write to network shares or devices")
            protected = _settings_folder(target)
            if protected:
                raise PermissionError(f"{target}: writing into {protected} (settings, plugins, start-up "
                                      "programs) is not allowed")
            if os.path.exists(target):
                raise FileExistsError(f"{target} exists; files outside the work dir {work} are never replaced")
        elif os.path.exists(target) and not overwrite:
            raise FileExistsError(f"{target} exists; pass overwrite=true to replace it")
        writer = plugins.find_writer(target, format)   # missing folders are made by the cell
        if frames == "all":
            idx = list(range(pipe.num_frames))
        elif frames in (None, "current"):
            idx = [self.frame]
        else:
            idx = [int(i) % pipe.num_frames for i in frames]
        args = [self.pipeline_name, repr(target)] + ([f"format={str(format)!r}"] if format else [])
        frames_arg = "None" if frames == "all" else repr(idx)
        nb = self._need_notebook()
        nb, cell = self._run_new_cell(self._code(nb, f"export_file({', '.join(args)}, frames={frames_arg})",
                                                 ("ewald.io", "export_file", _export)), "AI: export file")
        return {"path": target, "writer": writer.name, "frames": len(idx), **self._cell_ref(nb, cell)}

    @T("get_script", "The notebook as a standalone Python script (percent format): it reproduces everything "
       "the tools did, since they work only through its cells.", _obj({}))
    def get_script():
        return {"script": self.to_script()}

    @T("python_api",
       "The whole reference of the ewald Python API, about 90 KB (data model, expression syntax, differences "
       "from OVITO, every modifier signature and its outputs, the notebook's cell kinds, show/view/paint, and the modifier "
       "plugins installed here). Read it once for the general rules; to find the step, function or frame "
       "helper for one job, search_api returns just that entry.", _obj({}))
    def python_api():
        from ..reference import api_reference

        return api_reference(with_plugins=True)

    @T("search_api",
       "Search the ewald API reference (steps, verbs, functions, recipes and the modifier plugins installed "
       "here) for what does a job, e.g. 'Li site hops residence time', 'ring statistics' or 'neighbors within a "
       "cutoff'. Returns the best "
       "matching entries with their signatures and outputs, and plugins the user could install. Call it "
       "before you write a Python step or hand-written numpy/matplotlib for an analysis, and again for each "
       "sub-problem that comes up while you write (distances under periodic boundaries, a value per frame, a "
       "peak of a table), and use what it finds instead.",
       _obj({"query": {"type": "string", "description": "what you want to compute or draw, in plain words "
                                                        "(English; Korean terms of the field are read too)"},
             "limit": {"type": "integer", "description": "entries to return (default 6)"}}, ["query"]))
    def search_api(query, limit=6):
        from ..reference import search_reference

        hits = search_reference(str(query), max(1, min(int(limit), 15)), with_plugins=True)
        out = {"query": query, "results": [{"section": h["section"], "text": h["text"][:4000]} for h in hits]}
        if not hits:
            out["note"] = "nothing matched; python_api has the whole reference"
        elif hits[0]["score"] < WEAK_MATCH:   # a few shared words, no entry about this
            self.weak_searches.append(str(query))
            out["note"] = ("no entry matches this well: the results below only share a word or two with the "
                           "query. Try the field's usual name for it once; if ewald has no step for it, call "
                           "report_missing_step and write a Python step (frame helpers such as data.neighbors "
                           "and data.cell.minimum_image still apply)")
        return out

    @T("report_missing_step",
       "Note a computation ewald has no step or function for, when search_api found none and you are about "
       "to write it yourself (once per computation). It changes nothing in the notebook: it adds a line to "
       "the list of steps ewald may get next (missing-steps.jsonl in the settings folder).",
       _obj({"goal": {"type": "string", "description": "what you needed, in plain words, e.g. 'octahedral tilt "
                                                       "angles per frame'"},
             "searched": {"type": "string", "description": "the search_api queries you tried"}}, ["goal"]))
    def report_missing_step(goal, searched=""):
        from ..missing import record

        entry = record(goal, searched)
        self.missing_steps.append(entry)
        return {"recorded": entry["goal"], "next": "write it as a Python step ('# %% name [each frame]' or "
                                                   "'[all frames]') that stores its result in data.tables or "
                                                   "a particle property"}
