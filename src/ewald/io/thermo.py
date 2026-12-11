"""Per-step results next to a trajectory: LAMMPS ``log.lammps`` thermo output, VASP OSZICAR.

A :class:`Thermo` is a table with a ``Step`` column. A pipeline source holding one
copies the row whose ``Step`` equals a frame's ``Timestep`` into that frame's
attributes (``Temp``, ``PotEng``, ``Press``, ... for LAMMPS, as the log names them;
``Energy``, ``Free Energy``, ``Temperature``, ... for VASP) and puts the whole table
into ``data.tables["Steps"]``, which the GUI's Plots tab draws with a marker at the
current frame. Frames without a matching step get the table but no attributes.
"""
from __future__ import annotations

import fnmatch
import os
import posixpath
import re

import numpy as np

from . import remote
from .base import open_binary


def read_lammps_log(path) -> dict:
    """Thermo output of every run in a LAMMPS log (one-line ``thermo_style``, ``multi`` or
    ``thermo_modify line yaml``) as one table.

    Runs with different ``thermo_style`` columns are joined by ``Step``: columns a run does
    not print are NaN, and a step printed twice (the last step of a run is the first of
    the next) keeps the values of both, the later run winning where both print a column.
    WARNING lines inside a run are skipped; a truncated last line (running job) is dropped.
    """
    rows: dict[int, dict] = {}
    names: dict[str, None] = {}
    cols, multi, yaml = None, None, None
    style = None
    with open_binary(path) as fh:
        for line in fh:
            tok = line.split()
            if not tok:
                continue
            if tok[0] == b"units" and len(tok) == 2 and cols is None and multi is None and yaml is None:
                style = tok[1].decode("ascii", "replace").lower()   # the log echoes the input's units command
                continue
            if tok[0] == b"keywords:":   # thermo_modify line yaml: "keywords: ['Step', 'Temp', ]"
                yaml = [k.decode() for k in _YAML_KEY.findall(line)]
                yaml = yaml if "Step" in yaml else None
                cols = multi = None
                continue
            if yaml is not None:
                body = line.strip()
                if body.startswith(b"- [") and body.endswith(b"]"):   # "  - [100, 0.75, -5.8, ]"
                    values = [v for v in body[3:-1].split(b",") if v.strip()]
                    if len(values) == len(yaml) and all(_is_number(v) for v in values):
                        names.update(dict.fromkeys(yaml))
                        row = rows.setdefault(int(float(values[yaml.index("Step")])), {})
                        row.update(zip(yaml, map(float, values)))
                    continue
                if body == b"data:":
                    continue
                yaml = None   # "..." ends the run's document
            if tok[0].startswith(b"-----") and len(tok) > 2 and tok[1] == b"Step" and _is_number(tok[2]):
                # thermo_style multi: '---- Step 100 ----- CPU = 0.1 (sec) ----' then 'Name = value' lines
                cols, multi = None, rows.setdefault(int(float(tok[2])), {})
                names["Step"] = None
                if b"CPU" in tok[3:-2] and _is_number(tok[tok.index(b"CPU") + 2]):
                    multi["CPU"] = float(tok[tok.index(b"CPU") + 2])
                    names["CPU"] = None
                continue
            if multi is not None:
                pairs = _MULTI_PAIR.findall(line)
                if pairs and all(_is_number(v) for _, v in pairs):
                    for k, v in pairs:
                        multi[k.decode()] = float(v)
                        names[k.decode()] = None
                    continue
                multi = None
            if cols is not None:
                if len(tok) == len(cols):
                    try:
                        values = [float(t) for t in tok]
                    except ValueError:
                        values = None
                    if values is not None:
                        step = int(values[cols.index("Step")])
                        row = rows.setdefault(step, {})
                        row.update(zip(cols, values))
                        continue
                if tok[0] in (b"Loop", b"ERROR:", b"ERROR"):
                    cols = None
                continue
            if b"Step" in tok and not _is_number(tok[0]):
                cols = [t.decode() for t in tok]
                names.update(dict.fromkeys(cols))
    if not rows:
        raise ValueError(f"{path}: no thermo output found; not a LAMMPS log?")
    order = sorted(rows)
    table = {"Step": np.array(order, dtype=np.int64)}
    for name in names:
        if name != "Step":
            table[name] = np.array([rows[s].get(name, np.nan) for s in order], dtype=float)
    return LogTable(table, style)


class LogTable(dict):
    """The table of a LAMMPS log, with the unit style its ``units`` command named (``units``,
    None when the log has none: LAMMPS then runs in lj units, which ewald does not assume)."""

    def __init__(self, columns, units: str | None = None):
        super().__init__(columns)
        self.units = units


_MULTI_PAIR = re.compile(rb"(\S+)\s+=\s+(\S+)")
_YAML_KEY = re.compile(rb"'([^']*)'")


def _is_number(tok: bytes) -> bool:
    try:
        float(tok)
    except ValueError:
        return False
    return True


def read_thermo(path) -> dict:
    """Table from a per-step result file: the reader of the simulation code that names the file
    as its ``thermo`` (:mod:`ewald.codes`), else a LAMMPS log or a VASP OSZICAR (by content,
    then by trying both)."""
    from .. import codes
    from .vasp_output import is_oszicar, read_oszicar

    name = os.path.basename(str(path)) if not remote.is_remote(str(path)) else \
        posixpath.basename(remote.parse_remote(str(path)).path)
    for code in codes.codes().values():
        if code.read_thermo is not None and any(fnmatch.fnmatchcase(name.lower(), n.lower())
                                                for names in code.thermo.values() for n in names):
            return code.hook("read_thermo")(path)

    if is_oszicar(path):
        return read_oszicar(path)
    try:
        return read_lammps_log(path)
    except ValueError:
        return read_oszicar(path)


def merge_tables(tables) -> dict:
    """Join tables on ``Step``; later tables win where both have a value."""
    tables = [t for t in tables if t]
    if len(tables) == 1:
        return tables[0]
    styles = [s for t in tables if (s := getattr(t, "units", None)) is not None]
    steps = np.unique(np.concatenate([np.asarray(t["Step"]) for t in tables]))
    out = {"Step": steps}
    for t in tables:
        idx = np.searchsorted(steps, t["Step"])
        for name, col in t.items():
            if name == "Step":
                continue
            merged = out.get(name)
            if merged is None:
                merged = np.full(len(steps), np.nan)
            else:
                merged = merged.copy()
            vals = np.asarray(col, dtype=float)
            ok = ~np.isnan(vals)
            merged[idx[ok]] = vals[ok]
            out[name] = merged
    return LogTable(out, styles[-1]) if styles else out


class Thermo:
    """A per-step table and the files it came from; see the module docstring."""

    def __init__(self, table: dict, sources=(), units: str | None = None):
        self.table = table
        self.sources = list(sources)
        self.units = units if units is not None else getattr(table, "units", None)
        self._plain = table if type(table) is dict else dict(table)   # what frames get as "Steps"
        self._row = {int(s): i for i, s in enumerate(table["Step"])}

    @property
    def columns(self) -> list[str]:
        return [k for k in self.table if k != "Step"]

    def __len__(self):
        return len(self.table["Step"])

    def row(self, step) -> dict:
        """Values at ``step`` (NaNs left out); empty when the step is not in the table."""
        try:
            i = self._row.get(int(step))
        except (TypeError, ValueError):
            i = None
        if i is None:
            return {}
        out = {}
        for k, col in self.table.items():
            if k != "Step":
                v = float(col[i])
                if v == v:
                    out[k] = v
        return out

    def annotate(self, data) -> None:
        for k, v in self.row(data.attributes.get("Timestep")).items():
            data.attributes.setdefault(k, v)
        if self.units is not None:   # the log's unit style, for a dump that has no ITEM: UNITS
            data.attributes.setdefault("Units", self.units)
        data.tables["Steps"] = self._plain

    def __repr__(self):
        return f"<Thermo {len(self)} steps, columns {self.columns}>"


def _siblings(kind: str) -> tuple:
    """Per-step result file names for files of the reader ``kind``, from every simulation code's
    ``thermo`` (:mod:`ewald.codes`: OSZICAR for an XDATCAR, log.lammps for a LAMMPS dump)."""
    from .. import codes

    return tuple(n for c in codes.codes().values() for n in c.thermo.get(kind, ()))


def sibling_files(path, kind: str) -> list[str]:
    """Result files next to ``path`` that belong to the same run (OSZICAR next to an
    XDATCAR, log.lammps next to a dump), local or remote."""
    path = str(path)
    names = _siblings(kind) if kind else ()
    if remote.is_remote(path):
        rp = remote.parse_remote(path)
        cands = [str(rp.with_path(posixpath.join(posixpath.dirname(rp.path), n))) for n in names]
        return [c for c in cands if remote.exists(c)]
    folder = os.path.dirname(os.path.abspath(path))
    return [os.path.join(folder, n) for n in names if os.path.isfile(os.path.join(folder, n))]
