"""File import/export."""
from __future__ import annotations

import glob
import os

import numpy as np

from ..data import DataCollection
from . import remote
from .ase_reader import AseDbReader, AseReader, AseTrajectoryReader, is_ase_db, is_ase_traj
from .base import FrameReader, IncompleteFileError, IncompleteFileWarning, natural_key
from .extxyz import ExtxyzReader, is_extxyz, write_extxyz
from .h5md import H5mdReader, is_h5md, write_h5md
from .lammps_data import LammpsDataReader, is_lammps_data, write_lammps_data
from .lammps_dump import LammpsDumpReader, is_lammps_dump, write_lammps_dump
from .thermo import Thermo, merge_tables, read_lammps_log, read_thermo, sibling_files
from .vasp_output import OutcarReader, VasprunReader, is_outcar, is_vasprun, read_oszicar
from .volumetric import (VolumetricReader, is_cube, is_vasp_volumetric, read_cube, read_vasp_volumetric,
                         write_cube, write_vasp_volumetric)
from .mdtraj_h5 import MdtrajH5Reader, is_mdtraj_h5
from .vasp_h5 import VaspoutReader, VaspwaveReader, is_vaspout, is_vaspwave
from .mdanalysis_reader import MDAnalysisReader, is_md_trajectory, write_md_trajectory
from .npz import NpzTrajectoryReader, is_npz_trajectory, write_npz_trajectory
from .neb import NebReader, is_neb, neb_run_of, read_lammps_neb_log
from .phonon import PhonopyYamlReader, VaspPhononReader, is_outcar_phonon, is_phonopy_yaml
from .xdatcar import XdatcarReader, is_xdatcar
from .xsf import XsfReader, is_xsf, write_xsf


class FileSource:
    """Pipeline source backed by one or more files, frames loaded lazily.

    ``path`` is one file, a wildcard (``dump.*.lammpstrj``, expanded in natural order, so
    ``dump.200`` comes before ``dump.1000``) or a list of files and wildcards, read one after the
    other in the order given. ``join`` says how the files are put together: ``"timestep"``
    (default) treats them as segments of one run that was restarted, so where a later file starts
    at a step an earlier one already reached, the later file wins and the earlier frames from that
    step on are dropped (LAMMPS dumps; formats whose steps restart in every run, such as XDATCAR
    and OUTCAR, are simply appended). A LAMMPS dump that a restarted run appended to
    (``dump_modify append yes``: the steps go back inside the file) is joined the same way, also
    when it is the only file (see :attr:`restarts`); a step counter reset inside a file
    (``reset_timestep 0``: back to or below the first step of the run before it) starts a new
    count instead, so nothing is cut there. Three other values change that: ``"restart"`` counts
    every step going back inside a file as a restart (also a rerun from step 0), ``"files"``
    joins on Timestep only where one file ends and the next begins and never splits a file, and
    ``"concat"`` keeps every frame of every file.

    ``thermo`` adds per-step results (see :mod:`ewald.io.thermo`): ``"auto"`` (default) picks
    up an OSZICAR next to an XDATCAR and a log.lammps next to a LAMMPS dump, a path or list
    of paths names LAMMPS logs / OSZICARs, ``None`` turns it off. OUTCAR and vasprun.xml
    carry their own. The result is ``self.thermo`` (a :class:`Thermo`, or None).

    ``frames`` keeps some of the frames, counted after the files were joined, as ASE's ``index``
    does: ``"::10"`` every tenth, ``"100:"`` from frame 100 on, ``-1`` the last one, ``[0, 5, 9]``
    those (a ``slice`` or an int work too). The pipeline then counts only those frames (frame 0
    is the first one kept); a slice open at the end keeps up with frames a running simulation
    adds (:meth:`refresh`). ``None`` (default) or ``":"`` keeps all.
    """

    def __init__(self, path, format: str | None = None, thermo="auto", join: str = "timestep",
                 frames=None, **kwargs):
        if join not in _JOINS:
            raise ValueError(f"join must be one of {', '.join(map(repr, _JOINS))}, not {join!r}")
        self.path = [os.fspath(p) for p in path] if _is_list(path) else os.fspath(path)
        self.format = format
        self.join = join
        self.kwargs = kwargs
        paths = self._expand()
        if not paths:
            raise FileNotFoundError(self.path)
        self.paths = paths
        if frames is not None and _reader_takes_frames(_readable_path(paths[0], format), format):
            # a reader whose own frames= says how many frames to make (a phonon mode's period)
            kwargs["frames"], frames = frames, None
        self.frames = frame_selection(frames)
        self.readers: list[FrameReader] = [open_reader(_readable_path(p, format), format, **kwargs)
                                           for p in paths]
        self._index = self._build_index(warn=True)
        self.thermo_arg = thermo
        self.thermo = self._load_thermo(thermo)

    def _patterns(self) -> list[str]:
        return list(self.path) if isinstance(self.path, list) else [self.path]

    def _expand(self, check: bool = True) -> list[str]:
        """The files ``path`` names, in reading order (wildcards in natural order)."""
        from .. import plugins

        neb = (self.format or "").lower() in _NEB_FORMATS  # a NEB reader takes the whole wildcard
        paths: list[str] = []
        seen: set[str] = set()
        for pattern in self._patterns():
            wildcard = any(c in pattern for c in "*?[") and not neb
            if plugins.scheme_reader(pattern) is not None:  # aiida:1234 and other plugin schemes
                found = [pattern]
            elif remote.is_remote(pattern):  # host:/path or ssh://host/path
                found = sorted(remote.glob(pattern), key=natural_key) if wildcard else [pattern]
                if check and not any(c in pattern for c in "*?["):
                    remote.stat(pattern)  # connect (and authenticate) once, up front; raises if missing
            else:
                found = sorted(glob.glob(pattern), key=natural_key) if wildcard else [pattern]
            if check and not found and isinstance(self.path, list):
                raise FileNotFoundError(pattern)
            paths += [p for p in found if not (p in seen or seen.add(p))]
        return paths

    def _build_index(self, warn: bool = False) -> list[tuple[FrameReader, int]]:
        """(reader, frame) of every frame shown. With ``join="timestep"`` (or ``"restart"``) the files, and the runs
        appended to one LAMMPS dump (:meth:`FrameReader.run_starts`), are pieces of one run: each
        piece is cut where a later one starts (a restart from an earlier step), found by
        bisection on the steps. Inside one file, a piece that goes back to or below the first
        step of the piece before it (``reset_timestep 0`` after a minimization) starts a new
        count instead: nothing before it is cut (not with ``"restart"``). ``"files"`` makes
        every file one piece."""
        by_step = self.join != "concat"
        split = self.join in ("timestep", "restart")  # look for runs inside a file too
        pieces = []  # (reader, first frame, end frame)
        for r in self.readers:
            bounds = [0, *(r.run_starts() if split else []), len(r)]
            pieces += [(r, a, b) for a, b in zip(bounds, bounds[1:]) if b > a] or [(r, 0, 0)]
        starts = [r.timestep(a) if b > a and by_step else None for r, a, b in pieces]
        known = [s for s, (_, a, _) in zip(starts, pieces) if s is not None and a == 0]
        if len(known) > 1 and len(set(known)) == 1:  # all files start at one step: not one run, append them
            starts = [None] * len(starts)
        reset = [self.join == "timestep" and k > 0 and a > 0 and None not in (starts[k], starts[k - 1])
                 and starts[k] <= starts[k - 1] for k, (_, a, _) in enumerate(pieces)]
        self._restarts = [(self.paths[self.readers.index(r)], a, starts[k]) for k, (r, a, _) in enumerate(pieces)
                          if a > 0 and starts[k] is not None and not reset[k]]
        stops = [b for _, _, b in pieces]
        cutoff = None  # the earliest step a later piece starts at
        for k in range(len(pieces) - 1, -1, -1):
            if starts[k] is None:
                continue
            r, a, b = pieces[k]
            if cutoff is not None:
                stops[k] = _frames_before(r, cutoff, a, b)
                if stops[k] == a and warn:
                    import warnings

                    where = self.paths[self.readers.index(r)]
                    if (a, b) != (0, len(r)):
                        where += f" (frames {a}-{b - 1})"
                    warnings.warn(f"{where}: every frame is at or after Timestep {cutoff}, where a later "
                                  "run starts, so it is left out (pass join='concat' to keep it)", stacklevel=4)
            cutoff = None if reset[k] else starts[k] if cutoff is None else min(cutoff, starts[k])
        index = [(r, i) for (r, a, _), stop in zip(pieces, stops) for i in range(a, stop)]
        return select_frames(index, getattr(self, "frames", None))

    @property
    def restarts(self) -> list[tuple[str, int, int]]:
        """``(file, frame, Timestep)`` where a restarted run went on writing into the same file
        (LAMMPS ``dump_modify append yes``); with ``join="timestep"`` the frames of the earlier
        run from that step on are left out. Empty with ``join="files"`` and ``"concat"``."""
        return list(self._restarts)

    @property
    def segments(self) -> list[tuple[str, int, int]]:
        """``(file, frames used, frames in the file)`` for every file, in reading order."""
        used: dict[int, int] = {}
        for r, _ in self._index:
            used[id(r)] = used.get(id(r), 0) + 1
        return [(p, used.get(id(r), 0), len(r)) for p, r in zip(self.paths, self.readers)]

    def _load_thermo(self, thermo) -> Thermo | None:
        tables = [r.thermo for r in self.readers[:1] if len(self.readers) == 1 and isinstance(getattr(r, "thermo", None), dict)]
        files: list[str] = []
        if thermo == "auto":
            kinds = _reader_names()
            for p, r in zip(self.paths, self.readers):
                files += [f for f in sibling_files(p, kinds.get(type(r), "")) if f not in files]
        elif thermo:
            files = [str(thermo)] if isinstance(thermo, (str, os.PathLike)) else [str(t) for t in thermo]
        for f in files:
            try:
                tables.append(read_thermo(f))
            except (OSError, ValueError) as exc:
                if thermo != "auto":
                    raise
                import warnings

                warnings.warn(f"ignoring {f}: {exc}", stacklevel=3)
        return Thermo(merge_tables(tables), files) if tables else None

    @property
    def num_frames(self) -> int:
        return len(self._index)

    def frame_timesteps(self) -> np.ndarray | None:
        """The MD step of every frame from readers that know it without reading the atoms
        (``timestep(i)``, a LAMMPS dump's ``ITEM: TIMESTEP``); None when one cannot."""
        out = []
        for reader, i in self._index:
            read = getattr(reader, "timestep", None)
            step = read(i) if read is not None else None
            if step is None:
                return None
            out.append(step)
        return np.asarray(out, dtype=np.int64)

    def frame_times(self) -> np.ndarray | None:
        """The time of every frame as the files record it (a LAMMPS dump's ``ITEM: TIME``, in
        the run's time unit), from readers that have ``frame_times``; None when one cannot."""
        times = {}
        out = []
        for reader, i in self._index:
            if id(reader) not in times:
                read = getattr(reader, "frame_times", None)
                times[id(reader)] = read() if read is not None else None
            t = times[id(reader)]
            if t is None:
                return None
            out.append(t[i])
        return np.asarray(out, dtype=float)

    def content_key(self) -> tuple | None:
        """What the frames come from, as contents (:mod:`ewald.result_store`): every file read
        (frames and steps tables) with its size and modification time, the format, ``join`` and
        the reader arguments. Taken once, and again after :meth:`refresh`; remote files by their
        SFTP size and modification time (whole seconds). None for plugin schemes (``aiida:``),
        whose results then stay in their own pipeline."""
        key = self.__dict__.get("_content_key", False)
        if key is False:
            key = self._content_key()
            self.__dict__["_content_key"] = key
        return key

    def _content_key(self):
        from .. import plugins
        from ..pipeline import _UNKEYABLE, _freeze

        files = [*self.paths, *(self.thermo.sources if self.thermo is not None else ())]
        stamps = []
        for p in files:
            p = os.fspath(p)
            if plugins.scheme_reader(p) is not None:
                return None
            try:
                if remote.is_remote(p):   # one round trip per Run all, as the open itself costs
                    st = remote.stat(p)
                    stamps.append((str(remote.parse_remote(p)), int(st.st_size or 0), int(st.st_mtime or 0)))
                    continue
                st = os.stat(p)
            except Exception:  # noqa: BLE001 - gone, or the host cannot be reached: not shared
                return None
            stamps.append((os.path.normcase(os.path.abspath(p)), st.st_size, st.st_mtime_ns))
        settings = _freeze((self.format, self.join, self.frames, self.kwargs,
                            self.thermo_arg if isinstance(self.thermo_arg, (str, type(None))) else str(self.thermo_arg)))
        if settings is _UNKEYABLE:
            return None
        return ("FileSource", tuple(stamps), settings, self.num_frames)

    @property
    def incomplete(self) -> list[str]:
        """``"file: what is missing"`` for each file of a calculation that is still running or
        was stopped (see :class:`~ewald.io.base.IncompleteFileWarning`); empty when all are complete."""
        return [f"{os.path.basename(str(p))}: {r.incomplete}" for p, r in zip(self.paths, self.readers)
                if getattr(r, "incomplete", None)]

    def refresh(self) -> int | None:
        """Follow files a running simulation is still writing: frames appended to the files
        (LAMMPS dump, XDATCAR, OUTCAR, vasprun.xml, extxyz, H5MD, NEB images), and for a wildcard,
        files that appeared.

        Returns the first frame whose data may have changed (see :meth:`FrameReader.refresh`),
        or None when nothing changed. Steps tables (log.lammps, OSZICAR) are read again.
        Use :meth:`ewald.pipeline.Pipeline.refresh`, which also drops stale cached frames.
        """
        readers = dict(zip(self.paths, self.readers))
        old_index = self._index
        paths = self.paths
        if any(c in p for p in self._patterns() for c in "*?[") and (self.format or "").lower() not in _NEB_FORMATS:
            try:
                paths = self._expand(check=False)
            except OSError:
                paths = self.paths
        changed_at: dict[int, int] = {}  # id(reader) -> its first frame that may have changed
        for k, p in enumerate(paths):
            reader = readers.get(p)
            if reader is None:  # a new file of the series
                try:
                    reader = open_reader(_readable_path(p, self.format), self.format, **self.kwargs)
                except (OSError, ValueError):
                    paths = paths[:k]  # still being created; try again next time
                    break
                readers[p] = reader
                changed = 0
            elif p != (self.paths[k] if k < len(self.paths) else None):
                changed = 0  # the series was renumbered around it
            else:
                changed = reader.refresh()
            if changed is not None:
                changed_at[id(reader)] = changed
        if not changed_at and list(paths) == self.paths:
            return None
        self.__dict__.pop("_content_key", None)
        self.paths = list(paths)
        self.readers = [readers[p] for p in paths]
        self._index = self._build_index()
        # the first frame shown that is another frame than before, or one whose file changed there
        first = next((k for k, (r, i) in enumerate(self._index)
                      if k >= len(old_index) or old_index[k] != (r, i) or i >= changed_at.get(id(r), i + 1)), None)
        if first is None:
            if len(self._index) == len(old_index):
                return None
            first = len(self._index)  # frames went away
        try:
            self.thermo = self._load_thermo(self.thermo_arg)
        except (OSError, ValueError):
            pass
        return first

    def compute(self, frame: int) -> DataCollection:
        if not -self.num_frames <= frame < self.num_frames:
            raise IndexError(f"frame {frame} out of range (0..{self.num_frames - 1})")
        reader, i = self._index[frame]
        data = reader.read(i)
        data.attributes["SourceFrame"] = frame % self.num_frames
        if self.thermo is not None:
            self.thermo.annotate(data)
        return data

    def read_positions(self, frames, check=None) -> dict | None:
        """Positions of frames ``frames`` (ascending) in a few reads, from readers that can
        (:meth:`FrameReader.read_positions`); None when one of the files cannot, or the
        particle count changes between files."""
        frames = [f % self.num_frames for f in frames]
        groups = []   # (reader, its frame indices), consecutive frames of one reader together
        for f in frames:
            reader, i = self._index[f]
            if groups and groups[-1][0] is reader:
                groups[-1][1].append(i)
            else:
                groups.append((reader, [i]))
        parts = []
        for reader, indices in groups:
            part = reader.read_positions(indices, check)
            if part is None:
                return None
            parts.append(part)
        if len({p["Position"].shape[1] for p in parts}) != 1:
            return None
        keys = set(parts[0]).intersection(*parts)   # image flags only when every file has them
        return {key: np.concatenate([p[key] for p in parts]) for key in parts[0] if key in keys}


class StaticSource:
    """Pipeline source wrapping in-memory frames: a DataCollection, an ASE ``Atoms``, a pymatgen
    ``Structure``/``Molecule``, or a list of them (one frame each)."""

    def __init__(self, frames):
        self.frames = list(frames) if isinstance(frames, (list, tuple)) else [frames]
        if not self.frames:
            raise ValueError("StaticSource needs at least one frame")
        self.frames = [_as_data(f) for f in self.frames]

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    def compute(self, frame: int) -> DataCollection:
        data = self.frames[frame].copy()
        data.attributes["SourceFrame"] = frame % self.num_frames
        return data


def _as_data(frame) -> DataCollection:
    """One in-memory frame as a DataCollection (see :class:`StaticSource`)."""
    if isinstance(frame, DataCollection):
        return frame
    if hasattr(frame, "get_positions") and hasattr(frame, "numbers"):   # ase.Atoms
        return DataCollection.from_ase(frame)
    if hasattr(frame, "sites") and hasattr(frame, "species"):           # pymatgen Structure/Molecule
        return DataCollection.from_pymatgen(frame)
    raise TypeError(f"cannot use a {type(frame).__name__} as a frame: give a DataCollection, an ASE Atoms "
                    "or a pymatgen Structure/Molecule")


def _reader_names() -> dict:
    """Reader class -> registered reader name (``XdatcarReader`` -> "xdatcar"), for the
    ``thermo`` files simulation codes name per reader (:mod:`ewald.codes`)."""
    from .. import plugins

    out = {XdatcarReader: "xdatcar", LammpsDumpReader: "lammps-dump"}
    for name, p in plugins.readers().items():
        if isinstance(p.factory, type):
            out.setdefault(p.factory, name)
    return out


def _in_memory(source) -> bool:
    """Whether :func:`import_file` got frames (Atoms, Structure, DataCollection, a list of them)
    rather than file names."""
    items = source if isinstance(source, (list, tuple)) else [source]
    return bool(items) and not any(isinstance(i, (str, os.PathLike)) for i in items)


def frame_selection(frames):
    """``frames=`` of :func:`import_file` in the one spelling sessions and notebooks keep: None
    (all frames), ``"start:stop:step"`` (ASE's ``index`` text; a ``slice`` or an int becomes one)
    or a list of frame numbers."""
    if frames is None:
        return None
    if isinstance(frames, slice):
        part = lambda v: "" if v is None else str(int(v))  # noqa: E731
        text = f"{part(frames.start)}:{part(frames.stop)}" + ("" if frames.step is None else f":{part(frames.step)}")
        return None if text in (":", "::") else text
    if isinstance(frames, (bool, np.bool_)):
        raise TypeError("frames takes an int, a 'start:stop:step' text, a slice or a list of frame numbers, not a bool")
    if isinstance(frames, (int, np.integer)):
        return str(int(frames))
    if isinstance(frames, str):
        text = frames.strip()
        parts = text.split(":")
        if len(parts) > 3 or not all(p.strip() == "" or _is_int(p) for p in parts) or (len(parts) == 1 and not text):
            raise ValueError(f"frames={frames!r}: give 'start:stop:step' as ASE's index does ('::10', '100:', '-1')")
        if len(parts) == 3 and parts[2].strip() and int(parts[2]) == 0:
            raise ValueError("frames: the step of a slice cannot be 0")
        text = ":".join(p.strip() for p in parts)
        return None if text in (":", "::") else text
    try:
        out = [int(f) for f in frames]
    except (TypeError, ValueError):
        raise TypeError(f"frames takes an int, a 'start:stop:step' text, a slice or a list of frame numbers, "
                        f"not {frames!r}") from None
    if not out:
        raise ValueError("frames=[] keeps no frame")
    return out


def _is_int(text: str) -> bool:
    try:
        int(text)
        return True
    except ValueError:
        return False


def select_frames(items: list, frames) -> list:
    """The items of ``items`` (one per frame) that :func:`frame_selection`'s ``frames`` keeps."""
    if frames is None:
        return items
    if isinstance(frames, list):
        n = len(items)
        bad = [f for f in frames if not -n <= f < n]
        if bad and n:
            raise IndexError(f"frames: {bad[0]} is out of range, the file has {n} frames (0..{n - 1})")
        return [items[f] for f in frames] if n else []
    parts = frames.split(":")
    if len(parts) == 1:   # one frame, as ASE's index=-1
        f = int(parts[0])
        if items and not -len(items) <= f < len(items):
            raise IndexError(f"frames: {f} is out of range, the file has {len(items)} frames (0..{len(items) - 1})")
        return [items[f]] if items else []
    nums = [int(p) if p else None for p in parts]
    return items[slice(*nums)]


_NEB_FORMATS = ("neb", "vasp-neb", "lammps-neb")
_JOINS = ("timestep", "restart", "files", "concat")


def _is_list(path) -> bool:
    return isinstance(path, (list, tuple))


def _frames_before(reader: FrameReader, step: int, lo: int = 0, hi: int | None = None) -> int:
    """The end of the leading frames in ``lo:hi`` of ``reader`` whose Timestep is below ``step``
    (steps increase within one run)."""
    hi = len(reader) if hi is None else hi
    if hi == lo or (reader.timestep(hi - 1) or 0) < step:
        return hi
    while lo < hi:
        mid = (lo + hi) // 2
        if (reader.timestep(mid) or 0) < step:
            lo = mid + 1
        else:
            hi = mid
    return lo

_STREAMING_FORMATS = ("lammps/dump", "lammps-dump", "lammps-dump-text", "vasp-xdatcar", "xdatcar",
                      "lammps/data", "lammps-data", "lammps-data-native", "outcar", "vasp-outcar", "vasprun",
                      "vasp-vasprun")


def _readable_path(path: str, format: str | None) -> str:
    """Remote files go to the native readers as they are (read in place, frame by frame);
    for every other reader, ASE and plugins included, they are downloaded to the local cache."""
    from .. import plugins

    if not remote.is_remote(path) or plugins.scheme_reader(path) is not None:
        return path
    fmt = (format or "").lower()
    if fmt in _NEB_FORMATS or (not fmt and _is_remote_dir(path)):
        return path  # a NEB folder: its image files are read (or fetched) one by one
    if fmt in _STREAMING_FORMATS or (not fmt and (is_lammps_dump(path) or is_xdatcar(path)
                                                  or is_lammps_data(path) or is_outcar(path)
                                                  or is_vasprun(path))):
        return path
    return remote.fetch(path)


def _is_remote_dir(path: str) -> bool:
    import stat

    try:
        return stat.S_ISDIR(remote.stat(path).st_mode or 0)
    except OSError:
        return False


def open_reader(path, format: str | None = None, **kwargs) -> FrameReader:
    """Reader for ``path``: chosen from the reader registry (built-in formats and plugins).
    A keyword the chosen reader does not take is a TypeError that names the format and the
    keywords it does take."""
    from .. import plugins

    plugin = plugins.find_reader(path, format)
    if not kwargs:
        return plugin.open(path, format=format)
    checked = _check_reader_keywords(plugin, path, format, kwargs)
    try:
        return plugin.open(path, format=format, **kwargs)
    except TypeError as exc:
        # A reader that hands its keywords on (to ase.io.read) fails with the name of a function
        # the caller never wrote: read_vasp() got an unexpected keyword argument 'typemap'.
        import re

        m = re.search(r"(\S+) got an unexpected keyword argument '(\w+)'\.?(.*)", str(exc), re.S)
        if checked or m is None or m.group(2) not in kwargs or getattr(exc, "reader_keyword", None):
            raise   # not about a keyword handed on, or said in these words already (a NEB band's image reader)
        function, name, did_you_mean = m.groups()   # Python 3.13 adds " Did you mean 'style'?" itself
        raise TypeError(f"load()/import_file() got an unexpected keyword argument {name!r}: the {plugin.name} "
                        f"reader ({_how_chosen(path, format)}) passes its keywords on, and {function} does not "
                        f"take it.{did_you_mean}") from exc


def _reader_takes_frames(path, format) -> bool:
    """Whether the reader for ``path`` takes a ``frames`` keyword of its own (the phonon readers:
    frames per period), which then wins over :func:`import_file`'s frame selection."""
    from .. import plugins

    try:
        plugin = plugins.find_reader(path, format)
    except Exception:  # noqa: BLE001 - opening the readers reports it
        return False
    return "frames" in (_reader_keywords(plugin.factory) or ())


def _how_chosen(path, format) -> str:
    return f"format={format!r}" if format else f"detected for {os.path.basename(str(path)) or path}"


def _reader_keywords(factory) -> list[str] | None:
    """The keywords the reader ``factory`` takes besides the path, or None when that cannot be
    told: it passes ``**kwargs`` on (the ASE readers to ``ase.io.read``, a NEB band to the reader
    of its images) or has no signature to inspect."""
    import inspect

    extra: tuple = ()
    if factory is _open_lammps_data:      # the wrappers here that only hand their keywords on
        factory, extra = LammpsDataReader, ("style",)
    elif factory is _open_vaspout:
        factory = VaspoutReader
    elif factory is _open_optimade:
        from ..optimade.reader import OptimadeReader

        factory = OptimadeReader
    try:
        params = list(inspect.signature(factory).parameters.values())
    except (TypeError, ValueError):
        return None
    if any(p.kind is p.VAR_KEYWORD for p in params):
        return None
    # the first parameter is the path; format= is load()'s own and reaches the reader by itself
    names = [p.name for p in params[1:] if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    return [n for n in (*names, *extra) if n != "format"]


def _check_reader_keywords(plugin, path, format, kwargs) -> bool:
    """Raise TypeError for the first of ``kwargs`` the reader ``plugin`` does not take, before it
    opens the file: the reader's own ``ExtxyzReader.__init__() got an unexpected keyword argument``
    names a class the caller of ``load()`` never wrote, and not what could have been passed
    instead. Returns False when the reader's keywords cannot be told (nothing was checked)."""
    type_map = kwargs.get("type_map")
    if type_map is not None and not hasattr(type_map, "items"):
        err = TypeError(f"type_map maps the file's type ids to element names, as {{1: 'Cu', 2: 'Zr'}}; "
                        f"it cannot be {type_map!r}")
        err.reader_keyword = "type_map"
        raise err
    known = _reader_keywords(plugin.factory)
    if known is None:
        return False
    unknown = [k for k in kwargs if k not in known]
    if not unknown:
        return True
    import difflib

    takes = ", ".join(f"{k}=" for k in known) or "no keywords of its own"
    close = difflib.get_close_matches(unknown[0], [*known, "format", "thermo", "join"], 1)
    err = TypeError(
        f"load()/import_file() got an unexpected keyword argument {unknown[0]!r}: the {plugin.name} reader "
        f"({_how_chosen(path, format)}) takes {takes}." + (f" Did you mean {close[0]!r}?" if close else ""))
    # ewald.load() reads this: an error about the call, which it must not answer with its
    # "this file is a table" hint (a plain TypeError may also come from a reader that failed on the file)
    err.reader_keyword = unknown[0]
    raise err


def _open_lammps_data(path, **kwargs):
    if "style" in kwargs:  # ASE's keyword name
        kwargs["atom_style"] = kwargs.pop("style")
    return LammpsDataReader(path, **kwargs)


def _open_ase(path, format=None, **kwargs):
    return AseReader(path, format=format, **kwargs)


def _open_cube(path, pbc=False):
    return VolumetricReader(path, "cube", pbc=pbc)


def _open_vasp_volumetric(path, format=None, kind=None):
    fmt = (format or "").lower()
    kind = kind or ("potential" if "locpot" in fmt else "elf" if "elfcar" in fmt else
                    "charge" if "chgcar" in fmt else None)
    return VolumetricReader(path, "vasp", kind=kind)


def _open_ase_lammps_data(path, **kwargs):
    return AseReader(path, format="lammps-data", **kwargs)


def _open_cif(path, **kwargs):
    return AseReader(path, format="cif", **kwargs)


def _open_vaspout(path, **kwargs):
    """vaspout.h5, or when VASP has not written a readable one yet (still running, or killed
    before closing it) the vasprun.xml, OUTCAR or XDATCAR of the same run next to it."""
    try:
        return VaspoutReader(path, **kwargs)
    except IncompleteFileError as exc:
        folder = os.path.dirname(os.path.abspath(str(path)))
        for name in ("vasprun.xml", "OUTCAR", "XDATCAR"):
            other = os.path.join(folder, name)
            if not os.path.isfile(other):
                continue
            import warnings

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", IncompleteFileWarning)
                try:
                    reader = open_reader(other)
                except (OSError, ValueError):
                    continue
            for w in caught:
                if not issubclass(w.category, IncompleteFileWarning):
                    warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
            note = f"not readable yet, read from {name} instead"
            reader._set_incomplete(note + (f": {reader.incomplete}" if reader.incomplete else ""), stacklevel=4)
            return reader
        raise exc from None


def _open_md_trajectory(path, format=None, topology=None):
    fmt = (format or "").upper()
    fmt = {"NETCDF": "NCDF", "MDANALYSIS": None, "": None}.get(fmt, fmt)
    return MDAnalysisReader(path, topology=topology, format=fmt)


def _open_optimade(path, **kwargs):
    from ..optimade.reader import OptimadeReader   # urllib and the database table only when used

    return OptimadeReader(path, **kwargs)


def builtin_readers():
    """ewald's own formats, registered in :mod:`ewald.plugins` like any reader plugin."""
    from ..plugins import ReaderPlugin

    B = "built-in"
    return [
        ReaderPlugin("neb", NebReader, (), is_neb,
                     "NEB band, one frame per image: VASP NEB folder (00..NN) or LAMMPS neb run folder "
                     "(detected), or format='neb' with one file per image (dump.neb.*)", B, 4, _NEB_FORMATS[1:]),
        ReaderPlugin("phonopy-yaml", PhonopyYamlReader, ("band.yaml", "mesh.yaml", "qpoints.yaml", "*.yaml"),
                     is_phonopy_yaml, "phonopy band.yaml/mesh.yaml/qpoints.yaml with eigenvectors: phonon modes "
                     "(PhononMode animates one); frames= per period, structure= for qpoints.yaml", B, 9,
                     ("phonopy", "band.yaml", "phonon")),
        ReaderPlugin("vasp-phonon", VaspPhononReader, ("OUTCAR*",), is_outcar_phonon,
                     "VASP OUTCAR of an IBRION=5-8 run: Gamma phonon modes (PhononMode animates one)", B, 15,
                     ("outcar-phonon",)),   # before the OUTCAR reader (16): ionic steps
        ReaderPlugin("cube", _open_cube, ("*.cube", "*.cub"), is_cube,
                     "Gaussian cube volumetric data (atoms + grid)", B, 5, ("gaussian-cube",), category="volumetric"),
        ReaderPlugin("vasp-volumetric", _open_vasp_volumetric,
                     ("CHGCAR*", "CHG*", "PARCHG*", "AECCAR*", "LOCPOT*", "ELFCAR*"), is_vasp_volumetric,
                     "VASP CHGCAR/CHG/PARCHG/AECCAR/LOCPOT/ELFCAR (atoms + grid)", B, 6,
                     ("vasp-chgcar", "chgcar", "vasp-locpot", "locpot", "vasp-elfcar", "elfcar"),
                     takes_format=True, category="volumetric"),
        ReaderPlugin("vaspout", _open_vaspout, ("vaspout*.h5",), is_vaspout,
                     "VASP 6 vaspout.h5: ionic steps with forces, energies, stress, velocities, moments, "
                     "local potential grid, DOS/PDOS and bands, lazy; a file VASP has not closed yet is read from "
                     "the vasprun.xml/OUTCAR next to it; needs h5py", B, 7, ("vasp-h5", "vaspout.h5")),
        ReaderPlugin("vaspwave", VaspwaveReader, ("vaspwave*.h5",), is_vaspwave,
                     "VASP 6 vaspwave.h5 charge density (structure from vaspout.h5 next to it); needs h5py",
                     B, 7, ("vaspwave.h5",), category="volumetric"),
        ReaderPlugin("mdtraj-h5", MdtrajH5Reader, ("*.h5",), is_mdtraj_h5,
                     "MDTraj/OpenMM HDF5 trajectory (HDF5Reporter), topology and bonds, lazy; needs h5py", B, 7,
                     ("mdtraj", "openmm-h5")),
        ReaderPlugin("h5md", H5mdReader, ("*.h5md", "*.h5"), is_h5md,
                     "H5MD trajectory (LAMMPS dump h5md, MDAnalysis, ...), lazy; needs h5py", B, 7),
        ReaderPlugin("xsf", XsfReader, ("*.xsf", "*.axsf"), is_xsf,
                     "XCrySDen XSF/AXSF: structure, ANIMSTEPS trajectory, DATAGRID_3D grids", B, 8),
        ReaderPlugin("lammps-dump", LammpsDumpReader, ("*.lammpstrj", "*.dump"), is_lammps_dump,
                     "LAMMPS text dump (atom/custom), lazy", B, 10, ("lammps/dump", "lammps-dump-text")),
        ReaderPlugin("xdatcar", XdatcarReader, ("XDATCAR*",), is_xdatcar,
                     "VASP XDATCAR, fixed or variable cell, lazy", B, 11, ("vasp-xdatcar",)),
        ReaderPlugin("lammps-data", _open_lammps_data, ("*.data",), is_lammps_data,
                     "LAMMPS data file", B, 12, ("lammps/data", "lammps-data-native")),
        ReaderPlugin("ase-db", AseDbReader, ("*.db",), is_ase_db,
                     "ASE database (SQLite .db or .json), one row per frame, lazy; selection= query", B, 13,
                     ("db", "ase.db")),
        ReaderPlugin("ase-traj", AseTrajectoryReader, ("*.traj",), is_ase_traj,
                     "ASE binary trajectory (.traj), lazy", B, 14, ("traj",)),
        ReaderPlugin("md-trajectory", _open_md_trajectory, ("*.xtc", "*.trr", "*.dcd", "*.nc", "*.ncdf"),
                     is_md_trajectory, "GROMACS XTC/TRR, DCD, AMBER NetCDF via MDAnalysis, lazy; "
                     "topology= (.gro/.pdb/.tpr/...) for atom types", B, 15,
                     ("xtc", "trr", "dcd", "netcdf", "ncdf", "mdanalysis"), takes_format=True),
        ReaderPlugin("npz-trajectory", NpzTrajectoryReader, ("*.npz",), is_npz_trajectory,
                     "NumPy .npz archive with positions (frames, atoms, 3), types, cell and per-atom/per-frame "
                     "arrays (forces, energies, ...)", B, 18, ("npz", "numpy")),
        ReaderPlugin("optimade", _open_optimade, (), None,
                     "OPTIMADE databases (optimade:mp/mp-149, optimade:cod/1000041, optimade:oqmd?Li-P-S): "
                     "Materials Project, COD, OQMD, Alexandria, NOMAD, Materials Cloud, JARVIS, ...", B, 3,
                     schemes=("optimade",)),
        ReaderPlugin("extxyz", ExtxyzReader, ("*.xyz", "*.extxyz"), is_extxyz,
                     "XYZ / extended XYZ (Lattice=, Properties=), lazy", B, 20, ("xyz", "ext-xyz")),
        ReaderPlugin("cif", _open_cif, ("*.cif",), None, "Crystallographic Information File via ASE", B, 90),
        ReaderPlugin("outcar", OutcarReader, ("OUTCAR*",), is_outcar,
                     "VASP OUTCAR: ionic steps with forces, energies, stress, magnetic moments, lazy", B, 16,
                     ("vasp-outcar",)),
        ReaderPlugin("vasprun", VasprunReader, ("vasprun*.xml",), is_vasprun,
                     "VASP vasprun.xml: ionic steps with cell, forces, stress, energies, DOS/PDOS and bands, lazy", B, 17,
                     ("vasp-vasprun",)),
        ReaderPlugin("lammps-data-ase", _open_ase_lammps_data, (), None,
                     "LAMMPS data file via ASE", B, None),
        ReaderPlugin("ase", _open_ase, ("*POSCAR*", "*CONTCAR*", "*.vasp", "*.poscar", "OUTCAR*", "vasprun*.xml",
                                        "*.xyz", "*.extxyz", "*.cif", "*.pdb", "*.gro", "*.gen", "*.res",
                                        "*.cell", "*.castep", "*.pwi", "*.pwo", "geometry.in"), lambda path: True,
                     "anything ase.io.read understands (POSCAR, OUTCAR, vasprun.xml, extxyz, cif, ...); "
                     "other format= names are passed to ASE", B, 100, takes_format=True),
    ]


def import_file(path, format: str | None = None, frames=None, **kwargs):
    """Create a Pipeline reading ``path`` (wildcards allowed: ``dump.*.lammpstrj``).

    Several files make one trajectory: a wildcard (natural order, ``dump.200`` before
    ``dump.1000``) or a list such as ``["run1/dump.lammpstrj", "run2/dump.lammpstrj"]`` (read in
    the order given). ``join="timestep"`` (default) joins the segments of a restarted run: a
    later file wins from the Timestep it starts at, so the frames an earlier file wrote past the
    restart point are dropped, also inside one dump a restarted run appended to;
    ``"restart"``, ``"files"`` and ``"concat"`` change how much is joined (see :class:`FileSource`).

    ``format`` names a built-in format, an ASE format, or a reader plugin (see
    :mod:`ewald.plugins`); without it the format is detected from the file.
    ``path`` may be on another machine: ``host:/path``, ``user@host:path`` or
    ``ssh://user@host:port/path`` (see :mod:`ewald.io.remote`). LAMMPS dumps and
    XDATCARs are then read frame by frame over SFTP; other formats are downloaded
    once to a local cache.

    ``frames`` keeps some of the frames, as ASE's ``index``: ``load("dump.lammpstrj",
    frames="::10")`` every tenth, ``frames=-1`` the last one, ``frames=[0, 50, 99]`` those (see
    :class:`FileSource`); the pipeline's frame 0 is then the first one kept. A reader with a
    ``frames`` of its own keeps it (a phonon ``band.yaml``: frames per period).

    Keyword arguments go to the reader, e.g. ``type_map={1: "Cu", 2: "Zr"}`` for
    LAMMPS dumps/data files that only contain numeric types, or
    ``atom_style="atomic"`` for LAMMPS data files without an ``Atoms # style`` hint.
    Volumetric files (VASP CHGCAR/CHG/PARCHG/AECCAR/LOCPOT/ELFCAR, ``*.cube``) give the
    atoms plus a grid in ``data.grids``; ``kind="charge"|"potential"|"elf"`` overrides the
    VASP file-name guess and ``pbc=True`` marks a cube file periodic.
    A NEB run (a VASP folder with image folders ``00 .. NN``, or ``format="neb"`` with a
    wildcard naming one file per image) is read with one frame per image, and the pipeline
    starts with ``UnwrapTrajectories`` (images are written wrapped into the cell, each file its
    own way, so atoms on a cell face would jump across it from image to image),
    ``NebEnergyProfile`` and ``OverlayFrames`` (every image see-through behind the current one;
    see :mod:`ewald.io.neb`).

    ``path`` may also be frames already in memory: an ASE ``Atoms``, a pymatgen ``Structure`` or
    ``Molecule``, a :class:`DataCollection`, or a list of them (one frame each; see
    :class:`StaticSource`), so ``load(ase.io.read("OUTCAR", ":"))`` works.
    """
    from ..pipeline import Pipeline

    if "index" in kwargs:   # ASE's read(path, index=...): ase.io.read said "multiple values for 'index'"
        err = TypeError(f"load()/import_file() takes no index=; frames={kwargs['index']!r} keeps those frames, "
                        "as ASE's index does (frames=0 the first, frames='::10' every tenth, frames=-1 the last)")
        err.reader_keyword = True
        raise err
    if _in_memory(path):
        if format is not None or kwargs:
            raise TypeError("format and reader options apply to files, not to frames in memory")
        items = list(path) if isinstance(path, (list, tuple)) else [path]
        return Pipeline(StaticSource(select_frames(items, frame_selection(frames))))
    pipe = Pipeline(FileSource(path, format, frames=frames, **kwargs))
    if any(isinstance(r, NebReader) for r in pipe.source.readers):
        from ..modifiers import NebEnergyProfile, OverlayFrames, UnwrapTrajectories

        pipe.modifiers += [UnwrapTrajectories(), NebEnergyProfile(), OverlayFrames()]
    return pipe


def _ase_write(path, images, format, **kwargs):
    """``ase.io.write`` with LF line ends and UTF-8 on every platform: ASE opens text files in
    the platform's text mode, so on Windows a POSCAR would get CRLF ends that some codes on the
    cluster do not read. Text formats that take a file object get one opened here."""
    import ase.io
    from ase.io.formats import filetype, ioformats

    path = os.fspath(path)
    try:
        fmt = ioformats.get(format or filetype(path, read=False))
    except Exception:  # unknown name: let ase.io.write report it
        fmt = None
    if fmt is None or fmt.isbinary or not fmt.acceptsfd:
        return ase.io.write(path, images, format=format, **kwargs)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        return ase.io.write(fh, images, format=fmt.name, **kwargs)


def _write_poscar(path, data, sort: bool = True, direct: bool = True, **kwargs):
    from .extxyz import _to_atoms

    atoms = _to_atoms(data)
    if sort:  # one species block per element, in order of first appearance (stable)
        first = {s: i for i, s in reversed(list(enumerate(atoms.get_chemical_symbols())))}
        atoms = atoms[sorted(range(len(atoms)), key=lambda i: first[atoms[i].symbol])]
    _ase_write(path, atoms, "vasp", direct=direct, **kwargs)


def _write_with_ase(format):
    def write(path, frames, **kwargs):
        from .extxyz import _to_atoms

        images = [_to_atoms(d) for d in frames]
        _ase_write(path, images if len(images) > 1 else images[0], format, **kwargs)

    return write


def _write_ase_fallback(path, frames, format=None, **kwargs):
    return _write_with_ase(format)(path, frames, **kwargs)


def _write_ase_traj(path, frames, **kwargs):
    from ase.io.trajectory import Trajectory

    from .extxyz import _to_atoms

    with Trajectory(os.fspath(path), "w", **kwargs) as traj:
        for d in frames:
            traj.write(_to_atoms(d))


def _write_ase_db(path, frames, append: bool = True, **kwargs):
    import re

    import ase.db
    from ase.db.core import reserved_keys

    from .extxyz import _to_atoms

    db = ase.db.connect(os.fspath(path), append=append)
    ok = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    for d in frames:
        atoms = _to_atoms(d)
        pairs = {k: v.item() if hasattr(v, "item") else v for k, v in atoms.info.items()
                 if ok.match(k) and k not in reserved_keys and isinstance(getattr(v, "item", lambda: v)(),
                                                                       (bool, int, float, str))}
        atoms.info = {}
        db.write(atoms, key_value_pairs=pairs, **kwargs)


def _write_md_trajectory(path, frames, format=None, **kwargs):
    fmt = (format or "").upper()
    return write_md_trajectory(path, frames, format={"MD-TRAJECTORY": None, "": None}.get(fmt, fmt), **kwargs)


def _write_cube(path, data, **kwargs):
    write_cube(path, data, **kwargs)


def _write_vasp_volumetric(path, data, format=None, **kwargs):
    write_vasp_volumetric(path, data, **kwargs)


def builtin_writers():
    """ewald's own writers, registered in :mod:`ewald.plugins` like any writer plugin."""
    from ..plugins import WriterPlugin

    B = "built-in"
    return [
        WriterPlugin("cube", _write_cube, ("*.cube",), "Gaussian cube (one grid property + atoms)", B, 5,
                     ("gaussian-cube",), multi_frame=False, category="volumetric"),
        WriterPlugin("vasp-volumetric", _write_vasp_volumetric, ("CHGCAR*", "LOCPOT*", "ELFCAR*", "PARCHG*"),
                     "VASP CHGCAR-style grid (VESTA reads it)", B, 6, ("vasp-chgcar", "chgcar"),
                     takes_format=True, multi_frame=False, category="volumetric"),
        WriterPlugin("h5md", write_h5md, ("*.h5md", "*.h5"), "H5MD trajectory, streamed; needs h5py", B, 7),
        WriterPlugin("xsf", write_xsf, ("*.xsf", "*.axsf"), "XCrySDen XSF (structure, ANIMSTEPS, grid)", B, 8),
        WriterPlugin("lammps-dump", write_lammps_dump, ("*.lammpstrj", "*.dump"), "LAMMPS text dump", B, 10,
                     ("lammps/dump",)),
        WriterPlugin("poscar", _write_poscar, ("POSCAR*", "CONTCAR*", "*.vasp", "*.poscar"),
                     "VASP POSCAR (species grouped, Direct)", B, 11, ("vasp",), multi_frame=False),
        WriterPlugin("xdatcar", _write_with_ase("vasp-xdatcar"), ("XDATCAR*",), "VASP XDATCAR", B, 11,
                     ("vasp-xdatcar",)),
        WriterPlugin("lammps-data", write_lammps_data, ("*.data", "*.lmp"),
                     "LAMMPS data file (atomic/charge/molecular/full)", B, 12, ("lammps/data",), multi_frame=False),
        WriterPlugin("ase-db", _write_ase_db, ("*.db",), "ASE database, one row per frame", B, 13, ("db", "ase.db")),
        WriterPlugin("ase-traj", _write_ase_traj, ("*.traj",), "ASE binary trajectory", B, 14, ("traj",)),
        WriterPlugin("md-trajectory", _write_md_trajectory, ("*.xtc", "*.trr", "*.dcd"),
                     "GROMACS XTC/TRR or DCD via MDAnalysis, streamed", B, 15, ("xtc", "trr", "dcd"),
                     takes_format=True),
        WriterPlugin("npz-trajectory", write_npz_trajectory, ("*.npz",),
                     "NumPy .npz archive (positions, types, cell, properties, attributes)", B, 18, ("npz", "numpy")),
        WriterPlugin("extxyz", write_extxyz, ("*.extxyz", "*.xyz"), "extended XYZ, streamed", B, 20, ("xyz",)),
        WriterPlugin("cif", _write_with_ase("cif"), ("*.cif",), "CIF via ASE", B, 90),
        WriterPlugin("ase", _write_ase_fallback, (), "any format ase.io.write knows (format= name)", B, 100,
                     takes_format=True),
    ]


def _frame_indices(frames, n: int) -> list[int]:
    """``frames`` of :func:`export_file` as indices: None or ``"all"`` (every frame), ``"last"``, an int,
    a slice, or a list/range of ints (negative from the end)."""
    if frames is None or (isinstance(frames, str) and frames.lower() == "all"):
        return list(range(n))
    if isinstance(frames, str) and frames.lower() == "last":
        return [n - 1]
    if isinstance(frames, slice):
        return list(range(*frames.indices(n)))
    if isinstance(frames, (int, np.integer)):
        frames = [frames]
    if isinstance(frames, str) or not hasattr(frames, "__iter__"):
        raise TypeError(f"frames={frames!r}: give 'all', 'last', an int, a slice or a list of ints")
    out = []
    for i in frames:
        if not -n <= int(i) < n:
            raise IndexError(f"frame {i} out of range: there are {n} frames")
        out.append(int(i) % n)
    return out


def export_file(source, path, format: str | None = None, frames=None, **kwargs):
    """Write a DataCollection, a list of them, or a Pipeline's frames to ``path``.

    The writer comes from ``format`` (a writer name or alias such as ``"lammps/dump"``,
    ``"poscar"``, ``"xtc"``; unknown names go to ``ase.io.write``) or from the file name
    (``*.extxyz``, ``POSCAR``, ``*.data``, ``*.h5md``, ``*.xtc``, ``*.xsf``, ``*.cube``, ...;
    ``ewald plugins`` lists them, writer plugins included). Pipeline frames are computed and
    written one at a time. ``frames=`` picks frames of a Pipeline: ``"all"`` (default), ``"last"``, an
    int, a slice or a list of ints; one-frame formats (POSCAR,
    LAMMPS data, CHGCAR, cube) need exactly one, e.g. ``frames=[-1]``. Grid writers take
    ``property="Charge Density"`` (and ``grid=``); other keyword arguments go to the writer
    (``columns=`` for LAMMPS dumps, ``atom_style=`` for LAMMPS data). A missing parent folder
    of a local ``path`` is created, and removed again when writing fails.
    """
    from .. import plugins
    from ..pipeline import Pipeline
    from .remote import is_remote

    made = []   # folders created here, deepest first
    folder = os.path.dirname(os.fspath(path)) if isinstance(path, (str, os.PathLike)) else ""
    if folder and not is_remote(path):
        folder = os.path.abspath(folder)
        while not os.path.isdir(folder) and os.path.dirname(folder) != folder:
            made.append(folder)
            folder = os.path.dirname(folder)
        if made:
            os.makedirs(made[0], exist_ok=True)

    if isinstance(source, Pipeline):
        idx = _frame_indices(frames, source.num_frames)
        items = (source.compute(i) for i in idx)
    elif isinstance(source, DataCollection):
        items = [source]
    else:
        items = list(source)
        items = [items[i] for i in _frame_indices(frames, len(items))]
    try:
        return plugins.write_file(path, items, format=format, **kwargs)
    except BaseException:
        for d in made:
            try:
                os.rmdir(d)   # only while empty: a partly written file stays
            except OSError:
                break
        raise


__all__ = ["FileSource", "StaticSource", "IncompleteFileError", "IncompleteFileWarning", "import_file", "export_file", "open_reader", "builtin_readers",
           "builtin_writers", "ExtxyzReader", "XsfReader", "H5mdReader", "MDAnalysisReader", "AseDbReader",
           "AseTrajectoryReader", "NpzTrajectoryReader", "is_npz_trajectory", "write_npz_trajectory", "write_extxyz", "write_xsf", "write_h5md", "write_md_trajectory",
           "write_lammps_data", "write_lammps_dump",
           "LammpsDumpReader", "LammpsDataReader", "XdatcarReader", "AseReader", "VolumetricReader",
           "OutcarReader", "VasprunReader", "VaspoutReader", "VaspwaveReader", "MdtrajH5Reader", "NebReader",
           "read_lammps_neb_log", "Thermo", "read_lammps_log", "read_oszicar", "read_thermo",
           "read_vasp_volumetric", "read_cube", "write_vasp_volumetric", "write_cube"]
