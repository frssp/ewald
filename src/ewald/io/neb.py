"""Nudged elastic band (NEB) runs read as a trajectory: one frame per image.

Three layouts are recognized:

- a VASP (VTST) NEB folder with numbered image folders ``00``, ``01``, ..., ``NN``. Each
  image is read from its OUTCAR (last ionic step: positions, forces, energies) when there
  is one, else from CONTCAR, else from POSCAR; endpoints often have only a POSCAR, and
  their energy is then unknown unless ``energies=`` gives it. An endpoint with both an OUTCAR
  and a POSCAR takes its atoms from the POSCAR and its energy from the OUTCAR.
- a set of files with one file per image, given as a wildcard (``dump.neb.*``, LAMMPS
  ``neb`` with one dump per replica): the last frame of each file is the image, files in
  natural order (``dump.neb.10`` after ``dump.neb.9``). The energies come from the NEB
  table of the master ``log.lammps`` (``PE1 .. PEN`` of its last row), picked up from the
  same folder or named with ``log=``.
- a LAMMPS NEB run folder: its master ``log.lammps`` and one dump per replica, numbered
  like the replicas (``dump.neb.1 .. dump.neb.N`` from ``dump ... dump.neb.$u``).

Every frame gets ``Timestep`` = image number and, when known, the image energy as the
``Energy`` attribute (eV). The :class:`~ewald.modifiers.NebEnergyProfile` modifier turns the
band into the energy profile and barrier; :func:`ewald.import_file` adds it for these sources,
after ``UnwrapTrajectories`` (each image file wraps atoms into the cell its own way) and before
``OverlayFrames``.
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np

from ..data import DataCollection
from ..units import STYLES
from . import remote
from .base import FrameReader, IncompleteFileError, natural_key as _natural_key, open_binary


# NEB folders may be local or remote (host:/path, read over SFTP); these helpers do both
def _entries(folder: str) -> dict[str, tuple[bool, int]]:
    """``{name: (is_dir, size)}`` of a local or remote folder (empty if it is not one)."""
    try:
        if remote.is_remote(folder):
            return {name: (is_dir, size) for name, is_dir, size, _ in remote.listdir(folder)}
        with os.scandir(folder) as it:
            return {e.name: (e.is_dir(), 0 if e.is_dir() else e.stat().st_size) for e in it}
    except OSError:
        return {}


def _join(folder: str, name: str) -> str:
    return folder.rstrip("/") + "/" + name if remote.is_remote(folder) else os.path.join(folder, name)


def _dirname(path: str) -> str:
    return path.rsplit("/", 1)[0] if remote.is_remote(path) else os.path.dirname(path)


def _basename(path: str) -> str:
    """File name of a local or remote path (local ones use the OS separator: ``\\`` on Windows)."""
    return path.rsplit("/", 1)[-1] if remote.is_remote(path) else os.path.basename(path)


def vasp_neb_images(folder) -> list[str]:
    """Image folders ``00 .. NN`` of a VASP NEB run (empty if ``folder`` is not one)."""
    folder = str(folder)
    names = sorted(n for n, (is_dir, _) in _entries(folder).items() if n.isdigit() and is_dir)
    if len(names) < 3 or [int(n) for n in names] != list(range(len(names))):
        return []
    dirs = [_join(folder, n) for n in names]
    if not all(_image_file(d) for d in dirs):
        return []
    return dirs


def _image_file(folder: str, names=("OUTCAR", "CONTCAR", "POSCAR")) -> str | None:
    entries = _entries(folder)
    for name in names:
        for cand in (name, name + ".gz", name + ".xz", name + ".bz2"):
            is_dir, size = entries.get(cand, (True, 0))
            if not is_dir and size > 0:
                return _join(folder, cand)
    return None


def lammps_neb_images(folder) -> tuple[list[str], str | None]:
    """Replica files and master log of a LAMMPS NEB run folder: a ``log.lammps`` with the
    NEB table and one file per replica named with the replica number (``dump.neb.1`` ..
    ``dump.neb.N``, any prefix/suffix), as many as the table has images."""
    folder = str(folder)
    entries = _entries(folder)
    log = _join(folder, "log.lammps")
    if entries.get("log.lammps", (True,))[0] or not _is_lammps_neb_log(log):
        return [], None
    n = len(read_lammps_neb_log(log)["Energy"])
    groups: dict[tuple[str, str], dict[int, str]] = {}
    for name, (is_dir, _) in entries.items():
        m = re.fullmatch(r"(.*?)(\d+)((?:\.[A-Za-z]\w*)*)", name)
        if m and not name.startswith(("log.lammps", "screen")) and not is_dir:
            groups.setdefault((m.group(1), m.group(3)), {})[int(m.group(2))] = _join(folder, name)
    from .lammps_dump import is_lammps_dump

    for files in groups.values():
        ids = sorted(files)
        if len(ids) == n and ids == list(range(ids[0], ids[0] + n)) and is_lammps_dump(files[ids[0]]):
            return [files[i] for i in ids], log
    return [], log


def is_neb(path) -> bool:
    """A VASP NEB folder (image folders ``00 .. NN``) or a LAMMPS NEB run folder (master
    ``log.lammps`` plus one dump per replica); wildcards need ``format="neb"``."""
    return bool(vasp_neb_images(path)) or bool(lammps_neb_images(path)[0])


def neb_run_of(path) -> str | None:
    """The NEB run folder a single file belongs to, or None: an image file of a VASP NEB
    (``03/OUTCAR``, ``00/POSCAR``) or one replica dump of a LAMMPS NEB run (``dump.neb.3``).
    The GUI offers to open the whole band when such a file is opened on its own."""
    path = os.path.abspath(str(path))
    if not os.path.isfile(path):
        return None
    folder = os.path.dirname(path)
    if os.path.basename(folder).isdigit():
        run = os.path.dirname(folder)
        if folder in vasp_neb_images(run):
            return run
    files, _ = lammps_neb_images(folder)
    if path in files:
        return folder
    return None


def read_lammps_neb_log(path) -> dict:
    """Last row of the NEB table in a LAMMPS master log (``neb`` run on partitions):
    ``{"Reaction Coordinate": RD1..RDN (normalized), "Energy": PE1..PEN, "Step": step,
    "Units": the log's ``units`` style or None}``. The master log echoes the input script, so
    its ``units`` command names what PE1..PEN are in (kcal/mol for ``real``)."""
    cols, last, units = None, None, None
    with open_binary(path) as fh:
        for line in fh:
            tok = line.split()
            if len(tok) >= 2 and tok[0] == b"units" and cols is None:
                units = tok[1].decode(errors="replace").lower()
                continue
            if tok[:2] == [b"Step", b"MaxReplicaForce"]:
                cols = [t.decode() for t in tok]
                continue
            if cols is not None and len(tok) == len(cols):
                try:
                    last = [float(t) for t in tok]
                except ValueError:
                    pass
    if last is None:
        raise ValueError(f"{path}: no NEB table (Step MaxReplicaForce ...); not a LAMMPS NEB master log?")
    row = dict(zip(cols, last))
    n = max(int(m.group(1)) for c in cols if (m := re.fullmatch(r"PE(\d+)", c)))
    return {"Step": int(row["Step"]),
            "Reaction Coordinate": np.array([row[f"RD{i}"] for i in range(1, n + 1)]),
            "Energy": np.array([row[f"PE{i}"] for i in range(1, n + 1)]),
            "Units": units if units in STYLES else None}


def _input_units(folder) -> str | None:
    """The ``units`` style of the LAMMPS input script beside a NEB master log (``in.*`` or
    ``*.in`` that runs ``neb``): the partition master log holds only the NEB table, not the
    echoed script. None when no such script names one."""
    try:
        names = sorted(_entries(folder) or {})
    except OSError:
        return None
    for name in names:
        low = name.lower()
        if not (low.startswith("in.") or low.endswith(".in")):
            continue
        style, neb = None, False
        try:
            with open_binary(_join(folder, name)) as fh:
                for line in fh:
                    tok = line.split(b"#", 1)[0].split()
                    if len(tok) >= 2 and tok[0] == b"units":
                        style = tok[1].decode(errors="replace").lower()
                    neb = neb or (bool(tok) and tok[0] == b"neb")
        except OSError:
            continue
        if neb and style in STYLES:
            return style
    return None


def _is_lammps_neb_log(path) -> bool:
    try:
        with open_binary(path) as fh:
            return any(line.lstrip().startswith(b"Step") and b"MaxReplicaForce" in line for line in fh)
    except OSError:
        return False


def _open(path: str, **kwargs) -> FrameReader:
    """Reader of one image file; a remote OUTCAR or dump is read in place, others are fetched."""
    from . import _readable_path, open_reader

    return open_reader(_readable_path(path, None), **kwargs)


class NebReader(FrameReader):
    """One frame per NEB image; see the module docstring. ``frame`` picks the frame of
    each image file (default: the last one), ``energies`` overrides the image energies
    (None or NaN keeps an image's own), ``log`` names the LAMMPS master log."""

    def __init__(self, path, frame: int = -1, energies=None, log: str | None = None, **kwargs):
        self.path = str(path)
        self.frame = frame
        dirs = vasp_neb_images(self.path)
        lammps, found_log = lammps_neb_images(self.path) if not dirs else ([], None)
        # an endpoint's OUTCAR is often a separate relaxation (atoms in another order); VASP's
        # NEB uses its POSCAR, so that gives the structure and the OUTCAR the energy (as pymatgen)
        self._endpoint_poscars: dict[int, str] = {}
        if dirs:
            self.files = [_image_file(d) for d in dirs]
            for i in (0, len(dirs) - 1):
                poscar = _image_file(dirs[i], ("POSCAR",))
                if _basename(self.files[i]).startswith("OUTCAR") and poscar:
                    self._endpoint_poscars[i] = poscar
        elif lammps:
            self.files, log = lammps, log or found_log
        else:
            found = remote.glob(self.path) if remote.is_remote(self.path) else glob.glob(self.path)
            self.files = sorted(found, key=_natural_key)
            if _entries(self.path):
                raise ValueError(f"{path}: not a NEB folder (needs image folders 00, 01, ... with "
                                 f"OUTCAR, CONTCAR or POSCAR, or a LAMMPS NEB log.lammps with one dump "
                                 f"per replica)")
            if len(self.files) < 2:
                raise ValueError(f"{path}: a NEB band needs at least two image files, found {len(self.files)}")
        self.kwargs = kwargs
        self.log = log
        self.energies = None
        self.units = None   # the LAMMPS unit style the master log names (energies, lengths)
        if energies is not None:
            self.energies = np.asarray(energies, dtype=float)
        elif not dirs:
            if log is None:
                first = self.files[0] if remote.is_remote(self.files[0]) else os.path.abspath(self.files[0])
                cand = _join(_dirname(first), "log.lammps")
                log = cand if _is_lammps_neb_log(cand) else None
            if log is not None:
                self.log = log
                table = read_lammps_neb_log(log)
                self.energies, self.units = table["Energy"], table["Units"] or _input_units(_dirname(log) or ".")
        if self.energies is not None and len(self.energies) != len(self.files):
            raise ValueError(f"{len(self.energies)} energies for {len(self.files)} NEB images")
        self._readers: dict[int, FrameReader] = {}
        self._fallback: set[int] = set()  # images shown from CONTCAR/POSCAR until the OUTCAR has a step

    def __len__(self):
        return len(self.files)

    def _reader(self, i: int) -> FrameReader:
        r = self._readers.get(i)
        if r is None:
            try:
                r = _open(self.files[i], **self.kwargs)
            except IncompleteFileError:
                # an image whose OUTCAR has no finished ionic step yet: its CONTCAR or POSCAR
                start = _image_file(_dirname(self.files[i]), ("CONTCAR", "POSCAR"))
                if start is None:
                    raise
                r = _open(start)
                r.incomplete = f"{_basename(self.files[i])} has no finished ionic step yet, " \
                               f"{_basename(start)} shown"
                self._fallback.add(i)
            self._readers[i] = r
        return r

    @property
    def incomplete(self) -> str | None:
        """Images whose files are still being written (of the images read so far)."""
        notes = [f"image {i:02d}: {r.incomplete}" for i, r in sorted(self._readers.items())
                 if getattr(r, "incomplete", None)]
        return "; ".join(notes) or None

    def refresh(self) -> int | None:
        """A running NEB: images whose files grew (or that can now be read) are read again."""
        changed = []
        for i, r in list(self._readers.items()):
            if i in self._fallback:
                try:  # shown from CONTCAR/POSCAR: has the OUTCAR finished a step now?
                    self._readers[i] = _open(self.files[i], **self.kwargs)
                except (OSError, ValueError):
                    continue
                self._fallback.discard(i)
                changed.append(i)
            elif r.refresh() is not None:
                changed.append(i)
        return min(changed) if changed else None

    def _endpoint(self, index: int, outcar: DataCollection) -> DataCollection:
        """The POSCAR of endpoint ``index`` with the energies of its OUTCAR, and the OUTCAR's
        forces too when its atoms are the POSCAR's."""
        data = _open(self._endpoint_poscars[index]).read(0)
        if data.count == outcar.count:
            frac = data.cell.to_fractional(np.asarray(outcar.positions)) - data.cell.to_fractional(np.asarray(data.positions))
            if "Force" in outcar and np.abs((frac - np.round(frac)) @ data.cell.matrix).max() < 1e-3:
                data.particles["Force"] = outcar["Force"]
        data.attributes.update({k: v for k, v in outcar.attributes.items() if k != "Timestep"})
        return data

    def read(self, index: int) -> DataCollection:
        r = self._reader(index)
        data = r.read(self.frame % len(r))
        if index in self._endpoint_poscars:
            data = self._endpoint(index, data)
        if "Particle Identifier" not in data:   # POSCAR/CONTCAR images: the same ids as the OUTCAR ones,
            data.particles["Particle Identifier"] = np.arange(1, data.count + 1)   # so trajectory steps match them
        data.attributes["Timestep"] = index
        data.attributes["NEB.Source"] = self.files[index]
        if self.units is not None and not data.attributes.get("Units"):
            data.attributes["Units"] = self.units   # PE1..PEN are in the log's style (D105 labels)
        if self.energies is not None:
            e = float(self.energies[index])
            if e == e:  # None/NaN keeps the image file's own energy
                data.attributes["Energy"] = e
        return data
