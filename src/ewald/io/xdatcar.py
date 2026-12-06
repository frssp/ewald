"""Native lazy reader for VASP XDATCAR (fixed- and variable-cell).

Handles VASP 5/6 headers (including VASP 6.4 ``Si_GW/7a4c...`` species labels),
negative scale factors (target volume), Direct and Cartesian configurations, configurations
separated by blank lines instead of ``Direct configuration=`` (VASP 4 style),
compressed files and a truncated last configuration from a running/killed job.
"""
from __future__ import annotations

import os

import numpy as np

from ..data import Cell, DataCollection
from ._textparse import parse_rows
from .base import FrameReader, IncompleteFileError, file_size, floats, head_lines, open_binary, read_table, strip_compression


def is_xdatcar(path) -> bool:
    if "XDATCAR" in os.path.basename(strip_compression(path)).upper():
        return True
    head = head_lines(path, 8)
    return len(head) == 8 and b"configuration" in head[7].lower() and \
        head[7].strip().lower().startswith((b"direct", b"cartesian"))


def species_name(label: str) -> str:
    """'Fe_pv/2c5c46b5' -> 'Fe', 'Si_GW' -> 'Si', 'H.75' -> 'H'."""
    base = label.split("/")[0].split("_")[0]
    letters = "".join(c for c in base if c.isalpha())
    return letters[:1].upper() + letters[1:2].lower() if letters else label


def _xyz(line: bytes) -> list:
    """Three coordinates, also when VASP runs the columns together (``-0.63265286-0.11227753``)."""
    xyz = line.split()[:3]
    return xyz if len(xyz) == 3 else floats(line)[:3]


def _has_xyz(line: bytes) -> bool:
    return len(_xyz(line)) == 3


class XdatcarReader(FrameReader):
    def __init__(self, path):
        self.path = str(path)
        self._size = file_size(self.path)
        self._frames, truncated = self._indexed_scan()  # (header offset, configuration-line offset)
        if not self._frames:
            if truncated:
                raise IncompleteFileError(f"{path}: no complete configuration yet (VASP still running "
                                          f"or stopped before the first MD step was written)")
            raise ValueError(f"{path}: no configurations found")
        if truncated:
            self._set_incomplete(f"{len(self._frames)} configuration(s) read, the partial last one skipped")
        self._header_cache: dict[int, tuple] = {}

    def _indexed_scan(self) -> tuple[list[tuple[int, int]], bool]:
        """The whole file's :meth:`_scan`, or its result kept on disk from an earlier open of the
        unchanged file (:mod:`ewald.io.index_cache`)."""
        from . import index_cache

        kept = index_cache.lookup(self.path, "xdatcar")
        if kept is not None:
            return [tuple(f) for f in kept["frames"].tolist()], False
        grown = index_cache.lookup_prefix(self.path, "xdatcar")
        frames = [tuple(f) for f in grown["frames"].tolist()] if grown is not None else []
        if frames:   # VASP appended configurations since: scan from the old last one on
            self._header_cache = {}
            header, cfg = frames[-1]
            more, truncated = self._scan(cfg, header, sum(self._read_header(header)[3]))
            frames = frames[:-1] + more
        else:
            frames, truncated = self._scan(0, 0, None)
        if frames and not truncated:
            index_cache.store(self.path, "xdatcar", frames=np.asarray(frames).reshape(-1, 2))
        return frames, truncated

    def _scan(self, start, header, natoms) -> tuple[list[tuple[int, int]], bool]:
        """Frames from byte ``start`` on (``header``/``natoms``: the header in force there),
        and whether the scan stopped at an incomplete configuration or header."""
        frames = []
        with open_binary(self.path) as fh:
            if start:
                fh.seek(start)
            while True:
                offset = fh.tell()
                line = fh.readline()
                if not line:
                    break
                if not line.strip():
                    if natoms is not None and self._blank_configuration(fh):
                        # VASP 4 style (pymatgen's XDATCAR_4): a blank line, not "Direct
                        # configuration=", before each configuration
                        if not all(_has_xyz(fh.readline()) for _ in range(natoms)):
                            return frames, True
                        frames.append((header, offset))
                    continue
                if line.strip().lower().startswith((b"direct", b"cartesian")):
                    if natoms is None:
                        raise ValueError(f"{self.path}: configuration before header")
                    complete = all(_has_xyz(fh.readline()) for _ in range(natoms))
                    if not complete:
                        return frames, True
                    frames.append((header, offset))
                else:  # a (possibly repeated, variable-cell) 7-line header starts here
                    header = offset
                    for _ in range(6):
                        last = fh.readline()
                    if not last.endswith(b"\n"):  # VASP is still writing it
                        return frames, True
                    try:
                        natoms = sum(int(c) for c in last.split())
                    except ValueError:
                        raise ValueError(f"{self.path}: cannot read atom counts from header line "
                                         f"{last.decode(errors='replace').strip()!r}") from None
        return frames, False

    @staticmethod
    def _blank_configuration(fh) -> bool:
        """After a blank line: whether a configuration's atom lines follow (a header or the
        end of the file do not). ``fh`` is left where it was."""
        here = fh.tell()
        line = fh.readline()
        fh.seek(here)
        return _has_xyz(line) and not line.strip().lower().startswith((b"direct", b"cartesian"))

    def refresh(self) -> int | None:
        """Index configurations VASP appended since the last look; the old last one is
        scanned again (from its own line on) and counts as changed, since its last line
        may have been half written when it was read."""
        size = file_size(self.path)
        if size is None or size == self._size:
            return None
        if size < self._size:  # rewritten (a new run): index from scratch
            self._size = size
            frames, truncated = self._scan(0, 0, None)
            if not frames:
                return None
            self._frames, self._header_cache = frames, {}
            self._set_incomplete(f"{len(frames)} configuration(s) read, the partial last one skipped"
                                 if truncated else None, warn=False)
            return 0
        self._size = size
        header, cfg = self._frames[-1]
        natoms = sum(self._read_header(header)[3])
        frames, truncated = self._scan(cfg, header, natoms)
        first = len(self._frames) - 1  # its last line may have been half written
        if frames:
            self._frames = self._frames[:-1] + frames
        self._set_incomplete(f"{len(self._frames)} configuration(s) read, the partial last one skipped"
                             if truncated else None, warn=False)
        return first

    def _read_header(self, offset):
        if offset in self._header_cache:
            return self._header_cache[offset]
        with open_binary(self.path) as fh:
            fh.seek(offset)
            lines = [fh.readline().decode() for _ in range(7)]
        scale = float(lines[1].split()[0])
        lattice = np.array([l.split()[:3] for l in lines[2:5]], dtype=float)
        if scale < 0:  # negative scale = target volume
            scale = (-scale / abs(np.linalg.det(lattice))) ** (1 / 3)
        lattice *= scale
        species = [species_name(s) for s in lines[5].split()]
        counts = [int(c) for c in lines[6].split()]
        if len(species) != len(counts):
            raise ValueError(f"{self.path}: species line {lines[5].strip()!r} does not match counts "
                             f"{lines[6].strip()!r} (VASP 4 XDATCAR without species is not supported)")
        self._header_cache[offset] = result = (lattice, scale, species, counts)
        return result

    def __len__(self):
        return len(self._frames)

    def read(self, index: int) -> DataCollection:
        header, cfg = self._frames[index]
        lattice, scale, species, counts = self._read_header(header)
        n = sum(counts)
        with open_binary(self.path) as fh:
            fh.seek(cfg)
            kind = fh.readline().strip().lower()
            coords = read_table(fh, n, 3)   # one read and the compiled parser: 4-7x the line loop
            if coords is None:
                coords = np.array([_xyz(fh.readline()) for _ in range(n)], dtype=float)
        coords = coords.reshape(n, 3)
        cell = Cell(lattice, np.zeros(3), np.ones(3, bool))
        pos = coords * scale if kind.startswith(b"cartesian") else cell.to_cartesian(coords)   # VASP 4: blank, Direct
        types = np.repeat(species, counts)
        data = DataCollection(pos, types, cell)
        data.particles["Particle Identifier"] = np.arange(1, n + 1)
        try:
            data.attributes["Timestep"] = int(kind.split(b"=")[-1])
        except ValueError:
            data.attributes["Timestep"] = index
        return data

    #: bytes of the file read at once by :meth:`read_positions`
    BLOCK_BYTES = 32 << 20

    def read_positions(self, indices, check=None) -> dict | None:
        """:meth:`FrameReader.read_positions`: the configurations are read in pieces of about
        :attr:`BLOCK_BYTES` and every atom line of a piece goes to the compiled parser in one
        call, instead of one :meth:`read` per frame. None for a file whose atom counts change or
        whose lines the parser cannot take (columns run together); :meth:`read` handles those."""
        indices = np.asarray(indices, dtype=np.int64)
        if len(indices) == 0 or np.any(np.diff(indices) <= 0):
            return None
        headers = {self._frames[i][0] for i in indices.tolist()}
        info = {h: self._read_header(h) for h in headers}
        if len({sum(v[3]) for v in info.values()}) != 1:
            return None
        n = sum(next(iter(info.values()))[3])
        offsets = np.array([self._frames[i][1] for i in indices.tolist()], dtype=np.int64)
        ends = np.array([self._frames[i + 1][1] if i + 1 < len(self._frames) else -1
                         for i in indices.tolist()], dtype=np.int64)
        pos, cells, steps = [], [], []
        with open_binary(self.path) as fh:
            k = 0
            while k < len(indices):
                if check is not None:
                    check()
                stop = k + 1   # frames k..stop-1 in this piece: at most BLOCK_BYTES of file
                while stop < len(indices) and ends[stop] >= 0 and ends[stop] - offsets[k] <= self.BLOCK_BYTES:
                    stop += 1
                piece = self._piece(fh, indices[k:stop], offsets[k:stop], ends[stop - 1], n, info)
                if piece is None:
                    return None
                pos.append(piece[0])
                cells.append(piece[1])
                steps.append(piece[2])
                k = stop
        return {"Position": np.concatenate(pos), "cells": np.concatenate(cells),
                "Timestep": np.concatenate(steps)}

    def _piece(self, fh, indices, offsets, end, n, info):
        start = int(offsets[0])
        fh.seek(start)
        block = fh.read(int(end) - start) if end >= 0 else fh.read()
        buf = np.frombuffer(block, dtype=np.uint8)
        newlines = np.flatnonzero(buf == 10)
        line_s = np.concatenate(([0], newlines + 1))
        line_e = np.concatenate((newlines, [len(buf)]))
        first = np.searchsorted(line_s, offsets - start)   # the "Direct configuration=" lines
        if np.any(first >= len(line_s)) or np.any(line_s[first] != offsets - start):
            return None
        rows = (first[:, None] + 1 + np.arange(n)).ravel()
        if len(rows) and rows.max() >= len(line_s):
            return None
        try:
            coords = parse_rows(buf, line_s[rows], line_e[rows], 3, range(3)).reshape(len(indices), n, 3)
        except ValueError:
            return None
        cells = np.empty((len(indices), 3, 3))
        steps = np.empty(len(indices), dtype=np.int64)
        direct = np.empty(len(indices), dtype=bool)
        for j, (i, line) in enumerate(zip(indices.tolist(), first.tolist())):
            kind = block[line_s[line]:line_e[line]].strip().lower()
            lattice, scale, _, _ = info[self._frames[i][0]]
            cells[j] = lattice
            direct[j] = not kind.startswith(b"cartesian")   # "Direct configuration=", or blank (VASP 4)
            if not direct[j]:
                coords[j] *= scale
            try:
                steps[j] = int(kind.split(b"=")[-1])
            except ValueError:
                steps[j] = i
        if direct.all() and len(info) == 1:
            coords = coords @ cells[0]
        else:
            coords[direct] = np.einsum("tni,tij->tnj", coords[direct], cells[direct])
        return coords, cells, steps
