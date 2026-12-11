"""Example table reader plugin: i-PI's properties output (``simulation.out``).

Copy this file into ewald's plugin folder (``ewald plugins`` prints where it is). Then
``load_table("simulation.out")`` reads it with the column names i-PI writes in its header,
``show(t, y="temperature")`` plots against time and ``check_run(t)`` says from when the run is
equilibrated (the table has ``Step``); ``load("simulation.out")`` names ``load_table`` instead
of failing with no hint. As a plain text table the columns would be "column 1", "column 2", ...

A table reader is a function of the path that returns ``{column: values}``; ``patterns``
(globs, case ignored) or ``sniff(path)`` say which files it reads.
"""
import re

import numpy as np

from ewald.plugin_api import table_reader

#: "#  column   2     --> time{picosecond} : The elapsed simulation time."
_HEADER = re.compile(r"^#\s*(?:column|cols\.)\s+(\d+)(?:-(\d+))?\s*-->\s*([^\s:{]+)(?:\{([^}]*)\})?")


def _is_ipi(path) -> bool:
    with open(path, encoding="utf-8", errors="replace") as fh:
        return bool(_HEADER.match(fh.readline()))


@table_reader("ipi-properties", sniff=_is_ipi)
def read_ipi_properties(path):
    """i-PI properties output: one column per property, named by the '# column N --> name' header."""
    names = {}
    with open(path, encoding="utf-8", errors="replace") as fh:   # CRLF reads like LF in text mode
        for line in fh:
            m = _HEADER.match(line)
            if not m:
                break
            first, last, name = int(m.group(1)), int(m.group(2) or m.group(1)), m.group(3)
            for k in range(first, last + 1):
                names[k] = name if first == last else f"{name} {k - first + 1}"
    data = np.loadtxt(path, comments="#", ndmin=2, encoding="utf-8")
    out = {names.get(k + 1, f"column {k + 1}"): data[:, k] for k in range(data.shape[1])}
    if "step" in out:          # check_run reads a Step column, as in LAMMPS logs
        out["Step"] = out.pop("step").astype(int)
    if "time" in out:          # put time first, so plots run against it
        out = {"Time": out.pop("time"), **out}
    return out
