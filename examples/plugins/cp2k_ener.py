"""Example table reader plugin: CP2K's MD energy file (``PROJECT-1.ener``).

Copy this file into ewald's plugin folder (``ewald plugins`` prints where it is). Then
``load_table("run/PROJECT-1.ener")`` reads it as a table, ``show(t, y="Temp")`` plots the
temperature against time and ``check_run(t)`` says from when the run is equilibrated;
``load("PROJECT-1.ener")`` names ``load_table`` instead of failing with no hint.

A table reader is a function of the path that returns ``{column: values}``; ``patterns``
(globs, case ignored) or ``sniff(path)`` say which files it reads.
"""
import numpy as np

from ewald.plugin_api import table_reader


@table_reader("cp2k-ener", patterns=("*.ener",))
def read_cp2k_ener(path):
    """CP2K MD energies (.ener): step, time, kinetic and potential energy, temperature, conserved quantity."""
    data = np.loadtxt(path, comments="#", ndmin=2, encoding="utf-8")
    if data.shape[1] < 6:
        raise ValueError(f"{path}: a CP2K .ener file has 6 columns, this one has {data.shape[1]}")
    hartree = 27.211386245988        # eV
    return {"Time": data[:, 1] / 1000.0,                # fs -> ps
            "Step": data[:, 0].astype(int),
            "Temp": data[:, 3],
            "KinEng": data[:, 2] * hartree,
            "PotEng": data[:, 4] * hartree,
            "TotEng": data[:, 5] * hartree}
