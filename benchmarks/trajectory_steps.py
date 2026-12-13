"""All-frames analysis timings on generated trajectories: which steps take seconds, which a minute.

    python benchmarks/trajectory_steps.py                   # every step on both trajectories
    python benchmarks/trajectory_steps.py RDF MSD           # only steps whose name contains a word
    python benchmarks/trajectory_steps.py --keep DIR        # keep (and reuse) the generated files

Two trajectories are written once: a LAMMPS dump of 4000 atoms x 1000 frames (a classical MD
run) and an XDATCAR of 200 atoms x 20000 frames (an ab initio MD run: a small cell, many steps).
Each step, or short pipeline, is computed once on a fresh pipeline with the shared result store
off, so the time is the first run's, numba compile and cache loading included.
"""
from __future__ import annotations

import argparse
import os
import tempfile
import time

import numpy as np

os.environ.setdefault("EWALD_SHARED_RESULTS", "0")

import ewald  # noqa: E402
from ewald import modifiers as M  # noqa: E402

DENSITY = 0.08   # atoms per cubic Angstrom


def write_dump(path, n, frames, rng):
    box = (n / DENSITY) ** (1 / 3)
    pos = rng.random((n, 3)) * box
    types = rng.integers(1, 3, n)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for k in range(frames):
            pos = pos + 0.05 * rng.standard_normal((n, 3))
            fh.write(f"ITEM: TIMESTEP\n{k * 10}\nITEM: NUMBER OF ATOMS\n{n}\nITEM: BOX BOUNDS pp pp pp\n"
                     f"0 {box}\n0 {box}\n0 {box}\nITEM: ATOMS id type x y z\n")
            np.savetxt(fh, np.column_stack([np.arange(1, n + 1), types, pos % box]), fmt="%d %d %.5f %.5f %.5f")


def write_xdatcar(path, n, frames, rng):
    box = (n / DENSITY) ** (1 / 3)
    pos = rng.random((n, 3))
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"generated\n1.0\n{box} 0 0\n0 {box} 0\n0 0 {box}\nLi S\n{n // 2} {n - n // 2}\n")
        for k in range(frames):
            pos = (pos + 0.003 * rng.standard_normal((n, 3))) % 1
            fh.write(f"Direct configuration= {k + 1}\n")
            np.savetxt(fh, pos, fmt="%.8f")


STEPS = {
    "MSD": lambda: [M.MeanSquaredDisplacement()],
    "RDF averaged (CoordinationAnalysis + TimeAveraging)":
        lambda: [M.CoordinationAnalysis(6.0), M.TimeAveraging("table:coordination-rdf")],
    "partial RDF averaged":
        lambda: [M.CoordinationAnalysis(6.0, partial=True), M.TimeAveraging("table:coordination-rdf")],
    "bond angles averaged (CreateBonds + BondAngleDistribution + TimeAveraging)":
        lambda: [M.CreateBonds(3.0), M.BondAngleDistribution(), M.TimeAveraging("table:bond-angle-distr")],
    "LindemannIndex": lambda: [M.LindemannIndex()],
    "VanHoveCorrelation": lambda: [M.VanHoveCorrelation()],
    "SelfIntermediateScattering": lambda: [M.SelfIntermediateScattering()],
    "NonGaussianParameter": lambda: [M.NonGaussianParameter()],
    "GenerateTrajectoryLines (all atoms)": lambda: [M.GenerateTrajectoryLines(only_selected=False)],
    "UnwrapTrajectories + MSD": lambda: [M.UnwrapTrajectories(), M.MeanSquaredDisplacement(unwrapped=True)],
    "SelectType + MSD of the selection": lambda: [M.SelectType([1]), M.MeanSquaredDisplacement(only_selected=True)],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("only", nargs="*", help="run the steps whose name contains one of these words")
    ap.add_argument("--keep", help="folder for the generated trajectories (reused when they are there)")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        folder = args.keep or tmp
        os.makedirs(folder, exist_ok=True)
        cases = [("LAMMPS dump, 4000 atoms x 1000 frames", os.path.join(folder, "bench_4000x1000.lammpstrj"),
                  lambda p: write_dump(p, 4000, 1000, rng)),
                 ("XDATCAR, 200 atoms x 20000 frames", os.path.join(folder, "XDATCAR_200x20000"),
                  lambda p: write_xdatcar(p, 200, 20000, rng))]
        for title, path, write in cases:
            if not os.path.exists(path):
                write(path)
            print(f"{title} ({os.path.getsize(path) / 1e6:.0f} MB)", flush=True)
            for name, make in STEPS.items():
                if args.only and not any(word.lower() in name.lower() for word in args.only):
                    continue
                pipe = ewald.import_file(path)
                for step in make():
                    pipe.add(step)
                start, cpu = time.perf_counter(), time.process_time()
                pipe.compute(0)
                print(f"  {name:76s}{time.perf_counter() - start:7.2f} s   (CPU {time.process_time() - cpu:.1f} s)",
                      flush=True)


if __name__ == "__main__":
    main()
