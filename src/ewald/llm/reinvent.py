"""Hints for cells that rewrite what ewald has: when the AI writes a cell (``insert_cell``,
``edit_cell``), :func:`hints` looks for the hand-written code the 2026-12 transcripts were full of
(a minimum-image fold, a neighbor search, a loop that collects one attribute per frame, a peak
read off g(r), a matplotlib figure, ...) and names the helper, step output or function that does
it. The hints ride on the tool result, at the moment the model would not think of searching;
each kind is sent once per conversation (``Toolset.hints_given``), and none changes the cell:
the model decides whether it fits.

The checks read the cell's syntax tree where the pattern is a shape of code (loops, calls) and
its text where it is a spelling. A cell that does not parse gets no hints."""
from __future__ import annotations

import ast
import re

#: Longest list of hints one tool result carries.
MAX_HINTS = 3


def _calls(tree) -> set[str]:
    """The dotted names called anywhere in ``tree`` ("np.round", "cKDTree", "plt.plot")."""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            try:
                out.add(ast.unparse(node.func))
            except Exception:   # pragma: no cover - unparse of odd nodes
                pass
    return out


def _last(name: str) -> str:
    return name.rpartition(".")[2]


def _minimum_image(tree, text, calls) -> bool:
    """A fold to the nearest periodic image: ``d -= L * np.round(d / L)`` or its fractional form,
    i.e. a ``round``/``rint`` whose result is subtracted or multiplied into a vector."""
    if not {_last(c) for c in calls} & {"round", "rint"}:
        return False
    for node in ast.walk(tree):
        target = None
        if isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Sub):
            target = node.value
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
            target = node.right
        if target is not None and any(isinstance(sub, ast.Call) and _last(ast.unparse(sub.func)) in ("round", "rint")
                                      and not (len(sub.args) > 1 or sub.keywords)      # round(x, 3) formats a number
                                      for sub in ast.walk(target)):
            return True
    return False


def _own_neighbors(tree, text, calls) -> bool:
    return bool({_last(c) for c in calls} & {"cKDTree", "KDTree", "cdist", "pdist", "neighbor_list", "NeighborList",
                                             "query_ball_point", "query_pairs"})


def _frame_loop(tree, text, calls) -> bool:
    """A loop or comprehension over frames whose body reads ``.attributes[...]`` (one global per
    frame) and little else: what the TimeSeries step tabulates."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.While)):
            parts, source = node.body, getattr(node, "iter", None)
        elif isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            parts, source = [node.elt], node.generators[0].iter
        else:
            continue
        over = ast.unparse(source) if source is not None else ""
        body = [sub for part in parts for sub in ast.walk(part)]
        if not (re.search(r"\bframes\b|num_frames|\bpipe\b", over)
                or any(isinstance(sub, ast.Attribute) and sub.attr == "compute" for sub in body)):
            continue
        if any(isinstance(sub, ast.Attribute) and sub.attr == "attributes" for sub in body) and \
                not any(isinstance(sub, ast.Attribute) and sub.attr in ("positions", "particles", "tables", "bonds")
                        for sub in body):
            return True
    return False


_PEAK = {"argmax", "argmin", "find_peaks", "argrelextrema", "nanargmax", "nanargmin"}


def _rdf_peak(tree, text, calls) -> bool:
    return bool({_last(c) for c in calls} & (_PEAK | {"trapz", "trapezoid", "simpson"})) and \
        bool(re.search(r"g\(r\)|coordination-rdf|\brdf\(", text))


def _angle_stats(tree, text, calls) -> bool:
    return bool(re.search(r"bond-angle-distr|bond_angles\(", text)) and \
        bool(re.search(r"\.sum\(\)\s*/|average\(|\.mean\(|\.std\(|sqrt\(", text))


def _own_plot(tree, text, calls) -> bool:
    return any(c.startswith(("plt.", "matplotlib.")) or _last(c) in ("subplots", "savefig") for c in calls)


def _run_loop(tree, text, calls) -> bool:
    """Files found by pattern and loaded one by one in a loop: what load_runs does."""
    if not ({_last(c) for c in calls} & {"glob", "listdir", "iterdir", "scandir"}):
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.ListComp, ast.DictComp)):
            if any(isinstance(sub, ast.Call) and ast.unparse(sub.func) in ("load", "import_file", "ewald.load")
                   for sub in ast.walk(node)):
                return True
    return False


def _type_count(tree, text, calls) -> bool:
    return bool(re.search(r"unique\([^)]*(types|Particle Type)[^)]*return_counts|Counter\([^)]*(types|Particle Type)",
                          text))


def _density(tree, text, calls) -> bool:
    return bool(re.search(r"1\.6605\d*|6\.022\d*e\+?23", text)) and "volume" in text


def _probing(tree, text, calls) -> bool:
    return sum(1 for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
               and node.func.id in ("hasattr", "dir")) >= 2


#: ``(kind, check(tree, text, calls), hint)`` in the order they are reported.
CHECKS = [
    ("minimum-image", _minimum_image,
     "this cell folds vectors to the nearest periodic image by hand: data.cell.minimum_image(vectors) does it "
     "(any cell shape, only the periodic directions), data.distances(i, j) gives minimum-image distances, and "
     "data.neighbors(cutoff, of=..., to=...) the pairs within a cutoff"),
    ("neighbors", _own_neighbors,
     "this cell runs its own neighbor search: i, j, delta, dist = data.neighbors(cutoff, of='P', to='S') lists "
     "the pairs under the periodic boundaries (of/to: type names, a mask or indices), with the cell list the "
     "steps use"),
    ("frame-loop", _frame_loop,
     "this cell loops over frames to collect an attribute: pipe.add(TimeSeries(operate_on=('Name', ...))) "
     "writes the table 'time-series' (Frame, Timestep and one column per attribute, e.g. "
     "'PolyhedralTemplateMatching.counts.FCC' or 'Temp') in one pass, and show(pipe, table='time-series') plots it"),
    ("rdf-peak", _rdf_peak,
     "this cell reads the first peak or shell off g(r) by hand: CoordinationAnalysis (and rdf(...).attributes) "
     "writes CoordinationAnalysis.first_peak, .first_peak_height, .first_minimum and .first_shell (per pair "
     "with partial=True), and TimeAveraging of the table writes the same for the averaged g(r)"),
    ("angle-stats", _angle_stats,
     "this cell computes bond angle statistics from the histogram: BondAngleDistribution writes the attributes "
     "BondAngleDistribution.mean and .std (and .count) from the angles themselves"),
    ("own-plot", _own_plot,
     "this cell draws with matplotlib: show(pipe, table=...) and show({'x': ..., 'y': ...}) draw live, linked "
     "plots in the GUI; keep matplotlib for a figure they cannot draw"),
    ("run-loop", _run_loop,
     "this cell loads files one by one in a loop: runs = load_runs('folder/*pattern*') opens them as one "
     "series (labels from the names, runs.table(...), mean and error bars per group)"),
    ("type-count", _type_count,
     "data.type_counts is the number of particles per type ({'Li': 24, ...})"),
    ("density", _density,
     "data.density is the mass density in g/cm^3 (None when a type is no element), data.count / "
     "data.cell.volume the number density"),
    ("probing", _probing,
     "print(data.summary()) lists every property, attribute and table of a frame with shapes and ranges; "
     "search_api returns a step's outputs"),
]


def found(source: str) -> list[tuple[str, str]]:
    """``[(kind, hint)]`` for the patterns ``source`` (one cell's code) shows, in :data:`CHECKS` order."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):   # magics, an unfinished cell: nothing to say
        return []
    calls = _calls(tree)
    return [(kind, hint) for kind, check, hint in CHECKS if check(tree, source, calls)]


def hints(source: str, given: set | None = None) -> list[str]:
    """The hints for one cell, at most :data:`MAX_HINTS`, leaving out the kinds in ``given`` (which
    takes the ones returned, so each kind is said once per conversation)."""
    out = []
    for kind, hint in found(source):
        if given is not None and kind in given:
            continue
        out.append(hint)
        if given is not None:
            given.add(kind)
        if len(out) == MAX_HINTS:
            break
    return out


__all__ = ["CHECKS", "MAX_HINTS", "found", "hints"]
