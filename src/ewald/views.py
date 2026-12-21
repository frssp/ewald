"""Views: ``show(...)`` puts a plot of a pipeline's data under a notebook cell.

One function for every kind of data view, so a notebook needs no fixed panels::

    show(pipe, table="coordination-rdf")          # any data table: g(r), XRD, DOS, Bands, Steps, NEB
    show(pipe, table="DOS", y="Ga d")             # one column of it
    show(pipe, histogram="Coordination")          # histogram of a particle property
    snapshot(pipe, frame=3, camera={...})         # a picture of the 3D view (Insert › 3D snapshot)

A cell that is a single ``show(...)`` call with literal arguments is a *view cell*. In the GUI
it becomes a live, linked plot (drag a range to select atoms or frames; the DOS and band
structure follow the atoms picked in the viewport; a phonon band click plays the mode). Run as
a script, it draws the same data with matplotlib, so the ``.py`` file stays reproducible.

Where the GUI shows such a plot (:func:`in_panel`): under its cell, like Jupyter, unless it
changes with the frame or is linked to the 3D view (g(r), histograms, time series, the NEB
profile, DOS and bands, phonon bands). Those open in the Plots panel and leave a thumbnail
under the cell. ``show(..., panel=True)`` or ``panel=False`` overrides the rule.
"""
from __future__ import annotations

import numpy as np

from .data import _close, _no_column, _no_such
from .view3d import view  # noqa: F401 - notebooks import show and view from here

KINDS = ("table", "histogram")


def view_data(source, table: str | None = None, y: str | None = None, histogram: str | None = None,
              frame: int = 0, bins: int = 50, x: str | None = None) -> tuple[str, dict]:
    """What a view plots, as ``(title, {column: values})``: the first column is x (the table's
    first column, or the column ``x`` names). For a
    histogram the columns are the bin centers and the counts. ``source`` is a Pipeline, a
    DataCollection or a :class:`~ewald.verbs.Table` (an analysis result); a table comes back as a
    ``Table`` with its ``labels`` and ``attributes`` (the levels and regions drawn over it)."""
    from .verbs import Table

    if isinstance(table, Table):    # show(pipe, table=rdf) with the Table a verb returned: plot that result
        source, table = table, None
    source = as_table(source)
    if isinstance(source, Table):   # a result of its own (an analysis, a cell's numbers): the table is the data
        if table not in (None, source.name):
            raise KeyError(f"no table {table!r}; this result is {source.name!r}")
        names = list(source)
        if histogram is not None:   # the values of one column
            column = _known_column(names, histogram, source.name or "data")
            values = np.asarray(source[column], float).ravel()
            counts, edges = np.histogram(values[np.isfinite(values)], bins=_bins(values, bins))
            return column, {column: 0.5 * (edges[1:] + edges[:-1]), "count": counts}
        keep = _keep(names, x, y, source.name)
        return source.name, Table(source.name, {n: source[n] for n in keep}, labels=source.labels,
                                  attributes=source.attributes, units=source.units)
    data = source.compute(frame) if hasattr(source, "compute") else source
    if histogram is not None:
        if histogram not in data.particles:
            raise _no_property(data, histogram)
        values = np.asarray(data.particles[histogram], float)
        counts, edges = np.histogram(values[np.isfinite(values)], bins=bins)
        return histogram, {histogram: 0.5 * (edges[1:] + edges[:-1]), "count": counts}
    if table is None:
        if not data.tables:
            raise ValueError("no tables in this data: add an analysis step first, or pass histogram=")
        table = next(iter(data.tables))
    if table not in data.tables:
        bands = _no_bands_hint(data, table)
        if bands:
            raise KeyError(f"no table {table!r}; this frame has: {', '.join(data.tables) or 'none'}{bands}")
    columns = data.tables[table]   # a missing one: the same KeyError as data.tables[...] anywhere
    names = list(columns)
    keep = _keep(names, x, y, table)
    from .units import attribute_units, table_units

    attributes = getattr(columns, "attributes", None)
    units = {**table_units(data, table, keep), **attribute_units(data, attributes or ())}
    return table, Table(table, {n: columns[n] for n in keep}, labels=getattr(columns, "labels", None),
                        attributes=attributes, units=units)


ERROR_SUFFIXES = (" err", " error", " std", " sem")   # a column "D err" is the error bar of column "D"


def as_table(source):
    """``source`` as a :class:`~ewald.verbs.Table` when it is data a cell computed: a dict of
    columns (``{"density": rho, "sp3": f3}``; the first column is x), a pandas DataFrame (a named or
    text index becomes the first column) or a Series. Text in the first column names the rows (one
    bar per run, per surface). Pipelines, DataCollections and Tables come back unchanged."""
    from .verbs import Table

    if isinstance(source, Table) or _is_structure(source) or source is None:
        return source
    name = ""
    if type(source).__module__.startswith("pandas"):
        if hasattr(source, "to_frame"):      # a Series
            name = str(getattr(source, "name", None) or "")
            source = source.to_frame(name or "value")
        index = source.index
        if index.name is not None or not np.issubdtype(np.asarray(index).dtype, np.number) or \
                not np.array_equal(np.asarray(index), np.arange(len(index))):
            source = source.reset_index()
        source = {str(k): np.asarray(v) for k, v in source.items()}
    if not isinstance(source, dict):
        raise TypeError(f"show() draws a Pipeline, a DataCollection, a Table, a dict of columns or a pandas "
                        f"DataFrame; got {type(source).__name__}")
    if not source:
        raise ValueError("no columns to draw: pass {x name: values, y name: values, ...}")
    columns = {str(k): np.asarray(v) for k, v in source.items()}
    names = list(columns)
    x = columns[names[0]]
    lengths = {len(v) for v in columns.values() if v.ndim == 1}
    if len(lengths) > 1 and not any(v.ndim == 2 for v in columns.values()):
        raise ValueError("the columns differ in length: " + ", ".join(f"{n} {len(v)}" for n, v in columns.items()))
    labels = None
    if x.ndim == 1 and not np.issubdtype(x.dtype, np.number) and not np.issubdtype(x.dtype, np.bool_):
        labels = [str(v) for v in x]        # run names, surfaces: one row each
        columns[names[0]] = np.arange(len(x))
    return Table(name, columns, labels=labels)


def _bins(values, bins):
    """Integer data that spans fewer values than ``bins``: one bin per value; else ``bins``."""
    ok = values[np.isfinite(values)]
    if len(ok) and np.all(ok == np.round(ok)) and np.ptp(ok) <= bins:
        return np.arange(ok.min() - 0.5, ok.max() + 1.0)
    return bins


def error_columns(names) -> dict:
    """``{column: its error column}`` for the columns that have one (``"D"`` and ``"D err"``;
    also ``error``, ``std``, ``sem``)."""
    out = {}
    for n in names:
        for suffix in ERROR_SUFFIXES:
            if n.lower().endswith(suffix) and n[:-len(suffix)] in names:
                out[n[:-len(suffix)]] = n
    return out


def _keep(names: list, x, y, table: str) -> list:
    """The columns a plot of ``table`` draws, x first: ``x`` (default the first column), then
    ``y`` or every other column."""
    if isinstance(x, (list, tuple)):
        raise TypeError(f"x={x!r}: a plot has one x column")
    xcol = names[0] if x is None else _known_column(names, x, table, "x")
    rest = [_known_column(names, y, table)] if y is not None else [n for n in names if n != xcol]
    return [xcol] + [n for n in rest if n != xcol]


def _known_column(names: list, y, table: str, axis: str = "y") -> str:
    """``y`` when it is a column of ``table``; else the KeyError that names the table, its
    columns and the one probably meant (a bare ``KeyError: 'g'`` says none of that)."""
    if y in names:
        return y
    if isinstance(y, (list, tuple)):   # unhashable as a key; several columns are a comparison
        raise TypeError(f"{axis}={y!r}: view_data() draws one column; show(..., y=[...]) compares several")
    raise _no_column(table, y, names)


def _no_property(data, name) -> KeyError:
    """The KeyError of ``histogram=name`` for a property the frame does not have."""
    return _no_such("particle property", name, data.particles,
                    " A property that a step computes needs that step in the pipeline first: pipe.add(...).")


def _no_bands_hint(data, table) -> str:
    """Why a VASP run has no ``Bands`` table when its k-points are a uniform mesh ("" otherwise)."""
    es = data.attributes.get("Electronic Structure")
    if table != "Bands" or not getattr(es, "kmesh", False):
        return ""
    where = (data.attributes.get("sim-agent") or {}).get("step") or getattr(es, "source", "") or "this calculation"
    return (f". {where} ran on a uniform k-point mesh (a relaxation or SCF), not along a band path, so it has no "
            "band structure: open the band-structure calculation (the bands step of a workflow) and show that")


COUNT_TABLES = {"structures": "Count", "voronoi-coordination": "Count", "clusters": "Cluster Size"}


def _draw_counts(ax, x, columns, column, labels, color):
    """Bars of a counting table; with per-type columns ('Count Cu', ...) side by side."""
    from .plotstyle import axis_label

    ys = [column] + [n for n in columns if n.startswith(column + " ")]
    if len(ys) > 1:
        ys = ys[1:]
    width = 0.8 / len(ys)
    for k, name in enumerate(ys):
        off = (k - (len(ys) - 1) / 2) * width
        ax.bar(x + off, np.asarray(columns[name], float), width=width, lw=0,
               color=color if len(ys) == 1 else None, label=name[len(column):].strip() or None)
    names = list(columns)
    if labels is not None:
        ax.set_xticks(x, labels, rotation=45 if len(labels) > 5 else 0, ha="right" if len(labels) > 5 else "center")
    else:
        ax.set_xlabel(axis_label(names[0]))
    ax.set_ylabel(axis_label(column))
    ax.set_ylim(bottom=0)
    if len(ys) > 1:
        ax.legend(loc="best")


def _named_rows(x, labels) -> bool:
    """A table of one value per named row (per surface, per run): its x is only the row number."""
    return labels is not None and len(labels) == len(x) and np.array_equal(x, np.arange(len(x)))


def _draw_named_rows(ax, columns, labels, color, errors=None):
    """One bar per named row for the first value column, its value written on the bar (with its
    error bar when the table has an error column, :func:`error_columns`); the other columns stay
    in the table. The axis starts near the values when they are far from 0, so 4.6 and 4.9 eV do
    not look alike."""
    from .plotstyle import axis_label

    errors = errors or {}
    name = next(n for n in list(columns)[1:] if n not in errors.values())
    y = np.asarray(columns[name], float)
    x = np.arange(len(y))
    err = np.asarray(columns[errors[name]], float) if name in errors else None
    ax.bar(x, y, width=0.6, color=color, lw=0, yerr=err, capsize=3 if err is not None else 0,
           error_kw={"lw": 0.8})
    ok = y[np.isfinite(y)]
    if len(ok):
        lo, hi = ok.min(), ok.max()
        if err is not None and np.isfinite(err).any():
            lo, hi = min(lo, np.nanmin(y - err)), max(hi, np.nanmax(y + err))
        pad = max(0.1 * (hi - lo), 0.05 * max(abs(lo), abs(hi)), 1e-12)
        bottom = lo - 3 * pad if lo - 3 * pad > 0 else min(0.0, lo - pad)
        ax.set_ylim(bottom, max(0.0, hi) + pad)
        for xi, yi in zip(x, y):
            if np.isfinite(yi):
                top = yi + (err[xi] if err is not None and np.isfinite(err[xi]) and yi >= 0 else 0.0)
                ax.annotate(f"{yi:.3g}", (xi, top), xytext=(0, 2), textcoords="offset points",
                            ha="center", va="bottom", fontsize="small")
    ax.set_xticks(x, labels, rotation=45 if len(labels) > 5 else 0, ha="right" if len(labels) > 5 else "center")
    ax.set_xlim(-0.6, len(y) - 0.4)
    ax.set_ylabel(axis_label(name))


DECORATIONS = ("levels", "regions", "gaps", "energy_axis")   # what _draw_levels reads of a table's attributes


def decorations(table) -> dict:
    """The ``levels``/``regions``/``gaps``/``energy_axis`` a table's ``attributes`` put over its
    curves (empty for a plain table)."""
    attributes = getattr(table, "attributes", None) or {}
    return {k: attributes[k] for k in DECORATIONS if attributes.get(k)}


def _draw_levels(ax, attributes, x, colors, ink="0.15", muted="0.35"):
    """What a table's ``attributes`` put over its curves: ``regions`` (shaded x spans, named at the
    bottom), ``levels`` (horizontal lines over an x span or, as references like E_F, the whole
    width, named at their right end), ``gaps`` (arrows between two energies with their value) and
    ``energy_axis`` (the y label, in eV). ``ink`` draws the references and ``muted`` the region
    names (the Plots panel passes its theme's text colors)."""
    regions, levels, gaps = (attributes.get(k) or [] for k in ("regions", "levels", "gaps"))
    if attributes.get("energy_axis"):
        ax.set_ylabel(f"{attributes['energy_axis']} (eV)")
    if not (regions or levels or gaps):
        return
    x0, x1 = float(np.nanmin(x)), float(np.nanmax(x))
    for r in regions:
        ax.axvspan(*r["z"], color="0.5", alpha=0.12, lw=0, zorder=0)
        ax.text(sum(r["z"]) / 2, 0.02, r["name"], transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize="x-small", color=muted, zorder=4,
                bbox={"boxstyle": "round,pad=0.15", "fc": ax.get_facecolor(), "ec": "none", "alpha": 0.85})
    styles = {"solid": "-", "dashed": "--", "dotted": ":"}
    accent = colors[2 % len(colors)]
    for lv in levels:
        a, b = lv.get("z") or (x0, x1)
        color = ink if lv.get("z") is None else accent
        # a dense line, so the legend's "best" place keeps clear of it
        ax.plot(np.linspace(a, b, 64), np.full(64, float(lv["energy"])), color=color,
                ls=styles.get(lv.get("style"), "-"), lw=1.2, zorder=3)
        ax.annotate(lv["name"], (b, lv["energy"]), xytext=(3, 0), textcoords="offset points", va="center",
                    fontsize="x-small", color=color)
    ylo, yhi = ax.get_ylim()
    ylo, yhi = min([ylo] + [lv["energy"] for lv in levels]), max([yhi] + [lv["energy"] for lv in levels])
    top = 0.04
    for k, g in enumerate(gaps):
        gx = g.get("x")
        gx = x0 + (0.85 - 0.12 * k) * (x1 - x0) if gx is None else gx
        ax.annotate("", (gx, g["lower"]), (gx, g["upper"]),
                    arrowprops={"arrowstyle": "<->", "color": "C3", "lw": 1.0, "shrinkA": 0, "shrinkB": 0})
        small = g["upper"] - g["lower"] < 0.08 * (yhi - ylo)
        top = max(top, 0.12 if small else top)
        ax.annotate(g["name"], (gx, g["upper"] if small else 0.5 * (g["lower"] + g["upper"])),
                    xytext=(3, 6 if small else 0), textcoords="offset points", va="bottom" if small else "center",
                    fontsize="small", color="C3")
    # room on the right for the level names
    ax.set_xlim(x0, x1 + 0.2 * (x1 - x0))
    ax.set_ylim(ylo, yhi + top * (yhi - ylo))


def _draw_grid(ax, columns: dict, units: dict, cmap: str = "viridis", outline=None):
    """A 2D column over the two 1D ones (``{"phi": a, "psi": b, "F": F}``, ``F[i, j]`` at
    ``(a[i], b[j])``): filled contours with a color bar (free energy surfaces, grid slices).
    ``outline`` (``(n, 2)`` corners in x, y: a grid slice's section) clips the contours to it and
    is drawn, so an oblique cell's edge is straight, not the mesh's staircase."""
    from .colormaps import get_colormap
    from .plotstyle import axis_label

    names = list(columns)
    grids = [n for n in names if np.asarray(columns[n]).ndim == 2]
    axes_ = [n for n in names if np.asarray(columns[n]).ndim == 1]
    if len(grids) != 1 or len(axes_) != 2:
        raise ValueError("a 2D plot takes two 1D columns (x, y) and one 2D column z[i, j] at (x[i], y[j]); "
                         f"got {', '.join(f'{n} {np.shape(columns[n])}' for n in names)}")
    xn, yn, zn = axes_[0], axes_[1], grids[0]
    x, y, z = (np.asarray(columns[n], float) for n in (xn, yn, zn))
    if z.shape == (len(y), len(x)) and z.shape != (len(x), len(y)):
        z = z.T
    if z.shape != (len(x), len(y)):
        raise ValueError(f"{zn} has shape {z.shape}; it must be ({xn}, {yn}) = ({len(x)}, {len(y)})")
    z = np.ma.masked_invalid(z)   # NaN: outside the section (grid slices of oblique cells)
    filled = ax.contourf(x, y, z.T, levels=20, cmap=get_colormap(cmap))
    lines = ax.contour(x, y, z.T, levels=filled.levels[::4], colors="k", linewidths=0.3, alpha=0.5)
    ring = None if outline is None else np.asarray(outline, float)
    if ring is not None and ring.ndim == 2 and ring.shape[1] == 2 and len(ring) >= 3:
        from matplotlib.patches import Polygon

        edge = Polygon(ring, closed=True, fill=False, edgecolor="0.3", linewidth=0.6, zorder=3)
        ax.add_patch(edge)
        for contours in (filled, lines):
            contours.set_clip_path(edge)
        ax.set_xlim(ring[:, 0].min(), ring[:, 0].max())
        ax.set_ylim(ring[:, 1].min(), ring[:, 1].max())
    if units.get(xn) and units.get(xn) == units.get(yn) and units.get(xn) in ("Å", "nm", "bohr"):
        ax.set_aspect("equal")   # a map in space: one Angstrom is as long on both axes
    ax.figure.colorbar(filled, ax=ax, label=axis_label(zn, units.get(zn)))
    ax.set_xlabel(axis_label(xn, units.get(xn)))
    ax.set_ylabel(axis_label(yn, units.get(yn)))


def _draw(ax, title: str, columns: dict, histogram: str | None, show_title: bool = True, labels=None,
          attributes=None, units=None, own: bool = False):
    """Draw a view onto ``ax`` in the active :mod:`ewald.plotstyle` (labels with the ``units`` of
    the table's columns, :attr:`ewald.verbs.Table.units`); a table of named rows as bars, and the
    ``levels``/``regions``/``gaps`` of its ``attributes`` over it. A column ``"D err"`` (also
    ``error``, ``std``, ``sem``) is drawn as the error bars of ``"D"``; a 2D column over two 1D
    ones as filled contours. ``own``: data a cell computed, where a short series gets markers."""
    from .plotstyle import axis_label, legend_labels, start_at_zero

    import matplotlib as mpl

    colors = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
    first = colors[0]
    labels = getattr(columns, "labels", None) if labels is None else labels
    attributes = getattr(columns, "attributes", None) if attributes is None else attributes
    units = getattr(columns, "units", None) if units is None else units
    units = units or {}
    names = list(columns)
    if histogram is None and any(np.asarray(columns[n]).ndim == 2 for n in names):
        _draw_grid(ax, columns, units, outline=(attributes or {}).get("outline"))
        if show_title and title:
            ax.set_title(title)
        return
    x = np.asarray(columns[names[0]], float)
    if histogram is not None:
        width = x[1] - x[0] if len(x) > 1 else 1.0
        ax.bar(x, columns["count"], width=width, color=first, lw=0)
        ax.set_xlabel(axis_label(histogram))
        ax.set_ylabel("Count")
        ax.set_ylim(bottom=0)
        return
    ys = names[1:]
    if title in COUNT_TABLES:   # structure types, coordination numbers, cluster sizes: bars
        _draw_counts(ax, x, columns, COUNT_TABLES[title], labels, first)
        if show_title:
            ax.set_title(title)
        return
    errors = error_columns(names)
    ys = [n for n in ys if n not in errors.values()]
    if len(names) > 1 and _named_rows(x, labels):   # one value per surface, per run, ...: bars
        _draw_named_rows(ax, columns, labels, first, errors)
        if show_title and title:
            ax.set_title(title)
        return
    sticks = title.endswith("-peaks")
    if sticks and "Intensity" in columns:
        ys = ["Intensity"]
    # a cell's few numbers (per run, per temperature) get markers; out of order, markers only
    marker = "o" if own and len(x) <= 20 else None
    line = "none" if own and len(x) > 1 and not (np.all(np.diff(x) >= 0) or np.all(np.diff(x) <= 0)) else None
    if line and marker is None:
        marker = "o"
    for name, label in zip(ys, legend_labels(ys)):
        y = np.asarray(columns[name], float)
        ok = np.isfinite(y)
        if name in errors:
            err = np.asarray(columns[errors[name]], float)
            ax.errorbar(x[ok], y[ok], yerr=err[ok], label=label, zorder=2, capsize=2.5,
                        marker=marker or "o", ms=3.5, ls=line or "-")
        elif sticks:
            ax.vlines(x[ok], 0, y[ok], label=label, lw=1.0, color=first)
        elif name == "Experimental":   # measured pattern: points under the calculated curve
            ax.plot(x[ok], y[ok], ls="none", marker="o", ms=2.0, mew=0, color="0.45", label=label, zorder=1)
        elif name.endswith(" fit"):
            ax.plot(x[ok], y[ok], ls="--", lw=0.9, label=label, zorder=3)
        else:
            ax.plot(x[ok], y[ok], label=label, zorder=2, marker=marker, ms=3.5,
                    **({"ls": line} if line else {}))
    ax.set_xlabel(axis_label(names[0], units.get(names[0])))
    start_at_zero(ax, x)
    if sticks or title in ("diffraction", "structure-factor") or all(n.startswith("Count") for n in ys):
        ax.set_ylim(bottom=0)
    ylabels = {axis_label(n, units.get(n)) for n in ys}
    if len(ys) == 1 or len(ylabels) == 1:
        ax.set_ylabel(ylabels.pop() if ylabels else "")
    _draw_levels(ax, attributes or {}, x, colors)
    if len(ys) > 1 and (attributes or {}).get("levels"):   # over the level lines where it must
        ax.legend(loc="best", frameon=True, framealpha=0.85, edgecolor="none")
    elif len(ys) > 1:
        ax.legend(loc="best")
    if show_title and title:
        ax.set_title(title)


def figure(source, table: str | None = None, y: str | list | None = None, histogram: str | None = None,
           frame: int | list = 0, bins: int = 50, size: str | tuple | None = None, title: bool | str = False,
           xlim: tuple | None = None, ylim: tuple | None = None, layout: str | None = None,
           x: str | None = None):
    """The matplotlib Figure of a view (what :func:`show` draws), without pyplot, in the
    publication style of :mod:`ewald.plotstyle` (``size``: a column width name or inches;
    ``xlim``/``ylim``: the range shown, e.g. ``xlim=(-3, 3)`` for a DOS energy window).
    Save it with :func:`ewald.plotstyle.save` to keep the text editable in PDF/SVG. ``frame``
    or ``y`` as a list, or ``layout``, compares frames or columns as :func:`show` does."""
    from . import plotstyle

    fig = plotstyle.figure(size)
    text = title if isinstance(title, str) else None   # a title of its own; True: the table's name
    with plotstyle.context(*fig._ewald_style):
        if is_comparison({"frame": frame, "y": y, "layout": layout}):
            _compare_figure(fig, source, table, y, histogram, frame, bins, layout, xlim, ylim, bool(title) and not text, x)
            if text:
                fig.suptitle(text)
            return fig
        ax = fig.add_subplot()
        _draw(ax, *view_data(source, table, y, histogram, frame, bins, x), histogram,
              show_title=bool(title) and not text, own=source is not None and not _is_structure(source))
        _limit(ax, xlim, ylim)
        if text:
            ax.set_title(text)
    return fig


def _limit(ax, xlim, ylim):
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)


def show(source, table: str | None = None, y: str | list | None = None, histogram: str | None = None,
         frame: int | list = 0, bins: int = 50, xlim: tuple | None = None, ylim: tuple | None = None,
         layout: str | None = None, panel: bool | None = None, save=None, title: str | None = None,
         mark=None, x: str | None = None):
    """Show ``source`` (a Pipeline or a DataCollection) at ``frame``.

    ``show(pipe)`` alone (a Pipeline or DataCollection; a table still plots) is a picture of the structure, drawn with the pipeline's view settings (a
    :func:`snapshot`; under a notebook cell or in Jupyter it shows as an image, from a script it
    opens in a matplotlib window). With ``table`` (and ``y``) or ``histogram`` it plots a data table
    or a particle-property histogram with matplotlib (``plt.show()``) in the publication style;
    ``xlim``/``ylim`` set the range shown. ``save="rdf.pdf"`` also writes the figure (editable text
    in PDF/SVG, see :func:`ewald.plotstyle.save`). Returns the :class:`Snapshot` or a :class:`Plot`
    (``.figure`` is the matplotlib Figure).

    In the GUI, a plot of the notebook's pipeline is a live plot linked to the 3D view wherever it is
    called (the image stays for files and Jupyter); in a cell that is only this call, zooming writes
    the range back into the arguments. ``panel``: True opens the GUI's plot in the Plots panel (a
    thumbnail stays under the cell), False keeps it under the cell; None (default) decides by
    :func:`in_panel`.

    Comparisons: ``frame=[0, 5, -1]`` draws the table (one column: give ``y``) or histogram of
    each frame, ``y=["Cu-Cu", "Cu-Zr"]`` several columns of one frame (names or their legend
    labels). ``layout`` puts them on one axis (``"overlay"``, the default), shifted one above the
    other (``"offset"``, a waterfall) or in panels sharing x (``"stack"``). In the GUI a comparison
    is a live plot of the frames it names (zoom written back; a range on a linked table or
    histogram selects the 3D view's atoms); it does not follow the frame.

    Numbers a cell computed are drawn the same way, so they need no matplotlib code of their own:
    ``source`` may be a dict of columns (the first is x) or a pandas DataFrame (:func:`as_table`).
    ``show({"density": rho, "sp3": f3, "sp3 err": e3})`` draws lines with markers and error bars
    (a column ``"<name> err"``, also ``error``/``std``/``sem``); text in the first column
    (``{"run": ["Cl 0%", "Cl 50%"], "D": D}``) draws one bar per row; a 2D column over two 1D ones
    (``{"phi": phi, "psi": psi, "F (kJ/mol)": F}``, ``F[i, j]`` at ``(phi[i], psi[j])``) draws
    filled contours with a color bar; ``histogram="Cluster size"`` the histogram of a column;
    ``y=[...]`` and ``layout`` pick and arrange columns as for a table. ``title`` puts a title over
    the figure (the GUI's live plot of a pipeline table keeps its own). In the GUI these are live
    plots too (zoom written back), not linked to the 3D view.

    ``mark`` draws dashed vertical lines at x values a cell found: a number, a list, or
    ``{label: x}`` (``mark={"equilibrated": check.equilibrated_from_time}``); the GUI's live plot of
    a pipeline table has no marks, so such a plot stays a fixed figure there.

    ``x`` names the column on the x axis (default the table's first column), e.g.
    ``show(thermo, x="Time", y="Temp")``; with a pipeline table it also stays a fixed figure in
    the GUI."""
    from .verbs import Table

    if isinstance(table, Table):    # show(pipe, table=rdf) with the Table a verb returned: plot that result
        source, table = table, None
    own = source is not None and not _is_structure(source)
    source = as_table(source)
    comparison = is_comparison({"frame": frame, "y": y, "layout": layout})
    if table is None and y is None and x is None and histogram is None and not comparison and _is_structure(source):
        return _show_structure(source, frame, save)
    import matplotlib.pyplot as plt

    from . import plotstyle

    args = {"table": table, "y": list(y) if isinstance(y, (list, tuple)) else y, "histogram": histogram,
            "bins": bins, "frame": list(frame) if isinstance(frame, (list, tuple)) else None, "layout": layout,
            "xlim": None if xlim is None else [float(v) for v in xlim],
            "ylim": None if ylim is None else [float(v) for v in ylim],
            "panel": None if panel is None else bool(panel), "x": x}
    if comparison:
        name, xname, series = compare_data(source, table, y, histogram, frame, bins, x)
        drawing = Drawing("compare", name, (xname, series), layout=layout or "overlay",
                          frames=isinstance(frame, (list, tuple)) and len(frame) > 1, title=title, mark=mark)
        with plotstyle.context():
            w, h = plotstyle.figsize()
            n = len(series)
            fig = plt.figure(figsize=(w, h * max(1.0, 0.6 * n)) if layout == "stack" else (w, h),
                             layout="constrained")
            for ax in drawing.draw(fig):
                _limit(ax, xlim, ylim)
    else:
        name, columns = view_data(source, table, y, histogram, frame, bins, x)
        drawing = Drawing("plot", name, columns, histogram=histogram, title=title, mark=mark) if own else None
        with plotstyle.context():
            fig = plt.figure(figsize=plotstyle.figsize(), layout="constrained")
            ax, = drawing.draw(fig) if drawing else [fig.add_subplot()]
            if drawing is None:
                _draw(ax, name, columns, histogram, own=own)
                _draw_marks(ax, mark)
                if title:
                    ax.set_title(title)
            _limit(ax, xlim, ylim)
    # what was asked, for the GUI: a show() of the notebook's pipeline is a live plot there, and
    # so are a comparison and a cell's own numbers, drawn again from ``drawing`` (fixed numbers)
    if drawing is None and (_marks(mark) or x is not None):   # the live plot of a pipeline table has
        # neither marks nor another x column: keep the picture
        fig._ewald_view = (None, None)
    else:
        fig._ewald_view = (source, {k: v for k, v in args.items() if v is not None})
    fig._ewald_drawing = drawing
    if save is not None:
        plotstyle.save(fig, save)
    plt.show()
    return Plot(fig, title or name)


class Drawing:
    """What :func:`show` drew from numbers fixed when its cell ran, so the GUI can draw it again
    as a live plot (zoom, pan, ranges written back) without running anything: a comparison of
    frames or columns (``kind="compare"``, ``data`` = ``(x column, series)`` of
    :func:`compare_data`) or numbers a cell computed (``kind="plot"``, ``data`` = the columns of
    :func:`view_data`). Kept with the cell's output while the notebook is open, not in files."""

    def __init__(self, kind: str, name: str, data, layout: str = "overlay", frames: bool = False,
                 histogram: str | None = None, title: str | None = None, mark=None):
        self.kind, self.name, self.data = kind, name, data
        self.layout, self.frames, self.histogram, self.title = layout, frames, histogram, title
        self.mark = mark   # show(mark=...): dashed lines at x values

    def draw(self, fig) -> list:
        """Draw into ``fig`` (in the active plot style); returns its axes, the first one on top."""
        if self.kind == "compare":
            xname, series = self.data
            axes = _draw_compare(fig, xname, series, self.layout, self.frames)
            for ax in axes:
                _draw_marks(ax, self.mark)
            if self.title:
                fig.suptitle(self.title)
            return axes
        ax = fig.add_subplot()
        _draw(ax, self.name, self.data, self.histogram, own=True)
        _draw_marks(ax, self.mark)
        if self.title:
            ax.set_title(self.title)
        return [ax]

    def __repr__(self):
        return f"<Drawing {self.kind} {self.name!r}>"


def _marks(mark) -> list:
    """``[(label or None, x)]`` from ``show(mark=...)``: a number, a list of numbers or ``{label: x}``;
    None values (a check that found nothing) are left out."""
    if mark is None:
        return []
    if isinstance(mark, dict):
        items = list(mark.items())
    elif isinstance(mark, (list, tuple, np.ndarray)):
        items = [(None, v) for v in mark]
    else:
        items = [(None, mark)]
    out = []
    for label, x in items:
        if x is None:
            continue
        try:
            out.append((None if label is None else str(label), float(x)))
        except (TypeError, ValueError):
            raise TypeError(f"mark= takes numbers (x values) or {{label: x}}, not {x!r}") from None
    return out


def _draw_marks(ax, mark):
    items = _marks(mark)
    for label, x in items:
        ax.axvline(x, color="0.35", linestyle="--", linewidth=0.9, label=label, zorder=1)
    if any(label for label, _ in items):
        ax.legend()


# ------------------------------------------------------------------ comparison plots
LAYOUTS = ("overlay", "offset", "stack")


def is_comparison(args: dict) -> bool:
    """Whether ``show(**args)`` compares frames or columns (``frame`` or ``y`` a list, or a
    ``layout``): drawn from the numbers of its run (:class:`Drawing`), not a plot that follows the frame."""
    return (isinstance(args.get("frame"), (list, tuple)) or isinstance(args.get("y"), (list, tuple))
            or args.get("layout") is not None)


def _column(names: list, wanted, table: str) -> str:
    """The column of ``names`` that ``wanted`` names: its name, or its legend label ("Cu-Cu" for
    "g(r) Cu-Cu", "Total" for "g(r)")."""
    if wanted in names:
        return wanted
    from .plotstyle import legend_labels

    key = str(wanted).replace("\u2013", "-").strip().lower()
    for name, short in zip(names, legend_labels(names)):
        if short.replace("\u2013", "-").lower() == key:
            return name
    close = _close(wanted, names)
    raise KeyError(f"no column {wanted!r} in table {table!r}; this table has: {', '.join(names)}"
                   + (f". Did you mean {close!r}?" if close else ""))


def _frame(source, f) -> int:
    n = getattr(source, "num_frames", None)
    f = int(f)
    if n is not None:
        if f < 0:
            f += n
        if not 0 <= f < n:
            raise IndexError(f"frame {f} is out of range; this pipeline has {n} frames (0 to {n - 1})")
    return f


def compare_data(source, table: str | None = None, y=None, histogram: str | None = None, frame=0,
                 bins: int = 50, x: str | None = None) -> tuple[str, str, list]:
    """What a comparison plot draws: ``(title, x column, series)`` with one ``(label, x, values,
    column, units)`` (``units``: the table's, :attr:`ewald.verbs.Table.units`) per frame of ``frame`` (a list; negative counts from the end) or per column of ``y``
    (a list of column names or their legend labels, e.g. ``["Cu-Cu", "Cu-Zr"]``). Histograms of
    several frames share their bins."""
    from .verbs import Table

    source = as_table(source)
    frames = list(frame) if isinstance(frame, (list, tuple)) else [frame]
    columns = list(y) if isinstance(y, (list, tuple)) else None if y is None else [y]
    if not frames:
        raise ValueError("frame=[] names no frame")
    if len(frames) > 1 and columns is not None and len(columns) > 1:
        raise ValueError("compare several frames or several columns, not both: give one frame or one y")
    if len(frames) > 1 and (isinstance(source, Table) or not hasattr(source, "compute")):
        raise ValueError("comparing frames needs a Pipeline; this is the data of one frame")
    frames = [_frame(source, f) for f in frames] if hasattr(source, "compute") else frames
    several = len(frames) > 1
    if histogram is not None:
        if columns is not None:
            raise ValueError("y= is for tables; a histogram compares frames (frame=[...])")
        if isinstance(source, Table):
            raise ValueError("a histogram of a column is one plot: show(data, histogram=...) without layout")
        values = []
        for f in frames:
            data = source.compute(f) if hasattr(source, "compute") else source
            if histogram not in data.particles:
                raise _no_property(data, histogram)
            v = np.asarray(data.particles[histogram], float)
            values.append(v[np.isfinite(v)])
        every = np.concatenate(values)
        if len(every) and np.all(every == np.round(every)) and np.ptp(every) <= bins:   # counts: one bin each
            edges = np.arange(every.min() - 0.5, every.max() + 1.0)
        else:
            edges = np.histogram_bin_edges(every, bins=bins)
        x = 0.5 * (edges[1:] + edges[:-1])
        return histogram, histogram, [(f"frame {f}", x, np.histogram(v, edges)[0].astype(float), "Count", {})
                                      for f, v in zip(frames, values)]
    from .plotstyle import legend_labels

    series = []
    for f in frames:
        title, cols = view_data(source, table, None, None, f, bins, x)
        names = list(cols)
        ys = names[1:]
        pick = ys if columns is None else [_column(ys, c, title) for c in columns]
        if several and len(pick) > 1:
            raise ValueError(f"table {title!r} has several columns ({', '.join(ys)}); "
                             "give y= to pick the one to compare across frames")
        xs = np.asarray(cols[names[0]], float)
        labels = [f"frame {f}"] if several else legend_labels(pick)
        units = dict(getattr(cols, "units", None) or {})
        series += [(label, xs, np.asarray(cols[name], float), name, units) for label, name in zip(labels, pick)]
    return title, names[0], series


def _draw_compare(fig, xname: str, series: list, layout: str, frames: bool) -> list:
    """Draw comparison ``series`` (:func:`compare_data`) into ``fig``: on one axis (``overlay``),
    shifted up one above the other (``offset``) or in panels sharing x (``stack``). Frames take
    colors along viridis (early dark, late light), columns the plot style's color cycle.
    Returns the axes."""
    from .colormaps import get_colormap
    from .plotstyle import axis_label, start_at_zero

    import matplotlib as mpl

    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout {layout!r}; use one of {', '.join(LAYOUTS)}")
    n = len(series)
    if frames:
        cmap = get_colormap("viridis")
        colors = [cmap(0.9 * i / max(1, n - 1)) for i in range(n)]
    else:
        cycle = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
        colors = [cycle[i % len(cycle)] for i in range(n)]
    ylabels = {axis_label(s[3], s[4].get(s[3])) for s in series}
    ylabel = ylabels.pop() if len(ylabels) == 1 else ""
    counts = all(s[3] == "Count" or s[3].startswith("Count ") for s in series)
    if layout == "stack":
        axes = list(fig.subplots(n, 1, sharex=True, squeeze=False)[:, 0])
    else:
        axes = [fig.subplots()]
    peak = max((np.nanmax(np.abs(v)) for _, _, v, *_ in series if np.isfinite(v).any()), default=1.0)
    step = 0.7 * peak if layout == "offset" else 0.0
    for i, ((label, x, v, *_), color) in enumerate(zip(series, colors)):
        ax = axes[i] if layout == "stack" else axes[0]
        ok = np.isfinite(v)
        shift = i * step
        if counts:
            ax.plot(x[ok], v[ok] + shift, drawstyle="steps-mid", color=color, label=label)
        else:
            ax.plot(x[ok], v[ok] + shift, color=color, label=label)
        if layout == "stack":
            ax.text(0.98, 0.92, label, transform=ax.transAxes, ha="right", va="top")
        elif layout == "offset" and ok.any():   # over the curve's baseline, at its left end
            ax.annotate(label, (x[ok][0], shift), xytext=(2, 3), textcoords="offset points",
                        ha="left", va="bottom", color=color)
    for ax in axes:
        ax.set_ylabel(ylabel if layout != "offset" else (f"{ylabel} (offset)" if ylabel else "offset"))
        if counts and layout != "offset":
            ax.set_ylim(bottom=0)
    if layout == "offset":
        axes[0].set_yticks([])
        axes[0].set_ylim(top=(n - 1) * step + 1.08 * peak)
    elif layout == "overlay" and n > 1:
        axes[0].legend(loc="best")
    axes[-1].set_xlabel(axis_label(xname, series[0][4].get(xname) if series else None))
    start_at_zero(axes[-1], series[0][1])
    return axes


def _compare_figure(fig, source, table, y, histogram, frame, bins, layout, xlim, ylim, title=False, x=None):
    name, xname, series = compare_data(source, table, y, histogram, frame, bins, x)
    frames = isinstance(frame, (list, tuple)) and len(frame) > 1
    axes = _draw_compare(fig, xname, series, layout or "overlay", frames)
    for ax in axes:
        _limit(ax, xlim, ylim)
    if title:
        fig.suptitle(name)
    return name


class Plot:
    """What :func:`show` returns for a plot: ``.figure`` is the matplotlib Figure (``.savefig``,
    ``.axes`` and the other Figure attributes work on it directly). Its repr is one line, so a
    notebook cell ending in ``show(...)`` shows the plot once, not twice."""

    def __init__(self, figure, title: str = ""):
        self.figure, self.title = figure, title

    def save(self, target, **kwargs):
        """Write the figure with the plot style's settings (:func:`ewald.plotstyle.save`)."""
        from . import plotstyle

        plotstyle.save(self.figure, target, **kwargs)

    def __getattr__(self, name):
        if name == "figure":
            raise AttributeError(name)
        return getattr(self.figure, name)

    def _ipython_display_(self):
        pass   # plt.show() has drawn the figure already

    def __repr__(self):
        return f"<Plot {self.title!r}>" if self.title else "<Plot>"


def _is_structure(source) -> bool:
    from .data import DataCollection

    return isinstance(source, DataCollection) or (hasattr(source, "compute") and hasattr(source, "num_frames"))


def _show_structure(source, frame: int, save) -> "Snapshot":
    """``show(pipe)``: the structure picture; from a plain script (no IPython) also in a
    matplotlib window, since nothing else would display the returned :class:`Snapshot`."""
    shot = snapshot(source, frame)
    if save is not None:
        shot.save(save)
    try:
        from IPython import get_ipython

        interactive = get_ipython() is not None
    except ImportError:
        interactive = False
    if not interactive:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(layout="constrained")
        ax.imshow(shot.image())
        ax.set_axis_off()
        plt.show()
    return shot


DRAW_ARGS = ("table", "y", "histogram", "frame", "bins", "x")   # the arguments of view_data()


def in_panel(data, args: dict, num_frames: int | None = None) -> bool:
    """Whether the GUI shows the plot of ``show(source, **args)`` in the Plots panel (True) or
    under its cell (False). ``panel=`` in ``args`` decides when given. Otherwise a plot goes to
    the panel when it changes with the frame (``num_frames`` > 1) or is linked to the 3D view:
    a range on it selects atoms or frames (histograms, g(r), bond lengths and angles, time
    series, the NEB profile; :func:`ewald.linking.link_for`), it follows the picked atoms (DOS
    and bands) or a click plays a phonon mode. ``data`` is the frame shown (None: under the cell)."""
    if args.get("panel") is not None:
        return bool(args["panel"])
    if data is None:
        return False
    if num_frames is not None and num_frames > 1:
        return True
    from .linking import link_for

    hist = args.get("histogram")
    table = args.get("table")
    if not hist and table is None:
        table = next(iter(data.tables), None)
    y = args.get("y")
    try:
        if link_for(data, table, y, hist, num_frames) is not None:
            return True
    except Exception:  # noqa: BLE001 - a table the linking cannot read is just not linked
        pass
    if hist:
        return False
    if table in ("DOS", "Bands") and hasattr(data.attributes.get("Electronic Structure"), "dos_table"):
        return True
    return table == "Phonon Bands" and hasattr(data.attributes.get("Phonon Modes"), "frequencies")


def set_keyword(source: str, key: str, value, index: int = 0, function: str = "show") -> str | None:
    """``source`` with keyword ``key=value`` set in its ``index``-th ``function(<source>, ...)`` call
    (in reading order; ``value`` None removes the keyword). None when there is no such call or
    the source does not parse. The rest of the text stays as it was."""
    import ast

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    calls = sorted((n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                    and n.func.id == function and n.args),
                   key=lambda n: (n.lineno, n.col_offset))
    if not 0 <= index < len(calls):
        return None
    call = calls[index]
    lines = source.splitlines(keepends=True)
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line.encode("utf-8")))
    raw = source.encode("utf-8")

    def offset(lineno, col):
        return starts[lineno - 1] + col

    old = next((kw for kw in call.keywords if kw.arg == key), None)
    if old is not None:
        if value is None:   # drop ", key=value" with the comma before it
            others = [a for a in (*call.args, *call.keywords) if a is not old]
            before = max((a for a in others if (a.lineno, a.col_offset) < (old.lineno, old.col_offset)),
                         key=lambda a: (a.end_lineno, a.end_col_offset))
            lo, hi = offset(before.end_lineno, before.end_col_offset), offset(old.end_lineno, old.end_col_offset)
            new = raw[:lo] + raw[hi:]
        else:
            lo, hi = offset(old.value.lineno, old.value.col_offset), offset(old.value.end_lineno, old.value.end_col_offset)
            new = raw[:lo] + repr(value).encode("utf-8") + raw[hi:]
    elif value is None:
        return source
    else:
        last = max((*call.args, *call.keywords), key=lambda a: (a.end_lineno, a.end_col_offset))
        at = offset(last.end_lineno, last.end_col_offset)
        new = raw[:at] + f", {key}={value!r}".encode("utf-8") + raw[at:]
    return new.decode("utf-8")


class Snapshot:
    """A picture of the 3D view of ``source`` at ``frame``: shows as an image under a notebook
    cell (and in Jupyter); :meth:`save` writes it, :meth:`image` returns the RGB array.
    ``kwargs`` go to :func:`ewald.render.render` (``camera=``, ``size=``, style keywords)."""

    def __init__(self, source, frame: int = 0, view=None, **kwargs):
        from .render import check_keywords

        # here, in the cell: a picture that fails to draw only shows the text repr
        check_keywords(dict(kwargs))
        self.source, self.frame, self.kwargs = source, frame, kwargs
        self.view = view   # the View to draw with (a view tab); default: the source's pipe.view

    def _data(self):
        return self.source.compute(self.frame) if hasattr(self.source, "compute") else self.source

    def image(self, **kwargs) -> np.ndarray:
        from .display import options
        from .render import render

        from .view3d import merge

        data = self._data()
        kw = {k: v for k, v in options.items() if k not in ("enabled", "size")}
        kw = merge({**kw, **self._view_kwargs(data)}, {**self.kwargs, **kwargs})
        if kw.get("quality") is None:
            kw.pop("quality", None)
        return render(data, **kw)

    def _view_kwargs(self, data) -> dict:
        """The pipeline's :attr:`~ewald.pipeline.Pipeline.view` settings (style, colors, bonds, camera, ...)."""
        v = self.view if self.view is not None else getattr(self.source, "view", None)
        return v.render_kwargs(data, self.frame) if v is not None else {}

    def save(self, filename, **kwargs):
        """Write the picture (PNG, JPG, SVG/PDF, ...) with the same view; ``kwargs`` override."""
        from .render import render

        from .view3d import merge

        data = self._data()
        return render(data, filename, **merge(self._view_kwargs(data), {**self.kwargs, **kwargs}))

    def _repr_png_(self):
        import io

        from PIL import Image

        from .display import _quiet_vtk, options

        if not options.get("enabled", True):
            return None
        restore = _quiet_vtk()
        try:
            img = self.image()
        except Exception:  # noqa: BLE001 - the text repr instead
            return None
        finally:
            if restore:
                restore()
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG")
        return buf.getvalue()

    def __repr__(self):
        return f"<Snapshot frame {self.frame}>"


def snapshot(source, frame: int | None = None, tab: str | None = None, **kwargs) -> Snapshot:
    """A picture of ``source`` (a Pipeline or DataCollection) at ``frame`` (default: the view's)
    drawn with the pipeline's ``view`` settings (or those of its view tab ``tab``); ``camera=``,
    ``size=`` and the other keywords of :func:`ewald.render.render` override them. The last line of
    a cell shows it. Insert › 3D snapshot in the GUI writes one for the current view."""
    kwargs.setdefault("size", (480, 360))
    v = source.views[tab] if tab is not None else getattr(source, "view", None)
    if frame is None:
        frame = v.frame if v is not None else 0
    return Snapshot(source, frame, view=v if tab is not None else None, **kwargs)


def write_csv(path, columns: dict):
    """The columns of :func:`view_data` as a CSV file (header row, then one row per x)."""
    import csv

    names = list(columns)
    rows = np.column_stack([np.asarray(columns[n], float) for n in names])
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(names)
        w.writerows(rows.tolist())


def view_args(source: str, function: str = "show") -> dict | None:
    """The arguments of a cell that is a single ``show(<name>, key=literal, ...)`` call
    (optionally after imports): ``{"source": name, **literal keywords}``; None otherwise."""
    import ast

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    *head, last = tree.body or [None]
    if not isinstance(last, ast.Expr) or not all(isinstance(s, (ast.Import, ast.ImportFrom)) for s in head):
        return None
    call = last.value
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == function
            and len(call.args) == 1 and isinstance(call.args[0], ast.Name)):
        return None
    args = {"source": call.args[0].id}
    for kw in call.keywords:
        if kw.arg is None:
            return None
        try:
            args[kw.arg] = ast.literal_eval(kw.value)
        except ValueError:
            return None
    if function == "show" and args["source"] == "pipe" and not {"table", "y", "histogram"} & set(args):
        return None   # show(pipe) alone is a picture of the structure, not a plot (show(table) still plots)
    if function == "show" and is_comparison(args):
        return None   # frames or columns compared: a code cell's live plot of its run (Drawing), not a view cell
    return args


def view_source(source: str = "pipe", **kwargs) -> str:
    """Source of a view cell: ``show(pipe, table='DOS')``; None values are left out."""
    args = "".join(f", {k}={v!r}" for k, v in kwargs.items() if v is not None and v != "")
    return f"show({source}{args})"
