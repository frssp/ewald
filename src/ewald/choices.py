"""Analysis choices a step made by itself, recorded next to its results.

A number from an analysis rests on choices: the window an MSD is fitted over, where the sites of a
hopping analysis come from, the charges a conductivity used, which S(q) method ran. When a step
makes such a choice itself (a default, an ``"auto"``, a value derived from the data), it writes
the attribute ``"<Step>.choices"``: one line of text, the choices separated by ``"; "``, e.g.
``MeanSquaredDisplacement.choices = "fit window 2.1-8.6 ps (lags 20-80 % of the run, fit_range);
time per frame 0.1 ps"``. An answer that reports the number can quote it (Ask AI is told to), and
:attr:`ewald.verbs.Table.choices` lists the lines of a verb's table. The text is for people; the
values themselves stay in the step's other attributes (``.fit_start``, ``.fit_end``, ...).
"""
from __future__ import annotations

SUFFIX = ".choices"


def note(attributes: dict, step: str, *texts: str) -> None:
    """Add ``texts`` to ``attributes["<step>.choices"]`` (a new string; the dict may be a cached one's copy)."""
    key = step + SUFFIX
    have = [t for t in str(attributes.get(key, "")).split("; ") if t]
    for text in texts:
        if text and text not in have:
            have.append(text)
    if have:
        attributes[key] = "; ".join(have)


def amend(attributes: dict, step: str, old: str, new: str) -> None:
    """Replace the choice ``old`` of ``step`` with ``new`` (added when ``old`` is not there)."""
    key = step + SUFFIX
    have = [t for t in str(attributes.get(key, "")).split("; ") if t]
    attributes[key] = "; ".join([new if t == old else t for t in have] + ([] if old in have else [new]))


def of(attributes) -> dict:
    """``{step: text}`` of the choices recorded in ``attributes`` (a frame's, or a table's)."""
    return {k[:-len(SUFFIX)]: str(v) for k, v in dict(attributes).items() if k.endswith(SUFFIX) and v}


def lines(attributes) -> list:
    """The recorded choices as ``"<step>: <text>"`` lines."""
    return [f"{step}: {text}" for step, text in of(attributes).items()]


def window(t0: float, t1: float, unit: str, how: str) -> str:
    """``"fit window 2.1-8.6 ps (how)"``."""
    return f"fit window {t0:.3g}-{t1:.3g} {unit}" + (f" ({how})" if how else "")


def fit_how(fit_range, fit_time) -> str:
    """How an Einstein fit window was set: ``fit_time`` as given, or a fraction of the lags."""
    if fit_time is not None:
        return "fit_time as given"
    lo, hi = (float(v) for v in fit_range)
    return f"lags {lo:.0%}-{hi:.0%} of the run, fit_range"


def time_per_frame(tpf, unit: str = "ps") -> str:
    """``"time per frame 0.1 ps"`` (``unit``: τ for LAMMPS lj units) or what the times are without one."""
    return f"time per frame {tpf:g} {unit}" if (tpf or 0) > 0 else "no time_per_frame: times are frame lags"
