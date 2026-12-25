"""What a step writes, declared on its class: :attr:`ewald.pipeline.Modifier.outputs` (D142).

Every analysis step lists the particle properties, attributes and tables it writes as
:class:`Output` entries, so that a model (and a person reading the reference) knows the name to
read without probing ``data.attributes.keys()`` or ``hasattr``::

    class MeanSquaredDisplacement(Modifier):
        outputs = (
            Output("table", "msd", "MSD against lag time",
                   columns=(("Time", "ps"), ("MSD", "Å^2"), "MSD <type>", "MSD fit")),
            Output("attribute", "{step}.diffusion_coefficient", "D of the Einstein fit", unit="Å^2/ps"),
            Output("attribute", "{step}.diffusion_coefficient.<type>", "D per particle type", unit="Å^2/ps"),
        )

``{step}`` is the step's own name (the attribute prefix of D140; a subclass inherits the
declaration under its own name), and ``<...>`` parts stand for names the data decides: a
particle type, a structure type, a table identifier. Units are labels for ewald's default units
(Å, eV, ps when ``time_per_frame`` is given, else frames); a frame's ``data.units`` says what a
LAMMPS ``real`` or ``lj`` run's numbers are in (D105). A step run with ``output="x"`` writes
every name below with ``" (x)"`` after it (D106).

Plugins declare their steps the same way. A plain tuple ``(kind, name, doc)`` or a dict with
the field names works too, so a plugin that must still load in an ewald without this module
needs no import.

Declarations cost nothing while a pipeline runs: they are class attributes that only
:mod:`ewald.llm.reference` (``search_api``, ``python_api``, ``llms.txt``) and the tests read.
``tests/test_outputs.py`` runs the steps and checks that what each one writes is declared.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

#: The kinds of output, as :func:`ewald.pipeline.output_summary` names them in the singular.
KINDS = ("property", "attribute", "table", "surface", "grid", "bonds", "vectors")

_PLACEHOLDER = re.compile(r"<[^<>]+>")


@dataclass(frozen=True)
class Output:
    """One result a step writes.

    ``kind`` is one of :data:`KINDS`; ``name`` the key it is written under (``{step}`` for the
    step's name, ``<type>``-style parts for names that depend on the data); ``doc`` a few words on
    what it is; ``unit`` its unit label; ``columns`` a table's columns, each a name or
    ``(name, unit)``; ``when`` the option that makes the step write it (``"partial=True"``)."""

    kind: str
    name: str
    doc: str = ""
    unit: str = ""
    columns: tuple = ()
    when: str = ""

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"Output kind {self.kind!r} is none of {', '.join(KINDS)}")
        object.__setattr__(self, "columns", tuple(tuple(c) if isinstance(c, list) else c for c in self.columns))

    def named(self, step: str) -> "Output":
        """This output with ``{step}`` filled in."""
        if "{step}" not in self.name:
            return self
        return Output(self.kind, self.name.replace("{step}", step), self.doc, self.unit, self.columns, self.when)

    def pattern(self) -> re.Pattern:
        """A regular expression for the names this output stands for (each ``<...>`` part one or
        more characters)."""
        parts = _PLACEHOLDER.split(self.name)
        return re.compile("".join(re.escape(p) + (".+" if k < len(parts) - 1 else "") for k, p in enumerate(parts)))

    def matches(self, name: str) -> bool:
        return bool(self.pattern().fullmatch(name))

    def column_names(self) -> list[str]:
        return [c[0] if isinstance(c, tuple) else c for c in self.columns]

    def text(self, docs: bool = True) -> str:
        """One line: ``attribute `MSD.diffusion_coefficient` (Å^2/ps): D of the Einstein fit``."""
        out = f"{self.kind} `{self.name}`"
        if self.columns:
            cols = [f"{c[0]} ({c[1]})" if isinstance(c, tuple) and len(c) > 1 and c[1] else
                    (c[0] if isinstance(c, tuple) else c) for c in self.columns]
            out += " [" + ", ".join(cols) + "]"
        if self.unit:
            out += f" ({self.unit})"
        if self.when:
            out += f" with {self.when}"
        if docs and self.doc:
            out += f": {self.doc}"
        return out


def _coerce(entry) -> Output:
    if isinstance(entry, Output):
        return entry
    if isinstance(entry, dict):
        return Output(**entry)
    if isinstance(entry, (tuple, list)):
        return Output(*entry)
    raise TypeError(f"an output is an Output, a (kind, name, doc, ...) tuple or a dict, not {entry!r}")


def step_name(cls) -> str:
    """The name a step's attributes start with: its own name, or the ``_prefix`` it sets."""
    prefix = cls.__dict__.get("_prefix")
    return prefix if isinstance(prefix, str) else cls.__name__


def declared(step) -> tuple[Output, ...]:
    """The outputs a step class (or instance) declares, ``{step}`` filled in with its name;
    () when it declares none. Bad entries raise, so a plugin hears about them in its tests."""
    cls = step if isinstance(step, type) else type(step)
    entries = getattr(cls, "outputs", None) or ()
    if isinstance(entries, (Output, dict)):
        entries = (entries,)
    name = step_name(cls)
    return tuple(_coerce(e).named(name) for e in entries)


def covers(step, kind: str, name: str) -> bool:
    """Whether ``step`` declares ``name`` of ``kind`` (a name renamed by ``output=`` counts
    as its plain name, every step's ``<Step>.choices`` is declared for all)."""
    plain = re.sub(r" \([^()]*\)$", "", name)
    if kind == "attribute" and plain.endswith(".choices"):
        return True
    return any(o.kind == kind and (o.matches(name) or o.matches(plain)) for o in declared(step))


def describe(step, docs: bool = True) -> str:
    """The declared outputs as one ``Outputs: ...; ...`` sentence ('' without any)."""
    outs = declared(step)
    if not outs:
        return ""
    return "Outputs: " + "; ".join(o.text(docs) for o in outs) + "."


def _plural(kind: str) -> str:
    return {"property": "properties", "bonds": "bonds", "vectors": "vectors"}.get(kind, kind + "s")


def summary(step) -> str:
    """The declared outputs in few words, for ``llms.txt``: names, columns and units grouped by
    kind, an attribute after the first of its step as ``.rest`` ('' without any)::

        Outputs: table `msd` [Time (ps), MSD (Å^2), ...]; attributes
        `MeanSquaredDisplacement.diffusion_coefficient` (Å^2/ps), `.fit_start` (ps); property `MSD` (Å^2).
    """
    outs = declared(step)
    if not outs:
        return ""
    prefix = step_name(step if isinstance(step, type) else type(step)) + "."
    groups: dict[str, list[str]] = {}
    for o in outs:
        items = groups.setdefault(o.kind, [])
        name = o.name
        if o.kind == "attribute" and name.startswith(prefix) and any(i.startswith(f"`{prefix}") for i in items):
            name = name[len(prefix) - 1:]
        text = f"`{name}`"
        if o.columns:
            text += " [" + ", ".join(f"{c[0]} ({c[1]})" if isinstance(c, tuple) and len(c) > 1 and c[1] else
                                     (c[0] if isinstance(c, tuple) else c) for c in o.columns) + "]"
        extra = ", ".join(x for x in (o.unit, o.when) if x)
        items.append(text + (f" ({extra})" if extra else ""))
    return "Outputs: " + "; ".join(f"{_plural(k) if len(v) > 1 else k} " + ", ".join(v)
                                   for k, v in groups.items()) + "."


def describe_lines(step) -> str:
    """The declared outputs, one ``- ...`` line each, under an ``Outputs:`` heading ('' without any)."""
    outs = declared(step)
    if not outs:
        return ""
    return "Outputs (`<...>` = a name from the data; units for Å/eV/ps data):\n" + "\n".join(
        f"- {o.text()}" for o in outs)


__all__ = ["KINDS", "Output", "covers", "declared", "describe", "describe_lines", "step_name", "summary"]
