"""Core data model: a single simulation snapshot (``DataCollection``)."""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Cell:
    """Simulation cell. ``matrix`` rows are the cell vectors a, b, c (Angstrom)."""

    matrix: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    pbc: np.ndarray = field(default_factory=lambda: np.ones(3, dtype=bool))

    def __post_init__(self):
        self.matrix = np.asarray(self.matrix, dtype=float).reshape(3, 3)
        self.origin = np.asarray(self.origin, dtype=float).reshape(3)
        self.pbc = np.broadcast_to(np.asarray(self.pbc, dtype=bool), (3,)).copy()

    def __getitem__(self, key):
        """OVITO's cell matrix, 3 x 4: columns a, b, c and the origin (``cell[:, :3]`` is
        ``matrix.T``), so code written for OVITO reads the same numbers. Read-only."""
        m = np.column_stack([self.matrix.T, self.origin])
        m.flags.writeable = False
        return m[key]

    def __array__(self, dtype=None, copy=None):
        """``np.asarray(data.cell)`` is the same 3 x 4 matrix as ``cell[:, :]`` (OVITO's; models
        wrote ``np.asarray(data.cell)[:3, :3]`` and got a 0-d object array before)."""
        m = np.column_stack([self.matrix.T, self.origin])
        return m if dtype is None else m.astype(dtype)

    @property
    def volume(self) -> float:
        return float(abs(np.linalg.det(self.matrix)))

    @property
    def is_valid(self) -> bool:
        return self.volume > 1e-12

    def perpendicular_widths(self) -> np.ndarray:
        """Distance between opposite cell faces along each cell direction."""
        a, b, c = self.matrix.tolist()   # plain floats: np.cross and norm of 3-vectors cost 50 us a call

        def face(u, w):
            x, y, z = u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]
            return (x * x + y * y + z * z) ** 0.5

        v = self.volume
        with np.errstate(divide="ignore", invalid="ignore"):
            return v / np.array([face(b, c), face(c, a), face(a, b)])

    def to_fractional(self, positions: np.ndarray) -> np.ndarray:
        return (np.asarray(positions) - self.origin) @ np.linalg.inv(self.matrix)

    def to_cartesian(self, fractional: np.ndarray) -> np.ndarray:
        return np.asarray(fractional) @ self.matrix + self.origin

    def wrap(self, positions: np.ndarray) -> np.ndarray:
        f = self.to_fractional(positions)
        f[:, self.pbc] %= 1.0
        return self.to_cartesian(f)

    def minimum_image(self, vectors: np.ndarray) -> np.ndarray:
        """Displacement vectors (..., 3) wrapped to their nearest periodic image; unchanged
        without a valid cell or periodic directions."""
        v = np.asarray(vectors, float)
        if not (self.is_valid and self.pbc.any()):
            return v
        f = v @ np.linalg.inv(self.matrix)
        return (f - np.round(f) * self.pbc) @ self.matrix

    def copy(self) -> "Cell":
        new = Cell.__new__(Cell)   # every frame copy copies its cell: without __post_init__'s reshaping
        new.matrix = np.array(self.matrix, dtype=float)
        new.origin = np.array(self.origin, dtype=float)
        new.pbc = np.array(self.pbc, dtype=bool)
        return new


_COMPONENTS = {"X": 0, "Y": 1, "Z": 2}


class VoxelGrid:
    """Values on a regular 3D grid spanning ``domain`` (OVITO's VoxelGrid).

    Point ``(i, j, k)`` sits at ``domain.origin + (i/Nx, j/Ny, k/Nz) @ domain.matrix``,
    the VASP CHGCAR / Gaussian cube convention. ``properties`` maps names
    ("Charge Density", "Magnetization", "Potential", "ELF", ...) to arrays of shape
    ``shape`` or ``shape + (k,)``. ``domain.pbc`` says along which axes the grid repeats
    (isosurfaces close across those cell faces). Like particle arrays, property arrays
    are shared between copies: replace them, never write into them.
    """

    def __init__(self, domain: Cell, properties: dict | None = None, shape=None):
        self.domain = domain
        self.properties: dict[str, np.ndarray] = {}
        self.shape = tuple(int(n) for n in shape) if shape is not None else None
        for name, values in (properties or {}).items():
            self[name] = values

    def __setitem__(self, name: str, values) -> None:
        values = np.asarray(values)
        if self.shape is None:
            self.shape = tuple(values.shape[:3])
        if tuple(values.shape[:3]) != self.shape:
            raise ValueError(f"grid property '{name}' has shape {values.shape}, expected {self.shape}")
        self.properties[name] = values

    def __getitem__(self, name: str) -> np.ndarray:
        """A property; also "Name.X"/"Name.Y"/"Name.Z" (or "Name.1") components and, for a
        spin-polarised charge density, "Spin Up"/"Spin Down" = (total +- magnetization) / 2."""
        if name in self.properties:
            return self.properties[name]
        base, _, comp = name.rpartition(".")
        if base in self.properties and (comp.upper() in _COMPONENTS or comp.isdigit()):
            k = _COMPONENTS.get(comp.upper(), None)
            return self.properties[base][..., int(comp) - 1 if k is None else k]
        if name in ("Spin Up", "Spin Down") and "Charge Density" in self.properties \
                and self.properties.get("Magnetization", np.zeros(0)).ndim == 3:
            sign = 1.0 if name == "Spin Up" else -1.0
            return 0.5 * (self.properties["Charge Density"] + sign * self.properties["Magnetization"])
        raise KeyError(f"grid has no property {name!r} (has {list(self.properties)})")

    def __contains__(self, name: str) -> bool:
        try:
            self[name]
        except KeyError:
            return False
        return True

    def names(self) -> list[str]:
        """Property names, including the derived spin channels when available."""
        out = list(self.properties)
        if "Spin Up" in self and "Spin Up" not in out:
            out += ["Spin Up", "Spin Down"]
        return out

    @property
    def voxel_volume(self) -> float:
        return self.domain.volume / float(np.prod(self.shape))

    def integrate(self, name: str) -> float:
        """Sum of values times voxel volume (e.g. the electron count of a charge density)."""
        return float(np.sum(self[name]) * self.voxel_volume)

    def fractional_points(self) -> np.ndarray:
        """Fractional coordinates of every voxel point, shape ``shape + (3,)``."""
        axes = [np.arange(n) / n for n in self.shape]
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)

    def interpolate(self, name: str, points, order: int = 1) -> np.ndarray:
        """Values at Cartesian ``points`` (M x 3) by spline interpolation (``order=1``: trilinear),
        periodic along ``domain.pbc`` axes, clamped elsewhere."""
        from scipy.ndimage import map_coordinates

        values = np.asarray(self[name], float)
        if values.ndim != 3:
            raise ValueError(f"{name!r} is not a scalar grid property; pick a component like '{name}.Z'")
        idx = (self.domain.to_fractional(np.asarray(points, float).reshape(-1, 3)) * self.shape).T
        if self.domain.pbc.all():
            return map_coordinates(values, idx, order=order, mode="grid-wrap")
        for k in range(3):
            if self.domain.pbc[k]:
                idx[k] %= self.shape[k]
        pad = [(0, 1) if p else (0, 0) for p in self.domain.pbc]
        return map_coordinates(np.pad(values, pad, mode="wrap"), idx, order=order, mode="nearest")

    def copy(self) -> "VoxelGrid":
        new = VoxelGrid(self.domain.copy(), shape=self.shape)
        new.properties = dict(self.properties)
        return new

    def __repr__(self) -> str:
        return f"<VoxelGrid {'x'.join(map(str, self.shape))} props={self.names()}>"


def _readonly(array):
    """A read-only view of a numpy array (anything else is returned unchanged)."""
    if isinstance(array, np.ndarray) and array.flags.writeable:
        array = array.view()
        array.flags.writeable = False
    return array


def _same_state(a, b) -> bool:
    """True when ase.Atoms ``a`` and ``b`` have exactly the same numbers, positions, cell and pbc."""
    if a is None or len(a) != len(b):
        return False
    return (np.array_equal(a.numbers, b.numbers) and np.array_equal(a.positions, b.positions)
            and np.array_equal(a.cell, b.cell) and np.array_equal(a.pbc, b.pbc))


_LISTED = 12   # names a failed lookup lists before "..."


def _close(name, names) -> str | None:
    """The one of ``names`` that ``name`` most likely means: a near miss in spelling or case
    ("ParticleType", "coordination"), else one it starts ("Coord", "g" for "g(r)": too short for
    difflib) or is a part of ("rdf"); None without one."""
    if not isinstance(name, str) or not name.strip():
        return None
    import difflib

    lower = {}
    for n in names:
        lower.setdefault(str(n).lower(), n)
    key = name.strip().lower()
    hit = (difflib.get_close_matches(key, list(lower), n=1) or [n for n in lower if n.startswith(key)]
           or [n for n in lower if len(key) >= 3 and key in n])
    return lower[hit[0]] if hit else None


def _no_such(what: str, name, names, hint: str = "") -> KeyError:
    """The KeyError of a lookup by a name the frame does not have: what kind of thing is missing,
    what the frame has (the first dozen names) and a close match. A bare ``KeyError: 'Coord'``
    leaves the reader, often a model writing the next cell, guessing the name."""
    names = [str(n) for n in names]
    listed = ", ".join(names[:_LISTED]) + (f", ... ({len(names)} in all)" if len(names) > _LISTED else "")
    close = _close(name, names)
    return KeyError(f"no {what} {name!r}; this frame has: {listed or 'none'}."
                    + (f" Did you mean {close!r}?" if close else hint))


def _no_column(table: str, name, names) -> KeyError:
    """The KeyError of a column ``table`` does not have, worded the same wherever it is asked for
    (``table["g"]``, ``show(pipe, y="g")``)."""
    names = [str(n) for n in names]
    close = _close(name, names)
    return KeyError(f"no column {name!r} in table {table!r}; this table has: {', '.join(names) or 'no columns'}."
                    + (f" Did you mean {close!r}?" if close else ""))


class Particles(dict):
    """``DataCollection.particles``: a dict of property name -> array that also answers OVITO's
    ``particles.count`` and ``particles.positions`` (read-only shortcuts, so code written the OVITO
    way reads the same numbers). Reading a property the frame does not have names the ones it has."""

    def __missing__(self, name):   # only a failed [name]: get(), "in" and iteration are a dict's
        base, _, comp = name.rpartition(".") if isinstance(name, str) else ("", "", "")
        column = _COMPONENTS.get(comp.upper())
        if column is not None and base in self and column < (*np.shape(self[base]), 0, 0)[1]:
            raise KeyError(f"no particle property {name!r}: {name} is how expressions name a component; "
                           f"in Python take the column, data[{base!r}][:, {column}]")
        same = [k for k in self if isinstance(k, str) and k != name and re.sub(r"[^\w.]", "", k) == name]
        if len(same) == 1:
            # "ParticleType": how expressions spell "Particle Type", carried into Python (2026-12 probe)
            raise KeyError(f"no particle property {name!r}: {name} is how expressions spell {same[0]!r}; "
                           f"in Python use its name, data[{same[0]!r}]. Did you mean {same[0]!r}?")
        raise _no_such("particle property", name, self,
                       " A property that a step computes exists once that step is in the pipeline: "
                       "pipe.add(...) it, then read pipe.compute(frame).")

    @property
    def count(self) -> int:
        p = self.get("Position")
        return 0 if p is None else len(p)

    @property
    def positions(self) -> np.ndarray:
        return self["Position"]


class Tables(dict):
    """``DataCollection.tables``: a dict of table name -> columns, except that reading a table the
    frame does not have names the ones it has, and that a table a step wrote as a plain dict is
    read as an :class:`ewald.verbs.Table` (``tables["rdf"]["g"]`` names the columns there are when
    ``"g"`` is not one, ``.x``, ``.columns``, ``show(table)``). The plain dict is replaced in this
    collection on first read; iterating (``items()``, ``values()``) gives what was stored."""

    __slots__ = ()

    def __getitem__(self, name):
        value = dict.__getitem__(self, name)
        if type(value) is dict:
            value = _as_table(name, value)
            if value is not None:
                dict.__setitem__(self, name, value)
                return value
            return dict.__getitem__(self, name)
        return value

    def get(self, name, default=None):
        return self[name] if name in self else default

    def setdefault(self, name, default=None):
        dict.setdefault(self, name, default)
        return self[name]

    def __missing__(self, name):
        raise _no_such("table", name, self, " Analysis steps write tables: pipe.add(...) one, then read "
                                            "pipe.compute(frame).tables.")


def _as_table(name, columns: dict):
    """A plain ``{column: values}`` dict as an :class:`ewald.verbs.Table` (the same arrays), or
    None when it is no table of columns (values that make no array)."""
    from .verbs import Table

    try:
        return Table(name, columns)
    except Exception:  # noqa: BLE001 - ragged lists or objects: leave the dict as the step wrote it
        return None


# Steps name what they write into ``data.attributes`` "<StepName>.<output>" after their class
# (D140). The names below are the ones steps wrote before that, mostly OVITO's; reading one still
# finds the new attribute, with a DeprecationWarning, for one release (removed in 0.4).
# Only prefixes of step outputs: the NEB reader's own "NEB.Source" stays as it is.
RENAMED_ATTRIBUTE_PREFIXES = {
    "WignerSeitz.": "WignerSeitzAnalysis.",
    "Voronoi.": "VoronoiAnalysis.",
    "SelectExpression.": "ExpressionSelection.",
    "NEB.": "NebEnergyProfile.",
    "Phonon.": "PhononMode.",
}
RENAMED_ATTRIBUTES = {"MSD": "CalculateDisplacements.msd"}
ATTRIBUTE_ALIASES_REMOVED_IN = "0.4"


def renamed_attribute(name) -> str | None:
    """The current name of an attribute ``name`` that steps wrote before D140, or None."""
    if not isinstance(name, str):
        return None
    if name in RENAMED_ATTRIBUTES:
        return RENAMED_ATTRIBUTES[name]
    for old, new in RENAMED_ATTRIBUTE_PREFIXES.items():
        if name.startswith(old):
            return new + name[len(old):]
    return None


def old_attribute_names(name) -> list[str]:
    """The names before D140 of the attribute ``name`` (empty when it was not renamed)."""
    old = [k for k, v in RENAMED_ATTRIBUTES.items() if v == name]
    for o, n in RENAMED_ATTRIBUTE_PREFIXES.items():
        if isinstance(name, str) and name.startswith(n):
            old.append(o + name[len(n):])
    return old


def warn_renamed_attribute(old: str, new: str, stacklevel: int = 3) -> None:
    import warnings

    warnings.warn(f"attribute {old!r} is now {new!r} (steps name their outputs '<StepName>.<output>'); "
                  f"the old name stops working in ewald {ATTRIBUTE_ALIASES_REMOVED_IN}",
                  DeprecationWarning, stacklevel=stacklevel)


class Attributes(dict):
    """``DataCollection.attributes``: a plain dict of global values, except that reading an
    attribute the frame does not have names the ones it has, and that an attribute's name from
    before D140 (``"WignerSeitz.vacancy_count"``) still reads the renamed one
    (``"WignerSeitzAnalysis.vacancy_count"``) with a DeprecationWarning."""

    __slots__ = ()

    def _renamed(self, name):
        new = renamed_attribute(name)
        if new is not None and dict.__contains__(self, new):
            warn_renamed_attribute(name, new, stacklevel=4)
            return new
        return None

    def __missing__(self, name):
        new = self._renamed(name)
        if new is not None:
            return dict.__getitem__(self, new)
        raise _no_such("attribute", name, self)

    def __contains__(self, name):
        return dict.__contains__(self, name) or self._renamed(name) is not None

    def get(self, name, default=None):
        if dict.__contains__(self, name):
            return dict.__getitem__(self, name)
        new = self._renamed(name)
        return dict.__getitem__(self, new) if new is not None else default


class DataCollection:
    """One snapshot flowing through a pipeline.

    Per-particle data lives in ``particles``: a dict mapping OVITO-style property
    names ('Position', 'Particle Type', 'Particle Identifier', 'Color', 'Radius',
    'Selection', ...) to arrays whose first axis has length N.  Global values go
    into ``attributes`` and tabulated results (e.g. an RDF) into ``tables``.
    ``bonds`` (an :class:`ewald.bonds.Bonds`, or None) holds bonds between particles,
    ``surfaces`` maps names to :class:`ewald.mesh.SurfaceMesh` geometry (polyhedra,
    isosurfaces, grid slices) and ``grids`` maps names to volumetric
    :class:`VoxelGrid` data (CHGCAR, LOCPOT, cube files). ``vectors`` maps particle property
    names to :class:`ewald.arrows.VectorStyle`: those properties are drawn as arrows (VectorVis).
    ``units`` maps ``(table, column)`` pairs and attribute names to the unit a step recorded for
    them where the name does not tell (a time axis in ps or in frames; :mod:`ewald.units`).
    ``color_rule`` is how the steps chose the 'Color' property (:mod:`ewald.color_rule`; read it
    with ``color_rule.rule(data)``); it is kept apart from ``attributes``, which hold results.

    Modifiers receive a shallow copy, so they must *replace* arrays instead of
    writing into them in place; this keeps cached source frames untouched.
    """

    def __init__(self, positions=None, types=None, cell: Cell | None = None):
        self.particles = {}
        self.attributes: dict[str, object] = {}
        self.tables: dict[str, dict[str, np.ndarray]] = {}
        self.bonds = None
        self.surfaces: dict = {}
        self.grids: dict[str, VoxelGrid] = {}
        self.vectors: dict = {}
        self.units: dict = {}
        self.color_rule: dict | None = None
        self.cell = cell if cell is not None else Cell()
        if positions is not None:
            self.particles["Position"] = np.asarray(positions, dtype=float).reshape(-1, 3)
        if types is not None:
            self.particles["Particle Type"] = np.asarray(types).astype(str)

    @property
    def particles(self) -> Particles:
        """Property name -> per-particle array (a dict; any dict assigned is kept as :class:`Particles`)."""
        return self._particles

    @particles.setter
    def particles(self, value):
        self._particles = value if type(value) is Particles else Particles(value)

    # tables and attributes are assigned as plain dicts all over (data.tables = {...}); the setters
    # keep them the dict subclasses whose failed lookup explains itself
    @property
    def attributes(self) -> Attributes:
        """Name -> global value of the frame (a dict; any dict assigned is kept as :class:`Attributes`)."""
        return self._attributes

    @attributes.setter
    def attributes(self, value):
        self._attributes = value if type(value) is Attributes else Attributes(value)

    @property
    def tables(self) -> Tables:
        """Name -> data table (a dict; any dict assigned is kept as :class:`Tables`)."""
        return self._tables

    @tables.setter
    def tables(self, value):
        self._tables = value if type(value) is Tables else Tables(value)

    def __setstate__(self, state):
        # through the setters: a frame pickled before tables and attributes were properties holds
        # them under their plain names, which the properties would hide
        self.color_rule = None
        for name, value in state.items():
            setattr(self, name, value)
        rule = self._attributes.pop("Color.rule", None)   # pickled before the rule left attributes
        if isinstance(rule, dict) and self.color_rule is None:
            self.color_rule = rule

    # ---- convenience accessors -------------------------------------------------
    @property
    def count(self) -> int:
        p = self.particles.get("Position")
        return 0 if p is None else len(p)

    def __len__(self) -> int:
        return self.count

    @property
    def nbytes(self) -> int:
        """Bytes held by the per-particle arrays (what a cached frame costs)."""
        return sum(getattr(a, "nbytes", 0) for a in self.particles.values())

    @property
    def positions(self) -> np.ndarray:
        return self.particles["Position"]

    @positions.setter
    def positions(self, value):
        self.particles["Position"] = np.asarray(value, dtype=float).reshape(-1, 3)

    @property
    def types(self) -> np.ndarray:
        t = self.particles.get("Particle Type")
        return np.full(self.count, "X") if t is None else t

    @property
    def selection(self) -> np.ndarray:
        s = self.particles.get("Selection")
        return np.zeros(self.count, dtype=bool) if s is None else s.astype(bool)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.particles[name]

    def __setitem__(self, name: str, value) -> None:
        value = np.asarray(value)
        if value.ndim == 0:
            value = np.full(self.count, value)
        if len(value) != self.count:
            raise ValueError(f"property '{name}' has length {len(value)}, expected {self.count}")
        self.particles[name] = value

    def __contains__(self, name: str) -> bool:
        return name in self.particles

    # ---- structural operations -------------------------------------------------
    def copy(self) -> "DataCollection":
        """Shallow copy: containers are new, arrays are shared (copy-on-write)."""
        new = DataCollection.__new__(DataCollection)
        # straight into the slots behind the properties: this runs once per step and frame
        new._particles = Particles(self._particles)
        new._attributes = Attributes(self._attributes)
        # a table that carries labels or attributes (an ewald.verbs.Table: levels to draw) keeps them
        new._tables = Tables({k: dict(v) if type(v) is dict else copy.copy(v) for k, v in self._tables.items()}) \
            if self._tables else Tables()
        new.bonds = None if getattr(self, "bonds", None) is None else self.bonds.copy()
        new.surfaces = dict(getattr(self, "surfaces", {}))
        new.grids = {k: v.copy() for k, v in getattr(self, "grids", {}).items()}
        new.vectors = dict(getattr(self, "vectors", {}))
        new.units = dict(getattr(self, "units", {}))
        new.color_rule = getattr(self, "color_rule", None)
        new.cell = self.cell.copy()
        return new

    def take(self, index) -> "DataCollection":
        """Return a copy containing only the particles selected by ``index``."""
        new = self.copy()
        new.particles = {k: v[index] for k, v in self.particles.items()}
        if new.bonds is not None:
            new.bonds = new.bonds.remap_particles(index, self.count)
        return new

    def delete(self, mask) -> "DataCollection":
        return self.take(~np.asarray(mask, dtype=bool))

    def freeze(self) -> "DataCollection":
        """Make the per-particle and grid arrays read-only views, in place; returns ``self``.

        The pipeline freezes the frames it caches, so a modifier that writes into an array
        (``data.positions += d``) fails loudly instead of silently changing the cached source
        frame. Replace arrays instead: ``data.positions = data.positions + d``. Only this
        collection's containers change; whoever else holds the original arrays can still write
        them. Arrays without numpy's ``writeable`` flag (CuPy) are left as they are."""
        self.particles = {k: _readonly(v) for k, v in self.particles.items()}
        for grid in getattr(self, "grids", {}).values():
            grid.properties = {k: _readonly(v) for k, v in grid.properties.items()}
        return self

    # ---- interoperability --------------------------------------------------------
    def to_ase(self):
        from ase import Atoms

        cell = self.cell.matrix if self.cell.is_valid else None
        atoms = Atoms(symbols=[_ase_symbol(t) for t in self.types],
                      positions=self.positions - self.cell.origin,
                      cell=cell, pbc=self.cell.pbc if cell is not None else False)
        for name, arr in self.particles.items():
            if name not in ("Position", "Particle Type") and arr.dtype.kind in "biuf":
                atoms.arrays[name.replace(" ", "_")] = np.array(arr)
        return atoms

    @classmethod
    def from_ase(cls, atoms) -> "DataCollection":
        cell = Cell(np.array(atoms.cell), np.zeros(3), np.array(atoms.pbc))
        from ase.data import chemical_symbols

        # one symbol per distinct element, not per atom (atoms.get_chemical_symbols is a Python loop)
        elements, which = np.unique(atoms.numbers, return_inverse=True)
        symbols = np.asarray([chemical_symbols[z] for z in elements]).astype(str)[which.ravel()]
        data = cls(atoms.get_positions(), symbols, cell)
        skip = {"positions", "numbers"}
        for key, arr in atoms.arrays.items():
            if key not in skip and len(arr) == len(atoms):
                name = {"momenta": "Momentum", "masses": "Mass", "initial_charges": "Charge",
                        "initial_magmoms": "Magnetic Moment", "forces": "Force",
                        "id": "Particle Identifier"}.get(key, key)
                data.particles[name] = np.asarray(arr)
        calc = getattr(atoms, "calc", None)
        if calc is not None:
            # A calculator attached to these very atoms (what every ASE reader returns): take its
            # results directly; get_property's state check costs ~0.4 s per 1M atoms (np.isclose).
            fresh = _same_state(getattr(calc, "atoms", None), atoms) and isinstance(getattr(calc, "results", None), dict)
            for key, name in (("energy", "Energy"), ("forces", "Force"), ("stress", "Stress")):
                try:
                    val = calc.results.get(key) if fresh else calc.get_property(key, atoms, allow_calculation=False)
                except Exception:
                    val = None
                if val is None:
                    continue
                if fresh and isinstance(val, np.ndarray):
                    val = val.copy()  # get_property returns copies too
                if name == "Force":
                    data.particles["Force"] = np.asarray(val)
                else:
                    data.attributes[name] = val
        data.attributes.update({k: v for k, v in atoms.info.items() if np.isscalar(v)})
        return data

    def to_pymatgen(self):
        """This frame as a pymatgen ``Structure`` (a ``Molecule`` when there is no cell), via
        :meth:`to_ase`."""
        AseAtomsAdaptor = _pymatgen_adaptor("to_pymatgen")
        atoms = self.to_ase()
        if self.cell.is_valid:
            return AseAtomsAdaptor.get_structure(atoms)
        return AseAtomsAdaptor.get_molecule(atoms)

    @classmethod
    def from_pymatgen(cls, structure) -> "DataCollection":
        """A DataCollection from a pymatgen ``Structure`` or ``Molecule`` (via ASE)."""
        return cls.from_ase(_pymatgen_adaptor("from_pymatgen").get_atoms(structure))

    def with_structure(self, structure) -> "DataCollection":
        """This frame with its atoms and cell taken from ``structure`` (an ASE ``Atoms``, a pymatgen
        ``Structure`` or ``Molecule``, or another DataCollection); ``self`` stays as it was. What a
        step returns after it changed the structure with ASE or pymatgen::

            def rattle(frame, data):
                atoms = data.to_ase()
                atoms.rattle(0.05, seed=frame)
                return data.with_structure(atoms)

        ``DataCollection.from_ase(atoms)`` would start an empty frame; this one keeps what the
        pipeline had: attributes, tables, grids and surfaces always (a value the structure carries
        itself, such as the energy of an ASE calculator, replaces the one of that name), and the
        per-atom properties and bonds while the number of atoms is the same. Properties the
        structure carries (ASE keeps the numeric ones of :meth:`to_ase` through ``del atoms[i]``
        or ``atoms.repeat``) come from it. When the number of atoms changed, what the structure
        does not carry cannot be matched to the new atoms and is dropped, with a warning that
        names it. The cell keeps its origin, which ASE and pymatgen do not have. Atoms are matched
        by position in the list: when the structure has the same number of atoms in another order
        (``ase.build.sort``), the properties it carries follow the atoms and the others stay where
        they were, so sort before ``to_ase()`` or move such properties yourself."""
        if isinstance(structure, DataCollection):
            other, foreign = structure, False
        elif hasattr(structure, "arrays") and hasattr(structure, "get_positions"):
            other, foreign = DataCollection.from_ase(structure), True
        elif hasattr(structure, "sites") and hasattr(structure, "cart_coords"):
            other, foreign = DataCollection.from_pymatgen(structure), True
        else:
            raise TypeError("with_structure takes an ASE Atoms, a pymatgen Structure or Molecule, or a DataCollection, "
                            f"not {type(structure).__name__}")
        new = self.copy()
        spelled = {name.replace(" ", "_"): name for name in self.particles}   # to_ase() writes "Structure_Type"
        carried = {spelled.get(name, name): values for name, values in other.particles.items()}
        same = other.count == self.count
        if foreign:
            origin = np.array(self.cell.origin, dtype=float)
            carried["Position"] = carried["Position"] + origin   # to_ase() took the origin off
            new.cell = Cell(other.cell.matrix.copy(), origin, other.cell.pbc.copy())
            if same and "Particle Type" in self.particles:
                # to_ase() writes a type that is no element ("1", "Cu_surface") as X: such atoms keep their name
                unknown = carried["Particle Type"] == "X"
                if unknown.any():
                    carried["Particle Type"] = np.where(unknown, self.particles["Particle Type"], carried["Particle Type"])
        else:
            new.cell = other.cell.copy()
        dropped = [] if same else [name for name in self.particles if name not in carried]
        new.particles = {**self.particles, **carried} if same else carried
        if not foreign:
            new.bonds = None if other.bonds is None else other.bonds.copy()
            if same and other.bonds is None and self.bonds is not None:
                new.bonds = self.bonds.copy()
        elif not same:
            new.bonds = None
        if not same and new.bonds is None and self.bonds is not None:
            dropped.append("the bonds")
        new.vectors = {name: style for name, style in new.vectors.items() if name in new.particles}
        new.attributes.update(other.attributes)
        new.units.update(getattr(other, "units", {}))
        if getattr(other, "color_rule", None) is not None:
            new.color_rule = other.color_rule
        for name, table in other.tables.items():
            new.tables[name] = dict(table) if type(table) is dict else copy.copy(table)
        if dropped:
            import warnings

            warnings.warn(f"with_structure: the number of atoms changed ({self.count} -> {other.count}), so "
                          f"{', '.join(dropped)} could not be kept (the new structure does not carry "
                          f"{'it' if len(dropped) == 1 else 'them'}); attributes and tables are kept", stacklevel=2)
        return new

    # ---- geometry and composition helpers ---------------------------------------
    def _pick(self, which) -> np.ndarray:
        """Particle indices for ``which``: None (all), a type name or names ("S", ["S", "Cl"]), a
        boolean mask or indices."""
        if which is None:
            return np.arange(self.count)
        if isinstance(which, str):
            which = [which]
        a = np.asarray(which)
        if a.dtype.kind in "US":
            types = np.asarray(self.types).astype(str)
            unknown = sorted(set(a.tolist()) - set(types.tolist()))
            if unknown:
                raise KeyError(f"no particles of type {', '.join(map(repr, unknown))}; this frame has: "
                               f"{', '.join(self.type_counts)}")
            return np.flatnonzero(np.isin(types, a))
        if a.dtype == bool:
            if a.shape != (self.count,):
                raise ValueError(f"a mask needs one value per particle ({self.count}), got shape {a.shape}")
            return np.flatnonzero(a)
        return np.atleast_1d(a).astype(int)

    def distances(self, i, j) -> np.ndarray:
        """Distances between particles ``i`` and ``j`` (indices or index arrays, broadcast against
        each other) in Angstrom, along the shortest periodic image (minimum image convention):
        ``data.distances(0, 5)``, ``data.distances(i[:, None], j[None, :])`` for a matrix. The
        vectors themselves: ``data.cell.minimum_image(data.positions[j] - data.positions[i])``."""
        pos = self.positions
        d = np.linalg.norm(self.cell.minimum_image(pos[np.asarray(j)] - pos[np.asarray(i)]), axis=-1)
        return d if np.ndim(d) else float(d)

    def neighbors(self, cutoff: float, of=None, to=None):
        """Neighbor pairs within ``cutoff`` (Angstrom) under the periodic boundary conditions:
        ``i, j, delta, dist = data.neighbors(3.0)`` with ``delta = r_j - r_i`` of the image found,
        sorted by ``i`` then distance, each pair listed from both of its atoms. ``of`` and ``to``
        restrict the center atoms ``i`` and their neighbors ``j``: a type name or names, a boolean
        mask or indices (``data.neighbors(2.6, of="P", to="S")``: the S atoms around each P;
        ``np.bincount(i, minlength=data.count)`` counts them). This is the cell-list search the
        steps use; a cutoff beyond half the cell lists a pair once per periodic image."""
        from .neighbors import find_pairs

        i, j, delta, dist = (np.asarray(a) for a in find_pairs(self.positions, self.cell, float(cutoff)))
        keep = np.ones(len(i), dtype=bool)
        for index, which in ((i, of), (j, to)):
            if which is not None:
                inside = np.zeros(self.count, dtype=bool)
                inside[self._pick(which)] = True
                keep &= inside[index]
        i, j, delta, dist = i[keep], j[keep], delta[keep], dist[keep]
        order = np.lexsort((dist, i))
        return i[order], j[order], delta[order], dist[order]

    @property
    def type_counts(self) -> dict:
        """How many particles each type has, ``{"Li": 24, "P": 4, ...}``, in order of first appearance."""
        types = np.asarray(self.types).astype(str)
        names, first, counts = np.unique(types, return_index=True, return_counts=True)
        return {str(names[k]): int(counts[k]) for k in np.argsort(first)}

    @property
    def density(self) -> float | None:
        """Mass density in g/cm^3 from the element masses and the cell volume; None without a
        cell or when a type is no element (LAMMPS numeric types: pass ``type_map`` to ``load``).
        The number density is ``data.count / data.cell.volume`` (atoms per A^3)."""
        if not (self.cell.is_valid and self.count):
            return None
        from .radii import element_masses

        m = element_masses(self.types, default=None)
        if np.isnan(m).any():
            return None
        return float(m.sum() * 1.66053906660 / self.cell.volume)

    def apply(self, modifier) -> "DataCollection":
        """Run ``modifier`` (a :class:`~ewald.pipeline.Modifier` or an ``f(frame, data)`` function) on
        this frame alone and return the result, as OVITO's ``data.apply(mod)``; ``self`` stays as it
        was. Steps that read other frames (MSD, displacements) need a :class:`~ewald.pipeline.Pipeline`."""
        from .io import StaticSource
        from .pipeline import Pipeline

        pipe = Pipeline(StaticSource(self))
        pipe.cache_outputs = False
        pipe.add(modifier)
        return pipe.compute(0)

    def summary(self, max_values: int = 6) -> str:
        """Human- (and LLM-) readable overview: cell, every property with dtype, shape and
        range (or most common values), attributes and tables. Cheap; print it before
        writing code against an unfamiliar frame."""
        from collections import Counter

        lines = [f"DataCollection: {self.count} particles"]
        if self.cell.is_valid:
            lengths = np.linalg.norm(self.cell.matrix, axis=1)
            lines.append(f"cell: a,b,c = {', '.join(f'{x:.4g}' for x in lengths)} A, volume {self.cell.volume:.6g} A^3, "
                         f"pbc {self.cell.pbc.tolist()} (rows of cell.matrix are the cell vectors)")
        else:
            lines.append("cell: none (non-periodic)")
        lines.append("particles:")
        for name, arr in self.particles.items():
            a = np.asarray(arr)
            shape = "x".join(map(str, a.shape))
            if a.dtype.kind in "biuf" and a.size:
                rng = f"min {np.nanmin(a):.4g}, max {np.nanmax(a):.4g}"
                if a.ndim == 1:
                    rng += f", mean {np.nanmean(a):.4g}"
                    if a.dtype.kind in "biu" and len(np.unique(a)) <= max_values:
                        rng += f", values {sorted(Counter(a.tolist()).items())}"
                lines.append(f"  {name!r}: {a.dtype} [{shape}] {rng}")
            else:
                common = Counter(str(x) for x in a.ravel()).most_common(max_values)
                lines.append(f"  {name!r}: {a.dtype} [{shape}] {common}")
        scalars = {k: v for k, v in self.attributes.items() if np.isscalar(v)}
        if scalars:
            lines.append("attributes: " + ", ".join(f"{k}={v!r}" for k, v in scalars.items()))
        if getattr(self, "bonds", None) is not None:
            lines.append(f"bonds: {self.bonds.count} (properties {list(self.bonds.properties)})")
        for name, mesh in getattr(self, "surfaces", {}).items():
            lines.append(f"surface {name!r}: {mesh.vertex_count} vertices, {mesh.face_count} faces, "
                         f"area {mesh.area:.4g} A^2")
        for name, style in getattr(self, "vectors", {}).items():
            from .arrows import summary_line

            lines.append(summary_line(name, style))
        for name, table in self.tables.items():
            lines.append(f"table {name!r}: columns {list(table)}")
        for name, grid in getattr(self, "grids", {}).items():
            lines.append(f"grid {name!r}: {'x'.join(map(str, grid.shape))} voxels")
            for prop in grid.names():
                a = np.asarray(grid[prop])
                comp = f" [{a.shape[3]} components]" if a.ndim == 4 else ""
                lines.append(f"  {prop!r}{comp}: min {a.min():.4g}, max {a.max():.4g}, mean {a.mean():.4g}")
        return "\n".join(lines)

    def _repr_png_(self):  # Jupyter shows the frame as a picture (ewald.display.options)
        from .display import data_png

        return data_png(self)

    def __repr__(self) -> str:
        props = ", ".join(self.particles)
        return f"<DataCollection N={self.count} props=[{props}]>"


def _ase_symbol(t: str) -> str:
    from ase.data import chemical_symbols

    return t if t in chemical_symbols else "X"


def _pymatgen_adaptor(what: str):
    try:
        from pymatgen.io.ase import AseAtomsAdaptor
    except ImportError as exc:
        raise ImportError(f"{what} needs pymatgen: pip install pymatgen") from exc
    return AseAtomsAdaptor
