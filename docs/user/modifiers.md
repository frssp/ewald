# Modifiers

A modifier takes the data of one frame and adds or changes properties, attributes or tables,
or returns a smaller or larger set of particles. Modifiers run in the order they were
appended. Their names, output property names, structure type ids and colors follow OVITO, and
OVITO's class names also work: `CommonNeighborAnalysisModifier` resolves to
`CommonNeighborAnalysis`, `WrapPeriodicImagesModifier` to `WrapAtoms`.

Arguments have one name per idea across the modifiers: `bins` for a bin count, `range=(lo, hi)`
for a fixed value range, `unwrapped`, `only_selected` (always off by default). OVITO's and
older spellings (`number_of_bins`, `bin_count`, `nbins`, `fix_xrange` with `xrange_start` and
`xrange_end`, `start_value`/`end_value`, `unwrap_particles`, ...) are still accepted.

A few OVITO modifiers have no ewald counterpart: Construct Surface Mesh, Smooth Trajectory and
VoroTop (run OVITO's own through `OvitoModifier` when the `ovito` package is installed), Manual
Selection (use `ExpressionSelection` or pick atoms in the 3D view), Scatter Plot (`show(...)` or
matplotlib) and Color By Type (atoms are colored by type already). Importing one of these names
raises an ImportError that says so.

Every step declares what it writes, with units: `MeanSquaredDisplacement.outputs` lists the
`msd` table and its columns, the attribute `MeanSquaredDisplacement.diffusion_coefficient`
(Å²/ps) and the rest, and `ewald.outputs.describe_lines(MeanSquaredDisplacement)` prints them.
`<...>` in a name is a part the data decides (`MeanSquaredDisplacement.diffusion_coefficient.<type>`),
and units are those of Å, eV and ps data. The API reference (`python -m ewald api`) shows the
same lists.

```python
from ewald.modifiers import CommonNeighborAnalysis, ExpressionSelection, DeleteSelected

pipe.modifiers.append(CommonNeighborAnalysis())
pipe.modifiers.append(ExpressionSelection("StructureType == 1"))   # select FCC atoms
pipe.modifiers.append(DeleteSelected())
```

Two steps that write the same names overwrite each other: a second `CoordinationAnalysis` with
another cutoff replaces the `Coordination` property and the `coordination-rdf` table of the
first, and `CommonNeighborAnalysis` after `PolyhedralTemplateMatching` replaces its
`Structure Type`. ewald warns when a step replaces what an earlier step wrote. To keep both,
give the step a name for its results with `output=`, which every modifier takes:

```python
pipe.add(CoordinationAnalysis(cutoff=3.0))
pipe.add(CoordinationAnalysis(cutoff=4.5, output="second shell"))
data = pipe.compute()
data["Coordination"], data["Coordination (second shell)"]
data.tables["coordination-rdf (second shell)"]
```

Everything that step writes gets the name in parentheses (properties, attributes, tables), and
what the steps above wrote keeps its plain name. In expressions the name drops its spaces and
brackets (`Coordinationsecondshell`), or is written in backticks. Names that several steps
change on purpose stay as they are and are not warned about: `Color`, `Selection`,
`Transparency`, `Radius`, the structure (`Position`, `Particle Type`, ...) and the color
coding attributes. Without `output=` the default names are OVITO's. `ComputeProperty` and
`GridDifference` keep the meaning of their own `output` argument (the property they write).
Python steps are not warned about, since they write the names they are given.

Every constructor argument is listed with its default in the
[API reference](../reference/api.md) and in `llms.txt`; `help(CommonNeighborAnalysis)` shows
the full docstring.

## Expressions

`ExpressionSelection`, `ComputeProperty` and `ColorCoding` take OVITO-style expressions,
evaluated with NumPy. Property names lose their spaces and other characters a name cannot hold
(`ParticleType`, `ParticleIdentifier`, `SqDispAverage` for "SqDisp (Average)"; `ParticleIndex` is the 0-based row), vector components get a suffix (`Position.Z`, `Velocity.X`,
`Color.R`), and the globals `N`, `Frame`, `CellSize.X`, `CellOrigin.X` and every scalar
attribute are available. Combine conditions with `&`, `|`, `~` and parentheses, not
`and`/`or`/`not` (OVITO's `&&`, `||` and `!` also work, and need no parentheses; equality is `==`); `^` is a power as in OVITO (`Force.X^2`, the same as `Force.X**2`), and
OVITO's conditional `cond ? a : b` works too (`Coordination < 12 ? Position.Z : 0`). A name with
spaces may also be written as it is, in backticks (`` `Displacement Magnitude` > 0.3 ``):

```python
ExpressionSelection('(Position.Z > 10) & (ParticleType == "Cu")')
ComputeProperty("Speed", "sqrt(Velocity.X**2 + Velocity.Y**2 + Velocity.Z**2)")
ColorCoding("Position.Z - CellOrigin.Z", cmap="viridis")
```

Besides `abs`, `sqrt`, `exp`, `log`, `sin`, `cos`, `min` and `max`, an expression can call
NumPy's ufuncs and array functions such as `np.where`, `np.isin`, `np.clip`, `np.unique` and
`np.linalg.norm`, index arrays (`Position[:, 2]`) and use `.T`, `.sum()`, `.astype()` and
similar array attributes. Anything else (other attributes, names starting with `_`, lambdas,
comprehensions) is refused before the expression runs, because expressions also arrive from
session files and from Claude, and plain `eval` would let them reach the rest of Python.

## Selection and deletion

`ExpressionSelection(expression)` selects particles where the expression is true;
`ExpressionSelection(expression, top=5, by="MSD")` keeps only the five of them with the largest
`by` (a property or an expression; `top=-5` the smallest), for example the five fastest Li:
`ExpressionSelection("ParticleType == 'Li'", top=5, by="MSD")` after `MeanSquaredDisplacement`.
`SelectType(types)` selects by type (or another property). `InvertSelection()` and
`ClearSelection()` do what they say. `DeleteSelected()` removes the selected particles.
`Slice(normal, distance, width, inverse, select, miller)` keeps, deletes or selects a slab;
`miller=True` reads `normal` as Miller indices of the cell.
`ExpandSelection(mode, cutoff, num_neighbors, iterations)` grows the selection to the
neighbors of selected particles: within `cutoff` (`mode="cutoff"`), the `num_neighbors`
nearest ones (`"nearest"`) or the bonded ones (`"bonded"`, after `CreateBonds`);
`iterations=2` reaches second neighbors. Results match OVITO's ExpandSelectionModifier.

## Coloring

`ColorCoding(property, cmap, range)` maps a property or expression to a matplotlib
colormap over `range=(lo, hi)` (None: this frame's min and max) and stores the range, so the renderer can draw a legend. `AssignColor(color)` colors
the selected particles.

## Vector arrows

`VectorVis(property, scaling, width, alignment, ...)` draws a per-particle vector property as
arrows: "Force", "Displacement", "Velocity", "Magnetic Moment" or any N x 3 property (an empty
`property` takes the first of these that exists). A scalar property, such as a collinear
magnetic moment, points along z, so spin up and down read as up and down arrows. The options
follow OVITO's vector visual element:

| Option | Meaning |
|---|---|
| `scaling` | Å per unit of the property |
| `width` | shaft diameter in Å; the head is 2.5× as wide and 4.5× the shaft radius long, shrunk for short arrows |
| `alignment` | `"base"` (arrow starts at the atom), `"center"` or `"head"` (arrow ends at the atom) |
| `reverse`, `offset` | flip the arrows; shift them by a vector in Å |
| `color` | one color for every arrow |
| `color_mapping_property`, `cmap`, `color_mapping_interval` | color by `"Magnitude"` (the arrow's length), another property or an expression; the range is shown as the color legend unless a `ColorCoding` already owns it |
| `shading`, `transparency` | `"normal"` (lit 3D) or `"flat"` (solid color); 0 to 1 |
| `only_selected`, `min_length` | arrows of selected particles only; skip arrows shorter than this (Å) |

The modifier stores a style in `data.vectors[property]`; arrows are built from the final
particles when the frame is drawn, so `Slice`, `DeleteSelected` or `Replicate` after it keep
every arrow on its atom. Use one `VectorVis` per property. All three renderers draw them, and
the vector renderer splits each arrow where it passes its atom, so arrows run through atoms in
SVG/PDF output too.

```python
pipe.modifiers.append(VectorVis("Force", scaling=2.0, color_mapping_property="Magnitude"))
pipe.modifiers.append(VectorVis("Magnetic Moment", scaling=0.5, alignment="center", color="crimson"))
```

## Phonon modes

`PhononMode(qpoint, band, amplitude, supercell, arrows, ...)` animates one phonon mode of a
phonopy `band.yaml`/`mesh.yaml`/`qpoints.yaml` or a VASP IBRION=5-8 OUTCAR over one period (the
file's frames), in a commensurate supercell, with arrows that follow the motion (`arrow_mode`: displacement, velocity or the fixed pattern). See
[Phonon modes](phonons.md).

```python
pipe = import_file("band.yaml")
pipe.modifiers.append(PhononMode(qpoint=50, band=3, amplitude=0.3))
```

## Transformations

`AffineTransformation(matrix)` applies a 3×3 or 3×4 matrix to particles and optionally the
cell. `Replicate(n)` tiles the periodic cell. `WrapAtoms()` maps particles back into the cell.
`ComputeProperty(output, expressions)` writes an expression into a new or existing property.

## Neighbors, clusters and displacements

`CoordinationAnalysis(cutoff, bins, partial)` gives the coordination number of
every particle and the radial distribution function as `tables["coordination-rdf"]`, with
partial g(r) per type pair when `partial=True`. When the cutoff reaches past g(r)'s first minimum,
the attributes `CoordinationAnalysis.first_peak` and `.first_peak_height` (position and height of
the first peak), `.first_minimum` and `.first_shell` (the mean number of neighbors closer than the
first minimum, counted from the distances) describe the first shell, per pair with `partial`
(`.first_shell.Na-Cl`: Cl atoms around a Na atom); the `rdf(pipe)` table carries them too.
These come from one frame; `TimeAveraging("table:coordination-rdf")` writes the same values of the
averaged g(r) as `TimeAveraging.first_peak`, ..., `.first_shell` (integrated up to the minimum).
Averaging the g(r) of a trajectory file is fast: when the steps above leave the atoms as they are
and the cutoff is within half the cell, all frames are read in large pieces and counted in one
compiled loop (20000 frames of 200 atoms in about 2 s).
`ClusterAnalysis(cutoff, ...)` groups
particles connected by distances below the cutoff, with size, center of mass, gyration tensor
and unwrapped coordinates as OVITO computes them. `CalculateDisplacements(reference_frame)`
gives each particle's displacement from a reference frame, matched by id.

## Bonds and coordination polyhedra

`CreateBonds(cutoff, mode, pairs)` finds bonds with a uniform cutoff, a VESTA-style pair table
(`mode="pairwise", pairs=[("Ti", "O", 2.4)]`, `*` matches any type, the most specific rows for a
pair decide it, A-B before A-* before *-*, and a fifth item `False` keeps a rule's bonds inside the
cell, `"complete"` also draws the partner atoms beyond the cell edge; see
[bond rules](rendering.md#bond-rules-vesta)) or covalent radii
(`mode="covalent"`, VESTA's default; in a compound metal-metal pairs are left out, so SrTiO3 gets
Ti-O and Sr-O but not Sr-Ti). Bonds are stored once each in `data.bonds`, with periodic
images, so they stay correct across boundaries and through `DeleteSelected`, `Slice`,
`Replicate` and `WrapAtoms`. `EditBonds(add=[(a, b)], remove=[...])` adds or deletes single
bonds by particle identifier; the GUI's bond tool does the same by clicking two atoms.
`CoordinationPolyhedra(center_types)` puts a polyhedron around each center particle, colored
like the center, into `data.surfaces["coordination-polyhedra"]` from the bonds upstream; without any it searches
covalent bonds itself (as `mode="covalent"`), so it also works on the GUI's display bonds. LAMMPS
data files with a Bonds section fill `data.bonds` directly.

```python
pipe.modifiers.append(CreateBonds(mode="pairwise", pairs=[("Ti", "O", 2.4)]))
pipe.modifiers.append(CoordinationPolyhedra(center_types=["Ti"]))
```

## Histograms, binning and reductions

These match OVITO 3.16's Histogram, Spatial Binning and Reduce Property modifiers value for
value. A property is named as in expressions' dotted form: `"Mass"`, `"Position.Z"`,
`"Color.R"`, or a bond property such as `"Topology.A"` with `operate_on="bonds"`.

- `Histogram(property, bins, range, ...)`: `tables["histogram[<property>]"]`, as counts, relative
  frequency or probability density (`normalization`), over the value range or a fixed one;
  `select_elements=True` selects the elements in a value window.
- `SpatialBinning(property, reduction_operation, direction, bins)`: mean, sum, sum per
  volume, min or max of a property in bins along one, two or three cell vectors, for density
  and temperature profiles or 2D maps. 1D results go to `tables["binning"]` (with
  `first_derivative=True` for gradients), 2D and 3D results to `data.grids["binning"]`, where
  `GridSlice` and `CreateIsosurface` can show them. `property=""` counts particles; with
  `"sumvol"` that is the number density.
- `ReduceProperty(property, reduction_operation)`: min, max, sum, nonzero count, mean, median,
  variance, standard deviation, argmin or argmax as the attribute
  `ReduceProperty.particles.Mean.Position.Z` (one per component of a vector property).

```python
pipe.modifiers.append(SpatialBinning("Velocity.X", "mean", direction="Z", bins=40))
pipe.modifiers.append(SpatialBinning("", "sumvol", direction="XY", bins=(64, 64)))
pipe.modifiers.append(ReduceProperty("Potential Energy", "sum"))
```

## Bond networks and local order

- `BondAngleDistribution(bins, cosine_mode, partition)` and
  `BondLengthDistribution(bins, length_cutoff, partition)`: histograms of the angles between
  bonds at each atom and of bond lengths, as `tables["bond-angle-distr"]` and
  `tables["bond-length-distr"]`, identical to OVITO's. `partition` splits them by particle type
  ("Si-O-Si", the middle type at the vertex), particle selection, bond type or bond selection.
  The attributes `BondAngleDistribution.mean`, `.std` and `.count` give the mean angle and its
  spread in degrees from the angles themselves (not the bins), per class when partitioned.
- `FindRings(minimum_ring_size, maximum_ring_size)`: shortest-path ring statistics (Franzblau)
  of the bond network, for amorphous networks, glasses and zeolites:
  `tables["ring-size-histogram"]`, the atoms of every ring in `tables["6-rings"]` and so on,
  and the per-atom 'Ring Count'. Every ring OVITO's Find Rings modifier reports is among
  them; OVITO drops some of the largest rings that differ from another ring of the same size
  only by a smaller ring. A chain that closes only through the periodic boundary (it winds around
  the cell, as in small amorphous cells) is not counted; `periodic_rings=True` keeps it as
  OVITO does, and `FindRings.periodic_rings` says how many were left out.
- `SteinhardtOrderParameters(degrees, num_neighbors, cutoff, average, wl)`: bond-orientational
  order q_l and w_l per atom ('Steinhardt Q6', ...), with the neighbor-averaged form of Lechner
  and Dellago for solid/liquid separation. It runs on the pipeline device and matches freud.

The bond and ring modifiers need bonds upstream (`CreateBonds`, or a file with bonds).

```python
pipe.modifiers.append(CreateBonds(cutoff=2.85))
pipe.modifiers.append(BondAngleDistribution(partition="particle_type"))
pipe.modifiers.append(FindRings(3, 10))
pipe.modifiers.append(SteinhardtOrderParameters((4, 6), average=True))
```

## Symmetry and diffraction

- `SymmetryAnalysis(symprec, angle_tolerance, select_unique)`: space group (Hermann-Mauguin
  symbol and number), Hall symbol, point group and crystal system through spglib
  (installed with ewald), as `SymmetryAnalysis.*` attributes in the Attributes tab,
  and per atom the 'Wyckoff Position' ('4a'), 'Site Symmetry' and 'Equivalent Atom'.
  `select_unique=True` selects one atom per orbit (the asymmetric unit). `symprec` is in
  Angstrom; 0.01 finds the symmetry of relaxed DFT cells.
- `PowderDiffraction(radiation, wavelength, two_theta_min, two_theta_max, two_theta_step, fwhm, eta,
  debye_waller, elements, experimental)`: the powder X-ray (atomic form factors,
  Lorentz-polarization factor) or neutron (coherent scattering lengths) pattern of the cell,
  identical to pymatgen's XRDCalculator and NDCalculator. `tables["diffraction"]` is the
  pattern broadened by a pseudo-Voigt (`fwhm` in degrees, Lorentzian fraction `eta`, maximum
  100) and `tables["diffraction-peaks"]` the reflections with d, h k l and multiplicity, drawn
  as sticks in the Plots tab. `wavelength` takes Angstrom or a name (`"CuKa"`, `"CuKa1"`,
  `"MoKa"`, `"CoKa"`, `"AgKa"`, ...).
- `StructureFactor(method, q_max, q_min, bins, weighting, cutoff, lorch, elements,
  experimental)`: S(q) for liquids, glasses and MD in `tables["structure-factor"]`, by the
  direct sum over the reciprocal lattice of the cell (`"direct"`, exact for the periodic
  configuration), the Fourier transform of g(r) (`"rdf"`, smooth, with the Lorch window) or the
  Debye equation over all pairs (`"debye"`, for clusters and nanoparticles). `weighting="xray"`
  or `"neutron"` gives the Faber-Ziman total S(q) to compare with total-scattering data.
  The direct and Debye results match freud.

`experimental` is a measured pattern, any two-column text file (`.xy`, `.xye`, `.dat`, `.csv`;
headers and comments are skipped). It becomes the 'Experimental' column of the table, drawn as
points under the calculated curve, and the attribute `PowderDiffraction.Rwp` (or
`StructureFactor.Rwp`) is the weighted profile R factor between the two. For numbered LAMMPS
types, `elements={"1": "Si", "2": "O"}` (or `"1=Si, 2=O"` in the GUI) names the elements. A
supercell or MD frame gives the pattern of that configuration, thermal diffuse scattering
included, and `TimeAveraging("table:diffraction")` averages it over a trajectory. The cost grows
with atoms times reflections, about a second for 7000 atoms at Cu K-alpha.

```python
from ewald.modifiers import PowderDiffraction, StructureFactor, SymmetryAnalysis, TimeAveraging

pipe = import_file("CONTCAR")
pipe.modifiers.append(SymmetryAnalysis())
pipe.modifiers.append(PowderDiffraction(wavelength="CuKa", two_theta_max=80, experimental="measured.xy"))
data = pipe.compute()
print(data.attributes["SymmetryAnalysis.space_group"], data.attributes["PowderDiffraction.Rwp"])

md = import_file("dump.melt")
md.modifiers.append(StructureFactor(q_max=12, weighting="neutron"))
md.modifiers.append(TimeAveraging("table:structure-factor"))
```

## Volumetric data

Charge densities and potentials (VASP CHGCAR/CHG/PARCHG/AECCAR, LOCPOT, ELFCAR, Gaussian cube)
load into `data.grids`. `CreateIsosurface(isolevel, property)` draws a surface at `isolevel`
(the mean of |values| when None); `signed=True` adds the negative surface in `negative_color`,
the usual view of spin densities and density differences. `GridSlice(miller, distance)` cuts
an (hkl) plane at a fractional `distance` and maps the values through `cmap`
(`scale="log"` for valence densities), with its own color legend. The same section is a 2D
table too (`data.tables["slice"]`: `u`, `v` in Å and the values in the grid's unit, NaN beyond
one mesh step outside the cell, and the section's corners as the attribute `outline`), so a
view cell draws it as a contour map clipped to the cell's edge: `show(pipe, table="slice")`. `GridDifference(["A/CHGCAR",
"B/CHGCAR"])` subtracts other files' grids, e.g. rho(AB) − rho(A) − rho(B). Surfaces go into
`data.surfaces` and are drawn by every renderer, including vector output.

```python
pipe = import_file("CHGCAR")
pipe.modifiers.append(CreateIsosurface(0.05, transparency=0.3))
pipe.modifiers.append(GridSlice((0, 0, 1), 0.5, scale="log"))
show(pipe, table="slice")   # the same slice as a 2D contour plot
```

## Cavities and pores

`Cavities(probe=1.26, depth=None, separation=None, exclude_selected=False, spacing=0.3,
spheres=True)` finds the cavities of a porous framework (MOF, zeolite, cage) that a guest of
radius `probe` Å fits in (1.26 Å is about N2 or CO2). It computes the clearance, the distance from
each point of a `spacing` Å grid over the cell to the nearest atom surface (Alvarez van der Waals
radii), and cuts the space where a guest centre fits into cavities at its windows, from the widest
point down. A space stays a cavity of its own when its widest clearance rises above the window
leading out of it by at least `depth` (default 1/3) of its height above the probe; windows wider
than `separation` Å always join. A cavity that meets its own periodic image through such a window
is a channel, periodic in one to three directions; the rest are pockets.

It writes `tables["cavities"]` (Label C1, C2, ... widest first; Kind; Periodic Dimensions; Volume,
the Å³ a guest centre reaches, as Zeo++ "accessible volume"; Widest Clearance, the radius of the
largest sphere that fits, refined off the grid; Widest Point), `tables["cavity-windows"]` (the
widest window between each pair of cavities), the attributes `Cavities.count`, `.channels`,
`.volume`, `.void_fraction` and `.largest_clearance`, and the surface `cavities`: a see-through
sphere at each widest point, pockets blue and channels orange (D146). `exclude_selected=True`
leaves the selected atoms out, e.g. guest molecules sitting in the pores. The cell must be
periodic in all three directions and the atom types must be element names.

The rules follow the ones [cavitas](https://github.com/deng-group/cavitas) states for its cavity
engine; the code is EWALD's own (D147). On aluminium fumarate, a one-cell carbon tube, simple
cubic Si and a 2x2x2 supercell the counts and widest clearances match cavitas within 0.01 Å; the
volumes differ by definition. Where windows are nearly as wide as the cavities they join (an
expanded diamond lattice), the depth rule makes one 3D channel where cavitas reports pockets;
`depth=0` splits at every window.

```python
pipe = import_file("MOF.cif")
pipe.add(Cavities(probe=1.6))
data = pipe.compute()
data.tables["cavities"]          # one row per cavity
data.attributes["Cavities.void_fraction"]
```

## Structure identification (ported from OVITO)

These run in the C++ extension and are tested against OVITO 3.16 results.

- `CommonNeighborAnalysis(mode)`: adaptive, interval or fixed-cutoff CNA (FCC, HCP, BCC, ICO).
- `PolyhedralTemplateMatching(...)`: FCC, HCP, BCC, ICO, SC, cubic and hexagonal diamond,
  graphene, with RMSD, orientation, elastic deformation gradient and chemical ordering.

Neither is a melting criterion. In a heating run the share of FCC atoms already falls on thermal
noise far below the melting point (a Cu EAM crystal loses FCC atoms from 800 K and melts near
1600 K); read melting from the volume jump in the log (`show(load_table("log.lammps"), x="Temp",
y="Volume")`) or from `LindemannIndex` (see [Ion transport](#ion-transport)).
- `IdentifyDiamond()`: cubic and hexagonal diamond and their first and second neighbors.
- `AcklandJones()`: bond-angle analysis.
- `ChillPlus(cutoff)`: hexagonal, cubic and interfacial ice and clathrate hydrate.
- `CentroSymmetry(num_neighbors, mode)`: conventional or minimum-weight-matching CSP.
- `VoronoiAnalysis(...)`: atomic volumes, coordination, Voronoi indices, radical
  tessellation with `use_radii=True`, and the face list.
- `WignerSeitzAnalysis(reference_frame)`: vacancies and interstitials, with per-type
  occupancies.
- `AtomicStrain(cutoff, reference_frame)`: von Mises and volumetric strain, deformation
  gradient, Green-Lagrange tensor, D²min, rotation and stretch.
- `ElasticStrain(input_crystal_structure, lattice_constant, axial_ratio)`: atomic elastic
  strain relative to the ideal FCC, HCP, BCC, cubic or hexagonal diamond lattice. An extended
  CNA groups atoms into crystal clusters; each atom's neighbor vectors give the elastic
  deformation gradient ('Elastic Deformation Gradient' with
  `calculate_deformation_gradients=True`), the strain tensor 'Elastic Strain' (Euler-Almansi,
  or Green-Lagrange with `push_strain_tensors_forward=False`) and 'Volumetric Strain'. Stacking
  faults are mapped back to the parent crystal.
- `GrainSegmentation(algorithm, merging_threshold, min_grain_size)`: grains of a
  polycrystal from the lattice orientations of `PolyhedralTemplateMatching(output_orientation=True)`,
  which must come first. `algorithm="auto"` picks the merge threshold itself (reported in the
  attribute `GrainSegmentation.auto_merge_threshold`), `"manual"` uses `merging_threshold` on the
  log merge distance and `"mst"` a minimum spanning tree with a threshold in degrees. Writes
  'Grain' and per-grain colors, and the table 'grains' (size, structure, orientation, center of
  mass, radius); 'grains-merge' and 'grains-log' hold the merge sequence for choosing a
  threshold. `handle_stacking_faults` keeps stacking faults and twins in their parent fcc
  grain; `output_bonds=True` adds the neighbor graph as bonds with 'Disorientation'.
- `IdentifyFCCPlanarFaults()`: after PTM with orientations, classifies hcp atoms in fcc as
  intrinsic stacking fault, coherent twin boundary, multilayer stacking fault or
  indeterminate ('Planar Fault Type', colored like OVITO), with atom counts and estimated
  fault areas in the table 'planar_faults'.

```python
pipe.modifiers.append(PolyhedralTemplateMatching(output_orientation=True,
                                                 output_interatomic_distance=True))
pipe.modifiers.append(GrainSegmentation())
pipe.modifiers.append(IdentifyFCCPlanarFaults())
data = pipe.compute()
print(data.attributes["GrainSegmentation.grain_count"], data.tables["grains"]["Grain Size"])
```

With the optional `ovito` package, `DislocationAnalysis(...)` runs OVITO's dislocation
extraction algorithm (Burgers vectors, line lengths, polylines in `tables["dislocations"]`)
and `OvitoModifier(any_ovito_modifier)` runs any other OVITO modifier inside an ewald pipeline.

## Trajectory analysis

These modifiers read every frame of `start:stop:step` through the modifiers above them, one
frame at a time, cache the result, and show it at every frame. Changing an upstream modifier
recomputes them.

- `MeanSquaredDisplacement(time_per_frame, ...)`: FFT time-origin-averaged MSD, per type,
  unwrapped and matched by id, with the Einstein diffusion coefficient. It also writes the
  particle property `MSD`, each atom's own time-averaged MSD over the lags of `fit_range`, so
  the most mobile atoms can be selected and traced (example below). `fit_range` is a fraction
  of the lags, so runs of different length fit different times; compare runs with
  `fit_time=(t0, t1)` in the units of `time_per_frame`. The attributes
  `MeanSquaredDisplacement.fit_start` and `.fit_end` give the window that was fitted.
  How positions are unwrapped: a LAMMPS dump's image flags `ix iy iz` next to `x y z` shift
  every atom by its own counts, which is exact however far apart the stored frames are;
  `xu yu zu` are taken as they are. Without either, crossings are found by minimum image
  between consecutive frames, which needs atoms to move less than half the box between
  stored frames: for a sparse dump, write `ix iy iz` (`dump ... id type x y z ix iy iz`).
  The same holds for the other steps of this section and of Ion transport.
- `VelocityAutocorrelation(time_per_frame, ...)`: VACF from velocities or differentiated
  positions, with the Green-Kubo diffusion coefficient, and the vibrational density of states
  (`tables["vdos"]`: the VACF's cosine transform, Frequency in THz and Wavenumber in cm⁻¹ with
  `time_per_frame` in ps). `vdos_window` sets how much of the VACF goes in (default: a quarter
  of the averaging window); shorter is smoother and broader. On a 300 K Cu EAM run the TA and
  LA peaks (4.55 and 7.05 THz) sit within 0.1 THz of the harmonic phonon DOS of the same
  potential.
- `TimeAveraging(operate_on)`: average of a table, attribute or property over frames, for
  example the time-averaged g(r) with `"table:coordination-rdf"`.
- `TimeSeries(operate_on)`: attributes as a function of time.
- `GenerateTrajectoryLines(...)`: particle paths drawn as lines, plus path length, net and
  maximum displacement. It traces the particles selected at its first frame; the view colors
  the lines by Time, Frame, step length or a property over a Time window or a trail
  ([Rendering](rendering.md#trajectory-lines-with-a-color-map)).
- `OverlayFrames(transparency=0.7, min_displacement=0.1, start, stop, step)`: every frame of
  the range drawn at once, the current one opaque and the others as see-through copies of the
  atoms that moved more than `min_displacement` Å from where they are now (all NEB images
  behind the one on the timeline, a diffusion hop over an MD window). The copies are appended
  as extra particles with `Transparency` and `Overlay Frame`, so put it last in the pipeline.
  The display bonds are searched on the real atoms only, so the copies are drawn without bonds.
- `UnwrapTrajectories()`: undoes the wrapping at periodic boundaries so paths are continuous
  (OVITO's UnwrapTrajectoriesModifier, same positions). LAMMPS `ix iy iz` image flags are used
  when present; otherwise crossings are followed from frame 0, with checkpoints so a jump to a
  distant frame does not replay the whole run. Bond periodic images follow.
- `FreezeProperty(source_property, destination_property, freeze_at=0)`: the values of a
  property at `freeze_at` copied onto every frame, matched by identifier, e.g. the structure
  type at the start of a run next to the current one.

```python
pipe.modifiers.append(CommonNeighborAnalysis())
pipe.modifiers.append(FreezeProperty("Structure Type", "Initial Structure", freeze_at=0))
pipe.modifiers.append(ExpressionSelection("(InitialStructure == 1) & (StructureType != 1)"))  # fcc atoms that changed
```

```python
pipe.modifiers.append(MeanSquaredDisplacement(time_per_frame=0.002))   # ps per frame
pipe.modifiers.append(CoordinationAnalysis(cutoff=3.0))
pipe.modifiers.append(TimeAveraging("table:coordination-rdf"))
data = pipe.compute(0)
data.attributes["MeanSquaredDisplacement.diffusion_coefficient"]       # Å²/ps (Å²/frame without time_per_frame)
data.units["MeanSquaredDisplacement.diffusion_coefficient"]            # 'Å$^2$/ps': what it is in
data.tables["coordination-rdf[average]"]
```

The paths of the five Li atoms with the largest MSD:

```python
pipe.add(MeanSquaredDisplacement(time_per_frame=0.1))
pipe.add(ExpressionSelection("ParticleType == 'Li'", top=5, by="MSD"))
pipe.add(GenerateTrajectoryLines())          # traces the selected atoms
view(pipe, trajectory_color_by="Time", selection=False)
```

## Combining files

- `LoadTrajectory(file, format=None, type_map=None)`: positions and other per-particle
  properties of every frame of `file` laid onto the pipeline's source, e.g. a LAMMPS data
  file (bonds, charges, molecule ids, type names) plus the dump of the run. The pipeline then
  has the trajectory's frame count. Particles are matched by identifier (else by index); the
  source's type names win, the cell and attributes come from the trajectory, and bonds are
  re-imaged by minimum image.
- `CombineDatasets(file, format=None, type_map=None)`: adds the particles and bonds of another
  file (its frame with the same index), e.g. a solvent box next to a slab. Missing properties
  are zero-filled and clashing identifiers are renumbered.

```python
pipe = import_file("system.data")
pipe.modifiers.append(LoadTrajectory("run.lammpstrj"))
pipe.num_frames   # the dump's frames
```

## Ion transport

Trajectory modifiers for ionic conductors and liquids. They read `start:stop:step` like the
ones above; `time_per_frame` is the time between stored frames in ps (0 reports times in
frames). With `only_selected=True` they use the particles selected at `start`, so put
`SelectType("Li")` above them and pass `only_selected=True` to look at one species (it is off by
default in every modifier, as in OVITO, D55). Frames unevenly spaced in time (a LAMMPS variable
time step) take `frame_times=run_info(pipe).frame_times` instead of `time_per_frame`
([Runs](runs.md)).

- `IonicConductivity(temperature=300, time_per_frame, charges=None, ...)`: conductivity from
  the collective charge displacement (Einstein-Helfand, σ = d/dt ⟨|Σ qᵢ Δrᵢ|²⟩ / 6VkT, in
  S/cm), its Nernst-Einstein estimate from the self terms only, and the Haven ratio
  σ_NE / σ. Charges come from `charges={"Li": 1, "S": -2, ...}`, the `Charge` property, or
  formal oxidation states guessed from the types. `tables["conductivity"]` has the charge MSD
  and its fit.
- `VanHoveCorrelation(times=None, part="self", r_max=6.0)`: self part 4πr²G_s(r, t) (peaks
  at the hop distances) and distinct part G_d(r, t) (g(r) at t = 0) at a few lags.
- `SelfIntermediateScattering(q=None, directions=16)`: F_s(q, t) powder-averaged over q
  directions and every time origin, and the relaxation time where it drops below 1/e. The
  default q is 2π/d for the mean spacing d of the analyzed particles.
- `NonGaussianParameter()`: α₂(t) = 3⟨Δr⁴⟩ / 5⟨Δr²⟩² − 1, zero for Fickian motion and
  peaked at the hopping time scale.
- `LindemannIndex(window=0, cutoff=0.0)`: Berry's pair Lindemann index, the relative
  fluctuation of neighbor distances, per atom and per block of `window` frames
  (`tables["lindemann"]` with the block's mean thermo temperature when a log is loaded). A
  crystal stays below about 0.1 and melting jumps to 0.3: in a Cu EAM heating run (300 to
  2200 K in 200 ps) it goes from 0.11 to 0.36 between 1570 and 1680 K, where the volume jumps,
  while PTM's FCC fraction already falls from 800 K on thermal noise.
- `SiteHopping(sites=None, site_type="", site_radius=0.0, min_stay=0.0)`: assigns each mobile
  ion to a site (its own position at `start`, an array of positions, the atoms of a structure
  file such as the ideal Li sublattice, or `sites="density"`: the maxima of the ions'
  time-averaged density in the run, empty sites included) and records hops
  (`tables["site-hops"]`), residence times, site occupancy with the site positions, per-ion
  `Site Index` and `Hop Count`, the hop rate and the jump diffusion coefficient Σl²/6Nt.
  `site_radius` > 0 counts a hop only once the ion reaches the new site, so rattling across a
  site boundary is not a hop; `min_stay` > 0 (in units of `time_per_frame`) counts it only when
  the ion then stays there that long, so a quick visit and return is not a hop either.

```python
pipe = import_file("XDATCAR")                     # e.g. Li6PS5Cl at 600 K, 2 fs steps
pipe.modifiers.append(IonicConductivity(temperature=600, time_per_frame=0.002,
                                        charges={"Li": 1, "P": 5, "S": -2, "Cl": -1}))
pipe.modifiers.append(SelectType("Li"))
pipe.modifiers.append(SelfIntermediateScattering(time_per_frame=0.002))
pipe.modifiers.append(SiteHopping(sites="density", site_radius=0.8, min_stay=0.2, time_per_frame=0.002))
data = pipe.compute(0)
data.attributes["IonicConductivity.conductivity"]     # S/cm
data.attributes["IonicConductivity.haven_ratio"]
data.attributes["SiteHopping.mean_residence_time"]    # ps
```

## Nudged elastic band

- `NebEnergyProfile(energy="Energy", images=None, spline_points=200)`: energy profile and
  barrier of a NEB band whose images are the frames (a NEB folder, an ASE NEB trajectory, an
  extxyz of images). `images=7` takes the last 7 frames, the final band of an optimizer
  history. The reaction coordinate is the summed 3N-dimensional distance between images
  (minimum image between neighbouring images), as in VTST's nebbarrier.pl and ASE's
  NEBTools, so atoms wrapped differently in each image do not lengthen the path; with `Force` on the frames the profile is
  VTST's cubic spline through the energies with slopes from the force along the improved
  tangent, without forces a natural cubic spline. Writes `tables["NEB"]`,
  `tables["NEB spline"]`, `NebEnergyProfile.Barrier`, `NebEnergyProfile.Reverse Barrier`, `NebEnergyProfile.Reaction Energy`,
  `NebEnergyProfile.Spline Barrier`, `NebEnergyProfile.Saddle Image`, and on each image `NebEnergyProfile.Image`,
  `NebEnergyProfile.Reaction Coordinate`, `NebEnergyProfile.Relative Energy`.

```python
pipe = import_file("neb.traj")                         # ASE NEB: every optimizer step, 7 images each
pipe.modifiers.append(NebEnergyProfile(images=7))
pipe.compute(-1).attributes["NebEnergyProfile.Spline Barrier"]
```

## Volumetric data

These work on the `VoxelGrid`s in `data.grids` that the CHGCAR, LOCPOT, ELFCAR and cube
readers produce (see the README's volumetric section).

- `CreateIsosurface(isolevel, property="Charge Density", signed=False, ...)`: VESTA-style
  isosurface, with a second surface at `-isolevel` when `signed=True`.
- `GridSlice(miller=(0, 0, 1), distance=0.5, ...)`: colour-mapped cross-section on a lattice
  plane, linear or log scale.
- `GridDifference(subtract=[...])`: subtract the grids of other files, for example the
  charge-density difference rho_AB - rho_A - rho_B.

```python
pipe = import_file("AB/CHGCAR")
pipe.modifiers.append(GridDifference(["A/CHGCAR", "B/CHGCAR"]))
pipe.modifiers.append(CreateIsosurface(0.002, signed=True))
```

## PLUMED collective variables (ewald-plumed plugin)

With the [ewald-plumed plugin](plumed.md) installed (`Plumed` also needs the PLUMED library):

- `Plumed(input, start, stop, step, time_per_frame, temperature, ...)`: runs a `plumed.dat`
  (text or path) over the trajectory through PLUMED's MD-engine interface; every value becomes
  the attribute `Plumed.<name>`, per-atom vectors the property `Plumed <label>`, the series
  `tables["plumed"]`.
- `LoadColvar(file, align="index"|"time", stride, offset, ...)`: an existing COLVAR as
  attributes `Colvar.<field>` aligned to the frames.
- `FreeEnergySurface(hills, bins, ranges, up_to_frame=False)`: the metadynamics FES from a
  HILLS file, as `plumed sum_hills` computes it, in `tables["fes"]`.

```python
pipe.modifiers.append(Plumed("d: DISTANCE ATOMS=1,2\nphi: TORSION ATOMS=5,7,9,15", time_per_frame=0.1))
pipe.modifiers.append(FreeEnergySurface("HILLS", bins=(60, 60)))
```

## Python

`PythonScript(source)` runs `modify(frame, data)` from code kept as text, which the GUI edits
in place and which can be saved with a session. Any plain function `f(frame, data)` appended
to `pipe.modifiers` becomes a `PythonModifier`. To write a reusable modifier class, see
[Modifier plugins](../plugins/modifiers.md).
