# File formats

`import_file(path)` detects the format from the file name and the first lines of the file.
Pass `format=` to force one. Wildcards read a numbered series as one trajectory
(`import_file("dump.*.lammpstrj")`), and the native readers read `.gz`, `.bz2` and `.xz`
files directly.

`frames=` keeps some of the frames, as ASE's `index=` does: `load("dump.lammpstrj",
frames="::10")` every tenth frame, `frames="100:"` from frame 100 on, `frames=-1` the last
one, `frames=[0, 50, 99]` those. The pipeline then counts only the frames kept (its frame 0 is
the first one), sessions and the notebook's `load(...)` line keep the selection, and an open
slice (`"::10"`) follows frames a running simulation adds. A phonon `band.yaml` keeps its own
`frames=` (frames per period).

### Several files as one trajectory

A wildcard is expanded in natural order, so `dump.200` comes before `dump.1000` and `run10/`
after `run2/`. A list reads the files in the order given:

```python
pipe = load(["run1/dump.lammpstrj", "run2/dump.lammpstrj"])   # a restarted LAMMPS run
pipe = load("run*/dump.lammpstrj")                            # the same, run1, run2, ..., run10
pipe.source.segments   # [(file, frames used, frames in the file), ...]
```

By default (`join="timestep"`) the files are segments of one run: when a later file starts at a
Timestep an earlier one already reached (LAMMPS restarted from the last restart file), the later
file wins from that step on and the frames the earlier file wrote after it are dropped, so the
steps only go up. A file that is covered completely by a later one is left out with a warning.
Files that all start at the same step (independent runs, NEB replicas) and formats whose steps
start again in every run (XDATCAR, OUTCAR, vasprun.xml) are appended as they are.
One LAMMPS dump that a restarted run appended to (`dump_modify append yes`) is joined the same
way: where the Timestep goes back inside the file, the run after it wins from its first step on,
and `pipe.source.restarts` lists those places as `(file, frame, Timestep)`. A step counter that
goes back to or below the first step of the run before it (`reset_timestep 0` after a
minimization) starts a new count instead, so both parts are kept. To change that, pass
`join="restart"` (every step going back inside a file is a restart, also a rerun from step 0) or
`join="files"` (join on Timestep only between files, never inside one). The steps come from the index
the reader builds anyway (on SSH from the same remote `grep`), so this costs nothing extra.
`join="concat"` always keeps every frame of every file. Per-step tables (`Steps`) next to each file
(log.lammps, OSZICAR) are joined on the step the same way, the later run winning. Lists work for
remote paths, sessions and live reload too: a restart folder that appears later replaces the
frames it overlaps.
In the app, choose several data files in File › Open (or drop them on the window): a dialog lists
them in natural order; drag them (or use Move up/down, Alt+Up/Down) into the order to read them,
pick how to join them (on Timestep, every step back a restart, only between files, or keep every
frame), and Open makes the same `load([...], join=...)`
cell. The status bar says how many frames of earlier runs a later one replaced.

| Format | Reader | Notes |
|---|---|---|
| LAMMPS text dump (`dump atom/custom`) | native, lazy | orthogonal, `xy xz yz` and general (`abc origin`) triclinic boxes; `x`/`xu`/`xs`/`xsu`; `c_x[1] c_x[2]` become one vector property; `dump_modify units/time yes`; a partial last frame is skipped with a warning |
| LAMMPS data file | native | styles atomic, charge, bond/angle/molecular, full, sphere, dipole (from `Atoms # style`, inferred, or `atom_style=`); type names from `Atom Type Labels` or `Masses` comments; velocities, image flags, bonds in `data.bonds` |
| VASP XDATCAR | native, lazy | fixed and variable cell (NpT), VASP 6.4 `Si/hash` species labels, VASP 4 style blank lines between configurations |
| VASP POSCAR/CONTCAR | ASE | VASP 4 and 5, selective dynamics, CONTCAR velocities (`Velocity`, Å/fs) |
| VASP OUTCAR | native, lazy | every ionic step: `Force`, `Magnetic Moment` (collinear, or N x 3 non-collinear), energies, stress, pressure, magnetization, MD temperature (see [Simulation results](#simulation-results)); a partial last step is skipped with a warning |
| VASP OUTCAR of a phonon run (IBRION = 5-8) | built in (`vasp-phonon`) | Gamma-point phonon modes, animated by `PhononMode` (see [Phonon modes](phonons.md)) |
| phonopy `band.yaml`, `mesh.yaml`, `qpoints.yaml` (built in, `phonopy-yaml`); `phonopy.yaml` + `FORCE_SETS` (ewald-phonopy plugin) | built in / plugin | phonon modes with eigenvectors, band structure as the table "Phonon Bands" (see [Phonon modes](phonons.md)) |
| VASP vasprun.xml | native, lazy | every ionic step: cell, `Force`, energies, stress; a running job's open last step is skipped with a warning; total and projected DOS, bands and band projections as `data.attributes["Electronic Structure"]` and the tables "DOS" and "Bands" (see [DOS and band structure](electronic.md)) |
| VASP CHGCAR/LOCPOT/ELFCAR, Gaussian cube | native | atoms plus a grid in `data.grids` |
| VASP 6 `vaspout.h5` | native, lazy, needs `h5py` | every ionic step from `/intermediate/ion_dynamics` (the final structure when there is no history): cell with `scale`, `Force`, `Velocity` (Å/fs), `Magnetic Moment` (summed over orbitals, N x 3 non-collinear), energies, `Stress`, `Pressure`; the local potential (`WRT_POTENTIAL`/`LVTOT`) as `data.grids["potential"]` of the last frame; DOS, PDOS and bands (also KPOINTS_OPT) as for vasprun.xml |
| VASP 6 `vaspwave.h5` | native, needs `h5py` | `LCHARGH5` charge density as `data.grids["charge-density"]` (divided by the cell volume like a CHGCAR, e/Å³, plus `Magnetization`); the structure comes from `vaspout.h5` next to it or `structure=` |
| XYZ, extended XYZ (`*.xyz`, `*.extxyz`) | native, lazy | frames indexed by their atom-count lines and parsed on demand; the atom table goes through the same parallel numba parser as LAMMPS dumps and the rest through ASE's extxyz code, so the result is identical to `ase.io.read`: `Lattice=`, `Properties=`, `pbc=`, per-frame info (attributes), `forces` (`Force`), `energy` (`Energy`); a partial last frame is skipped with a warning |
| XCrySDen XSF/AXSF (`*.xsf`, `*.axsf`) | native, lazy | `CRYSTAL`/`SLAB`/`POLYMER`/`MOLECULE`, `ANIMSTEPS` trajectories with fixed or variable cell, forces (`Force`), every `DATAGRID_3D` as a property of `data.grids["xsf"]` (Quantum ESPRESSO `pp.x`, VESTA); the repeated end points of XSF's general grid are dropped for periodic axes |
| H5MD (`*.h5md`, `*.h5`) | native, lazy, needs `h5py` | LAMMPS `dump h5md`, MDAnalysis, ESPResSo; fixed or time-dependent box, `velocity`, `force`, `image`, `id`, `charge`, `mass`, scalar `/observables` as attributes; species names from string species, `/parameters/vmd_structure` or `type_map=`; `nm` converted to Å; `group=` picks a particle group |
| MDTraj / OpenMM HDF5 (`*.h5`) | native, lazy, needs `h5py` | OpenMM `HDF5Reporter`, `mdtraj.save_hdf5`: elements, residues (`Molecule Identifier`) and bonds from the JSON topology, cell from lengths and angles, `Velocity` (Å/fs), `Time` (ps), `Kinetic Energy`/`Potential Energy` (eV), `Temperature` |
| GROMACS XTC/TRR, DCD, AMBER NetCDF | MDAnalysis, lazy, needs `MDAnalysis` | atom types from `topology=` (`.gro`, `.pdb`, `.tpr`, `.psf`, LAMMPS `.data`, ...) or a file with the same stem, or `conf.gro`/`topol.tpr` next to it; type "X" without one; TRR velocities in Å/ps |
| ASE database (`*.db`, `.json`) | ASE, lazy | one row per frame; `selection="natoms<100,relaxed=1"` is an `ase db` query; key-value pairs, `Row Id`, `Unique Id` become attributes |
| ASE trajectory (`*.traj`) | ASE, lazy | written by ASE optimizers and MD |
| NumPy archive (`*.npz`) | native | `positions` (frames, atoms, 3; also `coords`, `pos`), `types` (or `symbols`, or atomic `numbers`), optional `cell` (3, 3 or one per frame; also `box`, `lattice`), `pbc`, `origin`; every other (frames, atoms[, k]) array becomes a property and every (frames,) array an attribute (`forces` → `Force`, `energies` → `Energy`); found by its `positions` array, so other `.npz` files are left alone; pickled (object) arrays are refused; written back in the same layout |
| OPTIMADE databases (`optimade:mp/mp-149`) | built in | structures of Materials Project, COD, OQMD, Alexandria, NOMAD, Materials Cloud, JARVIS and other OPTIMADE servers, no key; see [Structure databases](#structure-databases-optimade) |
| NEB runs (VASP folder `00 .. NN`, LAMMPS `neb`) | native | one frame per image, energies per image; see [NEB runs](#neb-runs) |
| CIF | ASE | every data block is a frame |
| others | ASE | anything `ase.io.read` understands, with `format=` set to the ASE name |

`ewald plugins` prints every reader and writer with its file-name patterns. The HDF5 formats
(h5py) work in every install; the MDAnalysis formats need the `formats` extra:
`pip install "ewald[formats]"`.

### HDF5 files

Several `*.h5` formats share the extension; ewald looks inside the file to pick the reader:
`vaspout.h5`/`vaspwave.h5` by their VASP groups, MDTraj files by `/coordinates` and the
"Pande" convention, H5MD by its `/h5md` group. Other simulation codes that write HDF5 (or
netCDF-4, which is HDF5 underneath), and where they stand in ewald:

| Code | HDF5 output | In ewald |
|---|---|---|
| VASP 6 | `vaspout.h5` (structures, forces, energies, DOS, bands, ...), `vaspwave.h5` (charge, wavefunctions) | read (structures, energies, potential, charge) |
| LAMMPS, ESPResSo, MDAnalysis, pyiron | H5MD | read and written |
| GROMACS 2026 | H5MD from `gmx mdrun` (experimental) | the H5MD reader; not tried on GROMACS output yet |
| OpenMM, MDTraj | MDTraj HDF5 (`HDF5Reporter`) | read |
| Quantum ESPRESSO (built with HDF5) | `charge-density.hdf5`, `wfc*.hdf5` in `prefix.save` (G-space) | not yet |
| ABINIT | netCDF-4 `*_HIST.nc`, `*_DEN.nc`, `*_GSR.nc` | not yet |
| phonopy, phono3py | `band.hdf5`, `mesh.hdf5`, `kappa-*.hdf5` | not yet |
| BerkeleyGW, QMCPACK, FLEUR, PySCF (chkfile), DeePMD-kit/dpdata | HDF5 | not planned |

"Lazy" means the file is indexed once and each frame is read when it is needed, so a
multi-gigabyte trajectory opens immediately and uses memory for the frames in the cache only.
The frame index of a LAMMPS dump, XDATCAR or extended XYZ file of 32 MB or more is kept on disk
(in the cache folder, `EWALD_CACHE_DIR`), also for files on another machine, so opening the file
again skips the scan; a file a running simulation has appended to since is scanned only from
its old last frame on. `EWALD_INDEX_CACHE=0` turns this off.

## Structure databases (OPTIMADE)

Crystal structures of [OPTIMADE](https://www.optimade.org) databases open by address, with no
account or API key:

```python
from ewald import load
from ewald.optimade import search

pipe = load("optimade:mp/mp-149")       # Materials Project, Si
pipe = load("optimade:cod/1000041")     # Crystallography Open Database
pipe = load("optimade:oqmd?Li-P-S")     # every Li-P-S structure it finds, one frame each (limit=50)

search("LiFePO4", db="mp")              # hits with .uri, .formula, .nsites
search("Li P S", db="alexandria")       # structures that contain Li, P and S
search('elements HAS ALL "Si","O" AND nsites<=6', db="cod")   # an OPTIMADE filter as it is
```

| Address | Opens |
|---|---|
| `optimade:DB/ID` | one structure, by the database's own id (it may hold slashes) |
| `optimade:DB?QUERY` | every structure the query finds, one frame each (`limit=50`) |
| `optimade:ID` | `ID` in the default database (Preferences › OPTIMADE) |

`load("optimade:DB", filter='...')` sends an OPTIMADE filter as it is. A query is a formula
(`LiFePO4`, `Ca(OH)2`), a chemical system with exactly those elements (`Li-P-S`), elements a
structure must contain (`Li P S` or `Li,P,S`), or an OPTIMADE filter (anything with `=`, `<`, `>`
or a keyword such as `HAS`, `AND`).

| Name | Database |
|---|---|
| `mp` | Materials Project |
| `cod`, `tcod` | Crystallography Open Database, Theoretical COD |
| `oqmd` | Open Quantum Materials Database |
| `alexandria`, `alexandria-pbesol` | Alexandria (PBE, PBEsol) |
| `nomad` | NOMAD |
| `mc3d`, `mc2d` | Materials Cloud three- and two-dimensional crystals |
| `jarvis` | JARVIS-DFT |
| `odbx` | open database of xtals |

Add others under Preferences › OPTIMADE › Extra databases, one `name = base URL` per line (the
URL without `/v1`), e.g. `mylab = https://optimade.mylab.org`; `ewald optimade databases` lists
them all and `ewald optimade search Li-P-S --db mp [--json]` searches from a shell. Downloads
use the operating system's certificate store, so a network that re-signs HTTPS works too.

A frame holds positions, elements and the cell. A direction that is not periodic (a molecule, a
slab) gets a box around the atoms with 10 Å of vacuum and is non-periodic. A partly occupied site
shows its majority element and gets the particle property `Occupancy`; site names that are not
plain elements (`Fe1`, mixed sites) are kept as `Species`. `attributes["OPTIMADE"]` holds the
database, id, address and the formulas the server gives.

The OPTIMADE button on the activity bar opens a side bar: pick a database, type a query, then
double-click a hit to open it, **Insert cell** to add `pipe = load("optimade:...")` to the
notebook, or **Open all** for every hit as frames. The AI gets the read-only tool
`optimade_search` ([What the AI may do](ai-permissions.md)). All of this was the `ewald-optimade`
plugin until 2026-10-28; it is the built-in plugin group "optimade" now, which
`ewald plugins --disable optimade` (or the Plugins side bar) switches off. With an older
`ewald-optimade` still installed, `ewald plugins` says to uninstall it; its code is not loaded.
For band structures, DOS and charge densities of Materials Project entries, use the `ewald-mp`
plugin ([Plugins](../plugins/index.md)).

## Simulation results

Energies, temperature, pressure and the other per-step numbers a code writes become frame
attributes, matched to frames by `Timestep` = step, and the whole series is the table
`data.tables["Steps"]`, which the GUI's Plots tab draws with a marker at the current frame.

| Source | Found how | Attributes |
|---|---|---|
| OUTCAR, vasprun.xml, vaspout.h5 | carried by the file | `Energy` (energy(sigma→0), eV), `Free Energy` (TOTEN), `Pressure` (external pressure, kB), `Stress` (xx yy zz yz xz xy, eV/Å³, ASE's sign), `Magnetization` (μB, OUTCAR); MD: `Temperature` (K), `Kinetic Energy`, `Total Energy` |
| OSZICAR | next to an XDATCAR | `Energy` (E0), `Free Energy` (F), `Magnetization` (mag, \|m\| when non-collinear); MD: `Temperature`, `Total Energy` (E), `Kinetic Energy` (EK), `Nose Potential` (SP), `Nose Kinetic` (SK) |
| log.lammps | next to a LAMMPS dump | every `thermo_style` column under its log name (`Temp`, `PotEng`, `Press`, `c_myT`, ...), in the run's units |

VASP frames from OUTCAR, vasprun.xml, vaspout.h5 and XDATCAR all count ionic steps from 1, as OSZICAR
does. A LAMMPS log may hold several runs with different `thermo_style` columns: they are
joined by `Step`, a column a run does not print is missing for its frames, and the step two
runs share keeps the values of both. Frames whose timestep the log does not print (dump
every 10 steps, thermo every 100) get the table but no attributes. One-line thermo output and
`thermo_style multi` blocks (with `CPU` from the block header) and YAML thermo output
(`thermo_modify line yaml`) are read; logs without a `Step` column are not.

```python
pipe = import_file("XDATCAR")                          # OSZICAR in the same folder is picked up
pipe = import_file("dump.lammpstrj", thermo="../log.lammps")   # or a list of logs; thermo=None turns it off
data = pipe.compute(10)
data.attributes["Temp"], data.attributes["PotEng"]
pipe.source.thermo.table["Step"], pipe.source.thermo.table["Press"]   # the whole series (numpy arrays)

from ewald.io import read_lammps_log, read_oszicar     # the parsers alone, as {column: array}
```

A file with no structure in it opens with `load_table` instead of `load`: a LAMMPS log or OSZICAR
on its own, or a plain text table (columns of numbers separated by spaces or commas, named by a
header line or by the last `#` comment with one word per column, such as PLUMED's
`#! FIELDS time phi psi`). It returns a `Table`, which `show` plots like an analysis result.
`load` on such a file stops with an error that names `load_table` and the columns it found.

```python
t = load_table("log.lammps")        # or "OSZICAR", "COLVAR", "runs.csv", "fes.dat"
show(t, y="Temp")                   # the first column is x
t["PotEng"].mean(), t.columns
```

A LAMMPS log or OSZICAR gets a `Time` column (ps) in front when the run's input files give the
MD time step (`timestep` and `units` in the log, POTIM in the INCAR next to the OSZICAR), so the
plot runs against time; a log that prints its own time keeps it. `check_run(t)` checks such a
table for equilibration (see [Runs](runs.md)). Plugins add formats with `@table_reader`
([Reader plugins](../plugins/readers.md)).

OUTCAR and vasprun.xml are indexed by searching only for the lines that matter, so a large
OUTCAR opens about three times faster than with ASE and holds one ionic step in memory at a
time; over SSH the search runs as `grep` on the host. What the search of an OUTCAR of 32 MB or
more found is kept in the cache folder, so opening it again does not search it, and one VASP has
written more steps to is searched only from there. A vasprun.xml of that size keeps its search
the same way (its ionic steps, energies, stress and where the DOS and bands start); one VASP has
written more to is searched again in full (`EWALD_INDEX_CACHE=0` turns both off). `format="vasp-out"` / `"vasp-xml"`
still use ASE's readers.

## NEB runs

A nudged elastic band run opens as a trajectory with one frame per image (`Timestep` = image
number), and the pipeline starts with `UnwrapTrajectories`, `NebEnergyProfile`, which gives the
energy profile and barrier ([Modifiers](modifiers.md#nudged-elastic-band)), and `OverlayFrames`,
which draws every other image see-through behind the current one, so the moving atoms show their
whole path. VASP writes each image wrapped into the cell on its own, so an atom on a cell face
sits at x = 0 in one CONTCAR and at x = L in the next; `UnwrapTrajectories` follows every atom
from image 00 by the minimum image, and the band plays without atoms jumping across the cell.
The reaction coordinate uses the minimum image either way.

| Layout | Open with | Each image | Energies |
|---|---|---|---|
| VASP (VTST) folder with `00`, `01`, ..., `NN` | `import_file("neb/")` | OUTCAR (last ionic step, with forces), else CONTCAR, else POSCAR | `Energy` from the OUTCAR; an endpoint with an OUTCAR and a POSCAR takes its atoms from the POSCAR (what the NEB used; the OUTCAR may be a separate relaxation), its energy from the OUTCAR; endpoints with only a POSCAR have none unless `energies=` gives them |
| LAMMPS `neb` run folder | `import_file("run/")` | last frame of the replica's dump (`dump ... dump.neb.$u`) | `PE1 .. PEN` of the last row of the master `log.lammps` NEB table |
| one file per image | `import_file("dump.neb.*", format="neb")` | last frame of each file (`frame=` picks another), natural order | from each file, or `log=` names the LAMMPS log |

```python
pipe = import_file("neb")                              # VASP NEB folder
data = pipe.compute(0)
data.attributes["NebEnergyProfile.Barrier"], data.attributes["NebEnergyProfile.Reverse Barrier"]   # eV, from the images
data.tables["NEB"]                                     # Reaction Coordinate, Energy, Tangent Force, Image, Frame
pipe = import_file("neb", energies=[-120.31, None, None, None, -120.12])  # endpoint energies by hand (None: from file)
```

In a notebook, `pipe = load("neb")` does the same. In the GUI, File › Open from › NEB folder opens
either folder layout and shows the profile in the Plots tab; dropping the folder on the window
does too. Opening one image on its own (`03/OUTCAR`, `dump.neb.3`) asks whether to open the
whole band instead. Remote NEB folders open the same way (`load("hpc:/scratch/neb")`, or
Open as NEB run on a folder in the Remotes side bar): OUTCARs and dumps are read in place over
SFTP, POSCAR/CONTCAR are downloaded to the cache.

## Reader options

Keyword arguments to `import_file` go to the reader:

```python
import_file("dump.lammpstrj", type_map={1: "Cu", 2: "Zr"})     # LAMMPS numeric types to elements
import_file("system.data", atom_style="full")                  # data file without an Atoms # style hint
import_file("structure.data", format="lammps-data-ase")        # use ASE's LAMMPS data reader instead
import_file("md.xtc", topology="conf.gro")                     # GROMACS: atom types from the topology
import_file("lammps.h5", type_map={1: "Cu", 2: "Zr"})          # H5MD with numeric species
import_file("train.db", selection="energy<-3")                 # rows of an ASE database
import_file("run.xyz", format="ase")                           # ASE's own reader instead of the native one
```

LAMMPS values stay in the file's unit style: ewald never converts them. The frames' `Units`
attribute names the style, from the dump's `ITEM: UNITS` (`dump_modify units yes`) or from
`load(path, units="real")` for a dump or data file that does not say (one of `lj`, `real`,
`metal`, `si`, `cgs`, `electron`, `micro`, `nano`). It labels the results: with `units="real"`
energies are labeled kcal/mol, with `units="nano"` lengths nm, and without a style ewald labels
Angstrom and eV as for VASP. See [units of results](notebooks.md#units-of-results).

## Property names

Readers name properties as OVITO does: `Position`, `Particle Type`, `Particle Identifier`,
`Velocity`, `Force`, `Charge`, `Mass`, and so on. `data.summary()` lists what a file produced.

## Writing files

`export_file(source, path)` writes a `DataCollection`, a list of them or a pipeline's frames
(after its modifiers). The writer follows the file name, or `format=` names one (or an ASE
format). Pipeline frames are computed and written one at a time, so exporting a long
trajectory to extxyz, H5MD or XTC never holds it in memory. A missing folder in `path` is
created (and removed again if writing fails).

```python
from ewald.io import export_file

export_file(pipe, "traj.extxyz", frames=range(0, 100, 10))   # every 10th frame
export_file(pipe, "md.h5md")                                 # H5MD, streamed
export_file(pipe, "md.xtc")                                  # GROMACS XTC (MDAnalysis)
export_file(pipe, "CONTCAR", frames=[-1])                    # last frame as a POSCAR
export_file(pipe.compute(0), "cu.data", atom_style="atomic") # LAMMPS data file
export_file(pipe, "out.lammpstrj", columns=("id", "type", "x", "y", "z"))
export_file(data, "rho.xsf")                                 # structure and its grid
```

| Writer | File names | Frames | Notes |
|---|---|---|---|
| `poscar` (`vasp`) | `POSCAR*`, `CONTCAR*`, `*.vasp` | one | species grouped in order of first appearance, `Direct`; `sort=False` keeps the atom order |
| `xdatcar` | `XDATCAR*` | many | through ASE |
| `lammps-data` | `*.data`, `*.lmp` | one | `atom_style` `atomic`, `charge` (default when there is a `Charge`), `molecular`, `full`; type names as `Masses` comments, so ewald and OVITO read them back; `Velocities`; a cell not in LAMMPS' lower-triangular form is rotated rigidly |
| `lammps-dump` | `*.lammpstrj`, `*.dump` | many | `columns=` |
| `extxyz` | `*.extxyz`, `*.xyz` | many | every numeric property, `Force` as `forces`, `Energy` and scalar attributes in the comment line; `columns=` limits the properties |
| `cif` | `*.cif` | many | through ASE |
| `xsf` | `*.xsf`, `*.axsf` | many | `ANIMSTEPS` for a trajectory; the first frame's grid as `DATAGRID_3D` (`grid=`, `property=`) |
| `h5md` | `*.h5md`, `*.h5` | many | position, species with names, box, other numeric properties and scalar attributes as observables; `group=` (default `all`, use `trajectory` for MDAnalysis), `compression=` |
| `md-trajectory` (`xtc`, `trr`, `dcd`) | `*.xtc`, `*.trr`, `*.dcd` | many | lower-triangular box (rotated rigidly when needed); TRR also velocities and forces |
| `ase-db` | `*.db` | many | one row per frame, scalar attributes as key-value pairs |
| `ase-traj` | `*.traj` | many | with `Energy` and `Force` |
| `cube`, `vasp-volumetric` (`chgcar`) | `*.cube`, `CHGCAR*`, `LOCPOT*` | one | one grid property (`property=`, `grid=`) |
| `ase` | any other `format=` | many | `ase.io.write` |

One-frame formats raise an error when given several frames; pass `frames=[i]`. The GUI's
File › Export › Data lists the same writers and asks whether to write the current frame or the
whole trajectory. A [writer plugin](../plugins/writers.md) adds a format.

## Files on an SSH host

Any path can be on another machine, written like `scp` or as a URL (no extra needed):
`import_file("cluster:/scratch/me/run1/dump.lammpstrj")`, `"me@login.hpc.edu:run1/XDATCAR"`
(relative to the remote home) or `"ssh://me@login.hpc.edu:2222/scratch/me/dump.*.lammpstrj"`.
In the GUI, File › Open from › Remote file (SSH)… browses the remote folders.

### Saved remote computers

Like the session list of an SSH terminal app, a remote computer can be saved once under a
short name, and the name then works as the host everywhere:

```python
from ewald.io import profiles
profiles.save(profiles.Profile("nurion", host="nurion.ksc.re.kr", user="me", auth="key",
                               key_file="~/.ssh/id_ed25519", jump="", folder="/scratch/me"),
              passphrase="...")            # optional; goes to the OS keychain
pipe = import_file("nurion:/scratch/me/run3/dump.lammpstrj")
```

A profile has a host (host name, IP or `~/.ssh/config` alias), user, port, login (*agent /
default keys*, *key file* or *password*), a jump host (another profile, an alias or
`user@host:port`, like `ProxyJump`), a start folder for the file browser, bookmarks and a note.
Profiles are kept in `remote_profiles.json` in the config folder without any secret. A password
or key passphrase you choose to save goes to the OS keychain (macOS Keychain, Windows Credential
Manager, Secret Service/KWallet), or, where there is none, to `credentials.json` readable only by
you; it never goes into settings, sessions or notebooks, which keep only `nurion:/path`.
One-time codes are always asked. If a saved password is refused you are asked for it.

In the GUI the Remotes side bar (activity bar, or Window › Remotes, Ctrl+Alt+R) lists
the profiles and the `~/.ssh/config` hosts not saved yet (right-click › Save as profile), with
+ New, Edit, Test connection, Duplicate and Delete. Below it a file browser opens the start
folder of the picked computer: double-click opens a file in place (streamed or cached, as
below), the ★ button bookmarks a folder, the drop-down holds bookmarks and recent files, and a
file's right-click menu offers Download and open local copy, Download to…, Copy path and Copy
Python (`pipe = load("nurion:/…")`) for a notebook cell; a folder's right-click menu has Open as
NEB run ([NEB runs](#neb-runs)). The same works from a terminal:

```bash
ewald remote add nurion --host nurion.ksc.re.kr --user me --key ~/.ssh/id_ed25519 --passphrase
ewald remote add lab --host 10.0.0.5 --user me --password --jump nurion   # asks, saves in the keychain
ewald remote list                 # profiles and unsaved ~/.ssh/config hosts
ewald remote test nurion          # connect and print the remote home
ewald remote ls nurion            # the start folder; or nurion:/scratch/me/run3
ewald remote get nurion:/scratch/me/run3/vasprun.xml .   # a local copy for analysis
ewald remote remove lab           # also forgets its saved password
```

Connections follow `~/.ssh/config` (HostName, User, Port, IdentityFile, IdentitiesOnly,
ProxyJump, ProxyCommand, UserKnownHostsFile, StrictHostKeyChecking), the SSH agent and your
keys, and host keys are checked against `known_hosts`. If key login fails, ewald asks for the
password or one-time code; only a saved profile keeps a password, in the keychain. LAMMPS dumps, LAMMPS data files, XDATCARs, OUTCARs and
vasprun.xml files are read in place, frame by frame (a dump is indexed with `grep -b` on the host), so a large
trajectory is not copied. Other formats, including plugin formats, are downloaded once into a
local cache (`ewald.io.remote.cache_dir()`, `EWALD_CACHE_DIR` overrides) and reused while the
remote file is unchanged. Host aliases need at least two characters, so `C:\data` stays local.

## Opening big files again

A LAMMPS dump, XDATCAR or extended XYZ file is scanned once when it opens, for where each frame
starts (about 4-8 s per GB). For local files of 32 MB and more that index is kept in the cache
folder (`index/` next to the remote-file cache; `EWALD_CACHE_DIR` moves both), so opening the same
file again skips the scan: a 40,000-frame XDATCAR of 340 MB opened in 3.9 s the first time and in
0.02 s after that. The index counts only while the file keeps its size and modification time; a run
that appends frames, or any other change, makes ewald scan it again. `EWALD_INDEX_CACHE=0` turns
it off, and deleting the folder (`ewald.io.index_cache.clear()`) is always safe.

## Runs that are still writing

A LAMMPS dump, XDATCAR, OUTCAR, vasprun.xml, extxyz or H5MD file, or a VASP NEB folder, can be
opened while the simulation is still writing it, locally or over SSH. `pipe.refresh()` looks for frames appended since the file was
opened (or last refreshed), reads only the new bytes (on an SSH host `tail -c | grep -b` runs
there), drops cached frames that may have changed and returns how many frames were added.
A half-written last frame is left out until it is complete, a file that shrank (a new run
overwrote it) is indexed again, and a wildcard such as `dump.*.lammpstrj` also picks up files
that appeared. Per-step tables (`Steps`) next to the trajectory (log.lammps, OSZICAR) are read again too.
Compressed files are not followed. A vasprun.xml is indexed again from the start when it grew
(its structure has no cheap resume point), so the DOS and bands appear on every frame once
VASP writes them at the end of the run.

```python
pipe = import_file("cluster:/scratch/me/run1/dump.lammpstrj")
...
if pipe.refresh():               # new frames since the last look
    data = pipe.compute(-1)      # the newest one
```

The GUI does this by itself every two seconds (Preferences › General › Live reload, and
File › Live reload for the current session): the timeline grows, and if it was on the last
frame it moves on to the newest one, as in OVITO and VMD.

## Calculations that have not finished

A file of a calculation that is still running, or was killed (queue time limit, a crash), is
read up to the last complete step: the half-written step at the end is left out, and the
reader says what is missing instead of failing.

| File | Read | Said |
| --- | --- | --- |
| vasprun.xml | every finished ionic step; before the first one, the initial structure | no `</modeling>`; DOS and bands "not written yet" or "cut short" (not shown) |
| OUTCAR | every ionic step with positions; before the first one, the initial positions (`Timestep` 0) | no timing summary at the end |
| vaspout.h5 | opened without HDF5 file locking (a running VASP holds a write lock); trailing all-zero steps left out | a file HDF5 cannot open (killed before it was closed) falls back to the vasprun.xml, OUTCAR or XDATCAR next to it |
| XDATCAR, LAMMPS dump, extxyz | every complete frame | the partial last frame |
| OSZICAR | every complete line | |
| CHGCAR, LOCPOT, ... | the complete grid blocks; a cut first block gives the atoms alone | the cut block |
| H5MD | frames whose step is written | |
| NEB folder | an image whose OUTCAR has no finished step yet shows its CONTCAR or POSCAR | the image |

Each such file gives an `IncompleteFileWarning` (a `UserWarning`) when it is opened, and the
note stays on the reader (`reader.incomplete`) and the source:

```python
pipe = import_file("run/vasprun.xml")      # VASP still running
pipe.source.incomplete
# ['vasprun.xml: 12 ionic step(s) read, the partial last one skipped; DOS and bands not written
#   yet (vasprun.xml has no </modeling>: VASP still running or stopped)']
```

When nothing is complete yet (VASP has only written the header), opening raises
`IncompleteFileError`, a `ValueError`; try again later or open another output of the run. The
GUI shows the note in the status bar and the log, follows the file with live reload, and
says "Calculation finished" when the run has written the rest.

## Formats ewald does not read

A [reader plugin](../plugins/readers.md) adds a format without changing ewald: once it is
installed, `import_file`, the GUI's open dialog and the AI tools all use it. A
[writer plugin](../plugins/writers.md) does the same for `export_file` and File › Export.

The Zarr stores NVIDIA ALCHEMI Toolkit (nvalchemi) writes, its batched MLIP trajectories and
datasets, open with the `ewald-alchemi` plugin: `load("run.zarr")`, or
`load("run.zarr", systems=S, system=k)` for system `k` of a batch of `S` simulated together
([Plugins](../plugins/index.md)).
