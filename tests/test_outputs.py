"""Declared step outputs (D142): every step says what it writes (``Modifier.outputs``), what it
writes is declared, and the API reference shows the declarations."""
import os

import numpy as np
import pytest

import ewald
import ewald.modifiers as mods
from ewald.examples import path
from ewald.outputs import KINDS, Output, covers, declared, describe
from ewald.pipeline import Modifier, PythonModifier

DATA = os.path.join(os.path.dirname(__file__), "data")


def _steps():
    for name in mods.__all__:
        cls = getattr(mods, name)
        if isinstance(cls, type) and issubclass(cls, Modifier) and cls not in (Modifier, PythonModifier):
            yield name, cls


def test_every_step_declares_its_outputs():
    missing = [name for name, cls in _steps() if not declared(cls)]
    assert not missing, f"steps without Modifier.outputs (see ewald/outputs.py): {missing}"
    for name, cls in _steps():
        for o in declared(cls):
            assert o.kind in KINDS and o.name and "{step}" not in o.name, (name, o)


def test_step_names_fill_in_per_subclass():
    cna = {o.name for o in declared(mods.CommonNeighborAnalysis)}
    ptm = {o.name for o in declared(mods.PolyhedralTemplateMatching)}
    assert "CommonNeighborAnalysis.counts.<structure>" in cna
    assert "PolyhedralTemplateMatching.counts.<structure>" in ptm and "RMSD" in ptm
    assert covers(mods.CommonNeighborAnalysis, "attribute", "CommonNeighborAnalysis.counts.FCC")
    assert not covers(mods.CommonNeighborAnalysis, "attribute", "PolyhedralTemplateMatching.counts.FCC")
    # output= renames, choices are every step's
    assert covers(mods.CommonNeighborAnalysis, "attribute", "CommonNeighborAnalysis.counts.FCC (cna)")
    assert covers(mods.CreateBonds, "attribute", "CreateBonds.choices")


def test_plain_tuples_and_dicts_declare_too():
    class Mine(Modifier):
        outputs = (("attribute", "{step}.mean", "mean Zr fraction"),
                   {"kind": "table", "name": "composition", "columns": ("Type", "Fraction")})

    outs = declared(Mine)
    assert outs[0] == Output("attribute", "Mine.mean", "mean Zr fraction")
    assert outs[1].column_names() == ["Type", "Fraction"]
    assert describe(Mine) == ("Outputs: attribute `Mine.mean`: mean Zr fraction; "
                              "table `composition` [Type, Fraction].")
    with pytest.raises(ValueError, match="kind"):
        Output("number", "x")


# step, file, steps before it, frame: one run per step (and per option that writes more)
def _cu():
    return path("Cu_md.extxyz")


SI = os.path.join(DATA, "vasp", "XDATCAR")
CASES = [
    (lambda: mods.CoordinationAnalysis(cutoff=3.0, partial=True), path("CuZr.data"), []),
    (lambda: mods.CoordinationAnalysis(cutoff=3.0), _cu(), []),
    (lambda: mods.CalculateDisplacements(0), _cu(), []),
    (lambda: mods.CreateBonds(cutoff=3.0), _cu(), []),
    (lambda: mods.EditBonds(remove=[(0, 1)]), _cu(), [mods.CreateBonds(cutoff=3.0)]),
    (lambda: mods.CoordinationPolyhedra(center_types=["Ti"]), path("POSCAR.SrTiO3"), []),
    (lambda: mods.ClusterAnalysis(cutoff=3.0, sort_by_size=True, compute_com=True, compute_gyration=True,
                                  cluster_coloring=True, unwrapped=True), _cu(), []),
    (lambda: mods.AssignColor(), _cu(), []),
    (lambda: mods.ColorCoding("Position.Z"), _cu(), []),
    (lambda: mods.CommonNeighborAnalysis(), _cu(), []),
    (lambda: mods.PolyhedralTemplateMatching(output_interatomic_distance=True, output_orientation=True,
                                             output_deformation_gradient=True, output_ordering=True), _cu(), []),
    (lambda: mods.AcklandJones(), _cu(), []),
    (lambda: mods.IdentifyDiamond(), path("Si.cif"), []),
    (lambda: mods.ChillPlus(), _cu(), []),
    (lambda: mods.CentroSymmetry(), _cu(), []),
    (lambda: mods.AtomicStrain(output_deformation_gradients=True, output_strain_tensors=True,
                               output_nonaffine_squared_displacements=True, output_rotations=True,
                               output_stretch_tensors=True), _cu(), []),
    (lambda: mods.ElasticStrain(lattice_constant=3.615, calculate_deformation_gradients=True), _cu(), []),
    (lambda: mods.GrainSegmentation(min_grain_size=10, output_bonds=True), _cu(),
     [mods.PolyhedralTemplateMatching(output_orientation=True)]),
    (lambda: mods.IdentifyFCCPlanarFaults(), _cu(), [mods.PolyhedralTemplateMatching(output_orientation=True)]),
    (lambda: mods.SymmetryAnalysis(select_unique=True), path("POSCAR.SrTiO3"), []),
    (lambda: mods.PowderDiffraction(), path("Si.cif"), []),
    (lambda: mods.StructureFactor(), _cu(), []),
    (lambda: mods.ExpressionSelection("Position.Z > 5"), _cu(), []),
    (lambda: mods.SelectType(["Cu"]), _cu(), []),
    (lambda: mods.InvertSelection(), _cu(), [mods.SelectType(["Cu"])]),
    (lambda: mods.ClearSelection(), _cu(), [mods.SelectType(["Cu"])]),
    (lambda: mods.DeleteSelected(), _cu(), [mods.ExpressionSelection("Position.Z > 5")]),
    (lambda: mods.Slice(width=3.0, select=True), _cu(), []),
    (lambda: mods.ExpandSelection(), _cu(), [mods.ExpressionSelection("Position.Z > 5")]),
    (lambda: mods.Histogram("Position.Z", select_elements=True, selection_start=1, selection_end=3), _cu(), []),
    (lambda: mods.SpatialBinning("Position.X", direction="Z", bins=10), _cu(), []),
    (lambda: mods.SpatialBinning("Position.X", direction="XY", bins=(5, 5, 1)), _cu(), []),
    (lambda: mods.ReduceProperty("Position.Z"), _cu(), []),
    (lambda: mods.SteinhardtOrderParameters(wl=True), _cu(), []),
    (lambda: mods.BondAngleDistribution(), _cu(), [mods.CreateBonds(cutoff=3.0)]),
    (lambda: mods.BondAngleDistribution(partition="particle_type"), path("CuZr.data"), [mods.CreateBonds(cutoff=3.2)]),
    (lambda: mods.BondLengthDistribution(), _cu(), [mods.CreateBonds(cutoff=3.0)]),
    (lambda: mods.FindRings(), path("Si.cif"), [mods.CreateBonds(cutoff=2.6)]),
    (lambda: mods.MeanSquaredDisplacement(time_per_frame=0.1, by_axis=True), SI, []),
    (lambda: mods.VelocityAutocorrelation(time_per_frame=0.1), _cu(), []),
    (lambda: mods.TimeAveraging("table:coordination-rdf"), _cu(), [mods.CoordinationAnalysis(cutoff=3.0)]),
    (lambda: mods.TimeAveraging("table:coordination-rdf"), path("CuZr.data"),
     [mods.CoordinationAnalysis(cutoff=3.0, partial=True)]),
    (lambda: mods.TimeAveraging("attribute:CalculateDisplacements.msd"), _cu(), [mods.CalculateDisplacements(0)]),
    (lambda: mods.TimeAveraging("property:Coordination"), _cu(), [mods.CoordinationAnalysis(cutoff=3.0)]),
    (lambda: mods.TimeSeries(), _cu(), []),
    (lambda: mods.GenerateTrajectoryLines(only_selected=False), _cu(), []),
    (lambda: mods.OverlayFrames(), _cu(), []),
    (lambda: mods.FreezeProperty("Position", "Start"), _cu(), []),
    (lambda: mods.UnwrapTrajectories(), SI, []),
    (lambda: mods.ComputeProperty("Height", "Position.Z"), _cu(), []),
    (lambda: mods.WrapAtoms(), _cu(), []),
    (lambda: mods.AffineTransformation(np.eye(3) * 1.01), _cu(), []),
    (lambda: mods.Replicate((2, 1, 1)), _cu(), []),
    (lambda: mods.IonicConductivity(time_per_frame=0.1, charges={"Si": 1.0}), SI, []),
    (lambda: mods.VanHoveCorrelation(part="both", r_max=2.5), SI, []),
    (lambda: mods.SelfIntermediateScattering(q=(2.0, 3.0)), SI, []),
    (lambda: mods.NonGaussianParameter(), SI, []),
    (lambda: mods.LindemannIndex(), SI, []),
    (lambda: mods.SiteHopping(), SI, []),
    (lambda: mods.VectorVis("Force", color_mapping_property="Force.X"), _cu(), []),
    (lambda: mods.CreateIsosurface(signed=True), path("CHGCAR.Si"), []),
    (lambda: mods.GridSlice(), path("CHGCAR.Si"), []),
    (lambda: mods.VoronoiAnalysis(compute_indices=True, compute_bonds=True), _cu(), []),
    (lambda: mods.WignerSeitzAnalysis(per_type_occupancies=True), SI, []),
    (lambda: mods.WignerSeitzAnalysis(output_current_config=True), SI, []),
    (lambda: mods.NebEnergyProfile(), os.path.join(DATA, "vasp", "neb"), [mods.UnwrapTrajectories()]),
    (lambda: mods.PhononMode(), os.path.join(DATA, "phonon", "band.yaml"), []),
    (lambda: mods.PythonScript(), _cu(), []),
]


def _ids():
    return [f"{k}-{type(make()).__name__}" for k, (make, _, _) in enumerate(CASES)]


@pytest.mark.parametrize("case", range(len(CASES)), ids=_ids())
def test_what_a_step_writes_is_declared(case):
    make, file, before = CASES[case]
    step = make()
    pipe = ewald.load(file)
    del pipe.modifiers[:]    # what opening a NEB folder adds
    for m in before:
        pipe.add(m)
    pipe.add(step)
    frame = pipe.num_frames - 1
    data = pipe.compute(frame)
    assert step.status is None, step.status
    out = step.last_output
    wrote = [("property", n) for n in out["properties"]] + [("attribute", n) for n in out["attributes"]] + \
        [("table", n) for n in out["tables"]]
    undeclared = [(k, n) for k, n in wrote if not covers(step, k, n)]
    assert not undeclared, f"{type(step).__name__} writes names it does not declare: {undeclared}"
    # the columns a table output lists are there (placeholders stand for any column)
    for o in declared(step):
        if o.kind == "table" and o.name in data.tables and o.columns:
            for col in data.tables[o.name]:
                assert any(Output("table", c).matches(col) for c in o.column_names()), \
                    f"{type(step).__name__}: column {col!r} of {o.name!r} is not declared"


def test_reference_shows_outputs():
    from ewald.llm.reference import api_reference, search_reference

    text = api_reference()
    line = next(ln for ln in text.splitlines() if ln.startswith("- `MeanSquaredDisplacement("))
    assert "Outputs:" in line and "`MeanSquaredDisplacement.diffusion_coefficient` (Å^2/ps)" in line
    hit = next(h for h in search_reference("mean squared displacement diffusion coefficient")
               if h["text"].startswith("- `MeanSquaredDisplacement("))
    assert "attribute `MeanSquaredDisplacement.diffusion_coefficient.<type>` (Å^2/ps): D per particle type" \
        in hit["text"]
    # an output's name finds its step
    top = search_reference("first_shell")[0]["text"]
    assert top.startswith("- `CoordinationAnalysis(") or top.startswith("- `TimeAveraging(")


def test_plugin_steps_show_outputs(monkeypatch):
    from ewald import plugins
    from ewald.llm.reference import plugin_reference, search_reference

    class LocalThing(Modifier):
        """Count things."""
        outputs = (("attribute", "{step}.count", "how many things"),)

        def modify(self, data, ctx):
            data.attributes["LocalThing.count"] = 1

    monkeypatch.setitem(plugins._registry.modifiers, "LocalThing",
                        plugins.ModifierPlugin("LocalThing", LocalThing, origin="test"))
    assert "Count things. Outputs: attribute `LocalThing.count`. [test]" in plugin_reference()
    hit = next(h for h in search_reference("count things", with_plugins=True) if "LocalThing" in h["text"])
    assert "- attribute `LocalThing.count`: how many things" in hit["text"]
