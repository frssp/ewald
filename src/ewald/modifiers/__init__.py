"""Built-in modifiers."""
from ..pipeline import Modifier, PythonModifier
from .analysis import CalculateDisplacements, CoordinationAnalysis
from .bonds import CoordinationPolyhedra, CreateBonds, EditBonds
from .cavities import Cavities
from .cluster import ClusterAnalysis
from .datasets import CombineDatasets, LoadTrajectory
from .coloring import AssignColor, ColorCoding
from .crystal import ElasticStrain, GrainSegmentation, IdentifyFCCPlanarFaults
from .diffraction import PowderDiffraction, StructureFactor
from .structure import CommonNeighborAnalysis, IdentifyDiamond, PolyhedralTemplateMatching
from .voronoi import VoronoiAnalysis
from .wigner_seitz import WignerSeitzAnalysis
from .local_order import AcklandJones, AtomicStrain, CentroSymmetry, ChillPlus
from .ovito_bridge import DislocationAnalysis, OvitoModifier
from .neb import NebEnergyProfile
from .phonon import PhononMode
from .selection import (ClearSelection, DeleteSelected, ExpandSelection, ExpressionSelection, InvertSelection,
                        SelectType, Slice)
from .script import PythonScript
from .statistics import Histogram, ReduceProperty, SpatialBinning
from .steinhardt import SteinhardtOrderParameters
from .symmetry import SymmetryAnalysis
from .topology import BondAngleDistribution, BondLengthDistribution, FindRings
from .trajectory import (FreezeProperty, GenerateTrajectoryLines, MeanSquaredDisplacement, OverlayFrames,
                         TimeAveraging, TimeSeries, UnwrapTrajectories, VelocityAutocorrelation)
from .transport import (IonicConductivity, LindemannIndex, NonGaussianParameter, SelfIntermediateScattering,
                        SiteHopping, VanHoveCorrelation)
from .transform import AffineTransformation, ComputeProperty, Replicate, WrapAtoms
from .vectors import VectorVis
from .volume import CreateIsosurface, GridDifference, GridSlice

__all__ = ["Modifier", "PythonModifier", "CalculateDisplacements", "CoordinationAnalysis", "ClusterAnalysis",
           "AssignColor", "ColorCoding", "ClearSelection", "DeleteSelected", "ExpressionSelection",
           "InvertSelection", "SelectType", "Slice", "AffineTransformation", "ComputeProperty",
           "Replicate", "WrapAtoms", "PythonScript", "CommonNeighborAnalysis", "PolyhedralTemplateMatching",
           "VoronoiAnalysis", "WignerSeitzAnalysis", "DislocationAnalysis", "OvitoModifier",
           "AcklandJones", "AtomicStrain", "CentroSymmetry", "ChillPlus", "IdentifyDiamond",
           "MeanSquaredDisplacement", "VelocityAutocorrelation", "TimeAveraging", "TimeSeries",
           "GenerateTrajectoryLines", "CreateBonds", "EditBonds", "CoordinationPolyhedra",
           "CreateIsosurface", "GridSlice", "GridDifference", "Histogram", "SpatialBinning", "ReduceProperty",
           "SteinhardtOrderParameters", "BondAngleDistribution", "BondLengthDistribution", "FindRings", "VectorVis",
           "NebEnergyProfile", "OverlayFrames", "PhononMode",
           "SymmetryAnalysis", "PowderDiffraction", "StructureFactor", "ElasticStrain", "GrainSegmentation",
           "IdentifyFCCPlanarFaults", "FreezeProperty", "UnwrapTrajectories", "ExpandSelection", "LoadTrajectory",
           "CombineDatasets", "IonicConductivity", "VanHoveCorrelation", "SelfIntermediateScattering",
           "NonGaussianParameter", "SiteHopping", "LindemannIndex", "Cavities"]

# OVITO spellings (``CommonNeighborAnalysisModifier``, ``WrapPeriodicImagesModifier``, ...) resolve to the
# ewald class, so OVITO scripts - and code written by LLMs that learned OVITO - run unchanged.
_OVITO_NAMES = {"WrapPeriodicImagesModifier": "WrapAtoms", "PythonScriptModifier": "PythonScript",
                "IdentifyDiamondStructureModifier": "IdentifyDiamond"}

_THROUGH_OVITO = "ewald has no port of it; with the ovito package installed, OvitoModifier(ovito.modifiers.{0}Modifier(...)) runs OVITO's"
# OVITO modifiers ewald does not have: name -> what to use instead (docs/user/modifiers.md lists them)
NOT_PORTED = {
    "ConstructSurface": _THROUGH_OVITO.format("ConstructSurface"),
    "SmoothTrajectory": "use TimeAveraging for averaged properties, or " + _THROUGH_OVITO.format("SmoothTrajectory"),
    "VoroTop": _THROUGH_OVITO.format("VoroTop"),
    "ManualSelection": "select atoms by a condition with ExpressionSelection, or pick them in the 3D view",
    "ScatterPlot": "plot a table with show(pipe, table=..., y=...), or two properties with matplotlib in a Python cell",
    "ColorByType": "atoms are colored by type already, unless a step writes Color; AssignColor colors a selection",
}

# modifiers that moved out of ewald into first-party plugins (frssp/ewald-plugins): name -> plugin
MOVED = {"Plumed": "plumed", "LoadColvar": "plumed", "FreeEnergySurface": "plumed"}
PLUGIN_PACKAGES = {"phonopy": "ewald-phonopy", "plumed": "ewald-plumed"}


def moved_hint(name: str) -> str | None:
    """How to get a modifier that moved into a plugin, or None."""
    plugin = MOVED.get(name)
    if plugin is None:
        return None
    package = PLUGIN_PACKAGES[plugin]
    return (f"{name} moved to the {package} plugin: install {plugin!r} from the Plugins panel, or "
            f"pip install 'git+https://github.com/frssp/ewald-plugins#subdirectory=packages/{package}'")


def __getattr__(name):
    target = _OVITO_NAMES.get(name) or (name[:-len("Modifier")] if name.endswith("Modifier") else None)
    if target and target in __all__:
        return globals()[target]
    if not name.startswith("_"):  # modifier plugins (ewald.plugins) import like built-ins
        from .. import plugins

        found = plugins.modifiers().get(name) or (plugins.modifiers().get(target) if target else None)
        if found is not None:
            return found.cls
    hint = moved_hint(name) or (moved_hint(target) if target else None)
    if hint:
        raise ImportError(hint, name=name)
    missing = NOT_PORTED.get(name) or NOT_PORTED.get(target)
    if missing:
        raise ImportError(f"{name}: {missing}", name=name)
    raise AttributeError(f"module 'ewald.modifiers' has no attribute {name!r}")
