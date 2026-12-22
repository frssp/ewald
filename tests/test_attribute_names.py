"""Steps name the attributes they write "<StepName>.<output>" (D140); names from before that
still read, with a DeprecationWarning, until ewald 0.4."""
import glob
import os
import re

import numpy as np
import pytest

import ewald.modifiers as mods
from ewald.data import (ATTRIBUTE_ALIASES_REMOVED_IN, RENAMED_ATTRIBUTE_PREFIXES, RENAMED_ATTRIBUTES,
                        DataCollection, old_attribute_names, renamed_attribute)
from ewald.modifiers.expression import evaluate
from ewald.overlays import format_label

MODIFIERS = os.path.join(os.path.dirname(mods.__file__))

# prefixes in modifiers/ that are no step's own name, each for a reason
NOT_STEP_OUTPUTS = {
    "ColorCoding",               # the legend channel VectorVis and GridSlice fill as ColorCoding does
    "StructureIdentification",   # the base class; every subclass sets its own _prefix
    "Position", "Force", "Color", "CellSize", "CellOrigin", "Magnetization",   # property components
}


def _frame():
    d = DataCollection(np.zeros((2, 3)), ["H", "H"])
    d.attributes["WignerSeitzAnalysis.vacancy_count"] = 2
    d.attributes["NebEnergyProfile.Image"] = 3
    d.attributes["CalculateDisplacements.msd"] = 0.5
    return d


def test_written_prefixes_are_step_names():
    """Every "<Prefix>.<output>" a built-in step writes names a step in modifiers.__all__."""
    steps = set(mods.__all__)
    bad = {}
    for path in glob.glob(os.path.join(MODIFIERS, "*.py")):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        for prefix in re.findall(r"attributes\[f?[\"']([A-Z][A-Za-z]+)\.", text):
            if prefix not in steps and prefix not in NOT_STEP_OUTPUTS:
                bad.setdefault(prefix, os.path.basename(path))
        for prefix in re.findall(r"_prefix = [\"']([A-Za-z]+)[\"']", text):
            if prefix not in steps and prefix not in NOT_STEP_OUTPUTS:
                bad.setdefault(prefix, os.path.basename(path))
    assert not bad, f"attribute prefixes that are no step name: {bad}"
    assert set(v.rstrip(".") for v in RENAMED_ATTRIBUTE_PREFIXES.values()) <= steps


def test_old_names_read_the_new_attribute_with_a_warning():
    d = _frame()
    with pytest.warns(DeprecationWarning, match=f"WignerSeitzAnalysis.vacancy_count.*{ATTRIBUTE_ALIASES_REMOVED_IN}"):
        assert d.attributes["WignerSeitz.vacancy_count"] == 2
    with pytest.warns(DeprecationWarning):
        assert "NEB.Image" in d.attributes
    with pytest.warns(DeprecationWarning):
        assert d.attributes.get("MSD") == 0.5
    # the new names and a missing one read as before, without a warning
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert d.attributes["WignerSeitzAnalysis.vacancy_count"] == 2
        assert "Voronoi.volume_sum" not in d.attributes and d.attributes.get("Voronoi.volume_sum", 7) == 7
        with pytest.raises(KeyError, match="no attribute 'Voronoi.volume_sum'"):
            d.attributes["Voronoi.volume_sum"]
    # iteration shows only the new names: the old ones are no second copy
    assert "WignerSeitz.vacancy_count" not in list(d.attributes)


def test_an_attribute_written_under_its_old_name_wins():
    """A frame that has the old name itself (a reader, a user's Python step) reads it as written."""
    import warnings
    d = _frame()
    d.attributes["MSD"] = 9.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert d.attributes["MSD"] == 9.0
    d.attributes["NEB.Source"] = "OUTCAR"    # the NEB reader's own attribute was not renamed
    assert renamed_attribute("NEB.Source") == "NebEnergyProfile.Source"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert d.attributes["NEB.Source"] == "OUTCAR"


def test_old_names_in_expressions_and_text_overlays():
    d = _frame()
    with pytest.warns(DeprecationWarning):
        assert evaluate("WignerSeitz.vacancy_count > 1", d)
    with pytest.warns(DeprecationWarning):
        assert evaluate("MSD * 2", d) == 1.0
    with pytest.warns(DeprecationWarning):
        assert format_label("image [NEB.Image]", 0, d) == "image 3"
    assert format_label("image [NebEnergyProfile.Image]", 0, d) == "image 3"


def test_alias_tables_round_trip():
    for old, new in RENAMED_ATTRIBUTES.items():
        assert renamed_attribute(old) == new and old in old_attribute_names(new)
    for old, new in RENAMED_ATTRIBUTE_PREFIXES.items():
        assert renamed_attribute(old + "x y") == new + "x y"
        assert old + "x y" in old_attribute_names(new + "x y")
    assert renamed_attribute("Timestep") is None and old_attribute_names("Timestep") == []


def test_old_names_survive_pickling():
    import pickle
    d = pickle.loads(pickle.dumps(_frame()))
    with pytest.warns(DeprecationWarning):
        assert d.attributes["WignerSeitz.vacancy_count"] == 2
