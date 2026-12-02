import pytest
from biomarker_modeling.observations import Observation
from biomarker_modeling.panel import ResearchPanel, ALL_FEATURES, extract_features


def observation(code, value, unit):
    return Observation(code, value, unit, "synthetic-source")


def panel(*observations):
    return ResearchPanel("synthetic-patient", "synthetic-panel", observations)


def test_ratios_use_canonical_scales():
    features = extract_features(panel(
        observation("787-2", 84, "fL"),
        observation("789-8", 4.2, "10*12/L"),
        observation("751-8", 6, "10*9/L"),
        observation("731-0", 2, "10*3/uL"),
        observation("777-3", 240, "10*9/L"),
    ))
    assert tuple(features) == ALL_FEATURES
    assert features["mentzer_index"] == pytest.approx(20)
    assert features["neutrophil_lymphocyte_ratio"] == pytest.approx(3)
    assert features["platelet_lymphocyte_ratio"] == pytest.approx(120)
    assert features["hemoglobin"] is None


def test_missing_or_zero_denominator():
    features = extract_features(panel(observation("731-0", 0, "10*3/uL"),
                                     observation("751-8", 5, "10*3/uL")))
    assert features["neutrophil_lymphocyte_ratio"] is None
    assert features["mentzer_index"] is None


def test_duplicate_code_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        panel(observation("718-7", 12, "g/dL"), observation("718-7", 13, "g/dL"))


@pytest.mark.parametrize("code,value,unit", [
    ("unknown", 1, "g/L"), ("789-8", 4, "10*3/uL"), ("718-7", -1, "g/dL")
])
def test_invalid_panel_rejected(code, value, unit):
    with pytest.raises(ValueError):
        panel(observation(code, value, unit))


def test_non_synthetic_identifier_rejected():
    with pytest.raises(ValueError, match="synthetic"):
        ResearchPanel("real", "synthetic-panel", (observation("718-7", 12, "g/dL"),))
