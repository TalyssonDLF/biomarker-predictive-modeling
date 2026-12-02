import pytest
from biomarker_modeling.observations import Observation
from biomarker_modeling.normalization import normalize
from biomarker_modeling.features import interval_position


def test_conversion_preserves_original_and_bounds():
    raw = Observation("718-7", 130, "g/L", "synthetic-1", 120, 160)
    result = normalize(raw)
    assert result.original == raw
    assert result.unit == "g/dL"
    assert result.value == pytest.approx(13)
    assert result.reference_low == pytest.approx(12)
    assert result.reference_high == pytest.approx(16)
    assert interval_position(result) == pytest.approx(0.25)


@pytest.mark.parametrize("code,unit", [("unknown", "g/L"), ("2345-7", "mmol/L")])
def test_unknown_mapping_rejected(code, unit):
    with pytest.raises(ValueError):
        normalize(Observation(code, 1, unit, "synthetic-2"))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), None, True])
def test_invalid_results_rejected(value):
    with pytest.raises(ValueError):
        Observation("2345-7", value, "mg/dL", "synthetic-3")


def test_missing_bounds_are_not_imputed():
    assert interval_position(normalize(
        Observation("2345-7", 90, "mg/dL", "synthetic-4")
    )) is None


def test_reversed_bounds_rejected():
    with pytest.raises(ValueError):
        Observation("2345-7", 90, "mg/dL", "synthetic-5", 100, 80)
