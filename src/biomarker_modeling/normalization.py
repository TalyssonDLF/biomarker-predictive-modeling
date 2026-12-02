"""Fail-closed demonstration catalog, not a complete LOINC/UCUM implementation.

Only mass-concentration units for explicitly supported LOINC codes are accepted.
No inferred specimen, timing, molecular conversion or clinical thresholds.
"""
from .observations import Observation, NormalizedObservation

CATALOG_VERSION = "0.1.0"
# https://loinc.org/2345-7/ (serum/plasma glucose, mass concentration)
# https://loinc.org/718-7/ (blood hemoglobin, mass concentration)
_CATALOG = {
    "2345-7": ("mg/dL", {"mg/dL": 1.0, "g/L": 100.0}),
    "718-7": ("g/dL", {"g/dL": 1.0, "g/L": 0.1}),
}


def normalize(observation: Observation) -> NormalizedObservation:
    if observation.loinc not in _CATALOG:
        raise ValueError("Unsupported code; terminology review required")
    canonical, conversions = _CATALOG[observation.loinc]
    if observation.unit not in conversions:
        raise ValueError("Unsupported unit; terminology review required")
    factor = conversions[observation.unit]

    def convert(value: float | None) -> float | None:
        if value is None:
            return None
        result = value * factor
        from math import isfinite
        if not isfinite(result):
            raise ValueError("Conversion overflow")
        return result

    return NormalizedObservation(
        original=observation, value=convert(observation.value),
        unit=canonical, reference_low=convert(observation.reference_low),
        reference_high=convert(observation.reference_high),
        catalog_version=CATALOG_VERSION,
    )
