"""Fail-closed demonstration catalog; not complete LOINC/UCUM support."""
from math import isfinite
from .observations import Observation, NormalizedObservation

CATALOG_VERSION = "0.3.0"
# Each entry refers to the exact measurement concept at https://loinc.org/<code>/.
# UCUM numerical scale changes only; do not convert mass to molar concepts.
_CATALOG = {
    "2345-7": ("mg/dL", {"mg/dL": 1.0, "g/L": 100.0}),
    "718-7": ("g/dL", {"g/dL": 1.0, "g/L": 0.1}),
    "787-2": ("fL", {"fL": 1.0}),
    "789-8": ("10*6/uL", {"10*6/uL": 1.0, "10*12/L": 1.0}),
    "751-8": ("10*3/uL", {"10*3/uL": 1.0, "10*9/L": 1.0}),
    "731-0": ("10*3/uL", {"10*3/uL": 1.0, "10*9/L": 1.0}),
    "777-3": ("10*3/uL", {"10*3/uL": 1.0, "10*9/L": 1.0}),
    "2160-0": ("mg/dL", {"mg/dL": 1.0, "g/L": 100.0}),
    "3094-0": ("mg/dL", {"mg/dL": 1.0, "g/L": 100.0}),
    "2951-2": ("mmol/L", {"mmol/L": 1.0}),
    "2823-3": ("mmol/L", {"mmol/L": 1.0}),
    "1742-6": ("U/L", {"U/L": 1.0}),
    "1920-8": ("U/L", {"U/L": 1.0}),
    "2571-8": ("mg/dL", {"mg/dL": 1.0, "g/L": 100.0}),
    "2093-3": ("mg/dL", {"mg/dL": 1.0, "g/L": 100.0}),
    "2085-9": ("mg/dL", {"mg/dL": 1.0, "g/L": 100.0}),
    "4548-4": ("%", {"%": 1.0}),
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
        if not isfinite(result):
            raise ValueError("Conversion overflow")
        return result

    return NormalizedObservation(
        original=observation, value=convert(observation.value),
        unit=canonical, reference_low=convert(observation.reference_low),
        reference_high=convert(observation.reference_high),
        catalog_version=CATALOG_VERSION,
    )
