"""Minimal explicit data contract for quantitative laboratory observations."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class Observation:
    loinc: str
    value: float
    unit: str
    source_id: str
    reference_low: float | None = None
    reference_high: float | None = None

    def __post_init__(self) -> None:
        if not all(isinstance(x, str) and x.strip()
                   for x in (self.loinc, self.unit, self.source_id)):
            raise ValueError("Code, unit and synthetic source identifier are required")
        for value in (self.value, self.reference_low, self.reference_high):
            if value is not None and (isinstance(value, bool) or
                    not isinstance(value, (int, float)) or not isfinite(value)):
                raise ValueError("Quantitative results must be finite numbers")
        if self.value is None:
            raise ValueError("Missing results cannot become observations")
        if (self.reference_low is not None and self.reference_high is not None
                and self.reference_low >= self.reference_high):
            raise ValueError("Invalid reference interval")


@dataclass(frozen=True, slots=True)
class NormalizedObservation:
    original: Observation
    value: float
    unit: str
    reference_low: float | None
    reference_high: float | None
    catalog_version: str
