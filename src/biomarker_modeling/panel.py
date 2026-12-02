"""Structured research panels and deterministic, fixed-schema features."""
from dataclasses import dataclass
from math import isfinite

from .observations import Observation
from .normalization import normalize
from .features import interval_position

FEATURE_CODES = {
    "hemoglobin": "718-7",
    "glucose": "2345-7",
    "mcv": "787-2",
    "rbc": "789-8",
    "neutrophils": "751-8",
    "lymphocytes": "731-0",
    "platelets": "777-3",
    "creatinine": "2160-0",
    "bun": "3094-0",
    "sodium": "2951-2",
    "potassium": "2823-3",
    "alt": "1742-6",
    "ast": "1920-8",
    "triglycerides": "2571-8",
    "total_cholesterol": "2093-3",
    "hdl_cholesterol": "2085-9",
    "hba1c": "4548-4",
}
RAW_FEATURES = tuple(FEATURE_CODES)
DERIVED_FEATURES = tuple(f"{name}_interval_position" for name in RAW_FEATURES) + (
    "mentzer_index", "neutrophil_lymphocyte_ratio", "platelet_lymphocyte_ratio",
    "ast_alt_ratio", "bun_creatinine_ratio", "non_hdl_cholesterol",
)
ALL_FEATURES = RAW_FEATURES + DERIVED_FEATURES


@dataclass(frozen=True, slots=True)
class ResearchPanel:
    """One collection context, guaranteed by the caller; synthetic IDs only."""
    patient_id: str
    panel_id: str
    observations: tuple[Observation, ...]

    def __post_init__(self):
        for identifier in (self.patient_id, self.panel_id):
            if not isinstance(identifier, str) or not identifier.startswith("synthetic-"):
                raise ValueError("Prototype accepts synthetic identifiers only")
        if not isinstance(self.observations, tuple) or not self.observations:
            raise ValueError("Provide a nonempty immutable observation tuple")
        if any(not isinstance(obs, Observation) for obs in self.observations):
            raise ValueError("Invalid observation")
        codes = [obs.loinc for obs in self.observations]
        if len(codes) != len(set(codes)):
            raise ValueError("Duplicate analyte; collection context review required")
        for obs in self.observations:
            if not obs.source_id.startswith("synthetic-"):
                raise ValueError("Prototype accepts synthetic source identifiers only")
            if obs.value < 0:
                raise ValueError("Negative quantitative measurement")
            normalize(obs)


def _ratio(numerator, denominator):
    if numerator is None or denominator is None or denominator <= 0:
        return None
    value = numerator / denominator
    return value if isfinite(value) else None


def extract_features(panel: ResearchPanel) -> dict[str, float | None]:
    normalized = {obs.loinc: normalize(obs) for obs in panel.observations}
    raw = {name: normalized[code].value if code in normalized else None
           for name, code in FEATURE_CODES.items()}
    relative = {f"{name}_interval_position":
                interval_position(normalized[code]) if code in normalized else None
                for name, code in FEATURE_CODES.items()}
    non_hdl = None
    total, hdl = raw["total_cholesterol"], raw["hdl_cholesterol"]
    if total is not None and hdl is not None and total >= hdl:
        non_hdl = total - hdl
    return {
        **raw, **relative,
        "mentzer_index": _ratio(raw["mcv"], raw["rbc"]),
        "neutrophil_lymphocyte_ratio": _ratio(raw["neutrophils"], raw["lymphocytes"]),
        "platelet_lymphocyte_ratio": _ratio(raw["platelets"], raw["lymphocytes"]),
        "ast_alt_ratio": _ratio(raw["ast"], raw["alt"]),
        "bun_creatinine_ratio": _ratio(raw["bun"], raw["creatinine"]),
        "non_hdl_cholesterol": non_hdl,
    }
