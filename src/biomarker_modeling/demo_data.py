"""Read-only, independently generated synthetic presentation cases."""
from datetime import datetime, timedelta, timezone

from .observations import Observation
from .normalization import normalize
from .panel import ResearchPanel, FEATURE_CODES, ALL_FEATURES, extract_features
from .longitudinal import TimedPanel, longitudinal_features
from .panel_benchmark import generate_panels

SCOPE = "synthetic_only_not_clinical_performance"
INDEX = datetime(2025, 6, 1, 12, tzinfo=timezone.utc)
LABELS = {
    "hemoglobin": "Hemoglobina", "glucose": "Glicose", "mcv": "VCM",
    "rbc": "Hemácias", "neutrophils": "Neutrófilos", "lymphocytes": "Linfócitos",
    "platelets": "Plaquetas", "creatinine": "Creatinina", "bun": "Nitrogênio ureico",
    "sodium": "Sódio", "potassium": "Potássio", "alt": "ALT (TGP)", "ast": "AST (TGO)",
    "triglycerides": "Triglicerídeos", "total_cholesterol": "Colesterol total",
    "hdl_cholesterol": "Colesterol HDL", "hba1c": "Hemoglobina glicada",
}
CODE_NAMES = {code: name for name, code in FEATURE_CODES.items()}


def make_cases():
    """Six fictional cases, separate from the experimental benchmark."""
    panels, _ = generate_panels(seed=731, n_patients=200)
    cases = {}
    for i, base in enumerate(panels[:6], start=1):
        identifier = f"synthetic-demo-{i:02}"
        history = []
        timeline = []
        for k, days in enumerate((90, 60, 30, 0)):
            collected = INDEX - timedelta(days=days, hours=2)
            available = collected + timedelta(hours=2)
            observations = []
            for j, original in enumerate(base.observations):
                # Arbitrary graphical trends, not simulated physiology.
                factor = 1 + (3-k) * ((i+j) % 5 - 2) * .025
                observations.append(Observation(
                    original.loinc, round(original.value * factor, 6), original.unit,
                    f"{identifier}-source-{k}-{j}",
                    original.reference_low, original.reference_high))
            panel = ResearchPanel(identifier, f"{identifier}-panel-{k}", tuple(observations))
            history.append(TimedPanel(panel, collected, available))
            measurements = {}
            for obs in observations:
                result = normalize(obs)
                measurements[CODE_NAMES[obs.loinc]] = {
                    "loinc": obs.loinc, "original_value": obs.value,
                    "original_unit": obs.unit, "value": result.value, "unit": result.unit,
                    "reference_low": result.reference_low, "reference_high": result.reference_high,
                    "source_id": obs.source_id, "catalog_version": result.catalog_version,
                }
            timeline.append({"collected_at": collected.isoformat(),
                             "available_at": available.isoformat(),
                             "measurements": measurements})
        current = extract_features(history[-1].panel)
        temporal = longitudinal_features(tuple(history), patient_id=identifier, index_at=INDEX)
        cases[identifier] = {
            "id": identifier, "label": f"Caso sintético {i:02}", "scope": SCOPE,
            "index_at": INDEX.isoformat(), "timeline": timeline,
            "cross_sectional": current, "longitudinal": temporal,
            "available_measurements": sum(current[name] is not None for name in FEATURE_CODES),
        }
    return cases
