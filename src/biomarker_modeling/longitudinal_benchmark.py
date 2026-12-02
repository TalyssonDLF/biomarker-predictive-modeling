"""Artificial trajectories and paired cross-sectional/longitudinal experiments."""
from datetime import datetime, timedelta, timezone
import numpy as np

from .observations import Observation
from .panel import ResearchPanel, ALL_FEATURES, extract_features
from .longitudinal import TimedPanel, LONGITUDINAL_FEATURES, longitudinal_features
from .panel_benchmark import generate_panels, partition, _logits, _metrics
from .model_registry import build_model, BASE_MODELS
from sklearn.linear_model import LogisticRegression

INDEX = datetime(2025, 1, 31, tzinfo=timezone.utc)


def cohort(seed=42, n_patients=1000):
    """One artificial index per patient; outcome depends on simulated change."""
    panels, _ = generate_panels(seed, n_patients)
    rng = np.random.default_rng(seed + 101)
    rows, labels, groups = [], [], []
    for i, panel in enumerate(panels):
        trend = float(rng.normal())
        nuisance = float(rng.normal())
        past = []
        for j, obs in enumerate(panel.observations):
            # Artificial multiplicative trajectory; no physiological claim.
            change = trend * .22 if j == 0 else nuisance * .07
            prior = max(0.0, obs.value * np.exp(-change))
            past.append(Observation(obs.loinc, float(prior), obs.unit,
                f"synthetic-past-{i}-{j}", obs.reference_low, obs.reference_high))
        historical = ResearchPanel(panel.patient_id, f"synthetic-history-{i}", tuple(past))
        history = (TimedPanel(historical, INDEX-timedelta(days=30), INDEX-timedelta(days=29)),
                   TimedPanel(panel, INDEX-timedelta(hours=2), INDEX))
        current = extract_features(panel)
        temporal = longitudinal_features(history, patient_id=panel.patient_id, index_at=INDEX)
        rows.append({**current, **temporal})
        labels.append(int(rng.binomial(1, 1/(1+np.exp(-(-.8 + 1.5*trend + .3*nuisance))))))
        groups.append(panel.patient_id)
    return rows, np.array(labels), np.array(groups)


def to_matrix(rows, names):
    return np.asarray([[np.nan if row[name] is None else row[name] for name in names]
                       for row in rows], dtype=float)


def run(seed=42, n_patients=1000, extended=False):
    """Return aggregate metrics, curves and optional held-out TreeSHAP summaries."""
    from .reporting import curve_data
    from .explainability import tree_shap_summary
    rows, y, groups = cohort(seed, n_patients)
    train, calibration, test = partition(y, groups, seed)
    report = {}
    names = BASE_MODELS + (("xgboost",) if extended else ())
    for label, features in (("cross_sectional", ALL_FEATURES),
                            ("longitudinal", ALL_FEATURES + LONGITUDINAL_FEATURES)):
        x = to_matrix(rows, features)
        for name in names:
            model = build_model(name, seed)
            model.fit(x[train], y[train])
            calibrator = LogisticRegression(max_iter=1000, random_state=seed)
            calibrator.fit(_logits(model.predict_proba(x[calibration])[:, 1]), y[calibration])
            raw = model.predict_proba(x[test])[:, 1]
            calibrated = calibrator.predict_proba(_logits(raw))[:, 1]
            result = {"raw": _metrics(y[test], raw), "calibrated": _metrics(y[test], calibrated),
                      "curves": curve_data(y[test], calibrated)}
            if name == "xgboost":
                result["tree_shap"] = tree_shap_summary(model, x[test], features)
            report[f"{name}:{label}"] = result
    return {"scope": "synthetic_only_not_clinical_performance", "seed": seed,
            "partitions": {"train": len(train), "calibration": len(calibration), "test": len(test)},
            "test_prevalence": float(y[test].mean()), "models": report}
