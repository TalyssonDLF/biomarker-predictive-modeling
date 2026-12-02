"""Integrated artificial-panel benchmark; not evidence of clinical efficacy."""
import json
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .observations import Observation
from .panel import ResearchPanel, RAW_FEATURES, ALL_FEATURES, extract_features


def generate_panels(seed=42, n_patients=1000):
    """Arbitrary simulated measurements and outcome; no disease labels."""
    if n_patients < 200:
        raise ValueError("At least 200 artificial patients required")
    rng = np.random.default_rng(seed)
    panels, labels = [], []
    for i in range(n_patients):
        a, b, c = rng.normal(size=3)
        # Artificial endpoint from latent factors, not a medical rule.
        p = 1 / (1 + np.exp(-(-1.0 + a - 0.8*b + 0.5*c*c)))
        labels.append(int(rng.binomial(1, p)))
        entries = [
            ("718-7", max(1, 13 + a + rng.normal(scale=.4)), "g/dL", 12, 16),
            ("2345-7", max(1, 95 + 12*b + rng.normal(scale=3)), "mg/dL", 70, 100),
            ("787-2", max(1, 85 + 6*c), "fL", 80, 100),
            ("789-8", max(.1, 4.6 + .4*a), "10*6/uL", 4, 5.5),
            ("751-8", max(.1, 4 + .7*b), "10*3/uL", 2, 7),
            ("731-0", max(.1, 2 + .3*c), "10*3/uL", 1, 4),
            ("777-3", max(1, 250 + 25*a), "10*3/uL", 150, 400),
            ("2160-0", max(.1, 1 + .18*a), "mg/dL", .5, 1.5),
            ("3094-0", max(1, 16 + 3*a), "mg/dL", 7, 22),
            ("2951-2", 140 + 2*c, "mmol/L", 135, 145),
            ("2823-3", max(.1, 4.1 + .3*a), "mmol/L", 3.5, 5),
            ("1742-6", max(1, 28 + 6*b), "U/L", 5, 45),
            ("1920-8", max(1, 25 + 5*c), "U/L", 5, 40),
            ("2571-8", max(1, 120 + 24*b), "mg/dL", 40, 150),
            ("2093-3", max(80, 185 + 20*b), "mg/dL", 100, 200),
            ("2085-9", max(1, 50 - 5*b), "mg/dL", 40, 80),
            ("4548-4", max(1, 5.5 + .3*b), "%", 4, 6),
        ]
        # Reference bounds above are simulation constants, not clinical advice.
        observations = []
        for j, (code, value, unit, low, high) in enumerate(entries):
            if j and rng.random() < .12:
                continue
            if code == "718-7" and i % 2:
                value, low, high, unit = value*10, low*10, high*10, "g/L"
            observations.append(Observation(
                code, float(value), unit, f"synthetic-source-{i}-{j}", low, high
            ))
        panels.append(ResearchPanel(f"synthetic-patient-{i}", f"synthetic-panel-{i}",
                                    tuple(observations)))
    return panels, np.asarray(labels, dtype=int)


def partition(y, groups, seed=42):
    ids = np.arange(len(y))
    development, test = next(GroupShuffleSplit(
        n_splits=1, test_size=.2, random_state=seed
    ).split(ids, y, groups))
    train_local, cal_local = next(GroupShuffleSplit(
        n_splits=1, test_size=.25, random_state=seed+1
    ).split(development, y[development], groups[development]))
    train, calibration = development[train_local], development[cal_local]
    sets = [set(groups[part]) for part in (train, calibration, test)]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise RuntimeError("Patient leakage")
    if any(len(np.unique(y[part])) != 2 for part in (train, calibration, test)):
        raise ValueError("Every partition must contain both labels")
    return train, calibration, test


def matrix(panels, names):
    rows = [extract_features(panel) for panel in panels]
    return np.asarray([[row[name] if row[name] is not None else np.nan
                        for name in names] for row in rows], dtype=float)


def _logits(probabilities):
    p = np.clip(probabilities, 1e-6, 1-1e-6)
    return np.log(p / (1-p)).reshape(-1, 1)


def _metrics(y, p):
    return {
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier_score": float(brier_score_loss(y, p)),
    }


def run(seed=42, n_patients=1000):
    panels, y = generate_panels(seed, n_patients)
    groups = np.array([panel.patient_id for panel in panels])
    train, calibration, test = partition(y, groups, seed)
    results = {}
    for feature_name, features in (("raw", RAW_FEATURES), ("engineered", ALL_FEATURES)):
        x = matrix(panels, features)
        models = {
            "logistic_regression": make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed)
            ),
            "hist_gradient_boosting": HistGradientBoostingClassifier(
                max_iter=100, random_state=seed
            ),
        }
        for model_name, model in models.items():
            model.fit(x[train], y[train])
            # Logistic recalibration of log-odds, independent of training/test.
            calibrator = LogisticRegression(max_iter=1000, random_state=seed)
            calibrator.fit(_logits(model.predict_proba(x[calibration])[:, 1]),
                           y[calibration])
            uncalibrated = model.predict_proba(x[test])[:, 1]
            calibrated = calibrator.predict_proba(_logits(uncalibrated))[:, 1]
            results[f"{model_name}:{feature_name}"] = {
                "uncalibrated": _metrics(y[test], uncalibrated),
                "calibrated": _metrics(y[test], calibrated),
            }
    return {
        "scope": "synthetic_only_not_clinical_performance",
        "seed": seed,
        "partitions": {
            name: {"patients": len(idx), "prevalence": float(y[idx].mean())}
            for name, idx in (("train", train), ("calibration", calibration), ("test", test))
        },
        "models": results,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
