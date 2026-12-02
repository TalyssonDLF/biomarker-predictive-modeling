"""Grouped outer cross-validation with independent inner calibration.

Synthetic evaluation only; no tuning or selection from outer test folds.
"""
import argparse
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from .model_registry import build_model, BASE_MODELS, OPTIONAL_MODELS
from .panel import ALL_FEATURES
from .panel_benchmark import generate_panels, matrix, _logits, _metrics


def grouped_folds(y, groups, seed=42, n_splits=4):
    x = np.zeros((len(y), 1))
    outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (dev, test) in enumerate(outer.split(x, y, groups)):
        inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed+fold+1)
        train_local, cal_local = next(inner.split(x[dev], y[dev], groups[dev]))
        train, cal = dev[train_local], dev[cal_local]
        sets = [set(groups[i]) for i in (train, cal, test)]
        if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
            raise RuntimeError("Group leakage")
        if any(len(np.unique(y[i])) != 2 for i in (train, cal, test)):
            raise ValueError("Each partition requires both labels")
        yield train, cal, test


def run(seed=42, n_patients=1000, n_splits=4, extended=False):
    panels, y = generate_panels(seed, n_patients)
    groups = np.asarray([p.patient_id for p in panels])
    x = matrix(panels, ALL_FEATURES)
    folds = list(grouped_folds(y, groups, seed, n_splits))
    names = BASE_MODELS + OPTIONAL_MODELS if extended else BASE_MODELS
    report = {}
    for name in names:
        fold_metrics = []
        for train, cal, test in folds:
            model = build_model(name, seed)
            model.fit(x[train], y[train])
            calibrator = LogisticRegression(max_iter=1000, random_state=seed)
            calibrator.fit(_logits(model.predict_proba(x[cal])[:, 1]), y[cal])
            raw = model.predict_proba(x[test])[:, 1]
            calibrated = calibrator.predict_proba(_logits(raw))[:, 1]
            fold_metrics.append({"raw": _metrics(y[test], raw),
                                 "calibrated": _metrics(y[test], calibrated)})
        summary = {}
        for stage in ("raw", "calibrated"):
            summary[stage] = {}
            for metric in ("average_precision", "roc_auc", "brier_score"):
                values = [f[stage][metric] for f in fold_metrics]
                summary[stage][metric] = {"mean": float(np.mean(values)),
                                           "fold_sd": float(np.std(values, ddof=1))}
        report[name] = {"folds": fold_metrics, "summary": summary}
    return {"scope": "synthetic_only_not_clinical_performance", "seed": seed,
            "n_patients": n_patients, "n_splits": n_splits, "models": report,
            "note": "Fold SD is descriptive, not a confidence interval."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--patients", type=int, default=1000)
    parser.add_argument("--folds", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(run(n_patients=args.patients, n_splits=args.folds,
                         extended=args.extended), indent=2, allow_nan=False))
