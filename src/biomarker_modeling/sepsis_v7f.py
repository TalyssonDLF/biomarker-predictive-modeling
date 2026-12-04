"""V7f: development-only candidate selection for the existing sepsis benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from . import sepsis_research as sepsis
from .accuracy_v7 import FIXED, operational_thresholds, paired_group
from .experts_v7c import group_folds
from .external_research import FoldSafeEstimator, split_grouped
from .nhanes import metrics
from .nhanes_advanced import apply_calibrator, classification, factory, fit_calibrator
from .nhanes_multicycle import crossfit
from .nhanes_v4c import convex_weights
from .ranking_v7e import EmpiricalRanks, ebm, gam, rank_weights

BASELINE = "fixed_ensemble"
CANDIDATES = ("logistic_regression", BASELINE, "probability_ensemble", "rank_optimized")
OUTER_SEEDS = (42, 73)
THRESHOLD = "precision_at_sensitivity_50"


def fit_candidates(x, y, groups):
    """Refit the four existing recipes using only the supplied training rows."""
    builders = {key: lambda key=key: factory(key, 1) for key in FIXED}
    builders.update({
        "gam": lambda: gam(False),
        "quantile_gam": lambda: gam(True),
        "ebm_additive": lambda: ebm(0),
        "ebm_interactions": lambda: ebm(5),
    })
    folds = group_folds(y, groups, False)
    models, columns = [], []
    for builder in builders.values():
        def make():
            return FoldSafeEstimator(builder())

        columns.append(crossfit(make, x, y, folds))
        models.append(make().fit(x, y))
    oof = np.column_stack(columns)
    weights = np.ones(len(y))
    base_mix = convex_weights(oof[:, :len(FIXED)], y, weights)
    probability_mix = convex_weights(oof, y, weights)
    ranks = EmpiricalRanks().fit(oof)
    rank_mix = rank_weights(ranks.transform(oof), y, weights, penalty=0.)

    def predict(values):
        p = np.column_stack([model.predict_proba(values)[:, 1] for model in models])
        return {
            "logistic_regression": p[:, 0],
            BASELINE: p[:, :len(FIXED)] @ base_mix,
            "probability_ensemble": p @ probability_mix,
            "rank_optimized": ranks.transform(p) @ rank_mix,
        }

    return predict


def select_candidate(fold_results):
    """Prefer mean paired AP gain, requiring strict gains on at least 2/3 of folds."""
    stability = {}
    for name in CANDIDATES:
        deltas = [
            fold["models"][name]["average_precision"]
            - fold["models"][BASELINE]["average_precision"]
            for fold in fold_results
        ]
        wins = sum(delta > 0 for delta in deltas)
        gain = float(np.mean(deltas))
        stability[name] = {
            "mean_ap_delta": gain,
            "wins": wins,
            "folds": len(deltas),
            "eligible": name != BASELINE and gain > 0 and wins * 3 >= len(deltas) * 2,
        }
    challengers = [name for name in stability if stability[name]["eligible"]]
    champion = max(challengers, key=lambda name: stability[name]["mean_ap_delta"], default=BASELINE)
    return champion, stability


def fit_protocol(train, calibration, threshold, names):
    x = train[list(names)].to_numpy(float)
    y = train.label.to_numpy()
    groups = train.group.to_numpy()
    development_ids = set(groups)
    for frame in (calibration, threshold):
        ids = set(frame.group)
        if development_ids & ids:
            raise ValueError("Development group overlap")
        development_ids.update(ids)

    fold_results = []
    for seed in OUTER_SEEDS:
        folds = group_folds(y, groups, False, seed=seed)
        for fold_index, (fit, validation) in enumerate(folds, start=1):
            predict = fit_candidates(x[fit], y[fit], groups[fit])
            labels = y[validation]
            fold_results.append({
                "seed": seed,
                "fold": fold_index,
                "n": len(validation),
                "positive": int(labels.sum()),
                "models": {
                    name: {
                        "average_precision": float(average_precision_score(labels, scores)),
                        "roc_auc": float(roc_auc_score(labels, scores)),
                    }
                    for name, scores in predict(x[validation]).items()
                },
            })
    champion, stability = select_candidate(fold_results)

    predict = fit_candidates(x, y, groups)
    cal = predict(calibration[list(names)].to_numpy(float))
    th = predict(threshold[list(names)].to_numpy(float))
    calibrators = {
        name: fit_calibrator(scores, calibration.label.to_numpy(), np.ones(len(calibration)))
        for name, scores in cal.items()
    }
    threshold_labels = threshold.label.to_numpy()
    cuts = {
        name: operational_thresholds(
            threshold_labels, apply_calibrator(calibrators[name], scores), np.ones(len(threshold))
        )[THRESHOLD]
        for name, scores in th.items()
    }

    def evaluate(test):
        if development_ids & set(test.group):
            raise ValueError("Test group overlap")
        labels = test.label.to_numpy()
        probabilities = {
            name: apply_calibrator(calibrators[name], scores)
            for name, scores in predict(test[list(names)].to_numpy(float)).items()
        }
        return {
            "n": len(test),
            "positive": int(labels.sum()),
            "prevalence": float(labels.mean()),
            "models": {
                name: {
                    **metrics(labels, scores),
                    "operating_point": classification(labels, scores, cuts[name]),
                }
                for name, scores in probabilities.items()
            },
            "paired_intervals": paired_group(labels, test.group.to_numpy(), probabilities, cuts),
        }

    return evaluate, {
        "champion": champion,
        "selection_rule": "Highest mean paired AP gain among challengers with positive gain on at least two thirds of outer folds; otherwise fixed ensemble.",
        "stability": stability,
        "validation_folds": fold_results,
        "threshold_policy": THRESHOLD,
        "thresholds": cuts,
        "partitions": {"fit": len(train), "calibration": len(calibration), "threshold": len(threshold)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/sepsis-v7f"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/v7f/report.json"))
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        development, source_a, flow_a = sepsis.load("A", args.cache)
        train, calibration, threshold, _ = split_grouped(development, external=True)
        names = sepsis.STATIC + tuple(f"{key}_{stat}" for key in sepsis.SERIES for stat in sepsis.STATS)
        evaluate, settings = fit_protocol(train, calibration, threshold, names)
        test, source_b, flow_b = sepsis.load("B", args.cache)
        results = evaluate(test)

    report = {
        "protocol": "V7f",
        "task": "sepsis",
        "features": names,
        "sources": [source_a, source_b],
        "eligibility": {"A": flow_a, "B": flow_b},
        "settings": settings,
        "tests": {"B": results},
        "limitations": [
            "Historical dataset B has been inspected in previous protocols. Results are exploratory.",
            "Repeated outer folds share training records; win counts describe stability and are not confidence intervals.",
            "The sensitivity target is applied in development. Sensitivity on B can differ.",
            "Fixed-hour shifted-label research endpoint. No clinical validation.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({"champion": settings["champion"], "stability": settings["stability"], "test": results},
                     allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
