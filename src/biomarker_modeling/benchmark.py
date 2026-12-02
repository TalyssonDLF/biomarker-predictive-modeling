"""Reproducible synthetic benchmark. No medical outcomes or predictions."""
import json
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def synthetic_data(seed: int = 42, n_patients: int = 1000):
    if n_patients < 100:
        raise ValueError("At least 100 synthetic groups required")
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_patients), 2)
    latent = rng.normal(size=(n_patients, 3))
    x = latent[groups] + rng.normal(scale=0.3, size=(len(groups), 3))
    # Arbitrary artificial endpoint, unrelated to any disease.
    logit = -1.4 + 1.2 * latent[:, 0] - 0.8 * latent[:, 1] + latent[:, 2] ** 2 * 0.4
    p = 1 / (1 + np.exp(-logit))
    y = rng.binomial(1, p)[groups]
    x[rng.random(x.shape) < 0.08] = np.nan
    return x, y, groups


def group_split(x, y, groups, seed: int = 42):
    train, test = next(GroupShuffleSplit(
        n_splits=1, test_size=0.25, random_state=seed
    ).split(x, y, groups))
    if set(groups[train]) & set(groups[test]):
        raise RuntimeError("Patient leakage detected")
    if len(np.unique(y[train])) != 2 or len(np.unique(y[test])) != 2:
        raise ValueError("Both partitions must contain both labels")
    return train, test


def run(seed: int = 42, n_patients: int = 1000) -> dict:
    x, y, groups = synthetic_data(seed, n_patients)
    train, test = group_split(x, y, groups, seed)
    models = {
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed)
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=100, random_state=seed
        ),
    }
    results = {}
    for name, model in models.items():
        model.fit(x[train], y[train])
        probabilities = model.predict_proba(x[test])[:, 1]
        results[name] = {
            "average_precision": float(average_precision_score(y[test], probabilities)),
            "roc_auc": float(roc_auc_score(y[test], probabilities)),
            "brier_score": float(brier_score_loss(y[test], probabilities)),
        }
    return {
        "scope": "synthetic_only_not_clinical_performance",
        "seed": seed,
        "train_groups": int(len(np.unique(groups[train]))),
        "test_groups": int(len(np.unique(groups[test]))),
        "test_prevalence": float(y[test].mean()),
        "models": results,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
