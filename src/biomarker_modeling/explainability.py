"""Aggregate native XGBoost TreeSHAP contributions on held-out artificial data."""
import numpy as np


def tree_shap_summary(model, x, feature_names):
    """Explain raw model margins, not calibrated probabilities or causality."""
    import xgboost as xgb
    if len(feature_names) != x.shape[1] or len(set(feature_names)) != len(feature_names):
        raise ValueError("Feature schema mismatch")
    booster = model.get_booster()
    matrix = xgb.DMatrix(x)
    contributions = booster.predict(matrix, pred_contribs=True, approx_contribs=False)
    margins = booster.predict(matrix, output_margin=True)
    if contributions.shape != (len(x), len(feature_names)+1):
        raise ValueError("Expected binary classifier contributions")
    residual = float(np.max(np.abs(contributions.sum(axis=1)-margins)))
    if not np.allclose(contributions.sum(axis=1), margins, atol=1e-4, rtol=1e-4):
        raise RuntimeError("TreeSHAP additivity check failed")
    importance = np.mean(np.abs(contributions[:, :-1]), axis=0)
    ranking = sorted(zip(feature_names, importance), key=lambda pair: (-pair[1], pair[0]))
    return {"scale": "uncalibrated_log_odds_margin", "n_explained": len(x),
            "max_additivity_residual": residual,
            "mean_absolute_contribution": [{"feature": name, "value": float(value)}
                                          for name, value in ranking],
            "note": "Associations in an artificial model, not causal or clinical explanations."}
