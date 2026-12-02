import numpy as np
import pytest
from biomarker_modeling.longitudinal_benchmark import cohort, run
from biomarker_modeling.reporting import render_html, curve_data
from biomarker_modeling.panel import ALL_FEATURES
from biomarker_modeling.longitudinal import LONGITUDINAL_FEATURES


def test_cohort_is_reproducible():
    rows, y, groups = cohort(n_patients=200)
    rows2, y2, groups2 = cohort(n_patients=200)
    assert rows == rows2
    assert np.array_equal(y,y2)
    assert len(set(groups)) == 200
    assert np.array_equal(groups,groups2)
    assert set(rows[0]) == set(ALL_FEATURES + LONGITUDINAL_FEATURES)


def test_curve_coordinates():
    curves = curve_data(np.array([0,1,0,1]), np.array([.1,.9,.4,.7]))
    assert set(curves) == {"roc","precision_recall","calibration"}
    assert all(0 <= a <= 1 and 0 <= b <= 1 for points in curves.values() for a,b in points)


def test_research_report():
    report = run(n_patients=200)
    assert report["scope"] == "synthetic_only_not_clinical_performance"
    assert len(report["models"]) == 4
    assert sum(report["partitions"].values()) == 200
    html = render_html(report)
    assert "Synthetic research only" in html and "Precision" in html
    assert "<svg" in html


def test_native_tree_shap():
    pytest.importorskip("xgboost")
    from biomarker_modeling.model_registry import build_model
    from biomarker_modeling.explainability import tree_shap_summary
    rng = np.random.default_rng(42)
    x = rng.normal(size=(100,3))
    y = (x[:,0] > 0).astype(int)
    model = build_model("xgboost")
    model.fit(x[:80],y[:80])
    result = tree_shap_summary(model,x[80:],["a","b","c"])
    assert result["scale"] == "uncalibrated_log_odds_margin"
    assert result["n_explained"] == 20
    assert len(result["mean_absolute_contribution"]) == 3
    assert result["max_additivity_residual"] < .001
