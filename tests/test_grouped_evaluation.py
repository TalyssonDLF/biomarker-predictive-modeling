import numpy as np
import pytest
from biomarker_modeling.panel_benchmark import generate_panels, matrix
from biomarker_modeling.panel import ALL_FEATURES
from biomarker_modeling.grouped_evaluation import grouped_folds, run
from biomarker_modeling.model_registry import OPTIONAL_MODELS, build_model


def test_outer_folds_and_inner_groups():
    panels, y = generate_panels(n_patients=200)
    groups = np.repeat([p.patient_id for p in panels], 2)
    y = np.repeat(y, 2)
    tests = []
    for train, cal, test in grouped_folds(y, groups):
        a, b, c = (set(groups[i]) for i in (train, cal, test))
        assert not (a & b or a & c or b & c)
        tests.extend(test)
    assert sorted(tests) == list(range(len(y)))


def test_grouped_evaluation():
    result = run(n_patients=200, n_splits=3)
    assert len(result["models"]) == 2
    for model in result["models"].values():
        assert len(model["folds"]) == 3
        for stage in model["summary"].values():
            assert all(0 <= m["mean"] <= 1 for m in stage.values())


@pytest.mark.parametrize("name", OPTIONAL_MODELS)
def test_optional_models(name):
    pytest.importorskip(name)
    panels, y = generate_panels(n_patients=200)
    x = matrix(panels, ALL_FEATURES)
    model = build_model(name)
    model.fit(x[:150], y[:150])
    p = model.predict_proba(x[150:])
    assert p.shape == (50, 2)
    assert np.isfinite(p).all()
