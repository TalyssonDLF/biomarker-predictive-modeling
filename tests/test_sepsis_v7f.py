import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("optuna")

from biomarker_modeling import sepsis_v7f as v7f


def test_selection_requires_consistent_positive_ap_gain():
    fold_results = [
        {"models": {
            "logistic_regression": {"average_precision": logistic},
            "fixed_ensemble": {"average_precision": .2},
            "probability_ensemble": {"average_precision": probability},
            "rank_optimized": {"average_precision": rank},
        }}
        for logistic, probability, rank in zip(
            [.9, .9, .9, .1, .1, .1],
            [.22, .22, .22, .22, .19, .19],
            [.21, .21, .21, .21, .1, .1],
        )
    ]
    champion, stability = v7f.select_candidate(fold_results)
    assert champion == "probability_ensemble"
    assert stability[champion]["wins"] == 4
    assert not stability["logistic_regression"]["eligible"]
    assert not stability["rank_optimized"]["eligible"]
    for fold in fold_results:
        fold["models"]["probability_ensemble"]["average_precision"] = .2
    assert v7f.select_candidate(fold_results)[0] == v7f.BASELINE


def test_protocol_keeps_groups_and_partitions_separate(monkeypatch):
    frame = pd.DataFrame({
        "group": np.arange(120),
        "label": np.tile([0, 1], 60),
        "feature": np.tile([.2, .8], 60),
        "group_check": np.arange(120),
    })
    fitted_groups = []

    def fit_candidates(x, y, groups):
        fit_ids = set(groups)
        assert fit_ids <= set(range(60))
        fitted_groups.append(fit_ids)

        def predict(values):
            assert fit_ids.isdisjoint(values[:, 1])
            return {name: values[:, 0] for name in v7f.CANDIDATES}

        return predict

    monkeypatch.setattr(v7f, "fit_candidates", fit_candidates)
    evaluate, settings = v7f.fit_protocol(
        frame.iloc[:60], frame.iloc[60:80], frame.iloc[80:100], ["feature", "group_check"]
    )
    assert len(fitted_groups) == 7
    assert fitted_groups[-1] == set(range(60))
    assert settings["champion"] == v7f.BASELINE
    result = evaluate(frame.iloc[100:])
    assert result["models"][v7f.BASELINE]["average_precision"] == 1.0
    assert result["models"][v7f.BASELINE]["operating_point"]["confusion"]["fp"] == 0
    with pytest.raises(ValueError, match="Test group overlap"):
        evaluate(frame.iloc[80:100])
