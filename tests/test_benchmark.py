from biomarker_modeling.benchmark import synthetic_data, group_split, run


def test_patient_disjoint_split():
    x, y, groups = synthetic_data()
    train, test = group_split(x, y, groups)
    assert not set(groups[train]) & set(groups[test])
    assert len(train) + len(test) == len(x)


def test_synthetic_benchmark_outputs_bounded_metrics():
    result = run(n_patients=200)
    assert result["scope"] == "synthetic_only_not_clinical_performance"
    assert result["train_groups"] + result["test_groups"] == 200
    for metrics in result["models"].values():
        assert all(0 <= value <= 1 for value in metrics.values())
