import numpy as np
from biomarker_modeling.panel_benchmark import generate_panels, partition, matrix, run
from biomarker_modeling.panel import ALL_FEATURES


def test_group_disjoint_three_way_partition():
    panels, y = generate_panels(n_patients=200)
    groups = np.array([p.patient_id for p in panels])
    # Include repeated groups to exercise leakage guard.
    groups, y = np.repeat(groups, 2), np.repeat(y, 2)
    partitions = partition(y, groups)
    sets = [set(groups[part]) for part in partitions]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert sum(map(len, partitions)) == len(y)


def test_fixed_schema_matrix():
    panels, _ = generate_panels(n_patients=200)
    x = matrix(panels, ALL_FEATURES)
    assert x.shape == (200, len(ALL_FEATURES))
    assert np.isnan(x).any()
    assert not np.isinf(x).any()


def test_calibrated_benchmark_smoke():
    result = run(n_patients=200)
    assert result["scope"] == "synthetic_only_not_clinical_performance"
    assert sum(p["patients"] for p in result["partitions"].values()) == 200
    assert len(result["models"]) == 4
    for model in result["models"].values():
        for metrics in model.values():
            assert all(0 <= value <= 1 for value in metrics.values())
