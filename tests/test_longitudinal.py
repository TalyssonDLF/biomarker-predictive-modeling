from datetime import datetime, timedelta, timezone
import json
import pytest
from biomarker_modeling.observations import Observation
from biomarker_modeling.panel import ResearchPanel, extract_features, ALL_FEATURES
from biomarker_modeling.longitudinal import TimedPanel, longitudinal_features
from biomarker_modeling.dataset_adapter import decode_panel, read_jsonl

T = datetime(2025, 1, 1, tzinfo=timezone.utc)
PATIENT = "synthetic-a"


def timed(i, value, day, available_day=None, patient=PATIENT):
    collected = T + timedelta(days=day)
    available = T + timedelta(days=available_day if available_day is not None else day)
    obs = Observation("2160-0", value, "mg/dL", f"synthetic-source-{i}")
    return TimedPanel(ResearchPanel(patient, f"synthetic-panel-{i}", (obs,)),
                      collected, available)


def test_as_of_cutoff_excludes_future_and_delayed_results():
    history = (timed(1, 1, 0), timed(2, 2, 2), timed(3, 9, 3, 8), timed(4, 10, 6))
    row = longitudinal_features(history, patient_id=PATIENT, index_at=T+timedelta(days=4))
    assert row["creatinine_latest"] == 2
    assert row["creatinine_previous"] == 1
    assert row["creatinine_delta_per_day"] == .5
    assert row["glucose_latest"] is None


def test_reject_mixed_patients_and_timestamps():
    with pytest.raises(ValueError):
        longitudinal_features((timed(1, 1, 0, patient="synthetic-b"),),
                              patient_id=PATIENT, index_at=T)
    with pytest.raises(ValueError):
        TimedPanel(timed(1, 1, 0).panel, T.replace(tzinfo=None), T)
    with pytest.raises(ValueError):
        TimedPanel(timed(1, 1, 0).panel, T, T-timedelta(days=1))


def test_new_feature_schema():
    def obs(code, v, unit):
        return Observation(code, v, unit, "synthetic-source")
    row = extract_features(ResearchPanel(PATIENT, "synthetic-panel", (
        obs("1920-8", 40, "U/L"), obs("1742-6", 20, "U/L"),
        obs("3094-0", 16, "mg/dL"), obs("2160-0", 1, "mg/dL"),
        obs("2093-3", 180, "mg/dL"), obs("2085-9", 50, "mg/dL"),
    )))
    assert len(ALL_FEATURES) == 40
    assert row["ast_alt_ratio"] == 2
    assert row["bun_creatinine_ratio"] == 16
    assert row["non_hdl_cholesterol"] == 130


def test_jsonl(tmp_path):
    row = {"patient_id": PATIENT, "panel_id": "synthetic-panel",
           "collected_at": T.isoformat(), "available_at": T.isoformat(),
           "observations": [{"loinc": "2160-0", "value": 1, "unit": "mg/dL",
                             "source_id": "synthetic-source", "reference_low": None,
                             "reference_high": None}]}
    path = tmp_path / "panels.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert len(list(read_jsonl(path))) == 1
    row["unexpected"] = True
    with pytest.raises(ValueError):
        decode_panel(json.dumps(row))
    with pytest.raises(ValueError):
        decode_panel('{"patient_id":"a","patient_id":"b"}')
