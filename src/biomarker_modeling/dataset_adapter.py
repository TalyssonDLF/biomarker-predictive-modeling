"""Streaming synthetic JSONL interchange contract; not a clinical data importer."""
import json
from datetime import datetime
from pathlib import Path
from .observations import Observation
from .panel import ResearchPanel
from .longitudinal import TimedPanel


def _fields(value, expected):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError("Unexpected or missing JSON fields")


def _unique_object(pairs):
    output = {}
    for k, v in pairs:
        if k in output:
            raise ValueError("Duplicate JSON field")
        output[k] = v
    return output


def decode_panel(line: str) -> TimedPanel:
    row = json.loads(line, object_pairs_hook=_unique_object)
    _fields(row, ("patient_id", "panel_id", "collected_at", "available_at", "observations"))
    if not isinstance(row["observations"], list):
        raise ValueError("Observations must be a list")
    observations = []
    for item in row["observations"]:
        _fields(item, ("loinc", "value", "unit", "source_id", "reference_low", "reference_high"))
        observations.append(Observation(**item))
    return TimedPanel(
        ResearchPanel(row["patient_id"], row["panel_id"], tuple(observations)),
        datetime.fromisoformat(row["collected_at"]),
        datetime.fromisoformat(row["available_at"]),
    )


def read_jsonl(path: str | Path):
    """Yield panels one line at a time; fail closed, without echoing source records."""
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield decode_panel(line)
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError(f"Invalid synthetic panel at line {line_no}") from None
