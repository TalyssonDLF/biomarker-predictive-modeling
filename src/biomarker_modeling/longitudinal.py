"""As-of-index feature construction for synthetic, timestamped panels."""
from dataclasses import dataclass
from datetime import datetime
from math import isfinite

from .panel import ResearchPanel, RAW_FEATURES, extract_features


def _aware(value):
    return isinstance(value, datetime) and value.utcoffset() is not None


@dataclass(frozen=True, slots=True)
class TimedPanel:
    panel: ResearchPanel
    collected_at: datetime
    available_at: datetime

    def __post_init__(self):
        if not isinstance(self.panel, ResearchPanel):
            raise ValueError("Invalid panel")
        if not _aware(self.collected_at) or not _aware(self.available_at):
            raise ValueError("Timezone-aware timestamps required")
        if self.available_at < self.collected_at:
            raise ValueError("Result availability precedes collection")


LONGITUDINAL_FEATURES = tuple(
    f"{name}_{suffix}" for name in RAW_FEATURES
    for suffix in ("latest", "previous", "delta", "days_between", "delta_per_day")
)


def longitudinal_features(history: tuple[TimedPanel, ...], *, patient_id: str,
                          index_at: datetime) -> dict[str, float | None]:
    """Only use results collected AND available at index time.

    Assay comparability across panels is a caller contract. No imputation.
    Duplicate collection times with competing measurements are rejected.
    """
    if not _aware(index_at) or not patient_id.startswith("synthetic-"):
        raise ValueError("Synthetic patient and timezone-aware index required")
    if any(p.panel.patient_id != patient_id for p in history):
        raise ValueError("Mixed-patient history")
    if len({p.panel.panel_id for p in history}) != len(history):
        raise ValueError("Duplicate panel ID")
    eligible = sorted((p for p in history if p.collected_at <= index_at
                       and p.available_at <= index_at), key=lambda p: p.collected_at)
    rows = [(p.collected_at, extract_features(p.panel)) for p in eligible]
    result = dict.fromkeys(LONGITUDINAL_FEATURES)
    for name in RAW_FEATURES:
        observed = [(t, row[name]) for t, row in rows if row[name] is not None]
        if len({t for t, _ in observed}) != len(observed):
            raise ValueError("Ambiguous same-time measurement")
        if not observed:
            continue
        latest_at, latest = observed[-1]
        result[f"{name}_latest"] = latest
        if len(observed) < 2:
            continue
        previous_at, previous = observed[-2]
        days = (latest_at - previous_at).total_seconds() / 86400
        delta = latest - previous
        rate = delta / days
        result.update({
            f"{name}_previous": previous, f"{name}_delta": delta if isfinite(delta) else None,
            f"{name}_days_between": days,
            f"{name}_delta_per_day": rate if isfinite(rate) else None,
        })
    return result
