"""Deterministic, unit-aware research features."""
from .observations import NormalizedObservation


def interval_position(observation: NormalizedObservation) -> float | None:
    """Relative position in a supplied reference interval, not a z-score.

    Zero and one denote the lower and upper reference bounds. A reference
    interval is not a diagnostic threshold. Missing bounds stay missing.
    """
    low, high = observation.reference_low, observation.reference_high
    if low is None or high is None or low >= high:
        return None
    return (observation.value - low) / (high - low)
