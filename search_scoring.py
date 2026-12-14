"""Small helpers for explaining relative face-search rankings."""
from collections.abc import Mapping, Sequence
from math import isfinite
from typing import Any


def top_score_gap(results: Sequence[Mapping[str, Any]]) -> float | None:
    """Return the gap between the two highest valid cosine-ranking scores."""
    scores = []
    for result in results:
        try:
            score = float(result["similarity"])
        except (KeyError, OverflowError, TypeError, ValueError):
            continue
        if isfinite(score) and 0.0 <= score <= 1.0:
            scores.append(score)

    if len(scores) < 2:
        return None

    scores.sort(reverse=True)
    return scores[0] - scores[1]


def format_similarity(score: object) -> str:
    """Format a cosine score as a percentage for display.

    Scores stay ranking values (the percentage is the same 0-1 scale shown
    on a 0-100% axis), but ``41.0%`` is immediately readable where
    ``0.410 / 1.000`` is not. Invalid values render as a dash instead of
    raising, so one malformed row cannot break a results grid.
    """
    try:
        value = float(score)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return "—"
    if not isfinite(value):
        return "—"
    value = min(1.0, max(0.0, value))
    return f"{value * 100:.1f}%"