"""Tests for recognition profiles and their threshold policy."""
from __future__ import annotations

from face_core.recognition_policy import (
    DEFAULT_PROFILE,
    get_policy,
    normalise_profile,
    profile_choices,
)


def test_profiles_are_conservative_and_bounded():
    assert profile_choices() == ("fast", "balanced", "maximum_accuracy", "custom")
    assert normalise_profile("Maximum Accuracy") == "maximum_accuracy"
    assert normalise_profile("max-accuracy") == "maximum_accuracy"
    assert normalise_profile("unknown") == DEFAULT_PROFILE

    balanced = get_policy("balanced")
    maximum = get_policy("maximum_accuracy")
    fast = get_policy("fast")
    assert maximum.grouping_threshold(0.35) > balanced.grouping_threshold(0.35)
    assert maximum.grouping_margin > balanced.grouping_margin
    assert fast.grouping_margin < balanced.grouping_margin
    assert 0.0 <= fast.grouping_threshold(0.35) <= 1.0
    assert 0.0 <= maximum.grouping_threshold(1.0) <= 1.0
    assert maximum.merge_proposal_threshold(0.35) > fast.merge_proposal_threshold(0.35)
    assert "ensemble" in maximum.description.lower()
    assert "default" in maximum.description.lower()
    assert DEFAULT_PROFILE == "maximum_accuracy"
