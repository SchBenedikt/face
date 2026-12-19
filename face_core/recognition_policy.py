"""Recognition profiles and conservative decision policy.

Profiles change thresholds and margins, never the embedding model silently.
``maximum_accuracy`` uses the validated primary model with conservative
thresholds and multi-prototype matching; it does not claim an unvalidated
multi-model ensemble. All similarity values stay ranking signals, not
probabilities.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict


@dataclass(frozen=True)
class RecognitionPolicy:
    name: str
    display_name: str
    description: str
    grouping_threshold_offset: float
    grouping_margin: float
    merge_proposal_lower_margin: float
    split_outlier_margin: float
    merge_proposal_ratio: float
    quality_weighted_suggestions: bool = True

    def grouping_threshold(self, base_threshold: float) -> float:
        return max(0.0, min(1.0, float(base_threshold) + self.grouping_threshold_offset))

    def merge_proposal_threshold(self, grouping_threshold: float) -> float:
        return max(0.0, float(grouping_threshold) * self.merge_proposal_ratio)


POLICIES: Dict[str, RecognitionPolicy] = {
    "fast": RecognitionPolicy(
        name="fast",
        display_name="Fast",
        description=(
            "Uses the same model and grouping pass with fewer conservative "
            "margins. Use for quick review of large libraries."
        ),
        grouping_threshold_offset=0.0,
        grouping_margin=0.03,
        merge_proposal_lower_margin=0.08,
        split_outlier_margin=0.12,
        merge_proposal_ratio=0.88,
    ),
    "balanced": RecognitionPolicy(
        name="balanced",
        display_name="Balanced",
        description=(
            "Validated primary model, quality-aware prototypes, "
            "current grouping thresholds and a medium ambiguity margin."
        ),
        grouping_threshold_offset=0.0,
        grouping_margin=0.04,
        merge_proposal_lower_margin=0.08,
        split_outlier_margin=0.10,
        merge_proposal_ratio=0.88,
    ),
    "maximum_accuracy": RecognitionPolicy(
        name="maximum_accuracy",
        display_name="Maximum Accuracy",
        description=(
            "Default: conservative setting for the validated primary model: "
            "slightly stricter grouping threshold, larger ambiguity margin and "
            "stricter duplicate-person proposals. No unvalidated model "
            "ensemble is used."
        ),
        grouping_threshold_offset=0.02,
        grouping_margin=0.05,
        merge_proposal_lower_margin=0.06,
        split_outlier_margin=0.08,
        merge_proposal_ratio=0.92,
    ),
    "custom": RecognitionPolicy(
        name="custom",
        display_name="Custom",
        description=(
            "Uses the saved similarity threshold and default grouping margins. "
            "Adjust thresholds directly in the settings form."
        ),
        grouping_threshold_offset=0.0,
        grouping_margin=0.04,
        merge_proposal_lower_margin=0.08,
        split_outlier_margin=0.10,
        merge_proposal_ratio=0.88,
    ),
}

PROFILE_CHOICES = tuple(POLICIES)
DEFAULT_PROFILE = "maximum_accuracy"


def normalise_profile(name: Any) -> str:
    key = str(name or "").strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "maximum": "maximum_accuracy",
        "max": "maximum_accuracy",
        "max_accuracy": "maximum_accuracy",
        "maximum_accuracy": "maximum_accuracy",
    }
    key = aliases.get(key, key)
    return key if key in POLICIES else DEFAULT_PROFILE


def get_policy(name: Any) -> RecognitionPolicy:
    return POLICIES[normalise_profile(name)]


def profile_choices() -> tuple[str, ...]:
    return PROFILE_CHOICES


def policy_descriptions() -> Dict[str, str]:
    return {policy.display_name: policy.description for policy in POLICIES.values()}
