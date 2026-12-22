"""Indexed incremental identity assignment.

This module combines the existing quality-aware multi-prototype matching with
conservative incremental assignment rules:

* candidates are retrieved through vector search by the caller;
* every candidate identity is scored with the existing multi-prototype blend;
* the required similarity and margin adapt to query quality and prototype
  support;
* ambiguous, low-quality or conflicting faces stay unassigned;
* user ``same`` links can force an identity, while user ``different`` links
  always block a person (cannot-link wins);
* an optional secondary resolver can decide only difficult cases.

Scores are ranking signals, not calibrated probabilities. Auto-assignment is
opt-in; no new threshold is enabled silently.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from face_core.config import FACE_AUTO_ASSIGN_AMBIGUITY_MARGIN, FACE_AUTO_ASSIGN_THRESHOLD
from face_core.identity_matching import match_person
from face_core.similarity import normalise_embedding


@dataclass(frozen=True)
class IncrementalPolicy:
    """Conservative decision policy for incremental assignment.

    ``base_threshold`` and ``margin`` are explicit opt-in values. The shipped
    default uses the documented legacy auto-assignment constants, but the
    feature itself is disabled by default in settings.
    """

    base_threshold: float = float(FACE_AUTO_ASSIGN_THRESHOLD)
    margin: float = float(FACE_AUTO_ASSIGN_AMBIGUITY_MARGIN)
    min_quality: float = 0.20
    quality_reference: float = 0.60
    quality_penalty_max: float = 0.10
    min_prototypes_for_full_support: int = 2
    missing_prototype_penalty: float = 0.05
    secondary_band: float = 0.05
    secondary_threshold: Optional[float] = None
    secondary_margin: Optional[float] = None
    candidate_lower_offset: float = 0.20
    # Decision tiers are ranking diagnostics, never calibrated probabilities.
    high_confidence_score_boost: float = 0.05
    high_confidence_margin_boost: float = 0.03
    ambiguous_band: float = 0.10

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def candidate_lower_bound(self) -> float:
        return max(0.0, min(0.99, self.base_threshold - self.candidate_lower_offset))


DEFAULT_POLICY = IncrementalPolicy()
SecondaryResolver = Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]


def _clamp(value: Any, default: float = 1.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(number):
        return default
    return max(0.0, min(1.0, number))


def assignment_trust_weight(
    metadata: Optional[Mapping[str, Any]],
    *,
    manual_weight: float = 1.0,
    high_confidence_weight: float = 0.5,
    provisional_weight: float = 0.15,
) -> float:
    """Return how strongly a face may shape identity prototypes.

    Manual assignments and legacy rows without history stay fully trusted.
    Unreviewed incremental assignments are bounded evidence: high-tier
    decisions contribute half weight, provisional decisions much less. This
    prevents a mistaken automatic assignment from immediately steering later
    matches, without freezing identity profiles or mutating stored labels.
    """
    metadata = metadata or {}
    try:
        history = json.loads(metadata.get("assignment_history") or "[]")
    except (TypeError, ValueError):
        return float(manual_weight)
    if not isinstance(history, list) or not history:
        return float(manual_weight)
    assigned = [
        event for event in history
        if isinstance(event, dict) and event.get("action") == "assigned"
    ]
    if not assigned:
        return float(manual_weight)
    latest = assigned[-1]
    source = str(latest.get("source") or "")
    reviewed = latest.get("reviewed", True)
    if source != "incremental_identity" or reviewed is True:
        return float(manual_weight)
    tier = str(latest.get("confidence_tier") or "provisional").lower()
    if tier == "high":
        return float(high_confidence_weight)
    return float(provisional_weight)


def quality_penalty(policy: IncrementalPolicy, query_quality: Any) -> float:
    """Return the threshold increase for a lower-quality query face."""
    quality = _clamp(query_quality, 1.0)
    if quality >= policy.quality_reference or policy.quality_reference <= 0:
        return 0.0
    deficit = (policy.quality_reference - quality) / policy.quality_reference
    return float(max(0.0, policy.quality_penalty_max) * min(1.0, max(0.0, deficit)))


def adaptive_parameters(
    policy: IncrementalPolicy,
    query_quality: Any,
    prototype_count: int,
) -> tuple[float, float, float]:
    """Return ``(threshold, margin, quality_penalty)`` for one query face."""
    penalty = quality_penalty(policy, query_quality)
    support_penalty = 0.0
    if prototype_count < max(1, int(policy.min_prototypes_for_full_support)):
        support_penalty = max(0.0, float(policy.missing_prototype_penalty))
    threshold = float(
        np.clip(
            policy.base_threshold + penalty + support_penalty,
            0.0,
            0.995,
        )
    )
    margin = float(
        np.clip(
            policy.margin + penalty * 0.5,
            0.0,
            0.5,
        )
    )
    return threshold, margin, penalty


def _feedback_conflicts(
    feedback: Optional[Mapping[str, Any]],
    face_id: str,
    face_to_person: Mapping[str, str],
) -> tuple[set[str], set[str]]:
    """Return ``(blocked_person_ids, same_linked_person_ids)`` for one face."""
    if not feedback or not face_id:
        return set(), set()
    blocked: set[str] = set()
    same_linked: set[str] = set()
    for pair in feedback.get("different") or []:
        try:
            first, second = str(pair[0]), str(pair[1])
        except (TypeError, IndexError):
            continue
        if first == face_id:
            other = second
        elif second == face_id:
            other = first
        else:
            continue
        person_id = face_to_person.get(other)
        if person_id:
            blocked.add(person_id)
    for pair in feedback.get("same") or []:
        try:
            first, second = str(pair[0]), str(pair[1])
        except (TypeError, IndexError):
            continue
        if first == face_id:
            other = second
        elif second == face_id:
            other = first
        else:
            continue
        person_id = face_to_person.get(other)
        if person_id:
            same_linked.add(person_id)
    return blocked, same_linked


def _candidate_summary(person_id: str, model: Mapping[str, Any], match: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "person_id": person_id,
        "score": float(match.get("score") or 0.0),
        "top1": float(match.get("top1") or 0.0),
        "top_k_mean": float(match.get("top_k_mean") or 0.0),
        "centroid": float(match.get("centroid") or 0.0),
        "prototype_count": len(model.get("prototypes") or []),
        "name": str((model.get("metadata") or {}).get("full_name") or ""),
    }


def _secondary_decision(
    resolver: Optional[SecondaryResolver],
    context: Dict[str, Any],
    policy: IncrementalPolicy,
    effective_threshold: float,
    effective_margin: float,
    blocked: set[str],
) -> Optional[Dict[str, Any]]:
    if resolver is None:
        return None
    try:
        proposal = resolver(context)
    except Exception:  # noqa: BLE001 - optional resolver must never crash assignment
        return None
    if not isinstance(proposal, Mapping):
        return None
    person_id = str(proposal.get("person_id") or "")
    if not person_id or person_id in blocked:
        return None
    candidate_ids = {item["person_id"] for item in context.get("candidates") or []}
    if person_id not in candidate_ids:
        return None
    threshold = (
        float(policy.secondary_threshold)
        if policy.secondary_threshold is not None
        else float(effective_threshold)
    )
    margin = (
        float(policy.secondary_margin)
        if policy.secondary_margin is not None
        else float(effective_margin)
    )
    score = _clamp(proposal.get("score"), 0.0)
    try:
        runner_up = float(proposal.get("runner_up_score"))
    except (TypeError, ValueError):
        runner_up = -1.0
    if score < threshold:
        return None
    if runner_up >= 0.0 and (score - runner_up) < margin:
        return None
    return {
        "person_id": person_id,
        "score": score,
        "runner_up_score": runner_up,
    }


def select_identity(
    query_embedding: Any,
    identities: Mapping[str, Mapping[str, Any]],
    *,
    face_id: str = "",
    feedback: Optional[Mapping[str, Any]] = None,
    face_to_person: Optional[Mapping[str, str]] = None,
    policy: IncrementalPolicy = DEFAULT_POLICY,
    query_quality: Any = None,
    secondary_resolver: Optional[SecondaryResolver] = None,
) -> Dict[str, Any]:
    """Decide whether one new face confidently belongs to a known identity.

    ``identities`` maps person id to a model with ``prototypes`` (and
    optionally ``centroid`` and ``metadata``). The caller normally limits this
    mapping to identities found by vector search. Returns a decision dict with
    ``action`` equal to ``"assign"`` or ``"leave_unassigned"``.
    """
    query = normalise_embedding(query_embedding)
    base_decision: Dict[str, Any] = {
        "face_id": str(face_id),
        "action": "leave_unassigned",
        "person_id": None,
        "reason": "no_candidates",
        "confidence_tier": "unknown",
        "uncertainty": None,
        "score": None,
        "top1": None,
        "runner_up_person_id": None,
        "runner_up_score": None,
        "margin": None,
        "effective_threshold": None,
        "effective_margin": None,
        "prototype_count": 0,
        "quality_penalty": 0.0,
        "secondary_used": False,
        "candidates": [],
    }
    if not np.any(query):
        base_decision["reason"] = "invalid_embedding"
        base_decision["confidence_tier"] = "unrecognized"
        return base_decision

    quality = _clamp(query_quality, 1.0) if query_quality is not None else 1.0
    if quality < policy.min_quality:
        base_decision["reason"] = "low_quality"
        base_decision["confidence_tier"] = "unrecognized"
        return base_decision

    face_to_person = face_to_person or {}
    blocked, same_linked = _feedback_conflicts(feedback, str(face_id), face_to_person)

    scored: List[Dict[str, Any]] = []
    for raw_person_id, model in identities.items():
        person_id = str(raw_person_id)
        if person_id in blocked:
            continue
        prototypes = list(model.get("prototypes") or [])
        if not prototypes:
            continue
        match = match_person(
            query,
            prototypes,
            model.get("centroid"),
        )
        if match.get("top1") is None:
            continue
        scored.append(_candidate_summary(person_id, model, match))

    scored.sort(key=lambda item: (-item["score"], item["person_id"]))
    base_decision["candidates"] = scored[:5]
    if not scored:
        base_decision["reason"] = "all_candidates_blocked" if blocked else "no_candidates"
        base_decision["confidence_tier"] = "blocked" if blocked else "unknown"
        return base_decision

    # User same-links are explicit corrections. They force the linked person
    # unless a different-person correction conflicts; cannot-link wins.
    if same_linked:
        linked = sorted(same_linked)
        if len(linked) > 1 or any(person_id in blocked for person_id in linked):
            base_decision["reason"] = "conflicting_user_links"
            base_decision["confidence_tier"] = "blocked"
            return base_decision
        forced_person = linked[0]
        if forced_person not in identities:
            base_decision["reason"] = "forced_person_not_candidate"
            base_decision["confidence_tier"] = "blocked"
            return base_decision
        forced_score = next(
            (item["score"] for item in scored if item["person_id"] == forced_person),
            None,
        )
        base_decision.update({
            "action": "assign",
            "person_id": forced_person,
            "reason": "user_same_link",
            "confidence_tier": "high",
            "score": forced_score,
            "top1": next(
                (item["top1"] for item in scored if item["person_id"] == forced_person),
                None,
            ),
        })
        return base_decision

    best = scored[0]
    runner_up = scored[1] if len(scored) > 1 else None
    effective_threshold, effective_margin, penalty = adaptive_parameters(
        policy, quality, int(best["prototype_count"])
    )
    best_margin = (
        best["score"] - runner_up["score"] if runner_up is not None else 1.0
    )
    base_decision.update({
        "score": best["score"],
        "top1": best["top1"],
        "runner_up_person_id": runner_up["person_id"] if runner_up else None,
        "runner_up_score": runner_up["score"] if runner_up else None,
        "margin": best_margin,
        "effective_threshold": effective_threshold,
        "effective_margin": effective_margin,
        "prototype_count": int(best["prototype_count"]),
        "quality_penalty": penalty,
        "uncertainty": {
            "score_minus_threshold": round(float(best["score"]) - effective_threshold, 6),
            "margin_minus_requirement": round(best_margin - effective_margin, 6),
            "prototype_support": int(best["prototype_count"]),
        },
    })

    passes_threshold = (
        best["score"] >= effective_threshold
        and best["top1"] >= effective_threshold
    )
    margin_ok = best_margin >= effective_margin
    strong_match = (
        best["score"] >= effective_threshold + policy.high_confidence_score_boost
        and best_margin >= effective_margin + policy.high_confidence_margin_boost
    )
    difficult = (
        (passes_threshold and not margin_ok)
        or (not passes_threshold and best["score"] >= effective_threshold - policy.secondary_band)
    )
    if passes_threshold and margin_ok:
        base_decision.update({
            "action": "assign",
            "person_id": best["person_id"],
            "reason": "high_confidence_match",
            "confidence_tier": "high" if strong_match else "provisional",
        })
        return base_decision

    if difficult and secondary_resolver is not None:
        context = {
            "face_id": str(face_id),
            "quality": quality,
            "threshold": effective_threshold,
            "margin": effective_margin,
            "best_person_id": best["person_id"],
            "best_score": best["score"],
            "runner_up_person_id": runner_up["person_id"] if runner_up else None,
            "runner_up_score": runner_up["score"] if runner_up else None,
            "candidates": scored,
        }
        resolved = _secondary_decision(
            secondary_resolver,
            context,
            policy,
            effective_threshold,
            effective_margin,
            blocked,
        )
        base_decision["secondary_used"] = True
        if resolved is not None:
            resolved_runner_up = float(resolved.get("runner_up_score", -1.0))
            resolved_margin = (
                float(resolved["score"]) - resolved_runner_up
                if resolved_runner_up >= 0.0 else 1.0
            )
            resolved_tier = "high" if (
                float(resolved["score"]) >= effective_threshold + policy.high_confidence_score_boost
                and resolved_margin >= effective_margin + policy.high_confidence_margin_boost
            ) else "provisional"
            base_decision.update({
                "action": "assign",
                "person_id": resolved["person_id"],
                "reason": "secondary_model_match",
                "confidence_tier": resolved_tier,
                "score": resolved["score"],
                "runner_up_score": (
                    resolved["runner_up_score"]
                    if resolved["runner_up_score"] >= 0
                    else base_decision["runner_up_score"]
                ),
            })
            return base_decision
        base_decision["reason"] = (
            "ambiguous_margin" if passes_threshold else "below_threshold"
        ) + "_secondary_unresolved"
        base_decision["confidence_tier"] = "ambiguous"
        return base_decision

    base_decision["reason"] = "ambiguous_margin" if passes_threshold else "below_threshold"
    base_decision["confidence_tier"] = (
        "ambiguous"
        if passes_threshold or best["score"] >= effective_threshold - policy.ambiguous_band
        else "unknown"
    )
    return base_decision


def build_identity_model(
    vectors: Sequence[Any],
    face_ids: Sequence[str],
    qualities: Optional[Sequence[Any]] = None,
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    max_prototypes: int = 5,
) -> Dict[str, Any]:
    """Build a prototype model from enrollment vectors for benchmarks/tests."""
    from face_core.face_grouping import centroid_of
    from face_core.face_quality import quality_weight
    from face_core.identity_matching import DEFAULT_MAX_PROTOTYPES, select_prototypes

    vectors = [normalise_embedding(vector) for vector in vectors]
    valid = [
        (str(face_id), vector)
        for face_id, vector in zip(face_ids, vectors)
        if np.any(vector)
    ]
    if not valid:
        return {
            "centroid": np.zeros(0, dtype=np.float32),
            "prototypes": [],
            "prototype_face_ids": [],
            "prototype_qualities": [],
            "face_ids": [],
            "metadata": dict(metadata or {}),
        }
    face_ids_valid = [face_id for face_id, _ in valid]
    vectors_valid = [vector for _, vector in valid]
    weights = [
        quality_weight(value)
        for value in (
            list(qualities)[: len(valid)]
            if qualities is not None
            else [1.0] * len(valid)
        )
    ]
    selected = select_prototypes(
        face_ids_valid,
        vectors_valid,
        weights,
        max_prototypes=min(int(max_prototypes), DEFAULT_MAX_PROTOTYPES),
    )
    return {
        "centroid": centroid_of(vectors_valid),
        "prototypes": [vectors_valid[index] for index in selected],
        "prototype_face_ids": [face_ids_valid[index] for index in selected],
        "prototype_qualities": [weights[index] for index in selected],
        "face_ids": face_ids_valid,
        "metadata": dict(metadata or {}),
    }
