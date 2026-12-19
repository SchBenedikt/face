"""Continuous cluster optimization over indexed face profiles.

The optimizer works on person/cluster profiles built from quality-filtered
multi-prototype embeddings. Candidate clusters come from indexed nearest-face
searches (vector search), never from an exhaustive cluster-pair matrix.

Automatic actions are conservative and opt-in:

* duplicate clusters can be auto-merged only when both are unprotected (no
  manually confirmed face) and pass high bidirectional prototype and
  consistency thresholds;
* outliers, split candidates, uncertain duplicate merges and unassigned-face
  matches are suggestions for review;
* permanent different-person feedback always blocks a merge; same-person
  feedback raises a merge to a user must-link proposal;
* manual corrections remain protected.

Thresholds are explicit policy values and are not silently changed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from face_core.face_grouping import centroid_of
from face_core.face_quality import quality_weight
from face_core.identity_matching import (
    DEFAULT_MAX_PROTOTYPES,
    match_person,
    select_prototypes,
)
from face_core.similarity import normalise_embedding


@dataclass(frozen=True)
class OptimizationPolicy:
    """Explicit thresholds for proposals and automatic merges."""

    proposal_threshold: float = 0.55
    auto_merge_threshold: float = 0.82
    auto_merge_centroid_threshold: float = 0.72
    consistency_threshold: float = 0.55
    support_offset: float = 0.12
    auto_merge_min_prototypes: int = 2
    min_profile_quality: float = 0.35
    min_cluster_size_for_outlier: int = 3
    outlier_threshold: float = 0.42
    max_proposals: int = 200
    allow_manual_auto_merge: bool = False
    max_prototypes: int = DEFAULT_MAX_PROTOTYPES

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


DEFAULT_POLICY = OptimizationPolicy()


def is_manual_confirmed(metadata: Optional[Mapping[str, Any]]) -> bool:
    """Return True unless every assignment event is an unreviewed auto one.

    Existing rows without assignment history are treated as manually named so
    the optimizer never changes them automatically.
    """
    metadata = metadata or {}
    if not str(metadata.get("person_id") or "").strip():
        return False
    try:
        import json

        history = json.loads(metadata.get("assignment_history") or "[]")
    except (TypeError, ValueError):
        return True
    if not isinstance(history, list) or not history:
        return True
    assigned_events = [
        event for event in history
        if isinstance(event, dict) and event.get("action") == "assigned"
    ]
    if not assigned_events:
        return True
    latest = assigned_events[-1]
    source = str(latest.get("source") or "")
    reviewed = latest.get("reviewed", True)
    return not (source == "incremental_identity" and reviewed is False)


def build_cluster_profile(
    cluster_id: str,
    face_ids: Sequence[str],
    embeddings: Mapping[str, Any],
    metadata: Mapping[str, Mapping[str, Any]],
    *,
    max_prototypes: int = DEFAULT_MAX_PROTOTYPES,
    min_profile_quality: float = 0.35,
) -> Dict[str, Any]:
    """Build a quality-filtered prototype profile for one cluster/person."""
    ids: List[str] = []
    vectors: List[np.ndarray] = []
    qualities: List[float] = []
    manual_ids: List[str] = []
    for raw_face_id in face_ids:
        face_id = str(raw_face_id)
        vector = normalise_embedding(embeddings.get(face_id, ()))
        if not np.any(vector):
            continue
        meta = metadata.get(face_id) or {}
        raw_quality = meta.get("quality_score")
        quality = quality_weight(raw_quality)
        ids.append(face_id)
        vectors.append(vector)
        qualities.append(quality)
        if is_manual_confirmed(meta):
            manual_ids.append(face_id)
    if not ids:
        return {
            "cluster_id": str(cluster_id),
            "face_ids": [],
            "face_id_set": set(),
            "face_vectors": {},
            "prototypes": [],
            "prototype_face_ids": [],
            "centroid": np.zeros(0, dtype=np.float32),
            "manual_face_ids": [],
            "protected": False,
            "quality_excluded_face_ids": [],
            "low_trust_only": True,
            "metadata": {},
        }

    def is_low_trust(face_id: str) -> bool:
        meta = metadata.get(face_id) or {}
        return str(meta.get("embedding_trust") or "").lower() == "low"

    def has_low_quality(face_id: str) -> bool:
        raw = (metadata.get(face_id) or {}).get("quality_score")
        return raw is not None and float(quality_weight(raw)) < float(min_profile_quality)

    eligible_indices = [
        index
        for index, face_id in enumerate(ids)
        if not is_low_trust(face_id) and not has_low_quality(face_id)
    ]
    low_trust_only = False
    if not eligible_indices:
        # Keep a profile for diagnostics/proposals, but mark it low-trust so
        # it can never trigger an automatic merge.
        eligible_indices = list(range(len(ids)))
        low_trust_only = True
    eligible_ids = [ids[index] for index in eligible_indices]
    eligible_vectors = [vectors[index] for index in eligible_indices]
    eligible_qualities = [qualities[index] for index in eligible_indices]
    selected = select_prototypes(
        eligible_ids,
        eligible_vectors,
        eligible_qualities,
        max_prototypes=max(1, int(max_prototypes)),
    )
    prototypes = [eligible_vectors[index] for index in selected]
    prototype_face_ids = [eligible_ids[index] for index in selected]
    excluded = [face_id for face_id in ids if face_id not in set(eligible_ids)]
    return {
        "cluster_id": str(cluster_id),
        "face_ids": ids,
        "face_id_set": set(ids),
        "face_vectors": dict(zip(ids, vectors)),
        "prototypes": prototypes,
        "prototype_face_ids": prototype_face_ids,
        "centroid": centroid_of(eligible_vectors),
        "manual_face_ids": sorted(set(manual_ids)),
        "protected": bool(manual_ids),
        "quality_excluded_face_ids": excluded,
        "low_trust_only": low_trust_only,
        "metadata": dict(metadata.get(ids[0]) or {}),
    }


def make_constraint_index(
    feedback: Optional[Mapping[str, Any]],
) -> Dict[str, Dict[str, Set[str]]]:
    """Build face-level must-link/cannot-link maps once per optimizer run."""
    index: Dict[str, Dict[str, Set[str]]] = {
        "same": {},
        "different": {},
    }
    if not feedback:
        return index
    for kind in ("same", "different"):
        for pair in feedback.get(kind) or []:
            try:
                first, second = str(pair[0]), str(pair[1])
            except (TypeError, IndexError):
                continue
            if not first or not second or first == second:
                continue
            index[kind].setdefault(first, set()).add(second)
            index[kind].setdefault(second, set()).add(first)
    return index


def _cluster_constraint_faces(
    profile: Mapping[str, Any],
    constraint_index: Mapping[str, Mapping[str, Set[str]]],
    kind: str,
) -> Set[str]:
    result: Set[str] = set()
    mapping = constraint_index.get(kind) or {}
    for face_id in profile.get("face_ids") or []:
        result.update(mapping.get(face_id, ()))
    return result


def find_candidate_pairs_indexed(
    profiles: Mapping[str, Mapping[str, Any]],
    neighbor_lookup: Any,
    *,
    max_neighbors: int = 48,
    max_pairs: Optional[int] = None,
    max_lookups: Optional[int] = None,
    state: Optional[Dict[str, Any]] = None,
) -> List[Tuple[str, str]]:
    """Find candidate cluster pairs through nearest-face lookup.

    ``neighbor_lookup(face_id, embedding, k)`` returns nearby face IDs from an
    index (e.g. ChromaDB). Lookups run round-robin by prototype rank so every
    cluster gets its first prototype checked before any cluster gets its
    second. No all-pairs matrix is built.

    ``state`` makes the scan resumable: pass the same dict on the next call.
    ``max_lookups`` bounds work per call and ``max_pairs`` is a total pair
    cap. ``state['completed']`` tells whether all eligible clusters were seen.
    """
    face_to_cluster: Dict[str, str] = {}
    for cluster_id, profile in profiles.items():
        for face_id in profile.get("face_ids") or []:
            face_to_cluster[str(face_id)] = str(cluster_id)

    cluster_ids = sorted(str(cluster_id) for cluster_id in profiles)
    selections_by_cluster: Dict[str, List[Tuple[str, Any]]] = {
        cluster_id: [
            (str(face_id), vector)
            for face_id, vector in zip(
                profiles[cluster_id].get("prototype_face_ids") or [],
                profiles[cluster_id].get("prototypes") or [],
            )
        ]
        for cluster_id in cluster_ids
    }
    work: List[Tuple[str, str, Any]] = []
    max_rank = max(
        (len(selections) for selections in selections_by_cluster.values()),
        default=0,
    )
    for rank in range(max_rank):
        for cluster_id in cluster_ids:
            selections = selections_by_cluster[cluster_id]
            if rank < len(selections):
                face_id, vector = selections[rank]
                work.append((cluster_id, face_id, vector))

    if state is None:
        state = {}
    pairs_raw = state.get("pairs") or []
    pairs: Set[Tuple[str, str]] = set()
    for pair in pairs_raw:
        try:
            pairs.add((str(pair[0]), str(pair[1])))
        except (TypeError, IndexError):
            continue
    cursor = int(state.get("next_work_index") or 0)
    cursor = max(0, min(cursor, len(work)))
    lookups_done = 0

    while cursor < len(work):
        if max_lookups is not None and lookups_done >= int(max_lookups):
            break
        if max_pairs is not None and len(pairs) >= int(max_pairs):
            break
        cluster_id, face_id, vector = work[cursor]
        cursor += 1
        lookups_done += 1
        try:
            neighbors = neighbor_lookup(face_id, vector, int(max_neighbors))
        except Exception:  # noqa: BLE001 - leave cursor advanced so retry can resume
            continue
        cluster_ids_found: Set[str] = set()
        for neighbor in neighbors or []:
            if isinstance(neighbor, Mapping):
                neighbor_id = str(
                    neighbor.get("face_id") or neighbor.get("id") or neighbor
                )
            else:
                neighbor_id = str(neighbor)
            other_cluster = face_to_cluster.get(neighbor_id)
            if other_cluster and other_cluster != cluster_id:
                cluster_ids_found.add(other_cluster)
        for other_cluster in cluster_ids_found:
            left, right = sorted((cluster_id, other_cluster))
            if left != right:
                pairs.add((left, right))

    state["next_work_index"] = cursor
    state["pairs"] = [list(pair) for pair in sorted(pairs)]
    state["lookups_done"] = int(state.get("lookups_done") or 0) + lookups_done
    state["total_lookups"] = len(work)
    state["completed"] = cursor >= len(work)
    state["pair_limit_reached"] = bool(
        max_pairs is not None and len(pairs) >= int(max_pairs) and cursor < len(work)
    )
    return sorted(pairs)


def _directional_score(
    source: Mapping[str, Any],
    target: Mapping[str, Any],
    *,
    support_threshold: float,
) -> Tuple[float, float]:
    scores: List[float] = []
    for prototype in source.get("prototypes") or []:
        result = match_person(
            prototype,
            target.get("prototypes") or [],
            target.get("centroid"),
        )
        score = result.get("score")
        if score is not None:
            scores.append(float(score))
    if not scores:
        return 0.0, 0.0
    support = sum(1 for score in scores if score >= support_threshold) / len(scores)
    return float(max(scores)), float(support)


def score_duplicate_clusters(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    *,
    policy: OptimizationPolicy = DEFAULT_POLICY,
    constraint_index: Optional[Mapping[str, Mapping[str, Set[str]]]] = None,
    left_blocked_faces: Optional[Set[str]] = None,
    right_blocked_faces: Optional[Set[str]] = None,
    left_same_faces: Optional[Set[str]] = None,
    right_same_faces: Optional[Set[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Score one candidate cluster pair with multi-prototype consistency."""
    left_ids = set(left.get("face_ids") or [])
    right_ids = set(right.get("face_ids") or [])
    if not left_ids or not right_ids or left_ids & right_ids:
        return None

    blocked = False
    must_link = False
    if constraint_index is not None:
        if left_blocked_faces is None:
            left_blocked_faces = _cluster_constraint_faces(left, constraint_index, "different")
        if right_blocked_faces is None:
            right_blocked_faces = _cluster_constraint_faces(right, constraint_index, "different")
        blocked = bool(left_blocked_faces & right_ids or right_blocked_faces & left_ids)
        if left_same_faces is None:
            left_same_faces = _cluster_constraint_faces(left, constraint_index, "same")
        if right_same_faces is None:
            right_same_faces = _cluster_constraint_faces(right, constraint_index, "same")
        must_link = bool(left_same_faces & right_ids or right_same_faces & left_ids)
    if blocked:
        return None

    left_to_right, left_support = _directional_score(
        left, right, support_threshold=max(0.0, policy.proposal_threshold - policy.support_offset)
    )
    right_to_left, right_support = _directional_score(
        right, left, support_threshold=max(0.0, policy.proposal_threshold - policy.support_offset)
    )
    similarity = min(left_to_right, right_to_left)
    consistency = min(left_support, right_support)
    left_centroid = normalise_embedding(left.get("centroid", ()))
    right_centroid = normalise_embedding(right.get("centroid", ()))
    centroid_similarity = (
        float(np.clip(np.dot(left_centroid, right_centroid), -1.0, 1.0))
        if np.any(left_centroid) and np.any(right_centroid)
        else 0.0
    )
    protected = bool(left.get("protected") or right.get("protected"))
    if not must_link and similarity < float(policy.proposal_threshold):
        return None

    min_prototypes = min(
        len(left.get("prototypes") or []),
        len(right.get("prototypes") or []),
    )
    confidence_ok = (
        similarity >= float(policy.auto_merge_threshold)
        and centroid_similarity >= float(policy.auto_merge_centroid_threshold)
        and consistency >= float(policy.consistency_threshold)
        and min_prototypes >= int(policy.auto_merge_min_prototypes)
    )
    low_trust_only = bool(left.get("low_trust_only") or right.get("low_trust_only"))
    auto_allowed = (
        confidence_ok
        and not low_trust_only
        and (not protected or bool(policy.allow_manual_auto_merge))
    )
    if must_link:
        reason = "user_same_link_between_groups"
    elif auto_allowed:
        reason = "high_confidence_duplicate_profile"
    else:
        reason = "similar multi-prototype profiles"
    return {
        "left_cluster_id": str(left.get("cluster_id")),
        "right_cluster_id": str(right.get("cluster_id")),
        "similarity": float(similarity),
        "left_to_right": float(left_to_right),
        "right_to_left": float(right_to_left),
        "centroid_similarity": float(centroid_similarity),
        "consistency": float(consistency),
        "min_prototypes": int(min_prototypes),
        "protected": protected,
        "must_link": bool(must_link),
        "auto_merge": bool(auto_allowed),
        "requires_review": not auto_allowed,
        "reason": reason,
        "left_prototype_face_ids": list(left.get("prototype_face_ids") or []),
        "right_prototype_face_ids": list(right.get("prototype_face_ids") or []),
        "left_face_count": len(left_ids),
        "right_face_count": len(right_ids),
    }


def detect_cluster_outliers(
    profile: Mapping[str, Any],
    *,
    policy: OptimizationPolicy = DEFAULT_POLICY,
) -> List[Dict[str, Any]]:
    """Return weak members and low-quality profile exclusions for one cluster."""
    face_ids = list(profile.get("face_ids") or [])
    if len(face_ids) < max(2, int(policy.min_cluster_size_for_outlier)):
        return []
    vectors = profile.get("face_vectors") or {}
    prototypes = list(profile.get("prototypes") or [])
    prototype_ids = list(profile.get("prototype_face_ids") or [])
    all_vectors = np.stack([vectors[face_id] for face_id in face_ids]).astype(np.float32)
    total = all_vectors.sum(axis=0)
    manual_ids = set(profile.get("manual_face_ids") or [])
    outlier_threshold = max(0.0, float(policy.outlier_threshold))
    proposals: List[Dict[str, Any]] = []
    for index, face_id in enumerate(face_ids):
        if len(face_ids) < 2:
            continue
        other_centroid = normalise_embedding(total - all_vectors[index])
        prototype_similarities = [
            float(np.dot(vectors[face_id], prototype))
            for prototype_id, prototype in zip(prototype_ids, prototypes)
            if prototype_id != face_id
        ]
        max_proto = max(prototype_similarities) if prototype_similarities else 0.0
        centroid_sim = float(np.dot(vectors[face_id], other_centroid)) if np.any(other_centroid) else 0.0
        consistency = 0.6 * max_proto + 0.4 * centroid_sim
        raw_quality = (profile.get("metadata") or {}).get("quality_score")
        is_low_quality = face_id in set(profile.get("quality_excluded_face_ids") or [])
        if consistency >= outlier_threshold and not is_low_quality:
            continue
        reason = "weak_member_and_low_quality" if (
            consistency < outlier_threshold and is_low_quality
        ) else "low_quality" if is_low_quality else "weak_member"
        proposals.append({
            "cluster_id": str(profile.get("cluster_id")),
            "face_id": face_id,
            "consistency": float(consistency),
            "prototype_similarity": float(max_proto),
            "centroid_similarity": float(centroid_sim),
            "manual_confirmed": face_id in manual_ids,
            "protected": face_id in manual_ids,
            "reason": reason,
            "requires_review": True,
        })
    proposals.sort(key=lambda item: (item["consistency"], item["face_id"]))
    return proposals[: int(policy.max_proposals)]


def optimize_clusters(
    profiles: Mapping[str, Mapping[str, Any]],
    *,
    candidate_pairs: Sequence[Sequence[str]],
    feedback: Optional[Mapping[str, Any]] = None,
    policy: OptimizationPolicy = DEFAULT_POLICY,
) -> Dict[str, Any]:
    """Build merge/split/outlier/profile reports without changing data."""
    constraint_index = make_constraint_index(feedback)
    blocked_by_cluster: Dict[str, Set[str]] = {}
    same_by_cluster: Dict[str, Set[str]] = {}
    for cluster_id, profile in profiles.items():
        blocked_by_cluster[str(cluster_id)] = _cluster_constraint_faces(
            profile, constraint_index, "different"
        )
        same_by_cluster[str(cluster_id)] = _cluster_constraint_faces(
            profile, constraint_index, "same"
        )

    merge_proposals: List[Dict[str, Any]] = []
    seen_pairs: Set[Tuple[str, str]] = set()
    for pair in candidate_pairs:
        try:
            left_id, right_id = sorted((str(pair[0]), str(pair[1])))
        except (TypeError, IndexError):
            continue
        if left_id == right_id or (left_id, right_id) in seen_pairs:
            continue
        seen_pairs.add((left_id, right_id))
        left, right = profiles.get(left_id), profiles.get(right_id)
        if not left or not right:
            continue
        proposal = score_duplicate_clusters(
            left,
            right,
            policy=policy,
            constraint_index=constraint_index,
            left_blocked_faces=blocked_by_cluster.get(left_id, set()),
            right_blocked_faces=blocked_by_cluster.get(right_id, set()),
            left_same_faces=same_by_cluster.get(left_id, set()),
            right_same_faces=same_by_cluster.get(right_id, set()),
        )
        if proposal is not None:
            merge_proposals.append(proposal)
    merge_proposals.sort(
        key=lambda item: (
            not item["auto_merge"],
            not item["must_link"],
            -item["similarity"],
            item["left_cluster_id"],
            item["right_cluster_id"],
        )
    )
    merge_proposals = merge_proposals[: int(policy.max_proposals)]
    auto_merges = [item for item in merge_proposals if item["auto_merge"]]

    outlier_proposals: List[Dict[str, Any]] = []
    profile_updates: List[Dict[str, Any]] = []
    for cluster_id in sorted(profiles):
        profile = profiles[cluster_id]
        outliers = detect_cluster_outliers(profile, policy=policy)
        outlier_proposals.extend(outliers)
        profile_updates.append({
            "cluster_id": str(cluster_id),
            "face_count": len(profile.get("face_ids") or []),
            "prototype_face_ids": list(profile.get("prototype_face_ids") or []),
            "quality_excluded_face_ids": list(profile.get("quality_excluded_face_ids") or []),
            "outlier_face_ids": [item["face_id"] for item in outliers],
            "manual_face_count": len(profile.get("manual_face_ids") or []),
            "protected": bool(profile.get("protected")),
        })
    outlier_proposals.sort(
        key=lambda item: (item["consistency"], item["cluster_id"], item["face_id"])
    )
    outlier_proposals = outlier_proposals[: int(policy.max_proposals)]

    return {
        "policy": policy.to_dict(),
        "profile_count": len(profiles),
        "candidate_pair_count": len(seen_pairs),
        "merge_proposals": merge_proposals,
        "auto_merges": auto_merges,
        "outlier_proposals": outlier_proposals,
        "split_proposals": outlier_proposals,
        "profile_updates": profile_updates,
        "summary": {
            "merge_proposals": len(merge_proposals),
            "auto_merges": len(auto_merges),
            "outlier_proposals": len(outlier_proposals),
            "split_proposals": len(outlier_proposals),
            "profile_updates": len(profile_updates),
        },
    }
