"""Tests for continuous cluster optimization and reversible actions."""
from __future__ import annotations

import json

import numpy as np
import pytest

from face_core.cluster_optimizer import (
    OptimizationPolicy,
    build_cluster_profile,
    find_candidate_pairs_indexed,
    optimize_clusters,
    score_duplicate_clusters,
)
from face_core.incremental_identity import IncrementalPolicy
from face_core.vector_store import FaceVectorStore


def _basis(size: int = 512, count: int = 12) -> np.ndarray:
    rng = np.random.default_rng(20261220)
    matrix, _ = np.linalg.qr(rng.normal(size=(size, count)))
    return matrix.T.astype(np.float32)


def _variation(base, cosine: float, orthogonal) -> np.ndarray:
    return (
        np.float32(cosine) * base
        + np.sqrt(1.0 - cosine * cosine) * orthogonal
    ).astype(np.float32)


def _auto_metadata(face_id: str, person_id: str, quality: float = 0.85):
    return {
        "face_id": face_id,
        "person_id": person_id,
        "full_name": person_id.title(),
        "image_path": f"/synthetic/{face_id}.jpg",
        "location": "10,210,210,10",
        "quality_score": quality,
        "assignment_history": json.dumps([{
            "action": "assigned",
            "source": "incremental_identity",
            "reviewed": False,
            "at": "2026-01-01T00:00:00",
            "to_person_id": person_id,
        }]),
    }


def _manual_metadata(face_id: str, person_id: str, quality: float = 0.85):
    meta = _auto_metadata(face_id, person_id, quality)
    meta["assignment_history"] = json.dumps([{
        "action": "assigned",
        "source": "manual_review",
        "reviewed": True,
        "at": "2026-01-01T00:00:00",
        "to_person_id": person_id,
    }])
    return meta


def _profiles():
    basis = _basis()
    a, b = basis[0], basis[1]
    metadata = {
        "a0": _auto_metadata("a0", "person-a", 0.95),
        "a1": _auto_metadata("a1", "person-a", 0.9),
        "a2": _auto_metadata("a2", "person-a", 0.1),
        "b0": _auto_metadata("b0", "person-b", 0.95),
        "b1": _auto_metadata("b1", "person-b", 0.9),
        "m0": _manual_metadata("m0", "person-m", 0.95),
        "m1": _manual_metadata("m1", "person-m", 0.9),
    }
    embeddings = {
        "a0": a,
        "a1": _variation(a, 0.90, basis[2]),
        "a2": _variation(a, 0.86, basis[3]),
        "b0": _variation(a, 0.87, basis[4]),
        "b1": _variation(a, 0.84, basis[5]),
        "m0": _variation(b, 0.90, basis[6]),
        "m1": _variation(b, 0.86, basis[7]),
    }
    profiles = {
        "person-a": build_cluster_profile("person-a", ["a0", "a1", "a2"], embeddings, metadata),
        "person-b": build_cluster_profile("person-b", ["b0", "b1"], embeddings, metadata),
        "person-m": build_cluster_profile("person-m", ["m0", "m1"], embeddings, metadata),
    }
    return profiles, embeddings, metadata, basis


def test_profile_excludes_low_quality_faces_and_marks_manual_protection():
    profiles, _, _, _ = _profiles()
    person_a = profiles["person-a"]
    assert person_a["protected"] is False
    assert "a2" in person_a["quality_excluded_face_ids"]
    assert "a2" not in person_a["prototype_face_ids"]
    assert len(person_a["prototypes"]) <= 2
    person_m = profiles["person-m"]
    assert person_m["protected"] is True
    assert sorted(person_m["manual_face_ids"]) == ["m0", "m1"]


def test_duplicate_scoring_respects_protection_and_constraints():
    profiles, _, _, _ = _profiles()
    policy = OptimizationPolicy(
        proposal_threshold=0.55,
        auto_merge_threshold=0.60,
        auto_merge_centroid_threshold=0.55,
        consistency_threshold=0.5,
        auto_merge_min_prototypes=2,
        support_offset=0.05,
    )
    auto_pair = score_duplicate_clusters(
        profiles["person-a"], profiles["person-b"], policy=policy
    )
    assert auto_pair is not None
    assert auto_pair["auto_merge"] is True
    assert auto_pair["requires_review"] is False

    protected_pair = score_duplicate_clusters(
        profiles["person-a"], profiles["person-m"], policy=policy
    )
    assert protected_pair is None or protected_pair["auto_merge"] is False

    # Different-person feedback blocks the pair completely.
    blocked = score_duplicate_clusters(
        profiles["person-a"],
        profiles["person-b"],
        policy=policy,
        constraint_index={"different": {"a0": {"b0"}}, "same": {}},
    )
    assert blocked is None

    # Same-person feedback proposes a must-link merge with high priority.
    same = score_duplicate_clusters(
        profiles["person-a"],
        profiles["person-b"],
        policy=policy,
        constraint_index={"different": {}, "same": {"a0": {"b0"}}},
    )
    assert same is not None
    assert same["must_link"] is True
    assert same["reason"] == "user_same_link_between_groups"


def test_indexed_candidate_lookup_is_fair_and_resumable():
    basis = _basis()
    profiles = {}
    for name in ("z-cluster", "a-cluster", "m-cluster"):
        metadata = {}
        embeddings = {}
        face_ids = []
        for index in range(3):
            face_id = f"{name}-{index}"
            face_ids.append(face_id)
            embeddings[face_id] = basis[index]
            metadata[face_id] = {"quality_score": 0.9}
        profiles[name] = build_cluster_profile(
            name, face_ids, embeddings, metadata, max_prototypes=3
        )

    calls = []

    def lookup(face_id, vector, k):
        calls.append(face_id)
        # Every lookup returns a neighbour from one fixed other cluster.
        return ["z-cluster-0"] if not face_id.startswith("z") else ["a-cluster-0"]

    state = {}
    first = find_candidate_pairs_indexed(
        profiles, lookup, max_neighbors=2, max_lookups=1, state=state
    )
    assert calls == ["a-cluster-0"]
    assert state["completed"] is False
    second = find_candidate_pairs_indexed(
        profiles, lookup, max_neighbors=2, max_lookups=1, state=state
    )
    assert calls == ["a-cluster-0", "m-cluster-0"]
    third = find_candidate_pairs_indexed(
        profiles, lookup, max_neighbors=2, max_lookups=1, state=state
    )
    assert calls == ["a-cluster-0", "m-cluster-0", "z-cluster-0"]
    assert state["completed"] is False

    while not state.get("completed"):
        third = find_candidate_pairs_indexed(
            profiles, lookup, max_neighbors=2, max_lookups=1, state=state
        )
    # Every cluster got its first prototype before any got its second.
    assert calls.index("z-cluster-1") > calls.index("a-cluster-0")
    assert calls.index("z-cluster-1") > calls.index("a-cluster-1")
    assert set(third) >= {("a-cluster", "z-cluster")}

    # Iteration order of the input mapping does not change the work order.
    reversed_profiles = dict(reversed(list(profiles.items())))
    reversed_calls = []
    find_candidate_pairs_indexed(
        reversed_profiles,
        lambda face_id, vector, k: reversed_calls.append(face_id) or [],
        max_neighbors=2,
    )
    assert reversed_calls == [
        "a-cluster-0", "m-cluster-0", "z-cluster-0",
        "a-cluster-1", "m-cluster-1", "z-cluster-1",
        "a-cluster-2", "m-cluster-2", "z-cluster-2",
    ]


def test_indexed_candidate_lookup_returns_cross_cluster_pairs():
    profiles, _, _, _ = _profiles()

    def neighbors(face_id, embedding, k):
        return ["b0", "b1", "a0"] if face_id.startswith("a") else ["a0", "a1"]

    pairs = find_candidate_pairs_indexed(profiles, neighbors, max_neighbors=3)
    assert ("person-a", "person-b") in pairs
    assert ("person-a", "person-a") not in pairs


def test_optimizer_detects_outliers_and_never_exhaustively_pairs():
    profiles, _, _, _ = _profiles()
    policy = OptimizationPolicy(
        proposal_threshold=0.55,
        auto_merge_threshold=0.80,
        auto_merge_centroid_threshold=0.70,
        outlier_threshold=0.55,
        max_prototypes=2,
    )
    report = optimize_clusters(
        profiles,
        candidate_pairs=[("person-a", "person-b")],
        policy=policy,
    )
    assert report["candidate_pair_count"] == 1
    assert report["summary"]["merge_proposals"] >= 1
    # a2 is low quality and a weak member; manual outliers are review-only.
    outlier_ids = {item["face_id"] for item in report["outlier_proposals"]}
    assert "a2" in outlier_ids
    assert all(item["requires_review"] for item in report["outlier_proposals"])
    assert report["summary"]["profile_updates"] == len(profiles)


def test_store_auto_merges_only_unprotected_duplicates_and_rolls_back(tmp_path):
    store = FaceVectorStore(
        db_path=str(tmp_path / "optimizer-vectors"),
        collection_name="optimizer-test",
    )
    basis = _basis()
    a = basis[0]

    def add(face_id, vector, **extra):
        store.add_face_embedding(face_id, vector, {
            "face_id": face_id,
            "image_path": f"/synthetic/{face_id}.jpg",
            "location": "10,210,210,10",
            **extra,
        })

    for face_id, vector in {
        "a0": a,
        "a1": _variation(a, 0.90, basis[2]),
        "a2": _variation(a, 0.88, basis[3]),
        "b0": _variation(a, 0.86, basis[4]),
        "b1": _variation(a, 0.83, basis[5]),
    }.items():
        add(face_id, vector, quality_score=0.9)
    for face_id in ("a0", "a1", "a2"):
        assert store.assign_person_name(
            face_id,
            {"first_name": "Auto", "last_name": "Alpha"},
            person_id="auto-a",
            assignment_source="incremental_identity",
            reviewed=False,
        ) == "auto-a"
    for face_id in ("b0", "b1"):
        assert store.assign_person_name(
            face_id,
            {"first_name": "Auto", "last_name": "Beta"},
            person_id="auto-b",
            assignment_source="incremental_identity",
            reviewed=False,
        ) == "auto-b"

    # A manually confirmed person stays protected even if similar.
    add("m0", _variation(a, 0.88, basis[6]), quality_score=0.95)
    add("m1", _variation(a, 0.84, basis[7]), quality_score=0.9)
    for face_id in ("m0", "m1"):
        assert store.assign_person_name(
            face_id,
            {"first_name": "Manual", "last_name": "Person"},
            person_id="manual-m",
        ) == "manual-m"

    store.record_identity_feedback("different", ["a0", "m0"], actor="tester")
    policy = OptimizationPolicy(
        proposal_threshold=0.50,
        auto_merge_threshold=0.65,
        auto_merge_centroid_threshold=0.60,
        consistency_threshold=0.5,
        auto_merge_min_prototypes=2,
        support_offset=0.05,
        outlier_threshold=0.45,
    )
    result = store.optimize_clusters(
        policy=policy,
        apply_auto=True,
        reevaluate_unassigned=False,
    )
    assert result["success"], result
    assert result["summary"]["auto_merges_applied"] == 1
    assert len(result["applied_actions"]) == 1
    action = result["applied_actions"][0]
    assert action["type"] == "merge_persons"
    # The smaller auto cluster moved into the larger auto cluster.
    assert action["source_person_id"] == "auto-b"
    assert action["target_person_id"] == "auto-a"
    assert {face["face_id"] for face in store.get_faces_by_person_id("auto-a")} == {
        "a0", "a1", "a2", "b0", "b1"
    }
    # Manual identity and its faces were not modified.
    assert {face["face_id"] for face in store.get_faces_by_person_id("manual-m")} == {
        "m0", "m1"
    }
    # All proposals remain available for review; nothing else changed.
    assert result["report"]["summary"]["merge_proposals"] >= 1

    rollback = store.rollback_cluster_optimization(result["applied_actions"])
    assert rollback["success"] is True
    assert rollback["undone"] == 2
    assert {face["face_id"] for face in store.get_faces_by_person_id("auto-b")} == {
        "b0", "b1"
    }


def test_store_reevaluates_unassigned_faces_and_can_apply_reversibly(tmp_path):
    store = FaceVectorStore(
        db_path=str(tmp_path / "reevaluate-vectors"),
        collection_name="reevaluate-test",
    )
    basis = _basis()
    a = basis[0]
    for face_id, vector, quality in (
        ("a0", a, 0.95),
        ("a1", _variation(a, 0.88, basis[2]), 0.9),
        ("a2", _variation(a, 0.85, basis[3]), 0.9),
        ("new", _variation(a, 0.90, basis[4]), 0.9),
    ):
        store.add_face_embedding(face_id, vector, {
            "face_id": face_id,
            "image_path": f"/synthetic/{face_id}.jpg",
            "location": "10,210,210,10",
            "quality_score": quality,
        })
    for face_id in ("a0", "a1", "a2"):
        store.assign_person_name(
            face_id,
            {"first_name": "Anna", "last_name": "Test"},
            person_id="person-a",
            assignment_source="incremental_identity",
            reviewed=False,
        )
    optimization_policy = OptimizationPolicy(
        proposal_threshold=0.55,
        auto_merge_threshold=0.95,
        auto_merge_min_prototypes=2,
        outlier_threshold=0.40,
    )
    incremental_policy = IncrementalPolicy(base_threshold=0.55, margin=0.05)
    preview = store.optimize_clusters(
        policy=optimization_policy,
        apply_auto=False,
        apply_unassigned=False,
        incremental_policy=incremental_policy,
    )
    assert preview["unassigned_reevaluation"]["planned_assignments"] == 1
    assert not (store.get_face_by_id("new")["metadata"].get("person_id") or "").strip()

    applied = store.optimize_clusters(
        policy=optimization_policy,
        apply_auto=False,
        apply_unassigned=True,
        incremental_policy=incremental_policy,
    )
    assert applied["summary"]["unassigned_applied"] == 1
    assert store.get_face_by_id("new")["metadata"]["person_id"] == "person-a"
    assert any(action["type"] == "assign_face" for action in applied["applied_actions"])
    rollback = store.rollback_cluster_optimization(applied["applied_actions"])
    assert rollback["success"] is True
    assert not (store.get_face_by_id("new")["metadata"].get("person_id") or "").strip()


def test_low_trust_profiles_never_auto_merge():
    vector = np.zeros(8, dtype=np.float32)
    vector[0] = 1.0
    embeddings = {"x0": vector, "x1": vector, "y0": vector, "y1": vector}
    metadata = {
        "x0": {"quality_score": 0.9, "embedding_trust": "low"},
        "x1": {"quality_score": 0.85, "embedding_trust": "low"},
        "y0": {"quality_score": 0.9, "embedding_trust": "low"},
        "y1": {"quality_score": 0.85, "embedding_trust": "low"},
    }
    left = build_cluster_profile("left", ["x0", "x1"], embeddings, metadata)
    right = build_cluster_profile("right", ["y0", "y1"], embeddings, metadata)
    assert left["low_trust_only"] is True
    assert right["low_trust_only"] is True
    policy = OptimizationPolicy(
        proposal_threshold=0.5,
        auto_merge_threshold=0.5,
        auto_merge_centroid_threshold=0.5,
        consistency_threshold=0.5,
        auto_merge_min_prototypes=2,
        support_offset=0.05,
    )
    scored = score_duplicate_clusters(left, right, policy=policy)
    assert scored is not None
    assert scored["auto_merge"] is False
    assert scored["reason"] != "high_confidence_duplicate_profile"
