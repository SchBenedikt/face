"""Tests for indexed incremental identity assignment."""
from __future__ import annotations

import json

import numpy as np
import pytest

from face_core.incremental_identity import (
    IncrementalPolicy,
    assignment_trust_weight,
    build_identity_model,
    select_identity,
)
from face_core.vector_store import FaceVectorStore


def _basis(size: int = 512, count: int = 12) -> np.ndarray:
    rng = np.random.default_rng(20261219)
    matrix, _ = np.linalg.qr(rng.normal(size=(size, count)))
    return matrix.T.astype(np.float32)


def _variation(base, cosine: float, orthogonal) -> np.ndarray:
    return (
        np.float32(cosine) * base
        + np.sqrt(1.0 - cosine * cosine) * orthogonal
    ).astype(np.float32)


def _add(store, face_id, embedding, **extra):
    metadata = {
        "face_id": face_id,
        "image_path": f"/synthetic/{face_id}.jpg",
        "location": "10,210,210,10",
        **extra,
    }
    store.add_face_embedding(face_id, embedding, metadata)


def _named_store(tmp_path):
    store = FaceVectorStore(
        db_path=str(tmp_path / "incremental-vectors"),
        collection_name="incremental-test",
    )
    basis = _basis()
    a, b = basis[0], basis[1]
    _add(store, "A0", a, quality_score=0.9)
    _add(store, "A1", _variation(a, 0.86, basis[2]), quality_score=0.85)
    _add(store, "A2", _variation(a, 0.80, basis[3]), quality_score=0.8)
    _add(store, "B0", b, quality_score=0.9)
    _add(store, "B1", _variation(b, 0.84, basis[4]), quality_score=0.8)
    person_a = {"first_name": "Anna", "middle_names": "", "last_name": "Test"}
    person_b = {"first_name": "Berta", "middle_names": "", "last_name": "Test"}
    for face_id in ("A0", "A1", "A2"):
        store.assign_person_name(face_id, person_a, person_id="person-a")
    for face_id in ("B0", "B1"):
        store.assign_person_name(face_id, person_b, person_id="person-b")
    return store, basis


def test_high_confidence_face_is_assigned_by_vector_search(tmp_path, monkeypatch):
    store, basis = _named_store(tmp_path)
    _add(
        store,
        "NEW",
        _variation(basis[0], 0.86, basis[5]),
        quality_score=0.9,
    )
    calls = []
    original_search = store.search_similar_faces

    def counted_search(*args, **kwargs):
        calls.append(1)
        return original_search(*args, **kwargs)

    monkeypatch.setattr(store, "search_similar_faces", counted_search)
    policy = IncrementalPolicy(base_threshold=0.60, margin=0.05)
    result = store.assign_new_faces_incrementally(
        policy=policy, apply=True, actor="tester"
    )

    assert result["success"], result
    assert result["assigned"] == 1
    assert result["planned_assignments"] == 1
    assert calls
    metadata = store.get_face_by_id("NEW")["metadata"]
    assert metadata["person_id"] == "person-a"
    assert metadata["full_name"] == "Anna Test"
    history = json.loads(metadata["assignment_history"])
    assert history[-1]["action"] == "assigned"
    assert history[-1]["source"] == "incremental_identity"
    assert history[-1]["reviewed"] is False
    assert history[-1]["actor"] == "tester"
    # Manually confirmed rows stay unchanged.
    assert store.get_face_by_id("A0")["metadata"]["person_id"] == "person-a"


def test_dry_run_reports_decision_without_writing(tmp_path):
    store, basis = _named_store(tmp_path)
    _add(store, "NEW", _variation(basis[0], 0.86, basis[5]), quality_score=0.9)
    result = store.assign_new_faces_incrementally(
        face_ids=["NEW"],
        policy=IncrementalPolicy(base_threshold=0.60, margin=0.05),
        apply=False,
    )
    assert result["planned_assignments"] == 1
    assert result["assigned"] == 0
    assert result["decisions"][0]["person_id"] == "person-a"
    assert not (store.get_face_by_id("NEW")["metadata"].get("person_id") or "").strip()


def test_ambiguous_face_stays_unassigned(tmp_path):
    store, basis = _named_store(tmp_path)
    mixed = basis[0] + basis[1]
    mixed = (mixed / np.linalg.norm(mixed)).astype(np.float32)
    _add(store, "MIXED", mixed, quality_score=0.9)
    result = store.assign_new_faces_incrementally(
        face_ids=["MIXED"],
        policy=IncrementalPolicy(base_threshold=0.60, margin=0.08),
        apply=True,
    )
    assert result["assigned"] == 0
    decision = result["decisions"][0]
    assert decision["action"] == "leave_unassigned"
    assert decision["reason"] == "ambiguous_margin"
    assert not (store.get_face_by_id("MIXED")["metadata"].get("person_id") or "").strip()


def test_quality_and_prototype_support_make_thresholds_adaptive():
    basis = _basis()
    identity = {"person-a": build_identity_model(
        [basis[0]], ["A0"], [0.9], metadata={"full_name": "Anna Test"}
    )}
    query = _variation(basis[0], 0.76, basis[2])
    policy = IncrementalPolicy(
        base_threshold=0.68,
        margin=0.02,
        quality_reference=0.60,
        quality_penalty_max=0.15,
        missing_prototype_penalty=0.05,
    )
    high = select_identity(query, identity, face_id="Q", policy=policy, query_quality=0.95)
    low = select_identity(query, identity, face_id="Q", policy=policy, query_quality=0.25)
    very_low = select_identity(query, identity, face_id="Q", policy=policy, query_quality=0.10)

    assert high["action"] == "assign"
    assert high["effective_threshold"] == pytest.approx(0.73)
    assert low["action"] == "leave_unassigned"
    assert low["reason"] == "below_threshold"
    assert low["effective_threshold"] > high["effective_threshold"]
    assert very_low["reason"] == "low_quality"

    # Two prototypes remove the missing-support penalty.
    two = {"person-a": build_identity_model(
        [basis[0], _variation(basis[0], 0.86, basis[3])],
        ["A0", "A1"],
        [0.9, 0.8],
    )}
    high_two = select_identity(query, two, face_id="Q", policy=policy, query_quality=0.95)
    assert high_two["effective_threshold"] == pytest.approx(0.68)


def test_cannot_link_and_manual_corrections_are_permanent(tmp_path):
    store, basis = _named_store(tmp_path)
    _add(store, "NEW", _variation(basis[0], 0.86, basis[5]), quality_score=0.9)
    policy = IncrementalPolicy(base_threshold=0.60, margin=0.05)

    store.record_identity_feedback("different", ["NEW", "A0"], actor="tester")
    blocked = store.assign_new_faces_incrementally(
        face_ids=["NEW"], policy=policy, apply=True
    )
    assert blocked["assigned"] == 0
    assert blocked["decisions"][0]["reason"] == "all_candidates_blocked"
    assert not (store.get_face_by_id("NEW")["metadata"].get("person_id") or "").strip()

    # Removing a name records a different-person correction and locks the
    # face out of automatic assignment.
    assert store.remove_person_name("A2", actor="tester") is True
    feedback = store.get_identity_feedback()
    different = {tuple(pair) for pair in feedback["different"]}
    assert ("A0", "A2") in different
    locked = store.assign_new_faces_incrementally(
        face_ids=["A2"], policy=policy, apply=True
    )
    assert locked["assigned"] == 0
    assert locked["decisions"][0]["reason"] == "manual_correction"
    assert not (store.get_face_by_id("A2")["metadata"].get("person_id") or "").strip()


def test_user_same_link_forces_assignment_and_cannot_link_wins_conflict(tmp_path):
    store, basis = _named_store(tmp_path)
    _add(store, "NEW", basis[6], quality_score=0.9)
    policy = IncrementalPolicy(base_threshold=0.90, margin=0.05)
    store.record_identity_feedback("same", ["NEW", "A0"], actor="tester")
    forced = store.assign_new_faces_incrementally(
        face_ids=["NEW"], policy=policy, apply=True
    )
    assert forced["assigned"] == 1
    assert forced["decisions"][0]["reason"] == "user_same_link"
    assert store.get_face_by_id("NEW")["metadata"]["person_id"] == "person-a"

    # A different-person correction for the same pair wins over same-link.
    store.record_identity_feedback("different", ["NEW", "A0"], actor="tester")
    conflicting = select_identity(
        basis[6],
        store._person_prototypes(),
        face_id="NEW",
        feedback=store.get_identity_feedback(),
        face_to_person={
            face_id: person_id
            for person_id, model in store._person_prototypes().items()
            for face_id in model.get("face_ids") or []
        },
        policy=policy,
        query_quality=0.9,
    )
    assert conflicting["action"] == "leave_unassigned"
    assert conflicting["person_id"] is None

    # If both constraints are stored, conflicting user links stay unassigned.
    conflict_both = select_identity(
        basis[6],
        store._person_prototypes(),
        face_id="NEW",
        feedback={"same": [["NEW", "A0"]], "different": [["NEW", "A0"]]},
        face_to_person={
            face_id: person_id
            for person_id, model in store._person_prototypes().items()
            for face_id in model.get("face_ids") or []
        },
        policy=policy,
        query_quality=0.9,
    )
    assert conflict_both["action"] == "leave_unassigned"
    assert conflict_both["reason"] == "conflicting_user_links"
    assert conflict_both["person_id"] is None


def test_secondary_resolver_runs_only_for_difficult_cases():
    basis = _basis()
    identities = {
        "person-a": build_identity_model([basis[0]], ["A0"], [0.9]),
        "person-b": build_identity_model([basis[1]], ["B0"], [0.9]),
    }
    policy = IncrementalPolicy(
        base_threshold=0.60,
        margin=0.08,
        missing_prototype_penalty=0.0,
        secondary_band=0.15,
    )
    calls = []

    def resolver(context):
        calls.append(context)
        return {"person_id": "person-a", "score": 0.97, "runner_up_score": 0.10}

    clear = select_identity(
        _variation(basis[0], 0.95, basis[2]),
        identities,
        face_id="CLEAR",
        policy=policy,
        secondary_resolver=resolver,
    )
    assert clear["action"] == "assign"
    assert calls == []

    mixed = basis[0] + basis[1]
    mixed = (mixed / np.linalg.norm(mixed)).astype(np.float32)
    resolved = select_identity(
        mixed,
        identities,
        face_id="MIXED",
        policy=policy,
        secondary_resolver=resolver,
    )
    assert len(calls) == 1
    assert resolved["action"] == "assign"
    assert resolved["reason"] == "secondary_model_match"
    assert resolved["secondary_used"] is True
    assert resolved["person_id"] == "person-a"

    unresolved = select_identity(
        mixed,
        identities,
        face_id="MIXED",
        policy=policy,
        secondary_resolver=lambda context: None,
    )
    assert unresolved["action"] == "leave_unassigned"
    assert unresolved["secondary_used"] is True
    assert unresolved["reason"].endswith("secondary_unresolved")


def test_decisions_do_not_depend_on_query_order():
    basis = _basis()
    identities = {
        "person-a": build_identity_model([basis[0], _variation(basis[0], 0.85, basis[2])], ["A0", "A1"], [0.9, 0.8]),
        "person-b": build_identity_model([basis[1]], ["B0"], [0.9]),
    }
    queries = {
        "Q1": _variation(basis[0], 0.84, basis[3]),
        "Q2": _variation(basis[1], 0.82, basis[4]),
        "Q3": ((basis[0] + basis[1]) / np.linalg.norm(basis[0] + basis[1])).astype(np.float32),
    }
    policy = IncrementalPolicy(base_threshold=0.60, margin=0.06, missing_prototype_penalty=0.0)
    forward = {
        face_id: select_identity(query, identities, face_id=face_id, policy=policy)
        for face_id, query in queries.items()
    }
    reverse = {
        face_id: select_identity(query, identities, face_id=face_id, policy=policy)
        for face_id, query in reversed(list(queries.items()))
    }
    for face_id in queries:
        assert forward[face_id]["action"] == reverse[face_id]["action"]
        assert forward[face_id]["person_id"] == reverse[face_id]["person_id"]
        assert forward[face_id]["reason"] == reverse[face_id]["reason"]


def test_same_link_bypass_requires_named_partner_and_assigns_face(tmp_path):
    store, basis = _named_store(tmp_path)
    policy = IncrementalPolicy(base_threshold=0.60, margin=0.05)
    _add(store, "C", _variation(basis[0], 0.86, basis[5]), quality_score=0.9)
    _add(store, "D", basis[6], quality_score=0.9)
    person = {"first_name": "Olga", "middle_names": "", "last_name": "Test"}
    assert store.assign_person_name("C", person, person_id="person-old")
    assert store.remove_person_name("C", actor="tester") is True

    # Same-link to another unnamed face must not bypass the manual guard.
    store.record_identity_feedback("same", ["C", "D"], actor="tester")
    blocked = store.assign_new_faces_incrementally(
        face_ids=["C"], policy=policy, apply=True
    )
    assert blocked["assigned"] == 0
    assert blocked["decisions"][0]["reason"] == "manual_correction"
    assert not (store.get_face_by_id("C")["metadata"].get("person_id") or "").strip()

    # A same-link to a named face is an explicit user correction and assigns.
    store.record_identity_feedback("same", ["C", "A0"], actor="tester")
    forced = store.assign_new_faces_incrementally(
        face_ids=["C"], policy=policy, apply=True
    )
    assert forced["assigned"] == 1
    assert forced["decisions"][0]["reason"] == "user_same_link"
    assert forced["decisions"][0]["person_id"] == "person-a"
    assert forced["decisions"][0]["confidence_tier"] == "high"
    assert store.get_face_by_id("C")["metadata"]["person_id"] == "person-a"


def test_decision_confidence_tiers_and_uncertainty_are_rank_diagnostics():
    basis = _basis()
    identity = {"person-a": build_identity_model([basis[0]], ["A0"], [0.9])}
    policy = IncrementalPolicy(
        base_threshold=0.60,
        margin=0.05,
        missing_prototype_penalty=0.0,
        high_confidence_score_boost=0.05,
        high_confidence_margin_boost=0.03,
        ambiguous_band=0.10,
    )
    strong = select_identity(
        _variation(basis[0], 0.95, basis[1]), identity,
        face_id="STRONG", policy=policy, query_quality=0.9,
    )
    assert strong["action"] == "assign"
    assert strong["confidence_tier"] == "high"
    assert strong["uncertainty"]["score_minus_threshold"] == pytest.approx(0.35, abs=1e-5)

    borderline = select_identity(
        _variation(basis[0], 0.62, basis[1]), identity,
        face_id="BORDER", policy=policy, query_quality=0.9,
    )
    assert borderline["action"] == "assign"
    assert borderline["confidence_tier"] == "provisional"

    ambiguous = select_identity(
        _variation(basis[0], 0.58, basis[1]), identity,
        face_id="AMBIG", policy=policy, query_quality=0.9,
    )
    assert ambiguous["action"] == "leave_unassigned"
    assert ambiguous["reason"] == "below_threshold"
    assert ambiguous["confidence_tier"] == "ambiguous"

    unrecognized = select_identity(
        basis[0], identity, face_id="LOWQ", policy=policy, query_quality=0.05,
    )
    assert unrecognized["confidence_tier"] == "unrecognized"
    unrelated = select_identity(
        basis[5], identity, face_id="FAR", policy=policy, query_quality=0.9,
    )
    assert unrelated["action"] == "leave_unassigned"
    assert unrelated["confidence_tier"] == "unknown"


def test_incremental_assignment_persists_confidence_tier(tmp_path):
    store, basis = _named_store(tmp_path)
    _add(store, "NEW", _variation(basis[0], 0.72, basis[5]), quality_score=0.9)
    policy = IncrementalPolicy(
        base_threshold=0.60, margin=0.05,
        missing_prototype_penalty=0.0,
        high_confidence_score_boost=0.20,
    )
    result = store.assign_new_faces_incrementally(
        face_ids=["NEW"], policy=policy, apply=True, actor="tester"
    )
    assert result["assigned"] == 1
    decision = result["decisions"][0]
    assert decision["confidence_tier"] == "provisional"
    assert result["assigned_tier_counts"] == {"provisional": 1}
    history = json.loads(
        store.get_face_by_id("NEW")["metadata"]["assignment_history"]
    )
    assert history[-1]["confidence_tier"] == "provisional"
    assert history[-1]["reviewed"] is False


def test_provisional_assignments_do_not_replace_trusted_prototypes(tmp_path):
    store, basis = _named_store(tmp_path)
    # An orthogonal, high-quality provisional assignment must not displace the
    # manually named reference faces or pull the identity centroid towards it.
    _add(store, "PROV", basis[1], quality_score=0.99)
    store.assign_person_name(
        "PROV", {"first_name": "Anna", "middle_names": "", "last_name": "Test"},
        person_id="person-a", assignment_source="incremental_identity",
        reviewed=False, confidence_tier="provisional",
    )
    model = store._person_prototypes(max_prototypes=3)["person-a"]
    assert set(model["prototype_face_ids"]) == {"A0", "A1", "A2"}
    assert "PROV" in model["provisional_face_ids"]
    assert "A0" in model["trusted_face_ids"]
    assert float(model["centroid"] @ basis[0]) > 0.95
    assert float(model["centroid"] @ basis[1]) < 0.2
    assert assignment_trust_weight({
        "assignment_history": json.dumps([{
            "action": "assigned", "source": "incremental_identity",
            "reviewed": False, "confidence_tier": "high",
        }])
    }) == 0.5
    assert assignment_trust_weight({}) == 1.0
