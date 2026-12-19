"""Tests for duplicate named-person proposals, merging and refinement report."""
from __future__ import annotations

import json

import numpy as np

from face_core.vector_store import FaceVectorStore


def _basis(size: int = 32, count: int = 4) -> np.ndarray:
    rng = np.random.default_rng(7)
    matrix, _ = np.linalg.qr(rng.normal(size=(size, count)))
    return matrix.T.astype(np.float32)


def _variation(base, cosine, orthogonal):
    return (
        np.float32(cosine) * base
        + np.sqrt(1.0 - cosine * cosine) * orthogonal
    ).astype(np.float32)


def _store_with_two_similar_people(tmp_path) -> FaceVectorStore:
    store = FaceVectorStore(
        db_path=str(tmp_path / "face-vectors"),
        collection_name="merge-test",
    )
    basis = _basis()
    rows = {
        "p1_a": basis[0],
        "p1_b": _variation(basis[0], 0.90, basis[1]),
        "p2_a": _variation(basis[0], 0.80, basis[2]),
        "u1": _variation(basis[0], 0.70, basis[3]),
    }
    for face_id, vector in rows.items():
        store.add_face_embedding(face_id, vector, {
            "face_id": face_id,
            "image_path": f"/synthetic/{face_id}.jpg",
            "location": "10,210,210,10",
        })
    person_a = {"first_name": "Anna", "middle_names": "", "last_name": "Test"}
    person_b = {"first_name": "Hanna", "middle_names": "", "last_name": "Test"}
    store.assign_person_name("p1_a", person_a, person_id="person-a")
    store.assign_person_name("p1_b", person_a, person_id="person-a")
    store.assign_person_name("p2_a", person_b, person_id="person-b")
    return store


def test_duplicate_people_proposal_and_confirm_merge(tmp_path):
    store = _store_with_two_similar_people(tmp_path)
    proposals = store.get_person_merge_proposals(threshold=0.55)
    assert len(proposals) == 1
    proposal = proposals[0]
    assert {proposal["left_person_id"], proposal["right_person_id"]} == {
        "person-a", "person-b"
    }
    assert proposal["similarity"] >= 0.55
    assert proposal["left_face_count"] + proposal["right_face_count"] == 3

    outcome = store.merge_persons("person-b", "person-a", actor="tester")
    assert outcome["success"] is True
    assert outcome["merged_faces"] == 1
    assert outcome["target_name"] == "Anna Test"
    merged_face = store.get_face_by_id("p2_a")["metadata"]
    assert merged_face["person_id"] == "person-a"
    assert merged_face["full_name"] == "Anna Test"
    history = json.loads(merged_face["assignment_history"])
    assert history[-1]["action"] == "merged_person"
    assert history[-1]["from_person_id"] == "person-b"
    assert history[-1]["actor"] == "tester"
    assert history[-1]["from_fields"]["full_name"] == "Hanna Test"
    assert store.get_person_merge_proposals(threshold=0.55) == []

    undo = store.undo_person_merge(
        "person-b", "person-a", outcome["merged_at"], actor="reviewer"
    )
    assert undo["success"] is True
    assert undo["undone_faces"] == 1
    restored = store.get_face_by_id("p2_a")["metadata"]
    assert restored["person_id"] == "person-b"
    assert restored["full_name"] == "Hanna Test"
    restored_history = json.loads(restored["assignment_history"])
    assert restored_history[-1]["action"] == "undo_merge"
    assert restored_history[-1]["actor"] == "reviewer"
    assert store.get_faces_by_person_id("person-b")[0]["face_id"] == "p2_a"


def test_undo_person_merge_skips_faces_changed_after_the_merge(tmp_path):
    store = _store_with_two_similar_people(tmp_path)
    outcome = store.merge_persons("person-b", "person-a", actor="tester")
    assert outcome["success"] is True
    assert store.remove_person_name("p2_a", actor="tester") is True

    undo = store.undo_person_merge(
        "person-b", "person-a", outcome["merged_at"], actor="reviewer"
    )
    assert undo["success"] is False
    assert undo["undone_faces"] == 0
    assert undo["skipped_faces"] >= 1
    assert not store.get_face_by_id("p2_a")["metadata"].get("person_id")


def test_cannot_link_feedback_suppresses_duplicate_people_proposal(tmp_path):
    store = _store_with_two_similar_people(tmp_path)
    store.record_identity_feedback(
        "different", ["p1_a"], other_face_ids=["p2_a"], actor="tester"
    )
    assert store.get_person_merge_proposals(threshold=0.55) == []


def test_refinement_report_lists_actionable_counts(tmp_path):
    store = _store_with_two_similar_people(tmp_path)
    report = store.get_refinement_report(threshold=0.55)
    assert not report.get("error"), report
    assert report["named_people"] == 2
    assert report["duplicate_people"] == 1
    assert report["unnamed_faces"] == 1
    assert "merge_proposals" in report
    assert "split_proposals" in report
    assert "unscored_quality_faces" in report
