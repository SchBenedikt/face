"""Tests for learned identity feedback ("same person" / "different people").

The user can teach the grouping: confirmed same-person faces must stay
together, confirmed different people must never share a group or a person
suggestion. Feedback lives locally in the data directory and never contains
embeddings or images.
"""
from __future__ import annotations

import numpy as np

from face_core.face_grouping import group_embeddings
from face_core.identity_feedback import (
    clear_feedback,
    load_feedback,
    record_different,
    record_different_between,
    record_same,
)
from face_core.vector_store import FaceVectorStore


def _basis(size: int = 512, count: int = 8) -> np.ndarray:
    rng = np.random.default_rng(20261121)
    matrix, _ = np.linalg.qr(rng.normal(size=(size, count)))
    return matrix.T.astype(np.float32)


def _variation(base: np.ndarray, cosine: float, orthogonal: np.ndarray) -> np.ndarray:
    return (
        np.float32(cosine) * base
        + np.sqrt(1.0 - cosine * cosine) * orthogonal
    ).astype(np.float32)


def test_feedback_persists_and_latest_decision_wins(tmp_path):
    path = tmp_path / "identity_feedback.json"

    result = record_same(["B", "A", "A"], path=path)
    assert result["verdict"] == "same"
    assert result["pairs_added"] == 1
    assert load_feedback(path)["same"] == [("A", "B")]
    assert load_feedback(path)["different"] == []

    # A later "different" statement replaces the earlier "same" pair.
    record_different(["A", "B"], path=path)
    feedback = load_feedback(path)
    assert feedback["same"] == []
    assert feedback["different"] == [("A", "B")]
    assert len(feedback["events"]) == 2

    record_different_between(["A"], ["B", "C"], path=path)
    feedback = load_feedback(path)
    assert feedback["different"] == [("A", "B"), ("A", "C")]

    record_same(["A", "C"], path=path)
    feedback = load_feedback(path)
    assert feedback["same"] == [("A", "C")]
    assert feedback["different"] == [("A", "B")]

    assert clear_feedback(path) is True
    assert load_feedback(path)["counts"] == {"same": 0, "different": 0}


def test_cannot_link_splits_highly_similar_faces():
    basis = _basis()
    a0 = basis[0]
    a1 = _variation(a0, 0.8, basis[2])
    embeddings = [a0, a1]

    baseline = group_embeddings(["A0", "A1"], embeddings, threshold=0.6)
    assert len(baseline) == 1

    result = group_embeddings(
        ["A0", "A1"],
        embeddings,
        threshold=0.6,
        cannot_link=[("A0", "A1")],
    )
    assert sorted(group["face_ids"] for group in result) == [["A0"], ["A1"]]


def test_must_link_keeps_low_similarity_faces_together():
    basis = _basis()
    a0 = basis[0]
    a1 = _variation(a0, 0.1, basis[2])
    embeddings = [a0, a1]

    baseline = group_embeddings(["A0", "A1"], embeddings, threshold=0.6)
    assert len(baseline) == 2

    result = group_embeddings(
        ["A0", "A1"],
        embeddings,
        threshold=0.6,
        must_link=[("A0", "A1")],
    )
    assert len(result) == 1
    assert result[0]["face_ids"] == ["A0", "A1"]


def test_cannot_link_wins_over_contradicting_must_link():
    basis = _basis()
    a0 = basis[0]
    a1 = _variation(a0, 0.9, basis[2])
    result = group_embeddings(
        ["A0", "A1"],
        [a0, a1],
        threshold=0.6,
        must_link=[("A0", "A1")],
        cannot_link=[("A0", "A1")],
    )
    assert sorted(group["face_ids"] for group in result) == [["A0"], ["A1"]]


def test_must_link_does_not_break_cannot_link_transitively():
    basis = _basis()
    a0 = basis[0]
    a1 = _variation(a0, 0.9, basis[2])
    # B is highly similar to A0 but the user said B differs from A0.
    result = group_embeddings(
        ["A0", "A1", "B0"],
        [a0, a1, a1.copy()],
        threshold=0.6,
        must_link=[],
        cannot_link=[("A0", "B0")],
    )
    assignment = {
        face_id: index
        for index, group in enumerate(result)
        for face_id in group["face_ids"]
    }
    assert assignment["A0"] != assignment["B0"]


def _make_store(tmp_path) -> FaceVectorStore:
    store = FaceVectorStore(
        db_path=str(tmp_path / "face-vectors"),
        collection_name="feedback-test",
    )
    basis = _basis()
    a0, b0 = basis[0], basis[1]
    embeddings = {
        "A0": a0,
        "A1": _variation(a0, 0.78, basis[2]),
        "B0": b0,
        "B1": _variation(b0, 0.8, basis[3]),
    }
    for face_id, embedding in embeddings.items():
        store.add_face_embedding(face_id, embedding, {
            "face_id": face_id,
            "image_path": f"/synthetic/{face_id}.jpg",
            "location": "10,210,210,10",
        })
    return store


def _grouped_sets(result) -> list[set[str]]:
    return [set(group["face_ids"]) for group in result["groups"]]


def test_store_grouping_learns_from_persisted_feedback(tmp_path):
    store = _make_store(tmp_path)

    baseline = store.get_face_groups(threshold=0.68, min_size=1)
    assert {"A0", "A1"} in _grouped_sets(baseline)
    assert {"B0", "B1"} in _grouped_sets(baseline)

    store.record_identity_feedback("different", ["A0", "A1"], actor="tester")
    after_split = store.get_face_groups(threshold=0.68, min_size=1)
    assert {"A0", "A1"} not in _grouped_sets(after_split)
    assert {"A0"} in _grouped_sets(after_split)
    assert {"A1"} in _grouped_sets(after_split)

    # Correcting the decision ("these are the same person") restores the group.
    store.record_identity_feedback("same", ["A0", "A1"], actor="tester")
    after_same = store.get_face_groups(threshold=0.68, min_size=1)
    assert {"A0", "A1"} in _grouped_sets(after_same)

    feedback = store.get_identity_feedback()
    assert feedback["counts"] == {"same": 1, "different": 0}
    assert store.clear_identity_feedback() is True


def test_store_grouping_exposes_merge_and_split_proposals(tmp_path):
    store = FaceVectorStore(
        db_path=str(tmp_path / "face-vectors"),
        collection_name="proposal-test",
    )
    basis = _basis()
    a0 = basis[0]
    embeddings = {
        "A0": a0,
        "A1": _variation(a0, 0.80, basis[2]),
        "N0": _variation(a0, 0.66, basis[3]),
    }
    for face_id, embedding in embeddings.items():
        store.add_face_embedding(face_id, embedding, {
            "face_id": face_id,
            "image_path": f"/synthetic/{face_id}.jpg",
            "location": "10,210,210,10",
        })

    result = store.get_face_groups(threshold=0.68, min_size=1)

    assert not result.get("error"), result
    assert "merge_proposals" in result
    assert "split_proposals" in result
    # N0 is below 0.68 but close enough to A0 to be a merge hint.
    assert any(
        set(proposal["left_face_ids"] + proposal["right_face_ids"]) == {"A0", "A1", "N0"}
        for proposal in result["merge_proposals"]
    )

    # A cannot-link constraint removes the merge hint.
    store.record_identity_feedback("different", ["A0", "N0"], actor="tester")
    after_feedback = store.get_face_groups(threshold=0.68, min_size=1)
    assert not any(
        set(proposal["left_face_ids"] + proposal["right_face_ids"]) == {"A0", "A1", "N0"}
        for proposal in after_feedback["merge_proposals"]
    )


def test_store_blocks_person_suggestion_for_marked_different_person(tmp_path):
    store = _make_store(tmp_path)
    store.add_face_embedding("N0", _basis()[0], {
        "face_id": "N0",
        "image_path": "/synthetic/N0.jpg",
        "location": "10,210,210,10",
    })
    store.assign_person_name(
        "N0",
        {"first_name": "Erika", "middle_names": "", "last_name": "Test"},
    )

    baseline = store.get_face_groups(threshold=0.68, min_size=1)
    a_group = next(
        group for group in baseline["groups"] if "A0" in group["face_ids"]
    )
    assert a_group["suggested_person"] is not None
    assert a_group["suggested_person"]["full_name"] == "Erika Test"

    store.record_identity_feedback(
        "different", ["A0"], other_face_ids=["N0"], actor="tester"
    )
    after_feedback = store.get_face_groups(threshold=0.68, min_size=1)
    a_group = next(
        group for group in after_feedback["groups"]
        if "A0" in group["face_ids"]
    )
    assert a_group["suggested_person"] is None
