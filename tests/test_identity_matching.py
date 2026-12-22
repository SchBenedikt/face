"""Tests for multi-prototype identity matching and prototype selection."""
from __future__ import annotations

import numpy as np
import pytest

from face_core.identity_matching import (
    match_person,
    match_person_matrix,
    select_prototypes,
)


def _basis(size: int = 8, count: int = 6) -> np.ndarray:
    rng = np.random.default_rng(42)
    matrix, _ = np.linalg.qr(rng.normal(size=(size, count)))
    return matrix.T.astype(np.float32)


def _variation(base, cosine, orthogonal):
    return (
        np.float32(cosine) * base
        + np.sqrt(1 - cosine * cosine) * orthogonal
    ).astype(np.float32)


def test_single_prototype_score_equals_cosine():
    basis = _basis()
    query = _variation(basis[0], 0.7, basis[2])
    result = match_person(query, [basis[0]])
    assert result["score"] == pytest.approx(0.7, abs=1e-5)
    assert result["top1"] == pytest.approx(0.7, abs=1e-5)


def test_prototype_selection_prefers_quality_and_diversity():
    basis = _basis()
    frontiers = np.stack([basis[0], basis[1], basis[2], basis[3]]).astype(np.float32)
    # Four near-duplicate frontal views (quality high) and one distinct profile
    # view (lower quality); max_prototypes=2 should keep one frontal and profile.
    embeddings = [
        basis[0],
        _variation(basis[0], 0.98, basis[4]),
        _variation(basis[0], 0.97, basis[5]),
        _variation(basis[0], 0.96, basis[4]),
        basis[1],  # orthogonal view
    ]
    face_ids = ["f0", "f1", "f2", "f3", "f4"]
    qualities = [0.95, 0.94, 0.93, 0.92, 0.35]
    selected = select_prototypes(face_ids, embeddings, qualities, max_prototypes=2)
    assert len(selected) == 2
    assert 4 in selected  # diverse orthogonal view beats near-duplicates
    assert selected[0] == 0  # highest-quality face starts the set
    assert set(selected) >= {0}
    assert frontiers.shape == (4, 8)


def test_multi_prototype_blend_handles_one_outlier_reference():
    basis = _basis()
    # Person has two consistent references and one unrelated/outlier reference.
    prototypes = [basis[0], _variation(basis[0], 0.85, basis[2]), basis[5]]
    query = _variation(basis[0], 0.80, basis[3])
    result = match_person(query, prototypes)
    unrelated = match_person(basis[4], prototypes)
    # Blending tempers one outlier reference while keeping the true match high.
    assert result["score"] > 0.5
    assert result["score"] < result["top1"]
    assert result["score"] > result["prototype_mean"]
    assert result["top1"] == pytest.approx(max(result["prototype_similarities"]))
    assert unrelated["score"] < result["score"]


def test_match_person_matrix_matches_single_calls():
    basis = _basis(16, 5)
    people = {
        "p1": {
            "prototypes": [basis[0], _variation(basis[0], 0.8, basis[2])],
            "centroid": basis[0],
        },
        "p2": {
            "prototypes": [basis[1]],
            "centroid": basis[1],
        },
    }
    queries = np.stack([basis[0], basis[1], basis[2]]).astype(np.float32)
    person_ids, matrix = match_person_matrix(queries, people)
    assert person_ids == ["p1", "p2"]
    for row, query in enumerate(queries):
        for column, person_id in enumerate(person_ids):
            expected = match_person(
                query,
                people[person_id]["prototypes"],
                people[person_id]["centroid"],
            )["score"]
            assert matrix[row, column] == pytest.approx(expected, abs=1e-5)


def test_store_builds_quality_aware_person_prototypes(tmp_path):
    from face_core.vector_store import FaceVectorStore

    basis = _basis(16, 5)
    store = FaceVectorStore(
        db_path=str(tmp_path / "prototype-vectors"),
        collection_name="prototype-test",
    )
    rows = {
        "p1_a": (basis[0], {"quality_score": 0.95}),
        "p1_b": (basis[0], {"quality_score": 0.9}),
        "p1_c": (_variation(basis[0], 0.9, basis[2]), {"quality_score": 0.2}),
        "p2_a": (basis[1], {"quality_score": 0.8}),
    }
    for index, (face_id, (vector, extra)) in enumerate(rows.items()):
        metadata = {
            "face_id": face_id,
            "image_path": f"/synthetic/{face_id}.jpg",
            "location": "10,210,210,10",
            **extra,
        }
        store.add_face_embedding(face_id, vector, metadata)
    person = {"first_name": "Anna", "middle_names": "", "last_name": "Test"}
    for face_id in ("p1_a", "p1_b", "p1_c"):
        store.assign_person_name(face_id, person, person_id="person-a")
    store.assign_person_name("p2_a", person | {"first_name": "Berta"}, person_id="person-b")

    models = store._person_prototypes(max_prototypes=2)
    assert set(models) == {"person-a", "person-b"}
    model = models["person-a"]
    assert len(model["prototypes"]) == 2
    # Highest-quality reference is always selected first.
    assert model["prototype_face_ids"][0] == "p1_a"
    assert model["metadata"].get("person_id") == "person-a"
    assert models["person-b"]["prototype_face_ids"] == ["p2_a"]
    # A different person's centroid/prototypes stay separate.
    assert np.dot(model["centroid"], models["person-b"]["centroid"]) == pytest.approx(0.0, abs=1e-6)

    # The UI-facing profile exposes only face IDs and qualities, no embeddings.
    profile = store.get_person_profile("person-a", max_prototypes=2)
    assert profile["face_count"] == 3
    assert profile["prototype_face_ids"][0] == "p1_a"
    assert len(profile["prototype_face_ids"]) == 2
    assert profile["prototype_qualities"][0] == pytest.approx(0.95)
    assert "embedding" not in profile


def test_prototype_selection_tolerates_bad_qualities_and_mixed_dimensions():
    basis = _basis()
    embeddings = [
        basis[0],
        _variation(basis[0], 0.9, basis[2]),
        np.ones(4, dtype=np.float32),
        np.full(8, np.nan, dtype=np.float32),
    ]
    selected = select_prototypes(
        ["a", "b", "wrong-dim", "nan"],
        embeddings,
        ["0.9", "bad"],
        max_prototypes=2,
    )
    assert len(selected) == 2
    assert set(selected) <= {0, 1}


def test_match_person_ignores_bad_dimensions_and_non_finite_queries():
    basis = _basis()
    mixed = match_person(
        basis[0],
        [basis[0], np.ones(4, dtype=np.float32)],
        np.ones(4, dtype=np.float32),
    )
    assert mixed["score"] == pytest.approx(1.0, abs=1e-6)
    assert mixed["top1"] == pytest.approx(1.0, abs=1e-6)
    assert mixed["centroid"] == pytest.approx(1.0, abs=1e-6)
    invalid = match_person([np.nan] * 8, [basis[0]], basis[0])
    assert invalid["score"] == 0.0

    people = {"p1": {"prototypes": [basis[0], np.ones(4, dtype=np.float32)]}}
    queries = np.stack([basis[0], np.full(8, np.nan, dtype=np.float32)])
    ids, scores = match_person_matrix(queries, people)
    assert ids == ["p1"]
    assert scores.shape == (2, 1)
    assert np.all(np.isfinite(scores))
    assert scores[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert scores[1, 0] == 0.0


def test_select_prototypes_honours_trusted_initial_indices():
    basis = _basis()
    embeddings = [basis[0], _variation(basis[0], 0.99, basis[2]), basis[1]]
    face_ids = ["trusted1", "trusted2", "outlier"]
    qualities = [0.7, 0.69, 0.99]
    # Without seeds the diverse high-quality outlier wins the second slot.
    plain = select_prototypes(face_ids, embeddings, qualities, max_prototypes=2)
    assert plain == [2, 0]
    seeded = select_prototypes(
        face_ids, embeddings, qualities,
        max_prototypes=2, initial_indices=[0],
    )
    assert seeded[0] == 0
    assert len(seeded) == 2
    assert set(seeded) <= {0, 1, 2}
    full = select_prototypes(
        face_ids, embeddings, qualities,
        max_prototypes=2, initial_indices=[0, 1],
    )
    assert full == [0, 1]
