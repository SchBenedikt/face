"""Regression tests for face identity grouping and similarity calibration.

The search used to treat ChromaDB's squared L2 distance as a Euclidean
distance, so a true cosine of 0.74 was reported as 0.86. That made the old
0.8 auto-assignment threshold behave like a much lower one and hid the real
similarity from the user. These tests pin the corrected scale and the new
reviewed grouping behaviour.
"""
from __future__ import annotations

import numpy as np
import pytest

from face_core.vector_store import FaceVectorStore

FACES_A = ("A0", "A1", "A2", "A3")
FACES_B = ("B0", "B1", "B2", "B3")


def _basis(size: int = 512, count: int = 12) -> np.ndarray:
    rng = np.random.default_rng(20261121)
    matrix, _ = np.linalg.qr(rng.normal(size=(size, count)))
    return matrix.T.astype(np.float32)


def _variation(base: np.ndarray, cosine: float, orthogonal: np.ndarray) -> np.ndarray:
    return (
        np.float32(cosine) * base
        + np.sqrt(1.0 - cosine * cosine) * orthogonal
    ).astype(np.float32)


def _make_store(tmp_path, named: dict[str, str] | None = None) -> FaceVectorStore:
    store = FaceVectorStore(
        db_path=str(tmp_path / "face-vectors"),
        collection_name="grouping-test",
    )
    basis = _basis()
    a0, b0 = basis[0], basis[1]
    embeddings = {
        "A0": a0,
        "A1": _variation(a0, 0.74, basis[2]),
        "A2": _variation(a0, 0.78, basis[3]),
        "A3": _variation(a0, 0.86, basis[4]),
        "B0": b0,
        "B1": _variation(b0, 0.72, basis[5]),
        "B2": _variation(b0, 0.81, basis[6]),
        "B3": _variation(b0, 0.85, basis[7]),
    }
    for face_id, embedding in embeddings.items():
        store.add_face_embedding(face_id, embedding, {
            "face_id": face_id,
            "image_path": f"/synthetic/{face_id}.jpg",
            "location": "10,210,210,10",
        })
    for face_id, name in (named or {}).items():
        store.assign_person_name(face_id, {
            "first_name": name,
            "middle_names": "",
            "last_name": "Test",
        })
    return store


def test_search_reports_true_cosine_instead_of_inflated_distance(tmp_path):
    store = _make_store(tmp_path)
    hits = store.search_similar_faces(
        store.get_face_by_id("A0")["embedding"],
        n_results=10,
        min_similarity=0.0,
    )
    by_id = {hit["face_id"]: hit for hit in hits}

    assert by_id["A1"]["similarity"] == pytest.approx(0.74, abs=0.01)
    assert by_id["A1"]["similarity"] < 0.80
    assert by_id["A1"]["cosine_similarity"] == pytest.approx(0.74, abs=0.01)
    assert by_id["A0"]["similarity"] == pytest.approx(1.0, abs=1e-6)


def test_grouping_recovers_two_identities_without_mixing(tmp_path):
    store = _make_store(tmp_path)

    result = store.get_face_groups(threshold=0.68, min_size=2)

    assert not result.get("error"), result
    assert result["unnamed_faces"] == 8
    assert result["grouped_faces"] == 8
    assert result["singletons"] == 0
    assert len(result["groups"]) == 2
    grouped = [set(group["face_ids"]) for group in result["groups"]]
    assert set(FACES_A) in grouped
    assert set(FACES_B) in grouped
    assert all(group["size"] == 4 for group in result["groups"])
    assert all(
        0.0 <= face["group_similarity"] <= 1.0
        for group in result["groups"]
        for face in group["faces"]
    )


def test_similar_faces_are_suggestions_until_individually_reviewed(tmp_path):
    store = _make_store(tmp_path)

    result = store.assign_person_name_with_auto_matching(
        "A0",
        {"first_name": "Anna", "middle_names": "", "last_name": "Test"},
        similarity_threshold=0.65,
    )

    assert result["success"], result
    assert result["total_assigned"] == 1, result
    assert result["requires_review"] is True
    assert {item["face_id"] for item in result["similar_faces"]} == set(FACES_A) - {"A0"}
    named = store.get_faces_by_person_id(result["person_id"])
    assert {face["face_id"] for face in named} == {"A0"}
    assert result["skipped_ambiguous"] == 0


def test_legacy_auto_assignment_api_never_writes_similar_identities(tmp_path):
    store = _make_store(tmp_path)
    store.assign_person_name(
        "A0",
        {"first_name": "Anna", "last_name": "Test"},
        person_id="person-a",
    )

    assigned_count = store.auto_assign_similar_faces(
        "A0", similarity_threshold=0.65
    )

    assert assigned_count == 0
    assert {face["face_id"] for face in store.get_faces_by_person_id("person-a")} == {"A0"}
    for face_id in set(FACES_A) - {"A0"}:
        face = store.get_face_by_id(face_id)
        assert not (face["metadata"].get("person_id") or "").strip()


def test_ambiguous_face_is_never_named_without_confirmation(tmp_path):
    store = _make_store(tmp_path)
    basis = _basis()
    # A face halfway between two identities: 0.707 to each anchor. It must not
    # inherit whichever name happened to be processed first.
    mixed = (
        basis[0] + basis[1]
    ) / np.linalg.norm(basis[0] + basis[1])
    store.add_face_embedding("MIXED", mixed.astype(np.float32), {
        "face_id": "MIXED",
        "image_path": "/synthetic/MIXED.jpg",
        "location": "10,210,210,10",
    })
    store.assign_person_name("B0", {
        "first_name": "Berta",
        "middle_names": "",
        "last_name": "Test",
    })

    result = store.assign_person_name_with_auto_matching(
        "A0",
        {"first_name": "Anna", "middle_names": "", "last_name": "Test"},
        similarity_threshold=0.65,
    )

    assert result["success"], result
    assert any(item["face_id"] == "MIXED" for item in result["similar_faces"])
    mixed_face = store.get_face_by_id("MIXED")
    assert not (mixed_face["metadata"].get("person_id") or "").strip()


def test_group_suggests_a_matching_named_person(tmp_path):
    store = _make_store(tmp_path)
    # The named face is excluded from the clusters but should be suggested.
    store.add_face_embedding(
        "N0",
        _basis()[0],
        {
            "face_id": "N0",
            "image_path": "/synthetic/N0.jpg",
            "location": "10,210,210,10",
        },
    )
    store.assign_person_name("N0", {
        "first_name": "Erika",
        "middle_names": "",
        "last_name": "Test",
    })

    result = store.get_face_groups(threshold=0.68, min_size=2)

    assert not result.get("error"), result
    a_group = next(group for group in result["groups"] if "A0" in group["face_ids"])
    suggestion = a_group["suggested_person"]
    assert suggestion is not None, a_group
    assert suggestion["full_name"] == "Erika Test"
    assert suggestion["similarity"] >= 0.68


def test_grouping_scales_to_many_identities():
    """A larger synthetic collection groups quickly and keeps identities apart."""
    from face_core.face_grouping import group_embeddings

    rng = np.random.default_rng(31)
    identity_count = 120
    faces_per_identity = 4
    dimension = 128
    bases = rng.normal(size=(identity_count, dimension)).astype(np.float32)
    bases /= np.linalg.norm(bases, axis=1, keepdims=True)

    face_ids = []
    embeddings = []
    for identity in range(identity_count):
        for index in range(faces_per_identity):
            cosine = rng.uniform(0.72, 0.92)
            orthogonal = rng.normal(size=dimension).astype(np.float32)
            orthogonal -= orthogonal.dot(bases[identity]) * bases[identity]
            orthogonal /= np.linalg.norm(orthogonal)
            vector = cosine * bases[identity] + np.sqrt(1 - cosine * cosine) * orthogonal
            face_ids.append(f"id{identity:03d}_{index}")
            embeddings.append(vector.astype(np.float32))

    groups = group_embeddings(face_ids, embeddings, threshold=0.55)
    assignment = {}
    for group_index, group in enumerate(groups):
        for face_id in group["face_ids"]:
            assignment[face_id] = group_index

    # Every face must be grouped, and no group may mix two identities.
    assert len(assignment) == len(face_ids)
    purity_total = 0
    for group in groups:
        identities = {face_id.split("_")[0] for face_id in group["face_ids"]}
        majority = max(
            sum(1 for face_id in group["face_ids"] if face_id.split("_")[0] == identity)
            for identity in identities
        )
        purity_total += majority
    assert purity_total / len(face_ids) >= 0.98
    # Most identities should end up in a single recovered group.
    recovered = {}
    for group in groups:
        for face_id in group["face_ids"]:
            recovered.setdefault(face_id.split("_")[0], set()).add(tuple(group["face_ids"]))
    single_group_identities = sum(1 for items in recovered.values() if len(items) == 1)
    assert single_group_identities >= identity_count * 0.85


def test_merge_proposals_surface_near_threshold_groups_without_merging():
    from face_core.face_grouping import propose_cluster_merges

    basis = _basis()
    a0 = basis[0]
    # This group is similar to A but just below a 0.80 grouping threshold.
    near = _variation(a0, 0.75, basis[2])
    clusters = [
        {"face_ids": ["A0", "A1"], "centroid": a0},
        {"face_ids": ["N0"], "centroid": near},
    ]

    proposals = propose_cluster_merges(clusters, threshold=0.80)

    assert len(proposals) == 1
    assert proposals[0]["similarity"] == pytest.approx(0.75, abs=0.01)
    assert set(proposals[0]["left_face_ids"] + proposals[0]["right_face_ids"]) == {"A0", "A1", "N0"}

    # A user-marked different-person pair suppresses the proposal.
    blocked = propose_cluster_merges(
        clusters, threshold=0.80, forbidden_pairs=[("A0", "N0")]
    )
    assert blocked == []


def test_split_proposals_flag_only_clearly_weak_group_members():
    from face_core.face_grouping import propose_cluster_splits

    groups = [
        {
            "face_ids": ["A0", "A1", "X0"],
            "mean_similarity": 0.70,
            "min_similarity": 0.20,
            "faces": [
                {"face_id": "A0", "group_similarity": 0.90},
                {"face_id": "A1", "group_similarity": 0.88},
                {"face_id": "X0", "group_similarity": 0.20},
            ],
        },
        {
            "face_ids": ["B0", "B1"],
            "mean_similarity": 0.80,
            "min_similarity": 0.70,
            "faces": [
                {"face_id": "B0", "group_similarity": 0.82},
                {"face_id": "B1", "group_similarity": 0.78},
            ],
        },
        {
            "face_ids": ["C0"],
            "mean_similarity": 1.0,
            "min_similarity": 1.0,
            "faces": [{"face_id": "C0", "group_similarity": 1.0}],
        },
    ]

    proposals = propose_cluster_splits(groups, threshold=0.60)

    assert len(proposals) == 1
    assert proposals[0]["face_id"] == "X0"
    assert proposals[0]["other_face_ids"] == ["A0", "A1"]
    assert proposals[0]["similarity"] == pytest.approx(0.20)


def test_density_refinement_moves_only_unambiguous_small_clusters():
    from face_core.face_grouping import _refine_small_clusters

    basis, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(16, 3)))
    a, b, orth = basis[:, 0], basis[:, 1], basis[:, 2]
    core_a = [("A0", a), ("A1", a), ("A2", a)]
    core_b = [("B0", b), ("B1", b), ("B2", b)]
    clear_a = (0.95 * a + np.sqrt(1 - 0.95**2) * orth).astype(np.float32)
    ambiguous = ((a + b) / np.linalg.norm(a + b)).astype(np.float32)
    members = [
        list(core_a),
        list(core_b),
        [("small_clear", clear_a)],
        [("small_mixed", ambiguous)],
    ]

    refined = _refine_small_clusters(members, core_min_size=3, threshold=0.55, margin=0.04)
    moved = {face_id for cluster in refined for face_id, _ in cluster}
    assert "small_clear" in moved
    singleton_ids = [cluster[0][0] for cluster in refined if len(cluster) == 1]
    assert singleton_ids == ["small_mixed"]


def test_normalise_embedding_handles_non_finite_values():
    from face_core.similarity import cosine_similarity, normalise_embedding

    for bad in ([np.nan, 1.0], [np.inf, 1.0], [0.0, 0.0], [-np.inf, 2.0]):
        normalised = normalise_embedding(bad)
        assert normalised.shape == (2,)
        assert not np.any(normalised)
        assert cosine_similarity(bad, [1.0, 0.0]) == 0.0


def test_grouping_stages_skip_invalid_vectors_and_mixed_dimensions():
    from face_core.face_grouping import group_embeddings_staged

    basis, _ = np.linalg.qr(np.random.default_rng(11).normal(size=(16, 3)))
    a, orth = basis[:, 0], basis[:, 1]
    variant = _variation(a, 0.86, orth)
    staged = group_embeddings_staged(
        ["a", "a2", "zero", "nan", "short"],
        [a, variant, np.zeros(16), np.full(16, np.nan), np.ones(4)],
        threshold=0.55,
    )
    diagnostics = staged["diagnostics"]
    assert diagnostics["faces_in"] == 5
    assert diagnostics["faces_valid"] == 2
    assert diagnostics["skipped_invalid"] == 2
    assert diagnostics["skipped_dimension"] == 1
    assert [sorted(group["face_ids"]) for group in staged["groups"]] == [["a", "a2"]]
    assert "B_neighbor_graph" in staged["stages"]
    assert "C_graph_components" in staged["stages"]
    assert staged["diagnostics"]["algorithm"] == "mutual_knn_graph"
    assert staged["diagnostics"]["k_neighbors"] >= 1


def test_mutual_knn_does_not_chain_two_identities_through_bridge_face():
    from face_core.face_grouping import group_embeddings

    basis = _basis(size=32, count=10)
    a, b = basis[0], basis[1]
    a_faces = [
        (f"A{index}", _variation(a, cosine, basis[2 + index]))
        for index, cosine in enumerate((0.90, 0.86, 0.82, 0.80))
    ]
    b_faces = [
        (f"B{index}", _variation(b, cosine, basis[6 + index]))
        for index, cosine in enumerate((0.90, 0.86, 0.82, 0.80))
    ]
    # A single low-quality face sits halfway between one A and one B face,
    # above the grouping threshold to both. Greedy single-linkage or centroid
    # chaining used to merge the two identities through such a bridge.
    bridge = (a + b) / np.linalg.norm(a + b)
    faces = a_faces + b_faces + [("X", bridge.astype(np.float32))]
    ids = [face_id for face_id, _ in faces]
    vectors = [vector for _, vector in faces]

    groups = group_embeddings(ids, vectors, threshold=0.55, k_neighbors=4)
    assignment = {
        face_id: index
        for index, group in enumerate(groups)
        for face_id in group["face_ids"]
    }
    assert assignment["A0"] == assignment["A3"]
    assert assignment["B0"] == assignment["B3"]
    assert assignment["A0"] != assignment["B0"]


def test_mutual_knn_keeps_valid_pairs_at_threshold():
    from face_core.face_grouping import group_embeddings

    basis = _basis(size=16, count=4)
    a0 = basis[0]
    a1 = _variation(a0, 0.70, basis[1])
    c0 = basis[2]
    groups = group_embeddings(["A0", "A1", "C0"], [a0, a1, c0], threshold=0.60)
    sets = [set(group["face_ids"]) for group in groups]
    assert {"A0", "A1"} in sets
    assert {"C0"} in sets


def test_incremental_assignment_needs_multiple_member_votes_and_preserves_clusters():
    from face_core.face_grouping import assign_new_faces_incremental

    basis = _basis(size=32, count=8)
    a = basis[0]
    b = basis[1]
    existing = {
        42: {
            "centroid": a,
            "members": [
                _variation(a, 0.95, basis[2]),
                _variation(a, 0.82, basis[3]),
            ],
        }
    }
    clear_a = _variation(a, 0.80, basis[4])
    weak_a = _variation(a, 0.50, basis[5])
    clear_b = _variation(b, 0.88, basis[6])
    result = assign_new_faces_incremental(
        existing,
        ["new_clear", "new_weak", "new_b"],
        [clear_a, weak_a, clear_b],
        threshold=0.60,
        margin=0.05,
        min_votes=2,
    )
    # A clear match joins the existing cluster ID 42 (no cluster is recreated).
    assert result["existing_assignments"].get("new_clear") == 42
    # One weak match is not enough to attach to a two-member cluster.
    assert "new_weak" not in result["existing_assignments"]
    assert "new_b" not in result["existing_assignments"]
    assert all(set(group["face_ids"]) != {"new_clear"} for group in result["new_groups"])


def test_incremental_assignment_groups_new_with_existing_ungrouped_faces():
    from face_core.face_grouping import assign_new_faces_incremental

    basis = _basis(size=32, count=8)
    a = basis[0]
    old = _variation(a, 0.90, basis[2])
    new = _variation(a, 0.84, basis[3])
    unrelated = basis[1]
    result = assign_new_faces_incremental(
        {},
        ["new_a", "new_other"],
        [new, unrelated],
        ungrouped_face_ids=["old_a"],
        ungrouped_embeddings=[old],
        threshold=0.55,
    )
    grouped = [set(group["face_ids"]) for group in result["new_groups"]]
    assert {"new_a", "old_a"} in grouped
    assert result["unmatched_new"] == ["new_other"]


def test_cohesion_split_separates_lookalike_identities_and_respects_must_link():
    from face_core.face_grouping import _split_incoherent_clusters

    basis = _basis(size=16, count=12)
    a = basis[0]
    b_lookalike = (
        np.float32(0.62) * a
        + np.sqrt(1.0 - 0.62 * 0.62) * basis[1]
    ).astype(np.float32)
    cluster_a = [
        (f"A{index}", _variation(a, cosine, basis[2 + index]))
        for index, cosine in enumerate((0.86, 0.82, 0.78, 0.74, 0.70))
    ]
    cluster_b = [
        (f"B{index}", _variation(b_lookalike, cosine, basis[7 + index]))
        for index, cosine in enumerate((0.86, 0.82, 0.78, 0.74, 0.70))
    ]
    split = _split_incoherent_clusters([cluster_a + cluster_b])
    assert sorted(sorted(face_id for face_id, _ in group) for group in split) == [
        ["A0", "A1", "A2", "A3", "A4"],
        ["B0", "B1", "B2", "B3", "B4"],
    ]
    protected = _split_incoherent_clusters(
        [cluster_a + cluster_b], must_pairs={("A0", "B0")}
    )
    assert len(protected) == 1
    assert len(protected[0]) == 10


def test_precision_guard_splits_large_low_cohesion_cluster():
    from face_core.face_grouping import _apply_precision_guard

    basis = _basis(size=32, count=20)
    a, b = basis[0], basis[1]
    cluster_a = [
        (f"A{index}", _variation(a, 0.98, basis[2 + index]))
        for index in range(7)
    ]
    cluster_b = [
        (f"B{index}", _variation(b, 0.98, basis[9 + index]))
        for index in range(8)
    ]
    guarded, info = _apply_precision_guard(
        [cluster_a + cluster_b],
        threshold=0.45,
        core_min_size=3,
        k_neighbors=20,
    )

    assert info["large_clusters_regrouped"] == 1
    assert sorted(sorted(face_id for face_id, _ in group) for group in guarded) == [
        sorted(face_id for face_id, _ in cluster_a),
        sorted(face_id for face_id, _ in cluster_b),
    ]
    protected, protected_info = _apply_precision_guard(
        [cluster_a + cluster_b],
        threshold=0.45,
        core_min_size=3,
        k_neighbors=20,
        must_pairs={("A0", "B0")},
    )
    assert protected_info["large_clusters_regrouped"] == 0
    assert len(protected) == 1
    assert len(protected[0]) == 15


def test_precision_guard_dissolves_weak_pairs_but_keeps_must_link():
    from face_core.face_grouping import _apply_precision_guard

    basis = _basis(size=16, count=4)
    weak = _variation(basis[0], 0.40, basis[1])
    members = [[("P1", basis[0]), ("P2", weak)]]

    guarded, info = _apply_precision_guard(
        members, threshold=0.45, core_min_size=3, k_neighbors=4
    )
    assert info["weak_pairs_dissolved"] == 1
    assert sorted(len(cluster) for cluster in guarded) == [1, 1]

    protected, protected_info = _apply_precision_guard(
        members,
        threshold=0.45,
        core_min_size=3,
        k_neighbors=4,
        must_pairs={("P1", "P2")},
    )
    assert protected_info["weak_pairs_dissolved"] == 0
    assert len(protected) == 1
    assert len(protected[0]) == 2


def test_grouping_stage_reports_and_can_disable_cohesion_guard():
    from face_core.face_grouping import group_embeddings_staged

    basis = _basis(size=16, count=4)
    pair_vectors = [basis[0], _variation(basis[0], 0.40, basis[1])]
    enabled = group_embeddings_staged(
        ["P1", "P2"],
        pair_vectors,
        threshold=0.30,
        weak_threshold=0.30,
        refine=False,
        k_neighbors=2,
    )
    assert [set(group["face_ids"]) for group in enabled["groups"]] == [{"P1"}, {"P2"}]
    assert enabled["stages"]["G_cohesion_guard"]["weak_pairs_dissolved"] == 1

    disabled = group_embeddings_staged(
        ["P1", "P2"],
        pair_vectors,
        threshold=0.30,
        weak_threshold=0.30,
        refine=False,
        k_neighbors=2,
        cohesion_guard=False,
    )
    assert [set(group["face_ids"]) for group in disabled["groups"]] == [{"P1", "P2"}]
    assert disabled["stages"]["G_cohesion_guard"]["skipped"] is True


def test_refine_tolerance_recovers_small_valid_fragments():
    from face_core.face_grouping import _refine_small_clusters

    basis, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(16, 4)))
    a, b, orth = basis[:, 0], basis[:, 1], basis[:, 2]
    core_a = [("A0", a), ("A1", a), ("A2", a)]
    core_b = [("B0", b), ("B1", b), ("B2", b)]
    near_a = _variation(a, 0.58, orth)
    members = [list(core_a), list(core_b), [("near_a", near_a)]]
    without_tolerance = _refine_small_clusters(
        [list(group) for group in members],
        core_min_size=3,
        threshold=0.60,
        margin=0.04,
    )
    assert [group[0][0] for group in without_tolerance if len(group) == 1] == ["near_a"]
    with_tolerance = _refine_small_clusters(
        [list(group) for group in members],
        core_min_size=3,
        threshold=0.60,
        margin=0.04,
        tolerance=0.04,
        rounds=2,
    )
    absorbed = {
        face_id
        for face_id, _ in next(group for group in with_tolerance if len(group) > 1)
    }
    assert "near_a" in absorbed


def test_incremental_assignment_accepts_numpy_member_arrays():
    from face_core.face_grouping import assign_new_faces_incremental

    basis = _basis(size=32, count=6)
    a = basis[0]
    existing = {
        42: {
            "members": np.stack(
                [
                    _variation(a, 0.95, basis[2]),
                    _variation(a, 0.84, basis[3]),
                ]
            ),
            "centroid": a,
        }
    }
    result = assign_new_faces_incremental(
        existing,
        ["new_face"],
        [_variation(a, 0.90, basis[4])],
        threshold=0.60,
        margin=0.05,
        min_votes=2,
    )
    assert result["existing_assignments"].get("new_face") == 42

def test_core_min_size_controls_weak_attachments():
    from face_core.face_grouping import group_embeddings

    basis = _basis(size=32, count=8)
    a = basis[0]
    weak = _variation(a, 0.57, basis[4])
    three_core = [
        ("A0", _variation(a, 0.98, basis[1])),
        ("A1", _variation(a, 0.96, basis[2])),
        ("A2", _variation(a, 0.94, basis[3])),
    ]
    groups = group_embeddings(
        [face_id for face_id, _ in three_core] + ["weak"],
        [vector for _, vector in three_core] + [weak],
        threshold=0.60,
        weak_threshold=0.55,
        core_min_size=3,
        k_neighbors=5,
    )
    sets = [set(group["face_ids"]) for group in groups]
    assert {"A0", "A1", "A2", "weak"} in sets

    two_core = three_core[:2]
    for core_min_size, expect_attached in ((3, False), (2, True)):
        groups = group_embeddings(
            [face_id for face_id, _ in two_core] + ["weak"],
            [vector for _, vector in two_core] + [weak],
            threshold=0.60,
            weak_threshold=0.55,
            core_min_size=core_min_size,
            k_neighbors=5,
        )
        sets = [set(group["face_ids"]) for group in groups]
        attached = {"A0", "A1", "weak"} in sets
        assert attached is expect_attached
        assert ({"weak"} in sets) is not expect_attached


def test_incremental_attach_only_rematching_skips_new_groups():
    from face_core.face_grouping import assign_new_faces_incremental

    basis = _basis(size=32, count=8)
    a = basis[0]
    existing = {
        7: {
            "members": [
                _variation(a, 0.95, basis[2]),
                _variation(a, 0.85, basis[3]),
            ],
            "centroid": a,
        }
    }
    result = assign_new_faces_incremental(
        existing,
        ["ungrouped_match", "ungrouped_other"],
        [_variation(a, 0.80, basis[4]), basis[1]],
        threshold=0.45,
        margin=0.05,
        min_votes=2,
        create_groups=False,
    )
    assert result["existing_assignments"] == {"ungrouped_match": 7}
    assert result["new_groups"] == []
    assert result["unmatched_new"] == ["ungrouped_other"]
    assert result["diagnostics"]["create_groups"] is False


def test_refinement_attaches_unambiguous_singleton_to_core():
    from face_core.face_grouping import group_embeddings_staged

    basis = _basis(size=32, count=8)
    a = basis[0]
    # Core members vary around a (pairwise cosine 0.8) so the query aligned
    # with the centroid direction (centroid cosine ~0.77) is not directly
    # connected to any single member (~0.72) but fits the core clearly.
    core_cosine = np.sqrt(0.8)
    core = [
        ("A0", _variation(a, core_cosine, basis[1])),
        ("A1", _variation(a, core_cosine, basis[2])),
        ("A2", _variation(a, core_cosine, basis[3])),
    ]
    singleton = ("NEAR", _variation(a, 0.8, basis[4]))
    face_ids = [face_id for face_id, _ in core] + [singleton[0]]
    vectors = [vector for _, vector in core] + [singleton[1]]

    baseline = group_embeddings_staged(
        face_ids, vectors, threshold=0.75, weak_threshold=0.75,
        margin=0.05, core_min_size=3, k_neighbors=5, refine=False,
    )
    baseline_sets = [set(group["face_ids"]) for group in baseline["groups"]]
    assert {"NEAR"} in baseline_sets

    refined = group_embeddings_staged(
        face_ids, vectors, threshold=0.75, weak_threshold=0.75,
        margin=0.05, core_min_size=3, k_neighbors=5, refine=True,
    )
    refined_sets = [set(group["face_ids"]) for group in refined["groups"]]
    assert {"A0", "A1", "A2", "NEAR"} in refined_sets
    assert refined["stages"]["D_cluster_refinement"]["skipped"] is False

    blocked = group_embeddings_staged(
        face_ids, vectors, threshold=0.75, weak_threshold=0.75,
        margin=0.05, core_min_size=3, k_neighbors=5, refine=True,
        cannot_link=[("NEAR", "A1")],
    )
    blocked_sets = [set(group["face_ids"]) for group in blocked["groups"]]
    assert {"NEAR"} in blocked_sets
    assert {"A0", "A1", "A2"} in blocked_sets


def test_refinement_never_splits_must_link_cluster():
    from face_core.face_grouping import group_embeddings_staged

    basis = _basis(size=32, count=8)
    a = basis[0]
    face_ids = ["A0", "A1", "A2", "NEAR", "FAR"]
    vectors = [
        _variation(a, 0.98, basis[1]),
        _variation(a, 0.97, basis[2]),
        _variation(a, 0.96, basis[3]),
        _variation(a, 0.84, basis[4]),
        basis[5],
    ]
    result = group_embeddings_staged(
        face_ids, vectors, threshold=0.85, weak_threshold=0.85,
        margin=0.05, core_min_size=3, k_neighbors=5, refine=True,
        must_link=[("NEAR", "FAR")],
    )
    sets = [set(group["face_ids"]) for group in result["groups"]]
    assert {"NEAR", "FAR"} in sets
    assert {"A0", "A1", "A2"} in sets


def test_optional_singleton_pair_recovery_is_mutual_and_constraint_safe():
    from face_core.face_grouping import group_embeddings_staged

    basis = _basis(size=32, count=8)
    a = basis[0]
    face_ids = ["P1", "P2"]
    vectors = [a, _variation(a, 0.63, basis[1])]
    default = group_embeddings_staged(
        face_ids, vectors, threshold=0.65, weak_threshold=0.64,
        margin=0.04, core_min_size=3, k_neighbors=2, refine=True,
    )
    assert sorted(len(group["face_ids"]) for group in default["groups"]) == [1, 1]

    recovered = group_embeddings_staged(
        face_ids, vectors, threshold=0.65, weak_threshold=0.64,
        margin=0.04, core_min_size=3, k_neighbors=2, refine=True,
        pair_recovery_margin=0.04,
    )
    assert [set(group["face_ids"]) for group in recovered["groups"]] == [{"P1", "P2"}]
    assert recovered["stages"]["D_cluster_refinement"]["recovered_singleton_pairs"] == 1

    blocked = group_embeddings_staged(
        face_ids, vectors, threshold=0.65, weak_threshold=0.64,
        margin=0.04, core_min_size=3, k_neighbors=2, refine=True,
        pair_recovery_margin=0.04, cannot_link=[("P1", "P2")],
    )
    assert sorted(len(group["face_ids"]) for group in blocked["groups"]) == [1, 1]


def test_ivf_neighbor_index_is_deterministic_and_supports_grouping_backend():
    from face_core.face_grouping import (
        _top_k_neighbors,
        group_embeddings_staged,
    )
    from face_core.neighbor_index import build_ivf_index

    basis = _basis(size=64, count=8)
    rng = np.random.default_rng(31)
    vectors = []
    face_ids = []
    for index in range(96):
        base = basis[index % 4]
        noise = rng.normal(size=64).astype(np.float32)
        noise -= np.dot(noise, base) * base
        noise /= np.linalg.norm(noise)
        vector = 0.94 * base + np.sqrt(1 - 0.94**2) * noise
        vectors.append(vector.astype(np.float32))
        face_ids.append(f"f{index:03d}")
    matrix = np.stack(vectors)

    exact_indices, exact_similarities = _top_k_neighbors(matrix, 5)
    full_index = build_ivf_index(matrix, nlist=4, nprobe=4)
    ivf_indices, ivf_similarities = full_index.top_k(5)
    assert np.array_equal(ivf_indices, exact_indices)
    assert np.allclose(ivf_similarities, exact_similarities, atol=1e-5)
    rebuilt = build_ivf_index(matrix, nlist=4, nprobe=4)
    repeat_indices, repeat_similarities = rebuilt.top_k(5)
    assert np.array_equal(repeat_indices, ivf_indices)
    assert np.allclose(repeat_similarities, ivf_similarities)
    assert full_index.build_info["nlist"] == 4

    exact = group_embeddings_staged(
        face_ids, vectors, threshold=0.80, weak_threshold=0.75,
        margin=0.05, core_min_size=3, k_neighbors=5,
    )
    approximate = group_embeddings_staged(
        face_ids, vectors, threshold=0.80, weak_threshold=0.75,
        margin=0.05, core_min_size=3, k_neighbors=5,
        neighbor_backend="ivf", ivf_nlist=4, ivf_nprobe=4,
    )
    assert {frozenset(group["face_ids"]) for group in approximate["groups"]} == {
        frozenset(group["face_ids"]) for group in exact["groups"]
    }
    assert approximate["stages"]["B_neighbor_graph"]["neighbor_backend"] == "ivf"
    assert approximate["stages"]["B_neighbor_graph"]["index"]["nprobe"] == 4

    auto = group_embeddings_staged(
        face_ids, vectors, threshold=0.80, weak_threshold=0.75,
        margin=0.05, core_min_size=3, k_neighbors=5,
        neighbor_backend="auto",
    )
    assert auto["stages"]["B_neighbor_graph"]["neighbor_backend"] == "exact"
    with pytest.raises(ValueError):
        group_embeddings_staged(
            face_ids, vectors, threshold=0.80,
            neighbor_backend="unknown",
        )


def test_naming_one_face_assigns_the_whole_face_group(tmp_path):
    store = _make_store(tmp_path)

    outcome = store.assign_person_name_to_group(
        "A0",
        {"first_name": "Anna", "middle_names": "", "last_name": "Test"},
        threshold=0.68,
    )

    assert outcome["success"], outcome
    assert set(outcome["assigned"]) == set(FACES_A), outcome
    assert outcome["total_assigned"] == 4
    assert outcome["group_size"] == 4
    named = {
        face["face_id"]
        for face in store.get_faces_by_person_id(outcome["person_id"])
    }
    assert named == set(FACES_A)
    for face_id in FACES_B:
        person_id = store.get_face_by_id(face_id)["metadata"].get("person_id") or ""
        assert not person_id.strip(), face_id


def test_naming_a_group_to_an_existing_person_reuses_the_person(tmp_path):
    store = _make_store(tmp_path, named={"B0": "Berta"})
    berta = store.get_face_by_id("B0")["metadata"]

    outcome = store.assign_person_name_to_group(
        "A1",
        {"first_name": "Berta", "middle_names": "", "last_name": "Test"},
        berta["person_id"],
        threshold=0.68,
    )

    assert outcome["success"], outcome
    assert outcome["person_id"] == berta["person_id"]
    named = {
        face["face_id"]
        for face in store.get_faces_by_person_id(berta["person_id"])
    }
    assert set(FACES_A) <= named
    assert "B0" in named


def test_renaming_an_already_named_face_needs_confirmation(tmp_path):
    store = _make_store(tmp_path, named={"A0": "Anna"})
    old_person_id = store.get_face_by_id("A0")["metadata"]["person_id"]

    refused = store.assign_person_name_to_group(
        "A0",
        {"first_name": "Other", "middle_names": "", "last_name": "Person"},
        threshold=0.68,
    )
    assert refused["success"] is False, refused
    assert store.get_face_by_id("A0")["metadata"]["person_id"] == old_person_id

    changed = store.assign_person_name_to_group(
        "A0",
        {"first_name": "Other", "middle_names": "", "last_name": "Person"},
        allow_reassignment=True,
        threshold=0.68,
    )
    assert changed["success"], changed
    assert changed["assigned"] == ["A0"]
    assert store.get_face_by_id("A1")["metadata"].get("full_name", "") == ""


def test_grouping_still_shows_groups_for_legacy_index_version(tmp_path):
    """A stored index waiting for a reindex stays reviewable within its version."""
    store = FaceVectorStore(
        db_path=str(tmp_path / "face-vectors"),
        collection_name="legacy-grouping-test",
    )
    legacy_version = "legacy-pipeline-v1"
    basis = _basis()
    a0, b0 = basis[0], basis[1]
    embeddings = {
        "A0": a0,
        "A1": _variation(a0, 0.86, basis[2]),
        "A2": _variation(a0, 0.82, basis[3]),
        "B0": b0,
    }
    store.collection.add(
        ids=list(embeddings),
        embeddings=[embedding.tolist() for embedding in embeddings.values()],
        metadatas=[
            {
                "face_id": face_id,
                "image_path": f"/synthetic/{face_id}.jpg",
                "embedding_pipeline_version": legacy_version,
            }
            for face_id in embeddings
        ],
    )
    store.collection.modify(metadata={
        "embedding_pipeline_version": legacy_version,
        "embedding_pipeline_complete": True,
    })
    store._pipeline_status_cache = None

    status = store.get_embedding_pipeline_status()
    assert status["compatible"] is False
    assert status["reindex_required"] is True

    result = store.get_face_groups(threshold=0.68)

    assert "error" not in result, result
    assert result["unnamed_faces"] == 4
    groups = {frozenset(group["face_ids"]) for group in result["groups"]}
    assert groups == {frozenset({"A0", "A1", "A2"}), frozenset({"B0"})}


def _make_legacy_grouping_store(tmp_path, collection_name):
    store = FaceVectorStore(
        db_path=str(tmp_path / "face-vectors"),
        collection_name=collection_name,
    )
    legacy_version = "legacy-pipeline-v1"
    basis = _basis()
    a0, b0 = basis[0], basis[1]
    embeddings = {
        "A0": a0,
        "A1": _variation(a0, 0.86, basis[2]),
        "A2": _variation(a0, 0.82, basis[3]),
        "B0": b0,
    }
    store.collection.add(
        ids=list(embeddings),
        embeddings=[embedding.tolist() for embedding in embeddings.values()],
        metadatas=[
            {
                "face_id": face_id,
                "image_path": f"/synthetic/{face_id}.jpg",
                "embedding_pipeline_version": legacy_version,
            }
            for face_id in embeddings
        ],
    )
    store.collection.modify(metadata={
        "embedding_pipeline_version": legacy_version,
        "embedding_pipeline_complete": True,
    })
    store._pipeline_status_cache = None
    return store, basis


def test_grouping_keeps_legacy_faces_in_mixed_index(tmp_path):
    """New rows must not hide unnamed legacy faces or mix pipeline versions."""
    store, basis = _make_legacy_grouping_store(tmp_path, "mixed-grouping-test")
    # A new-pipeline face that is nearly identical to A0. It must stay a
    # singleton because vectors from different pipeline versions are never
    # compared.
    new_embedding = _variation(basis[0], 0.90, basis[4])
    assert store.add_face_embedding(
        "NEW0",
        new_embedding,
        {"face_id": "NEW0", "image_path": "/synthetic/NEW0.jpg"},
    )
    status = store.get_embedding_pipeline_status()
    assert status["compatible"] is True
    assert status["complete"] is False

    result = store.get_face_groups(threshold=0.68)

    assert "error" not in result, result
    assert result["unnamed_faces"] == 5
    groups = {frozenset(group["face_ids"]) for group in result["groups"]}
    assert groups == {
        frozenset({"A0", "A1", "A2"}),
        frozenset({"B0"}),
        frozenset({"NEW0"}),
    }

    store.assign_person_name(
        "NEW0",
        {"first_name": "Neu", "middle_names": "", "last_name": "Test"},
        person_id="person-new",
    )
    after_naming = store.get_face_groups(threshold=0.68)

    assert "error" not in after_naming, after_naming
    assert after_naming["unnamed_faces"] == 4
    assert {frozenset(group["face_ids"]) for group in after_naming["groups"]} == {
        frozenset({"A0", "A1", "A2"}),
        frozenset({"B0"}),
    }


def test_grouping_keeps_legacy_faces_when_current_version_has_no_rows(tmp_path):
    """Deleting the only new row must not turn legacy unnamed faces into 0."""
    store, basis = _make_legacy_grouping_store(tmp_path, "empty-current-test")
    new_embedding = _variation(basis[0], 0.90, basis[4])
    assert store.add_face_embedding(
        "TMP0",
        new_embedding,
        {"face_id": "TMP0", "image_path": "/synthetic/TMP0.jpg"},
    )
    assert store.delete_face("TMP0")
    status = store.get_embedding_pipeline_status()
    assert status["compatible"] is True
    assert status["complete"] is False

    result = store.get_face_groups(threshold=0.68)

    assert "error" not in result, result
    assert result["unnamed_faces"] == 4
    assert {frozenset(group["face_ids"]) for group in result["groups"]} == {
        frozenset({"A0", "A1", "A2"}),
        frozenset({"B0"}),
    }

