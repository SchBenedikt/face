"""Tests for shadow-index migration, cross-detector matching and staged grouping."""
from __future__ import annotations

import json

import numpy as np
import pytest

from face_core.face_grouping import group_embeddings, group_embeddings_staged
from face_core.index_migration import (
    IndexMigrationError,
    build_shadow_from_engine,
    build_shadow_index,
    discard_shadow_index,
    finalize_migration,
    load_migration_state,
    promote_shadow_index,
    rollback_promoted_migration,
)
from face_core.vector_store import (
    FaceVectorStore,
    _inherit_matched_person_metadata,
    _preserve_face_metadata,
)


def _unit(index: int, size: int = 16) -> np.ndarray:
    vector = np.zeros(size, dtype=np.float32)
    vector[index % size] = 1.0
    return vector


def _store(tmp_path):
    return FaceVectorStore(
        db_path=str(tmp_path / "vectors"),
        collection_name="migration_test",
    )


def _seed_store(tmp_path):
    store = _store(tmp_path)
    for index in range(4):
        face_id = f"old-{index}"
        assert store.add_face_embedding(
            face_id,
            _unit(index),
            {
                "face_id": face_id,
                "image_path": f"/photos/{index // 2}.jpg",
                "location": f"{10 + (index % 2) * 100},110,110,10",
                "full_name": "Ada Lovelace" if index == 0 else "",
                "person_id": "person-ada" if index == 0 else "",
                "first_name": "Ada" if index == 0 else "",
                "last_name": "Lovelace" if index == 0 else "",
            },
        )
    return store


def _new_rows():
    # New detector boxes are shifted, so IoU alone may fall below 0.35.
    return [
        {
            "face_id": "new-0",
            "embedding": _unit(0) * 0.9 + _unit(8) * 0.1,
            "metadata": {
                "image_path": "/photos/0.jpg",
                "location": "16,128,128,28",
            },
        },
        {
            "face_id": "new-1",
            "embedding": _unit(1),
            "metadata": {"image_path": "/photos/0.jpg", "location": "110,210,210,110"},
        },
        {
            "face_id": "new-2",
            "embedding": _unit(2),
            "metadata": {"image_path": "/photos/1.jpg", "location": "10,110,110,10"},
        },
    ]


def test_shadow_migration_preserves_metadata_promotes_and_rolls_back(tmp_path):
    store = _seed_store(tmp_path)
    old_ids = sorted(store.collection.get(include=[])["ids"])
    old_version = store._embedding_pipeline_version

    state = build_shadow_index(
        store,
        _new_rows(),
        target_pipeline_version="pipeline-v2",
        target_pipeline_metadata={
            "embedding_model": "Buffalo_L",
            "embedding_dimension": 16,
            "detector_backend": "retinaface",
        },
    )
    assert state["status"] == "ready"
    assert state["shadow_rows"] == 3
    assert state["target_version"] == "pipeline-v2"

    # Live index is untouched and still searchable while the shadow is ready.
    assert sorted(store.collection.get(include=[])["ids"]) == old_ids
    assert store._embedding_pipeline_version == old_version
    assert load_migration_state(store)["shadow_collection"] == state["shadow_collection"]

    shadow = store.client.get_collection(name=state["shadow_collection"])
    row = shadow.get(ids=["new-0"], include=["metadatas"])
    metadata = row["metadatas"][0]
    assert metadata["full_name"] == "Ada Lovelace"
    assert metadata["person_id"] == "person-ada"
    assert metadata["embedding_pipeline_version"] == "pipeline-v2"
    assert shadow.metadata["embedding_pipeline_complete"] is True

    promoted = promote_shadow_index(store)
    assert promoted["status"] == "promoted"
    assert store.collection.name == "migration_test"
    assert store._embedding_pipeline_version == "pipeline-v2"
    assert sorted(store.collection.get(include=[])["ids"]) == ["new-0", "new-1", "new-2"]
    assert store.get_embedding_pipeline_status()["stored_version"] == "pipeline-v2"
    assert store.client.get_collection(name=promoted["backup_collection"]).count() == 4

    rolled_back = rollback_promoted_migration(store)
    assert rolled_back["status"] == "rolled_back"
    assert store._embedding_pipeline_version == old_version
    assert sorted(store.collection.get(include=[])["ids"]) == old_ids
    assert store.client.get_collection(name=store.collection_name).count() == 4
    # Old version is active again and search still filters against it.
    assert store.get_embedding_pipeline_status()["stored_version"] == old_version


def test_shadow_migration_finalize_and_validation_errors(tmp_path):
    store = _seed_store(tmp_path)
    state = build_shadow_index(
        store,
        _new_rows(),
        target_pipeline_version="pipeline-v3",
        target_pipeline_metadata={"embedding_model": "Buffalo_L"},
    )
    with pytest.raises(IndexMigrationError):
        build_shadow_index(
            store,
            _new_rows()[:1],
            target_pipeline_version="pipeline-v3",
            shadow_name=state["shadow_collection"],
            overwrite=False,
        )
    with pytest.raises(IndexMigrationError):
        build_shadow_index(store, [], target_pipeline_version="pipeline-v3")
    with pytest.raises(IndexMigrationError):
        build_shadow_index(
            store,
            [
                {"face_id": "dup", "embedding": _unit(0), "metadata": {}},
                {"face_id": "dup", "embedding": _unit(1), "metadata": {}},
            ],
            target_pipeline_version="pipeline-v3",
            shadow_name="dup_shadow",
        )

    discarded = discard_shadow_index(store)
    assert discarded["status"] == "discarded"

    state = build_shadow_index(
        store,
        _new_rows(),
        target_pipeline_version="pipeline-v4",
        target_pipeline_metadata={"embedding_model": "Buffalo_L"},
        overwrite=True,
    )
    promoted = promote_shadow_index(store)
    backup_name = promoted["backup_collection"]
    finalized = finalize_migration(store, keep_backup=False)
    assert finalized["status"] == "finalized"
    assert backup_name is not None
    with pytest.raises(Exception):
        store.client.get_collection(name=backup_name)


def test_cross_detector_box_matching_inherits_names_but_not_ambiguous_faces():
    existing = [
        {
            "image_path": "/photos/a.jpg",
            "location": "10,110,110,10",
            "full_name": "Ada Lovelace",
            "person_id": "person-ada",
        },
        {
            "image_path": "/photos/a.jpg",
            "location": "10,210,210,110",
            "full_name": "Grace Hopper",
            "person_id": "person-grace",
        },
    ]
    incoming = [
        {"image_path": "/photos/a.jpg", "location": "16,128,128,28"},
        {"image_path": "/photos/a.jpg", "location": "55,160,160,55"},
        {"image_path": "/photos/a.jpg", "location": "14,216,216,114"},
    ]
    matched = _inherit_matched_person_metadata(incoming, existing)
    assert matched[0]["person_id"] == "person-ada"
    assert matched[2]["person_id"] == "person-grace"
    # The box in the middle is ambiguous between both existing faces.
    assert not matched[1].get("person_id")


def test_grouping_stages_report_counts_and_match_legacy_result():
    vectors = [_unit(0), _unit(0) * 0.98 + _unit(1) * 0.2, _unit(2), _unit(2) * 0.97 + _unit(3) * 0.24]
    face_ids = ["a", "b", "c", "d"]
    staged = group_embeddings_staged(
        face_ids,
        vectors,
        threshold=0.8,
        margin=0.05,
        core_min_size=2,
        must_link=[["a", "c"]],
    )
    for key in (
        "A_input",
        "B_blocked_assignment",
        "C_cluster_merge",
        "C2_cohesion_split",
        "D_density_refinement",
        "D2_post_refine_split",
        "E_constraint_application",
        "F_proposal_generation",
    ):
        assert key in staged["stages"]
        assert "seconds" in staged["stages"][key]
    assert staged["stages"]["A_input"]["faces_in"] == 4
    assert staged["stages"]["E_constraint_application"]["must_link_pairs"] == 1
    assert isinstance(staged["merge_proposals"], list)
    assert isinstance(staged["split_proposals"], list)
    legacy = group_embeddings(
        face_ids,
        vectors,
        threshold=0.8,
        margin=0.05,
        core_min_size=2,
        must_link=[["a", "c"]],
    )
    assert [sorted(group["face_ids"]) for group in staged["groups"]] == [
        sorted(group["face_ids"]) for group in legacy
    ]


def test_cross_detector_preserves_manual_identity_metadata_only_for_same_box():
    existing = [
        {
            "face_id": "old",
            "image_path": "/photos/a.jpg",
            "location": "10,110,110,10",
            "person_id": "person-ada",
            "full_name": "Ada Lovelace",
            "manual_confirmed": True,
            "assignment_history": json.dumps([{"action": "assigned", "actor": "tester"}]),
            "name_removed_at": "2026-12-20T10:00:00",
        }
    ]
    # Incoming placeholders such as "[]" must not hide persisted history.
    incoming = [
        {
            "face_id": "new",
            "image_path": "/photos/a.jpg",
            "location": "16,128,128,28",
            "assignment_history": "[]",
        }
    ]
    inherited = _inherit_matched_person_metadata(incoming, existing)[0]
    assert inherited["person_id"] == "person-ada"
    assert inherited["manual_confirmed"] is True
    assert inherited["name_removed_at"] == "2026-12-20T10:00:00"
    assert json.loads(inherited["assignment_history"])[0]["actor"] == "tester"

    preserved = _preserve_face_metadata(
        existing[0], {"face_id": "old", "location": "16,128,128,28"}
    )
    assert preserved["manual_confirmed"] is True
    assert preserved["name_removed_at"] == "2026-12-20T10:00:00"
    # A clearly different face in the same image must not inherit identity.
    stale = _preserve_face_metadata(
        existing[0], {"face_id": "old", "location": "500,600,600,500"}
    )
    for field in (
        "person_id",
        "full_name",
        "manual_confirmed",
        "assignment_history",
        "name_removed_at",
    ):
        assert field not in stale


class _PartialEngine:
    def process_image(self, path):
        path = str(path)
        if "bad" in path:
            raise RuntimeError("decode failed")
        return {
            "image_path": path,
            "faces": [
                {
                    "face_id": "new-face",
                    "embedding": _unit(0).tolist(),
                    "location": [10, 110, 110, 10],
                }
            ],
        }


def test_partial_shadow_cannot_be_promoted_and_can_be_discarded(tmp_path):
    store = _seed_store(tmp_path)
    paths = ["/photos/good.jpg", "/photos/bad.jpg"]
    with pytest.raises(IndexMigrationError, match="allow_partial"):
        build_shadow_from_engine(
            store,
            _PartialEngine(),
            paths,
            target_pipeline_version="pipeline-v5",
            shadow_name="partial_shadow",
        )

    partial = build_shadow_from_engine(
        store,
        _PartialEngine(),
        paths,
        target_pipeline_version="pipeline-v5",
        shadow_name="partial_shadow",
        allow_partial=True,
    )
    assert partial["status"] == "ready_partial"
    assert partial["reprocess_error_count"] == 1
    assert partial["partial"] is True
    with pytest.raises(IndexMigrationError, match="no ready shadow"):
        promote_shadow_index(store)
    assert store.collection_name == "migration_test"
    assert sorted(store.collection.get(include=[])["ids"]) == [
        "old-0", "old-1", "old-2", "old-3"
    ]
    discarded = discard_shadow_index(store)
    assert discarded["status"] == "discarded"
    with pytest.raises(Exception):
        store.client.get_collection(name="partial_shadow")


def test_finalize_after_rollback_removes_rolled_back_collection(tmp_path):
    store = _seed_store(tmp_path)
    build_shadow_index(
        store,
        _new_rows(),
        target_pipeline_version="pipeline-v6",
        target_pipeline_metadata={"embedding_model": "Buffalo_L"},
    )
    promote_shadow_index(store)
    rolled_back = rollback_promoted_migration(store)
    failed_name = rolled_back["rolled_back_collection"]
    assert failed_name
    assert store.client.get_collection(name=failed_name).count() == 3
    finalized = finalize_migration(store, keep_backup=False)
    assert finalized["status"] == "finalized"
    assert finalized["backup_collection"] is None
    assert finalized["rolled_back_collection"] is None
    assert finalized["removed_collections"] == [failed_name]
    with pytest.raises(Exception):
        store.client.get_collection(name=failed_name)
    assert store.collection_name == "migration_test"
    assert store.get_embedding_pipeline_status()["stored_version"] == store._embedding_pipeline_version


def test_shadow_names_are_sanitized_and_fit_chroma_limit(tmp_path):
    store = FaceVectorStore(
        db_path=str(tmp_path / "long-vectors"),
        collection_name="c" * 50,
    )
    assert store.add_face_embedding(
        "old-0",
        _unit(0),
        {"face_id": "old-0", "image_path": "/photos/0.jpg", "location": "10,110,110,10"},
    )
    state = build_shadow_index(
        store,
        _new_rows()[:1],
        target_pipeline_version="buffalo_l@v2/weird version!",
        shadow_name="bad name/with spaces@v2",
    )
    assert state["status"] == "ready"
    shadow_name = state["shadow_collection"]
    assert len(shadow_name) <= 63
    assert shadow_name[0].isalnum() and shadow_name[-1].isalnum()
    assert store.client.get_collection(name=shadow_name).count() == 1
    discard_shadow_index(store)
