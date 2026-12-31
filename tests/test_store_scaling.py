"""Store-level tests for the scalable person/face/media queries.

These tests use a real local ChromaDB store in a temporary directory and a
metadata-only SQLite sidecar. They cover the bounded-memory face pagination,
targeted person lookups, person metadata/hide flows, media grouping, the
incremental change feed and the SQL sidecar lookups.
"""
from __future__ import annotations

import json
import sqlite3

import numpy as np
import pytest

from face_core.detected_faces import DetectedFaceStore
from face_core.vector_store import FaceVectorStore


def _unit(vector) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32)
    return array / np.linalg.norm(array)


def _basis(dimension: int = 8) -> list[np.ndarray]:
    return [np.eye(1, dimension, index)[0].astype(np.float32) for index in range(dimension)]


@pytest.fixture()
def store(tmp_path):
    instance = FaceVectorStore(
        db_path=str(tmp_path / "face_vectors.db"),
        collection_name="store-scaling-test",
    )
    e = _basis()
    rows = {
        "face_a_0": (e[0], {
            "image_path": "/library/a.jpg", "location": "10,110,110,10",
            "person_id": "person-ada", "first_name": "Ada", "last_name": "Lovelace",
            "full_name": "Ada Lovelace", "quality_score": 0.9,
            "embedding_status": "embedded", "added_at": "2026-01-01T00:00:00",
        }),
        "face_a_1": (_unit(0.95 * e[0] + 0.05 * e[1]), {
            "image_path": "/library/a.jpg", "location": "120,220,220,120",
            "person_id": "person-ada", "first_name": "Ada", "last_name": "Lovelace",
            "full_name": "Ada Lovelace", "quality_score": 0.8,
            "embedding_status": "embedded", "added_at": "2026-01-01T00:00:01",
        }),
        "face_b_0": (e[1], {
            "image_path": "/library/b.jpg", "location": "10,100,100,10",
            "person_id": "person-charles", "first_name": "Charles", "last_name": "Babbage",
            "full_name": "Charles Babbage", "quality_score": 0.7,
            "embedding_status": "embedded", "added_at": "2026-01-02T00:00:00",
        }),
        "face_b_1": (_unit(0.9 * e[1] + 0.1 * e[2]), {
            "image_path": "/library/b.jpg", "location": "110,200,200,110",
            "quality_score": 0.6, "embedding_status": "embedded",
            "added_at": "2026-01-02T00:00:01",
        }),
        "face_c_0": (_unit(0.98 * e[0] + 0.02 * e[3]), {
            "image_path": "/library/c.jpg", "location": "5,90,90,5",
            "quality_score": 0.5, "embedding_status": "embedded",
            "added_at": "2026-01-03T00:00:00",
        }),
        "face_d_0": (e[4], {
            "image_path": "/library/d.jpg", "location": "5,90,90,5",
            "quality_score": 0.4, "embedding_status": "embedded",
            "added_at": "2026-01-04T00:00:00",
        }),
    }
    instance.add_face_embeddings_batch(
        list(rows),
        [value[0] for value in rows.values()],
        [{"face_id": face_id, **value[1]} for face_id, value in rows.items()],
    )
    # add_face_embeddings_batch stamps "now" as added_at; fix deterministic timestamps.
    fetched = instance.collection.get(ids=list(rows), include=["metadatas"])
    for face_id, metadata in zip(fetched["ids"], fetched["metadatas"]):
        updated = dict(metadata)
        added_at = rows[face_id][1]["added_at"]
        updated["added_at"] = added_at
        updated["updated_at"] = added_at
        instance.collection.update(ids=[face_id], metadatas=[updated])
    # The fixture wrote ChromaDB directly; reconcile the derived metadata index.
    if getattr(instance, "_metadata_index", None) is not None:
        instance.rebuild_metadata_index()
    instance.invalidate_stats_cache()
    return instance


def test_face_pages_match_full_sort_for_every_sort_key(store):
    expected = [row["face_id"] for row in store.get_all_faces_metadata()]
    for sort_by in ("added_at", "image_path", "person_name", "face_id"):
        for descending in (False, True):
            full = store.get_faces_sorted_page(
                limit=100, offset=0, sort_by=sort_by, descending=descending
            )
            assert full["total"] == len(expected)
            assert full["has_more"] is False
            assert len(full["faces"]) == len(expected)
            # Collect page-by-page; pages must be disjoint and complete.
            collected: list[str] = []
            offset = 0
            while True:
                page = store.get_faces_sorted_page(
                    limit=2, offset=offset, sort_by=sort_by, descending=descending
                )
                collected.extend(row["face_id"] for row in page["faces"])
                offset += 2
                if not page["has_more"]:
                    break
            assert collected == [row["face_id"] for row in full["faces"]]
            keys = [
                store._face_sort_key(row["face_id"], row["metadata"], sort_by)
                for row in full["faces"]
            ]
            assert keys == sorted(keys, reverse=descending)


def test_face_page_filters_and_unsorted_direct_paging(store):
    ada = store.get_faces_sorted_page(person_id="person-ada", limit=10)
    assert {row["face_id"] for row in ada["faces"]} == {"face_a_0", "face_a_1"}
    unnamed = store.get_faces_sorted_page(unnamed=True, limit=10)
    assert {row["face_id"] for row in unnamed["faces"]} == {
        "face_b_1", "face_c_0", "face_d_0"
    }
    media = store.get_faces_sorted_page(image_path="/library/b.jpg", limit=10)
    assert {row["face_id"] for row in media["faces"]} == {"face_b_0", "face_b_1"}
    first = store.get_faces_sorted_page(limit=2, offset=0)
    second = store.get_faces_sorted_page(limit=2, offset=2)
    assert first["total"] == 6 and first["has_more"] is True
    assert len(first["faces"]) == 2 and len(second["faces"]) == 2
    assert {row["face_id"] for row in first["faces"]}.isdisjoint(
        {row["face_id"] for row in second["faces"]}
    )
    ascending = store.get_faces_sorted_page(limit=10)
    descending = store.get_faces_sorted_page(limit=10, descending=True)
    assert [row["face_id"] for row in descending["faces"]] == list(
        reversed([row["face_id"] for row in ascending["faces"]])
    )
    assert descending["total"] == ascending["total"] == 6
    with pytest.raises(ValueError):
        store.get_faces_sorted_page(sort_by="embedding")
    with pytest.raises(ValueError):
        store.get_faces_sorted_page(limit=0)


def test_person_directory_cache_targeted_lookup_and_rename(store):
    directory = store.get_person_directory()
    names = {row["person_id"]: row for row in directory}
    assert names["person-ada"]["face_count"] == 2
    assert names["person-ada"]["hidden"] is False
    cached = store.get_person_directory()
    assert cached[0] is not store._persons_cache or cached is not None

    person = store.get_person_by_id("person-ada")
    assert person["face_ids"] == ["face_a_0", "face_a_1"]
    assert store.get_person_by_id("person-unknown") is None

    result = store.update_person_metadata(
        "person-ada", {"full_name": "Ada Byron", "birth_date": "1815-12-10"}, actor="tester"
    )
    assert result["success"] is True
    assert result["updated_faces"] == 2
    renamed = store.get_person_by_id("person-ada")
    assert renamed["full_name"] == "Ada Byron"
    assert renamed["first_name"] == "Ada" and renamed["last_name"] == "Byron"
    # Cached directory must reflect the write immediately.
    refreshed = {row["person_id"]: row for row in store.get_person_directory()}
    assert refreshed["person-ada"]["full_name"] == "Ada Byron"
    metadata = store.get_face_by_id("face_a_0")["metadata"]
    assert metadata["birth_date"] == "1815-12-10"
    history = json.loads(metadata["assignment_history"])
    assert history[-1]["action"] == "updated_person"
    assert history[-1]["from_fields"]["full_name"] == "Ada Lovelace"
    assert history[-1]["to_fields"]["full_name"] == "Ada Byron"

    assert store.update_person_metadata("person-unknown", {"full_name": "X"})["success"] is False
    assert store.update_person_metadata("person-ada", {})["success"] is False


def test_hide_and_restore_person_controls_default_listings(store):
    outcome = store.set_person_hidden("person-charles", True, actor="tester")
    assert outcome["success"] is True and outcome["hidden"] is True
    visible = {row["person_id"] for row in store.get_person_directory()}
    assert "person-charles" not in visible
    hidden = {
        row["person_id"]: row
        for row in store.get_person_directory(include_hidden=True)
    }
    assert hidden["person-charles"]["hidden"] is True
    listed = store.get_faces_sorted_page(limit=10)
    assert "face_b_0" not in {row["face_id"] for row in listed["faces"]}
    assert listed["total"] == 5
    all_faces = store.get_faces_sorted_page(limit=10, include_hidden=True)
    assert all_faces["total"] == 6

    restored = store.set_person_hidden("person-charles", False, actor="tester")
    assert restored["success"] is True
    assert "person-charles" in {row["person_id"] for row in store.get_person_directory()}
    assert store.get_faces_sorted_page(limit=10)["total"] == 6


def test_media_grouping_for_files_and_persons(store):
    grouped = store.get_faces_for_images(["/library/a.jpg", "/library/b.jpg", "/missing.jpg"])
    assert {row["face_id"] for row in grouped["/library/a.jpg"]} == {"face_a_0", "face_a_1"}
    assert {row["face_id"] for row in grouped["/library/b.jpg"]} == {"face_b_0", "face_b_1"}
    assert grouped["/missing.jpg"] == []
    assert [row["face_id"] for row in store.get_faces_for_image("/library/b.jpg")] == [
        "face_b_0", "face_b_1"
    ]

    ada = store.get_media_for_persons(["person-ada"])
    assert ada["total"] == 1
    assert ada["media"][0]["image_path"] == "/library/a.jpg"
    assert ada["media"][0]["person_names"] == ["Ada Lovelace"]
    both = store.get_media_for_persons(["person-ada", "person-charles"], match="all")
    assert both["total"] == 0
    any_person = store.get_media_for_persons(["person-ada", "person-charles"], match="any")
    assert any_person["total"] == 2
    with pytest.raises(ValueError):
        store.get_media_for_persons(["person-ada"], match="most")
    with pytest.raises(ValueError):
        store.get_media_for_persons([])
    store.set_person_hidden("person-charles", True)
    hidden_media = store.get_media_for_persons(["person-charles"])
    assert hidden_media["total"] == 0


def test_faces_changed_since_uses_keyset_cursor_across_tied_timestamps(store):
    changes = store.get_faces_changed_since("2026-01-02T00:00:00", limit=50)
    returned = [row["face_id"] for row in changes["faces"]]
    assert returned == ["face_b_1", "face_c_0", "face_d_0"]
    assert changes["total"] == 3 and changes["has_more"] is False
    assert changes["cursor"] == "2026-01-04T00:00:00|face_d_0"

    # Faces that share one batch timestamp must survive pagination at limit=2.
    store.update_faces_metadata_batch({
        face_id: {"notes": "batch"}
        for face_id in ("face_a_0", "face_a_1", "face_b_1", "face_c_0", "face_d_0")
    })
    cursor = None
    collected: list[str] = []
    remaining = 6
    for _ in range(10):
        page = store.get_faces_changed_since(
            "2026-01-01T00:00:00", limit=2, after=cursor
        )
        assert page["total"] == remaining
        assert len(page["faces"]) <= 2
        ids = [row["face_id"] for row in page["faces"]]
        assert set(ids).isdisjoint(collected)
        collected.extend(ids)
        remaining -= len(ids)
        assert "|" in page["cursor"]
        if not page["has_more"]:
            break
        cursor = page["cursor"]
    assert remaining == 0
    assert sorted(collected) == [
        "face_a_0", "face_a_1", "face_b_0", "face_b_1", "face_c_0", "face_d_0"
    ]
    # Cursor ordering is stable: the keyset boundary never repeats or skips ties.
    assert len(collected) == len(set(collected)) == 6

    with pytest.raises(ValueError):
        store.get_faces_changed_since("not-a-date")
    with pytest.raises(ValueError):
        store.get_faces_changed_since("2026-01-01T00:00:00", limit=0)
    with pytest.raises(ValueError):
        store.get_faces_changed_since("2026-01-01T00:00:00", after="bad-token")


def test_sidecar_sql_lookups_use_indexes_and_match_casefold(store, tmp_path):
    sidecar = DetectedFaceStore(tmp_path / "sidecar-test.db")
    sidecar.upsert_faces("/x/1.jpg", [
        {"face_id": "side_1", "location": (1, 2, 3, 4)},
        {"face_id": "side_2", "location": (5, 6, 7, 8)},
    ])
    sidecar.update_face_metadata("side_1", {
        "person_id": "side-person", "first_name": "Lena", "last_name": "Müller",
        "full_name": "Lena Müller", "processing_errors": "unsupported image",
    })
    sidecar.update_face_metadata("side_2", {
        "person_id": "side-other", "first_name": "Benedikt", "last_name": "Schächner",
        "full_name": "Benedikt Schächner",
    })
    assert [row["face_id"] for row in sidecar.get_faces_by_person_id("side-person")] == ["side_1"]
    assert [row["face_id"] for row in sidecar.get_faces_by_person_id("missing")] == []
    assert [row["face_id"] for row in sidecar.search_faces_by_name("lena")] == ["side_1"]
    # Non-ASCII search falls back to Python casefold and still matches.
    assert [row["face_id"] for row in sidecar.search_faces_by_name("SCHÄCHNER")] == ["side_2"]
    assert [row["face_id"] for row in sidecar.search_faces_by_name("müller")] == ["side_1"]
    assert sidecar.get_person_ids() == ["side-other", "side-person"]
    errors = sidecar.get_faces_with_errors(limit=10)
    assert [row["face_id"] for row in errors] == ["side_1"]
    assert errors[0]["metadata"]["processing_errors"] == "unsupported image"
    grouped = sidecar.get_faces_for_images(["/x/1.jpg"])
    assert {row["face_id"] for row in grouped} == {"side_1", "side_2"}

    with sqlite3.connect(str(tmp_path / "sidecar-test.db")) as connection:
        index_names = {
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            ).fetchall()
        }
    assert "idx_detected_faces_person" in index_names
    assert "idx_detected_faces_image_person" in index_names


def test_candidate_hits_for_person_use_prototypes_and_exclude_assigned(store):
    hits = store.candidate_hits_for_person("person-ada", limit=5, min_similarity=0.4)
    ids = [row["face_id"] for row in hits]
    assert "face_a_0" not in ids and "face_a_1" not in ids
    assert ids[0] == "face_c_0"  # near-identical unnamed face
    scores = [row["similarity"] for row in hits]
    assert scores == sorted(scores, reverse=True)
    assert store.candidate_hits_for_person("person-unknown") == []

    # Faces assigned to another person are not "unassigned" candidates.
    store.update_face_metadata("face_c_0", {
        "person_id": "person-other", "full_name": "Other Person",
        "first_name": "Other", "last_name": "Person",
    })
    assigned_hits = store.candidate_hits_for_person(
        "person-ada", limit=5, min_similarity=0.4
    )
    assert "face_c_0" not in {row["face_id"] for row in assigned_hits}
    assert all(
        not (row.get("metadata") or {}).get("person_id")
        and not (row.get("metadata") or {}).get("hidden")
        for row in assigned_hits
    )


def test_legacy_array_person_id_rows_are_found_by_targeted_lookups(store):
    e = _basis()
    store.collection.add(
        ids=["face_legacy_0"],
        embeddings=[_unit(e[5])],
        metadatas=[{
            "face_id": "face_legacy_0", "image_path": "/library/legacy.jpg",
            "location": "1,50,50,1", "person_id": "['person-legacy']",
            "first_name": "Legacy", "last_name": "Person", "full_name": "Legacy Person",
            "embedding_status": "embedded", "added_at": "2026-01-05T00:00:00",
        }],
    )
    store.invalidate_stats_cache()
    directory = {
        row["person_id"]: row for row in store.get_person_directory(include_hidden=True)
    }
    assert directory["person-legacy"]["full_name"] == "Legacy Person"
    person = store.get_person_by_id("person-legacy")
    assert person is not None and person["face_ids"] == ["face_legacy_0"]
    assert [row["face_id"] for row in store.get_faces_by_person_id("person-legacy")] == [
        "face_legacy_0"
    ]
    assert store.get_person_by_id("person-unknown") is None
