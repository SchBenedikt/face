"""Tests for the derived SQLite metadata index, thumbnails and Phase II APIs."""
from __future__ import annotations

import sqlite3
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from face_core.detected_faces import DetectedFaceStore
from face_core.metadata_index import (
    SCHEMA_VERSION,
    FaceMetadataIndex,
    build_row,
    decode_cursor,
    encode_cursor,
    fold_name,
)
from face_core.thumbnail_cache import ThumbnailCache
from face_core.vector_store import FaceVectorStore


def _unit(vector) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32)
    return array / np.linalg.norm(array)


def _basis(dimension: int = 8) -> list[np.ndarray]:
    return [np.eye(1, dimension, index)[0].astype(np.float32) for index in range(dimension)]


def _seed_store(data_dir, image_a, image_b):
    store = FaceVectorStore(
        db_path=str(data_dir / "face_vectors.db"), collection_name="metadata-index-test"
    )
    e = _basis()
    rows = {
        "face_a_0": (e[0], {
            "image_path": str(image_a), "person_id": "p-ada",
            "first_name": "Ada", "last_name": "Lovelace", "full_name": "Ada Lovelace",
            "added_at": "2026-01-01T00:00:00", "updated_at": "2026-01-01T00:00:00",
        }),
        "face_a_1": (_unit(0.9 * e[0] + 0.1 * e[1]), {
            "image_path": str(image_a), "person_id": "p-muller",
            "first_name": "Hans", "last_name": "Müller", "full_name": "Hans Müller",
            "added_at": "2026-01-02T00:00:00", "updated_at": "2026-01-02T00:00:00",
        }),
        "face_b_0": (e[1], {
            "image_path": str(image_b), "person_id": "p-ivan",
            "first_name": "Иван", "last_name": "Петров", "full_name": "Иван Петров",
            "added_at": "2026-01-03T00:00:00", "updated_at": "2026-01-03T00:00:00",
        }),
        "face_b_1": (_unit(0.8 * e[1] + 0.2 * e[2]), {
            "image_path": str(image_b), "added_at": "2026-01-04T00:00:00",
            "updated_at": "2026-01-04T00:00:00",
        }),
        "face_hidden": (e[3], {
            "image_path": str(image_b), "person_id": "p-hidden", "full_name": "Hidden Person",
            "hidden": True, "added_at": "2026-01-05T00:00:00",
            "updated_at": "2026-01-05T00:00:00",
        }),
    }
    store.add_face_embeddings_batch(
        list(rows),
        [value[0] for value in rows.values()],
        [{"face_id": face_id, **value[1]} for face_id, value in rows.items()],
    )
    # add_face_embeddings_batch stamps "now"; write deterministic timestamps and
    # reconcile the derived index (direct ChromaDB writes bypass the hooks).
    fetched = store.collection.get(ids=list(rows), include=["metadatas"])
    for face_id, metadata in zip(fetched["ids"], fetched["metadatas"]):
        updated = dict(metadata)
        for key in ("added_at", "updated_at"):
            updated[key] = rows[face_id][1][key]
        # batch upsert stamps updated_at now; restore hidden flag too.
        if face_id == "face_hidden":
            updated["hidden"] = True
        store.collection.update(ids=[face_id], metadatas=[updated])
    if getattr(store, "_metadata_index", None) is not None:
        store.rebuild_metadata_index()
    store.detected_face_store.upsert_faces(str(image_a), [{
        "face_id": "side_0", "location": (5, 20, 20, 5), "detection_confidence": 0.5,
    }])
    store.detected_face_store.update_face_metadata("side_0", {
        "person_id": "p-ada", "first_name": "Ada", "last_name": "Lovelace",
        "full_name": "Ada Lovelace", "added_at": "2026-01-06T00:00:00",
        "embedding_status": "unavailable",
    })
    store.invalidate_stats_cache()
    return store


@pytest.fixture()
def seeded(tmp_path, monkeypatch):
    monkeypatch.delenv("FACE_TOMBSTONE_RETENTION_DAYS", raising=False)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    image_a = data_dir / "a.jpg"
    image_b = data_dir / "b.jpg"
    image_a.write_bytes(b"a")
    image_b.write_bytes(b"b")
    store = _seed_store(data_dir, image_a, image_b)
    return SimpleNamespace(store=store, data_dir=data_dir, image_a=image_a, image_b=image_b)


# -- FaceMetadataIndex unit tests -------------------------------------------

def test_fold_name_handles_accents_and_scripts():
    assert fold_name("  Hans   MÜLLER ") == "hans muller"
    assert fold_name("Иван Петров") == "иван петров"
    assert fold_name("Ångström") == "angstrom"


def test_unicode_and_short_substring_search(tmp_path):
    index = FaceMetadataIndex(tmp_path / "m.db")
    index.upsert_many([
        ("a", {"full_name": "Hans Müller", "person_id": "p1"}, "vector"),
        ("b", {"full_name": "Иван Петров", "person_id": "p2"}, "vector"),
        ("c", {"full_name": "Ada Lovelace", "person_id": "p3"}, "vector"),
        ("d", {"full_name": "Unnamed"}, "vector"),
    ])
    assert [row["face_id"] for row in index.search_faces_by_name("muller")] == ["a"]
    assert [row["face_id"] for row in index.search_faces_by_name("MÜLLER")] == ["a"]
    assert [row["face_id"] for row in index.search_faces_by_name("иван")] == ["b"]
    # Two-character terms use the instr() fallback (below FTS trigram length).
    assert [row["face_id"] for row in index.search_faces_by_name("da")] == ["c"]
    # Fallback also works when FTS5 is unavailable.
    index._fts_available = False
    assert [row["face_id"] for row in index.search_faces_by_name("love")] == ["c"]
    assert index.search_faces_by_name("") == []


def test_schema_upgrade_drops_derived_tables_and_rebuilds(tmp_path):
    db_path = tmp_path / "m.db"
    index = FaceMetadataIndex(db_path)
    index.upsert_many([("a", {"full_name": "Old", "person_id": "p1"}, "vector")])
    with sqlite3.connect(db_path) as connection:
        connection.execute("UPDATE meta SET value = '0' WHERE key = 'schema_version'")
    upgraded = FaceMetadataIndex(db_path)
    assert upgraded.source_counts() == {"vector": 0, "sidecar": 0}
    rebuilt = upgraded.rebuild(
        [("a", {"full_name": "New", "person_id": "p1"})], []
    )
    assert rebuilt == {"vector": 1, "sidecar": 0}
    report = upgraded.integrity(vector_count=1, sidecar_count=0)
    assert report["ok"] is True
    assert report["schema_version"] == str(SCHEMA_VERSION)
    with sqlite3.connect(db_path) as connection:
        version = connection.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'"
        ).fetchone()[0]
    assert version == str(SCHEMA_VERSION)


def test_tombstones_retention_and_readd(tmp_path, monkeypatch):
    monkeypatch.setenv("FACE_TOMBSTONE_RETENTION_DAYS", "30")
    index = FaceMetadataIndex(tmp_path / "m.db")
    index.upsert_many([
        ("a", {"full_name": "Ada", "person_id": "p1"}, "vector"),
        ("b", {"full_name": "Bob", "person_id": "p2"}, "vector"),
    ])
    index.delete_faces(["a", "b"], deleted_at="2026-12-30T10:00:00")
    page = index.deleted_since("2026-12-29T00:00:00", limit=1)
    assert len(page["deleted"]) == 1 and page["has_more"] is True
    cursor = page["cursor"]
    next_page = index.deleted_since("2026-12-29T00:00:00", limit=1, after=cursor)
    assert len(next_page["deleted"]) == 1 and next_page["has_more"] is False
    # Re-adding clears the tombstone.
    index.upsert_many([("a", {"full_name": "Ada", "person_id": "p1"}, "vector")])
    assert [row["face_id"] for row in index.deleted_since("2026-12-29T00:00:00")["deleted"]] == ["b"]
    # Old tombstones beyond retention are pruned automatically on delete.
    index.delete_faces(["a"], deleted_at="2020-01-01T00:00:00")
    assert index.prune_tombstones() == 0
    remaining = index.deleted_since("2019-01-01T00:00:00")["deleted"]
    assert [row["face_id"] for row in remaining] == ["b"]


def test_clear_all_removes_rows_tombstones_and_vacuums(tmp_path):
    db_path = tmp_path / "m.db"
    index = FaceMetadataIndex(db_path)
    index.upsert_many([("a", {"full_name": "Ada", "person_id": "p1"}, "vector")])
    index.delete_faces(["a"], tombstone=True)
    index.clear_all(clear_tombstones=True)
    assert index.source_counts() == {"vector": 0, "sidecar": 0}
    assert index.deleted_since("2000-01-01T00:00:00")["deleted"] == []
    with sqlite3.connect(db_path) as connection:
        assert connection.execute("PRAGMA quick_check").fetchone()[0] == "ok"


def test_cursor_encoder_round_trip_and_invalid_values():
    token = encode_cursor(["2026-01-01", "face_1"])
    assert decode_cursor(token) == ["2026-01-01", "face_1"]
    with pytest.raises(ValueError):
        decode_cursor("not-a-cursor!!")
    with pytest.raises(ValueError):
        decode_cursor("")


def test_index_page_keyset_matches_full_order(tmp_path):
    index = FaceMetadataIndex(tmp_path / "m.db")
    rows = []
    for number in range(12):
        rows.append((
            f"f{number:02d}",
            {
                "full_name": "Same Name" if number % 3 == 0 else f"Name {12 - number:02d}",
                "person_id": "" if number % 4 == 0 else "p1",
                "image_path": f"/img/{number % 2}.jpg",
                "added_at": f"2026-01-{1 + number % 2:02d}T00:00:00",
                "hidden": number == 11,
            },
            "vector",
        ))
    index.upsert_many(rows)
    for sort_by in ("added_at", "image_path", "person_name", "face_id", None):
        for descending in (False, True):
            full = index.page_faces(
                limit=100, sort_by=sort_by, descending=descending, include_hidden=True
            )["faces"]
            expected = [row["face_id"] for row in full]
            collected = []
            cursor = None
            for _page in range(20):
                page = index.page_faces(
                    limit=3, sort_by=sort_by, descending=descending,
                    include_hidden=True, after=cursor,
                )
                collected.extend(row["face_id"] for row in page["faces"])
                if not page["has_more"]:
                    break
                cursor = page["next_cursor"]
            assert collected == expected
    unnamed = index.page_faces(limit=100, unnamed=True, include_hidden=True)
    assert unnamed["total"] == 3
    assert all(row["metadata"]["person_id"] == "" for row in unnamed["faces"])
    visible = index.page_faces(limit=100)
    assert all(not row["metadata"].get("hidden") for row in visible["faces"])


# -- store integration -------------------------------------------------------

def test_store_writes_keep_index_in_sync(seeded):
    store = seeded.store
    index = store._metadata_index
    assert index is not None
    report = store.metadata_integrity(deep=True)
    assert report["ok"] is True
    assert report["schema_counts"] == {"vector": 5, "sidecar": 1}

    # Rename flows through update_faces_metadata_batch -> index update.
    store.update_faces_metadata_batch(
        {"face_b_1": {"full_name": "Grace Hopper", "person_id": "p-grace"}}
    )
    assert [row["face_id"] for row in store.search_faces_by_name("Hopper")] == ["face_b_1"]
    assert store.metadata_integrity(deep=True)["ok"] is True

    # Sidecar callback keeps metadata-only detections searchable.
    store.detected_face_store.update_face_metadata("side_0", {
        "person_id": "p-ada", "first_name": "Ada", "last_name": "Byron",
        "full_name": "Ada Byron", "added_at": "2026-01-06T00:00:00",
        "embedding_status": "unavailable",
    })
    assert {row["face_id"] for row in store.search_faces_by_name("byron")} == {"side_0"}
    assert store.metadata_integrity(deep=True)["ok"] is True


def test_store_deleted_feed_and_readd_clears_tombstone(seeded):
    store = seeded.store
    assert store.delete_face("face_a_0") is True
    deleted = store.get_deleted_faces_since("2026-01-01T00:00:00")
    assert [row["face_id"] for row in deleted["deleted"]] == ["face_a_0"]
    # Paged tombstone sync with more than one tombstone.
    assert store.delete_faces_by_image_path(str(seeded.image_b)) >= 1
    page = store.get_deleted_faces_since("2026-01-01T00:00:00", limit=1)
    assert page["has_more"] is True
    rest = store.get_deleted_faces_since("2026-01-01T00:00:00", limit=10, after=page["cursor"])
    assert rest["has_more"] is False
    # Re-adding the face clears its tombstone.
    store.add_face_embedding(
        "face_a_0", _basis()[0],
        {"image_path": str(seeded.image_a), "full_name": "Ada Lovelace", "person_id": "p-ada"},
    )
    remaining = {row["face_id"] for row in store.get_deleted_faces_since("2026-01-01T00:00:00")["deleted"]}
    assert "face_a_0" not in remaining
    assert store.metadata_integrity(deep=True)["ok"] is True


def test_store_rebuilds_missing_index_on_startup(seeded):
    store = seeded.store
    old_path = store._metadata_index.db_path
    old_path.unlink()
    reopened = FaceVectorStore(
        db_path=str(seeded.data_dir / "face_vectors.db"),
        collection_name="metadata-index-test",
    )
    assert reopened._metadata_index is not None
    assert reopened.metadata_integrity(deep=True)["ok"] is True
    assert {row["face_id"] for row in reopened.search_faces_by_name("lovelace")} == {"face_a_0", "side_0"}
    assert reopened.get_faces_sorted_page(limit=2, sort_by="added_at")["total"] >= 5


def test_store_fallback_when_index_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("FACE_METADATA_INDEX", "off")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    image = data_dir / "a.jpg"
    image.write_bytes(b"a")
    store = _seed_store(data_dir, image, image)
    assert store._metadata_index is None
    page = store.get_faces_sorted_page(limit=2, sort_by="added_at")
    assert page["limit"] == 2 and len(page["faces"]) == 2
    cursor = store.get_faces_sorted_page(
        limit=2, sort_by="added_at", after=encode_cursor(["2026-01-02T00:00:00", "face_a_1"])
    )
    assert {row["face_id"] for row in cursor["faces"]} <= {"face_b_0", "face_b_1", "face_hidden", "side_0"}
    assert [row["face_id"] for row in store.search_faces_by_name("muller")] == ["face_a_1"]
    changes = store.get_faces_changed_since("2026-01-04T00:00:00")
    assert changes["total"] >= 1
    assert store.get_deleted_faces_since("2026-01-01T00:00:00")["deleted"] == []
    assert store.metadata_integrity()["enabled"] is False


def test_integrity_detects_orphan_and_rebuild_repairs(seeded):
    store = seeded.store
    store._metadata_index.upsert_one("orphan_face", {"full_name": "Ghost"}, "vector")
    report = store.metadata_integrity(deep=True)
    assert report["ok"] is False
    assert "orphan_face" in report["deep"]["orphan_sample"]
    result = store.rebuild_metadata_index()
    assert result["success"] is True
    assert result["integrity"]["ok"] is True
    assert store.metadata_integrity(deep=True)["ok"] is True


def test_index_concurrent_writes_remain_consistent(tmp_path):
    index = FaceMetadataIndex(tmp_path / "m.db")
    errors = []

    def worker(worker_id):
        try:
            for number in range(25):
                face_id = f"w{worker_id}_{number}"
                index.upsert_many([(face_id, {"full_name": f"Person {worker_id} {number}",
                                              "person_id": f"p{worker_id}",
                                              "added_at": "2026-01-01T00:00:00"}, "vector")])
                if number % 5 == 0:
                    index.delete_faces([face_id])
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(worker_id,)) for worker_id in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    counts = index.source_counts()
    assert counts["vector"] == 4 * 20
    assert index.integrity(vector_count=4 * 20, sidecar_count=0)["ok"] is True


# -- thumbnail cache ---------------------------------------------------------

def test_thumbnail_cache_reuse_invalidation_and_pruning(tmp_path):
    source = tmp_path / "photo.jpg"
    source.write_bytes(b"first")
    cache = ThumbnailCache(tmp_path / "thumbs", max_bytes=10_000)
    calls = []

    def generate():
        calls.append(1)
        return b"jpeg-bytes"

    data, key, from_cache = cache.get_or_create(str(source), [0, 10, 10, 0], 64, generate)
    assert data == b"jpeg-bytes" and from_cache is False and len(calls) == 1
    again, key2, from_cache2 = cache.get_or_create(str(source), [0, 10, 10, 0], 64, generate)
    assert again == data and key2 == key and from_cache2 is True and len(calls) == 1
    # Different size produces a different key.
    _other, other_key, _fc = cache.get_or_create(str(source), [0, 10, 10, 0], 96, generate)
    assert other_key != key
    # Changing the source file changes the key (mtime/size fingerprint).
    source.write_bytes(b"second-content")
    _new, new_key, _fc = cache.get_or_create(str(source), [0, 10, 10, 0], 64, generate)
    assert new_key != key
    stats = cache.stats()
    assert stats["files"] >= 1 and stats["hits"] >= 1 and stats["misses"] >= 2
    # Tiny size limit prunes old entries on the next put.
    bounded = ThumbnailCache(tmp_path / "bounded", max_bytes=8)
    bounded.get_or_create(str(source), None, 32, lambda: b"12345678")
    bounded.get_or_create(str(source), [0, 5, 5, 0], 32, lambda: b"abcdefgh")
    assert bounded.stats()["bytes"] <= 8
    bounded.clear()
    assert bounded.stats()["files"] == 0


def test_thumbnail_cache_deduplicates_concurrent_generation(tmp_path):
    source = tmp_path / "photo.jpg"
    source.write_bytes(b"image")
    cache = ThumbnailCache(tmp_path / "thumbs")
    calls = []
    lock = threading.Lock()
    barrier = threading.Barrier(4)

    def generate():
        with lock:
            calls.append(1)
        import time
        time.sleep(0.05)
        return b"jpeg"

    results = []

    def worker():
        barrier.wait()
        results.append(cache.get_or_create(str(source), None, 64, generate)[0])

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == [b"jpeg"] * 4
    assert len(calls) == 1


# -- HTTP integration --------------------------------------------------------

@pytest.fixture()
def api(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from PIL import Image

    from face_service import FaceService, FaceServiceConfig
    from face_service.http_api import create_app

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    image_a = data_dir / "a.jpg"
    image_b = data_dir / "b.jpg"
    Image.new("RGB", (160, 160), (90, 60, 40)).save(image_a, format="JPEG")
    Image.new("RGB", (160, 160), (30, 120, 80)).save(image_b, format="JPEG")
    store = _seed_store(data_dir, image_a, image_b)
    service = FaceService(
        FaceServiceConfig(data_dir=data_dir, default_limit=10),
        engine=SimpleNamespace(primary_model="Buffalo_L"),
        store=store,
    )
    client = TestClient(create_app(service))
    return SimpleNamespace(
        client=client, service=service, store=store, data_dir=data_dir,
        image_a=image_a, image_b=image_b,
    )


def test_api_cursor_pagination_for_faces_and_persons(api):
    collected = []
    after = None
    for _ in range(10):
        params = {"limit": 2, "sort_by": "added_at", "include_hidden": "true"}
        if after:
            params["after"] = after
        response = api.client.get("/v1/faces", params=params)
        assert response.status_code == 200, response.text
        body = response.json()
        collected.extend(face["face_id"] for face in body["faces"])
        after = body["page"]["next_cursor"]
        if not body["page"]["has_more"]:
            break
    full = api.client.get(
        "/v1/faces", params={"limit": 50, "sort_by": "added_at", "include_hidden": "true"}
    ).json()
    assert collected == [face["face_id"] for face in full["faces"]]

    invalid = api.client.get("/v1/faces", params={"after": "bad-token"})
    assert invalid.status_code == 422

    people_ids = []
    after = None
    for _ in range(10):
        params = {"limit": 2, "sort": "name"}
        if after:
            params["after"] = after
        body = api.client.get("/v1/persons", params=params).json()
        people_ids.extend(person["person_id"] for person in body["persons"])
        after = body["page"]["next_cursor"]
        if not body["page"]["has_more"]:
            break
    all_people = api.client.get("/v1/persons").json()
    assert people_ids == [person["person_id"] for person in all_people["persons"]]
    # Descending face-count pagination also matches the full list.
    after = None
    counted = []
    for _ in range(10):
        params = {"limit": 1, "sort": "face_count"}
        if after:
            params["after"] = after
        body = api.client.get("/v1/persons", params=params).json()
        counted.extend(person["person_id"] for person in body["persons"])
        after = body["page"]["next_cursor"]
        if not body["page"]["has_more"]:
            break
    assert counted == [
        person["person_id"]
        for person in api.client.get("/v1/persons", params={"sort": "face_count"}).json()["persons"]
    ]


def test_api_deleted_feed_and_index_admin(api):
    assert api.client.delete("/v1/faces/face_a_0").status_code == 200
    deleted = api.client.get("/v1/faces/deleted", params={"since": "2026-01-01T00:00:00"})
    assert deleted.status_code == 200, deleted.text
    body = deleted.json()
    assert [row["face_id"] for row in body["deleted"]] == ["face_a_0"]
    assert body["has_more"] is False
    bad = api.client.get("/v1/faces/deleted", params={"since": "nope"})
    assert bad.status_code == 422

    integrity = api.client.get("/v1/index/integrity", params={"deep": "true"})
    assert integrity.status_code == 200
    report = integrity.json()
    assert report["ok"] is True and report["enabled"] is True
    assert report["schema_counts"]["vector"] == 4

    api.store._metadata_index.upsert_one("orphan", {"full_name": "Ghost"}, "vector")
    assert api.client.get("/v1/index/integrity").json()["ok"] is False
    rebuilt = api.client.post("/v1/index/rebuild")
    assert rebuilt.status_code == 200
    assert rebuilt.json()["integrity"]["ok"] is True


def test_api_thumbnails_are_cached_private_and_conditional(api):
    first = api.client.get("/v1/faces/face_a_0/thumbnail", params={"size": 64})
    assert first.status_code == 200, first.text
    assert first.headers["content-type"] == "image/jpeg"
    etag = first.headers["etag"]
    assert etag.startswith('W/"')
    assert "private" in first.headers["cache-control"]
    assert "no-store" not in first.headers["cache-control"]
    second = api.client.get(
        "/v1/faces/face_a_0/thumbnail", params={"size": 64},
        headers={"If-None-Match": etag},
    )
    assert second.status_code == 304 and second.headers["etag"] == etag
    stats = api.service.thumbnail_cache_stats()
    assert stats["files"] >= 1 and stats["misses"] >= 1 and stats["hits"] >= 1

    person = api.client.get("/v1/persons/p-ada/thumbnail", params={"size": 48})
    assert person.status_code == 200
    person_etag = person.headers["etag"]
    assert "private" in person.headers["cache-control"]
    again = api.client.get(
        "/v1/persons/p-ada/thumbnail", params={"size": 48},
        headers={"If-None-Match": person_etag},
    )
    assert again.status_code == 304


def test_api_conditional_json_request_skips_handler(api):
    first = api.client.get("/v1/faces", params={"limit": 2})
    assert first.status_code == 200
    etag = first.headers["etag"]
    # Prove the handler is not executed on a matching conditional request.
    def exploding(*args, **kwargs):
        raise AssertionError("handler ran for a 304 response")

    original = api.service.list_faces_page
    api.service.list_faces_page = exploding  # type: ignore[method-assign]
    try:
        conditional = api.client.get(
            "/v1/faces", params={"limit": 2}, headers={"If-None-Match": etag}
        )
        assert conditional.status_code == 304
        assert conditional.headers["etag"] == etag
        # A different query string is a different representation, so the
        # handler does run (and our test stub raises).
        with pytest.raises(AssertionError):
            api.client.get(
                "/v1/faces", params={"limit": 3}, headers={"If-None-Match": etag}
            )
    finally:
        api.service.list_faces_page = original
    other = api.client.get(
        "/v1/faces", params={"limit": 3}, headers={"If-None-Match": etag}
    )
    assert other.status_code == 200 and other.headers["etag"] != etag


def test_api_pre_handler_304_requires_token(api):
    from fastapi.testclient import TestClient

    from face_service.http_api import create_app

    client = TestClient(create_app(api.service, api_token="secret-token"))
    auth = {"Authorization": "Bearer secret-token"}
    first = client.get("/v1/faces", params={"limit": 2}, headers=auth)
    assert first.status_code == 200
    etag = first.headers["etag"]
    missing = client.get("/v1/faces", params={"limit": 2}, headers={"If-None-Match": etag})
    assert missing.status_code == 401
    wrong = client.get(
        "/v1/faces",
        params={"limit": 2},
        headers={"If-None-Match": etag, "Authorization": "Bearer wrong"},
    )
    assert wrong.status_code == 401
    ok = client.get(
        "/v1/faces", params={"limit": 2}, headers={**auth, "If-None-Match": etag}
    )
    assert ok.status_code == 304 and ok.headers["etag"] == etag


def test_api_etag_changes_after_write_and_legacy_prefix_matches(api):
    versioned = api.client.get("/v1/persons")
    legacy = api.client.get("/persons")
    assert versioned.status_code == legacy.status_code == 200
    assert versioned.headers["etag"] == legacy.headers["etag"]
    etag = versioned.headers["etag"]
    renamed = api.client.patch(
        "/v1/persons/p-ada", json={"full_name": "Ada Byron", "actor": "tester"}
    )
    assert renamed.status_code == 200, renamed.text
    refreshed = api.client.get("/v1/persons", headers={"If-None-Match": etag})
    assert refreshed.status_code == 200
    assert refreshed.headers["etag"] != etag
    assert any(person["full_name"] == "Ada Byron" for person in refreshed.json()["persons"])


def test_privacy_clear_removes_metadata_index_and_sidecar_rows(api):
    from face_core.privacy_data import delete_local_biometric_data

    thumb_dir = api.data_dir / "thumbnails"
    api.service.face_thumbnail("face_a_0", size=32)
    assert any(thumb_dir.rglob("*.jpg"))
    outcome = delete_local_biometric_data(
        api.store,
        delete_source_images=False,
        managed_image_directories=(),
        derived_directories=(thumb_dir,),
        backup_directories=(),
        auxiliary_files=(),
    )
    assert outcome["success"] is True, outcome
    assert api.store.collection.count() == 0
    assert api.store.detected_face_store.count() == 0
    assert api.store.metadata_integrity(deep=True)["ok"] is True
    assert api.store._metadata_index.source_counts() == {"vector": 0, "sidecar": 0}
    assert api.store.get_deleted_faces_since("2000-01-01T00:00:00")["deleted"] == []
    assert not any(thumb_dir.rglob("*.jpg"))


def test_sidecar_notifies_and_clear_is_compact(tmp_path):
    sidecar = DetectedFaceStore(tmp_path / "sidecar.db")
    events = []
    sidecar.set_change_callback(lambda action, payload: events.append((action, payload)))
    sidecar.upsert_faces("/x.jpg", [{"face_id": "s1", "location": (0, 5, 5, 0)}])
    sidecar.delete_face("s1")
    sidecar.upsert_faces("/x.jpg", [{"face_id": "s2", "location": (0, 5, 5, 0)}])
    sidecar.clear()
    actions = [action for action, _payload in events]
    assert actions == ["upsert", "delete", "upsert", "clear"]
    assert sidecar.count() == 0

# -- regressions found by the Phase II audit ---------------------------------

def test_sidecar_delete_keeps_face_owned_by_vector_store(seeded):
    store = seeded.store
    face_id = "face_a_0"
    # Old metadata-only row exists before the face is embedded again.
    store.detected_face_store.upsert_faces(str(seeded.image_a), [{
        "face_id": face_id, "location": (2, 20, 20, 2),
    }])
    # Service re-index writes fresh vector rows first, then deletes old
    # sidecar rows for the image. The face must stay indexed and not be
    # reported as deleted.
    store.add_face_embeddings_batch(
        [face_id],
        [np.eye(1, 8, 4)[0].astype(np.float32)],
        [{
            "face_id": face_id, "image_path": str(seeded.image_a),
            "person_id": "p-ada", "full_name": "Ada Lovelace",
            "first_name": "Ada", "last_name": "Lovelace",
            "added_at": "2026-01-01T00:00:00",
            "updated_at": "2026-01-01T00:00:00",
        }],
    )
    store.detected_face_store.delete_face(face_id)
    page = store.get_faces_sorted_page(limit=100, include_hidden=True)
    assert face_id in {row["face_id"] for row in page["faces"]}
    deleted = store.get_deleted_faces_since("2000-01-01T00:00:00")
    assert face_id not in {row["face_id"] for row in deleted["deleted"]}
    report = store.metadata_integrity(deep=True)
    assert report["ok"] is True, report
    assert store.get_face_by_id(face_id) is not None


def test_metadata_deep_integrity_tolerates_float32_rounding(tmp_path):
    index = FaceMetadataIndex(tmp_path / "m.db")
    original = {
        "quality_score": 0.9739594429731369,
        "detection_confidence": 0.9995017051696777,
    }
    rounded = {
        key: float(np.float32(value)) for key, value in original.items()
    }
    assert rounded != original
    index.upsert_one("face_float", original, "vector")
    report = index.integrity(
        vector_count=1,
        sidecar_count=0,
        vector_ids=["face_float"],
        expected_rows={"face_float": build_row("face_float", rounded, "vector")},
    )
    assert report["ok"] is True, report
    assert report["deep"]["stale_count"] == 0


def test_deep_integrity_after_real_float_metadata_writes(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    image = data_dir / "float.jpg"
    image.write_bytes(b"x")
    store = FaceVectorStore(
        db_path=str(data_dir / "face_vectors.db"),
        collection_name="float-metadata-test",
    )
    e = _basis()
    quality = 0.9739594429731369
    confidence = 0.9995017051696777
    assert store.add_face_embedding(
        "float_single",
        e[0],
        {
            "image_path": str(image),
            "quality_score": quality,
            "detection_confidence": confidence,
        },
    ) is True
    written = store.add_face_embeddings_batch(
        ["float_batch_a", "float_batch_b"],
        [e[1], e[2]],
        [
            {
                "image_path": str(image),
                "quality_score": quality,
                "detection_confidence": confidence,
            },
            {
                "image_path": str(image),
                "quality_score": 0.9123456789012345,
                "detection_confidence": 0.8765432109876543,
            },
        ],
    )
    assert written == 2
    report = store.metadata_integrity(deep=True)
    assert report["ok"] is True, report
    assert report["deep"]["stale_count"] == 0


def test_metadata_deep_integrity_detects_stale_values(seeded):
    store = seeded.store
    assert store.metadata_integrity(deep=True)["ok"] is True
    store._metadata_index.upsert_one(
        "face_a_0",
        {
            "image_path": str(seeded.image_a), "person_id": "p-stale",
            "first_name": "Stale", "last_name": "Name", "full_name": "Stale Name",
            "added_at": "2026-01-01T00:00:00", "updated_at": "2026-01-01T00:00:00",
        },
        "vector",
    )
    report = store.metadata_integrity(deep=True)
    assert report["ok"] is False
    assert report["deep"]["stale_count"] >= 1
    assert "face_a_0" in report["deep"]["stale_sample"]
    rebuilt = store.rebuild_metadata_index()
    assert rebuilt["success"] is True
    assert store.metadata_integrity(deep=True)["ok"] is True


def test_collections_in_same_directory_are_isolated(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    image = data_dir / "a.jpg"
    image.write_bytes(b"a")
    alpha = FaceVectorStore(
        db_path=str(data_dir / "face_vectors.db"), collection_name="alpha"
    )
    alpha.add_face_embeddings_batch(
        ["alpha_face"],
        [np.eye(1, 8, 0)[0].astype(np.float32)],
        [{
            "face_id": "alpha_face", "image_path": str(image),
            "added_at": "2026-01-01T00:00:00", "updated_at": "2026-01-01T00:00:00",
        }],
    )
    beta = FaceVectorStore(
        db_path=str(data_dir / "face_vectors.db"), collection_name="beta"
    )
    assert alpha._metadata_index.db_path != beta._metadata_index.db_path
    assert alpha.detected_face_store.db_path != beta.detected_face_store.db_path
    # Creating the second collection must not rebuild or empty the first.
    assert [row["face_id"] for row in alpha.get_faces_sorted_page(limit=10)["faces"]] == ["alpha_face"]
    beta.add_face_embeddings_batch(
        ["beta_face"],
        [np.eye(1, 8, 1)[0].astype(np.float32)],
        [{
            "face_id": "beta_face", "image_path": str(image),
            "added_at": "2026-01-02T00:00:00", "updated_at": "2026-01-02T00:00:00",
        }],
    )
    assert [row["face_id"] for row in alpha.get_faces_sorted_page(limit=10)["faces"]] == ["alpha_face"]
    assert [row["face_id"] for row in beta.get_faces_sorted_page(limit=10)["faces"]] == ["beta_face"]
    assert alpha.metadata_integrity(deep=True)["ok"] is True
    assert beta.metadata_integrity(deep=True)["ok"] is True


def test_disabled_index_capabilities_and_deleted_feed(tmp_path, monkeypatch):
    from face_service import FaceService, FaceServiceConfig
    from face_service.errors import FaceServiceError

    monkeypatch.setenv("FACE_METADATA_INDEX", "off")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    store = FaceVectorStore(
        db_path=str(data_dir / "face_vectors.db"), collection_name="disabled-index"
    )
    assert store.metadata_index_available() is False
    service = FaceService(
        FaceServiceConfig(data_dir=data_dir),
        engine=SimpleNamespace(primary_model="Buffalo_L"),
        store=store,
    )
    features = service.capabilities()["service"]["features"]
    assert "metadata_index" not in features
    assert "deletion_tombstones" not in features
    assert "cursor_pagination" in features and "thumbnail_cache" in features
    with pytest.raises(FaceServiceError) as exc:
        service.deleted_faces_since("2000-01-01T00:00:00")
    assert exc.value.code == "metadata_index_unavailable"
    assert exc.value.status_code == 409
    with pytest.raises(FaceServiceError):
        service.rebuild_metadata_index()


def test_face_delete_clears_service_thumbnail_cache(api):
    api.service.face_thumbnail("face_a_0", size=32)
    cache = api.service.thumbnail_cache()
    assert cache.stats()["files"] >= 1
    assert api.store.delete_face("face_a_0") is True
    assert cache.stats()["files"] == 0


def test_privacy_reports_failed_index_clear(api, monkeypatch):
    from face_core.privacy_data import delete_local_biometric_data

    thumb_dir = api.data_dir / "thumbnails"

    def failing_clear(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(api.store._metadata_index, "clear_all", failing_clear)
    outcome = delete_local_biometric_data(
        api.store,
        delete_source_images=False,
        managed_image_directories=(),
        derived_directories=(thumb_dir,),
        backup_directories=(),
        auxiliary_files=(),
    )
    assert outcome["success"] is False
    assert "metadata index" in outcome["error"].lower()


def test_conditional_dynamic_etag_and_wildcard(api):
    before = api.client.get("/v1/processing/status")
    assert before.status_code == 200
    old_etag = before.headers["etag"]
    thumb = api.client.get("/v1/faces/face_a_0/thumbnail", params={"size": 32})
    assert thumb.status_code == 200
    after = api.client.get("/v1/processing/status")
    assert after.status_code == 200
    assert after.headers["etag"] != old_etag
    stale = api.client.get(
        "/v1/processing/status", headers={"If-None-Match": old_etag}
    )
    assert stale.status_code == 200 and stale.json() == after.json()
    same = api.client.get(
        "/v1/processing/status", headers={"If-None-Match": after.headers["etag"]}
    )
    assert same.status_code == 304
    # Wildcard validators never turn missing resources or binary routes into 304.
    unknown = api.client.get(
        "/v1/faces/does-not-exist/thumbnail", headers={"If-None-Match": "*"}
    )
    assert unknown.status_code == 404
    missing = api.client.get("/v1/does-not-exist", headers={"If-None-Match": "*"})
    assert missing.status_code == 404
