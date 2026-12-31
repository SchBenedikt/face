"""Service and HTTP API tests for the expanded v1 API.

Uses a real local ChromaDB store, a metadata-only sidecar and small synthetic
JPEG files. No model weights or private photos are needed.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("fastapi", reason="service extra not installed")
pytest.importorskip("httpx", reason="TestClient needs httpx")

from PIL import Image

from face_core.vector_store import FaceVectorStore
from face_service import FaceNotFoundError, FaceService, FaceServiceConfig


def _unit(vector) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32)
    return array / np.linalg.norm(array)


def _basis(dimension: int = 8) -> list[np.ndarray]:
    return [np.eye(1, dimension, index)[0].astype(np.float32) for index in range(dimension)]


@pytest.fixture()
def api(tmp_path):
    from fastapi.testclient import TestClient

    from face_service.http_api import create_app

    data_dir = tmp_path / "data"
    images = data_dir / "images"
    images.mkdir(parents=True)
    photo_a = images / "a.jpg"
    photo_b = images / "b.jpg"
    photo_unindexed = images / "unindexed.jpg"
    Image.new("RGB", (200, 200), (120, 80, 60)).save(photo_a, format="JPEG")
    Image.new("RGB", (220, 180), (60, 120, 80)).save(photo_b, format="JPEG")
    Image.new("RGB", (100, 100), (10, 10, 10)).save(photo_unindexed, format="JPEG")

    store = FaceVectorStore(
        db_path=str(data_dir / "face_vectors.db"), collection_name="api-v1-test"
    )
    e = _basis()
    rows = {
        "face_a_0": (e[0], {
            "image_path": str(photo_a), "location": "10,110,110,10",
            "person_id": "person-ada", "first_name": "Ada", "last_name": "Lovelace",
            "full_name": "Ada Lovelace", "quality_score": 0.9,
            "embedding_status": "embedded", "added_at": "2026-01-01T00:00:00",
        }),
        "face_a_1": (_unit(0.95 * e[0] + 0.05 * e[1]), {
            "image_path": str(photo_a), "location": "120,220,220,120",
            "person_id": "person-ada", "first_name": "Ada", "last_name": "Lovelace",
            "full_name": "Ada Lovelace", "quality_score": 0.8,
            "embedding_status": "embedded", "added_at": "2026-01-01T00:00:01",
        }),
        "face_b_0": (e[1], {
            "image_path": str(photo_b), "location": "10,100,100,10",
            "person_id": "person-charles", "first_name": "Charles", "last_name": "Babbage",
            "full_name": "Charles Babbage", "quality_score": 0.7,
            "embedding_status": "embedded", "added_at": "2026-01-02T00:00:00",
        }),
        "face_b_1": (_unit(0.9 * e[1] + 0.1 * e[2]), {
            "image_path": str(photo_b), "location": "110,200,200,110",
            "quality_score": 0.6, "embedding_status": "embedded",
            "added_at": "2026-01-02T00:00:01",
        }),
        "face_c_0": (_unit(0.98 * e[0] + 0.02 * e[3]), {
            "image_path": str(photo_unindexed), "location": "5,90,90,5",
            "quality_score": 0.5, "embedding_status": "embedded",
            "added_at": "2026-01-03T00:00:00",
        }),
    }
    store.add_face_embeddings_batch(
        list(rows),
        [value[0] for value in rows.values()],
        [{"face_id": face_id, **value[1]} for face_id, value in rows.items()],
    )
    fetched = store.collection.get(ids=list(rows), include=["metadatas"])
    for face_id, metadata in zip(fetched["ids"], fetched["metadatas"]):
        updated = dict(metadata)
        added_at = rows[face_id][1]["added_at"]
        updated["added_at"] = added_at
        updated["updated_at"] = added_at
        store.collection.update(ids=[face_id], metadatas=[updated])
    if getattr(store, "_metadata_index", None) is not None:
        store.rebuild_metadata_index()

    # One metadata-only detection (unembedded face) for person-ada on photo_a.
    sidecar = store.detected_face_store
    sidecar.upsert_faces(str(photo_a), [
        {
            "face_id": "side_a_0",
            "location": (150, 190, 190, 150),
            "detection_confidence": 0.55,
            "processing_errors": "insufficient_quality",
        }
    ])
    sidecar.update_face_metadata("side_a_0", {
        "person_id": "person-ada", "first_name": "Ada", "last_name": "Lovelace",
        "full_name": "Ada Lovelace", "added_at": "2026-01-02T00:00:02",
        "embedding_status": "unavailable", "recognition_state": "recognition_unavailable",
    })
    store.invalidate_stats_cache()

    service = FaceService(
        FaceServiceConfig(data_dir=data_dir, default_limit=10),
        engine=SimpleNamespace(primary_model="Buffalo_L"),
        store=store,
    )
    client = TestClient(create_app(service))
    return SimpleNamespace(
        client=client, service=service, store=store,
        data_dir=data_dir, photo_a=photo_a, photo_b=photo_b,
        photo_unindexed=photo_unindexed, tmp_path=tmp_path,
    )


def test_versioned_paths_match_legacy_and_etag_round_trip(api):
    legacy = api.client.get("/persons")
    versioned = api.client.get("/v1/persons")
    assert legacy.status_code == 200 and versioned.status_code == 200
    assert legacy.json() == versioned.json()
    etag = versioned.headers.get("etag")
    assert etag and etag.startswith('W/"')
    assert api.client.get("/v1/persons", headers={"If-None-Match": etag}).status_code == 304
    unchanged = api.client.get("/persons", headers={"If-None-Match": etag})
    assert unchanged.status_code == 304 and unchanged.headers["etag"] == etag

    # A write invalidates the representation, so the old ETag returns 200 again.
    renamed = api.client.patch(
        "/v1/persons/person-ada", json={"full_name": "Ada Byron", "actor": "tester"}
    )
    assert renamed.status_code == 200
    refreshed = api.client.get("/v1/persons", headers={"If-None-Match": etag})
    assert refreshed.status_code == 200
    assert refreshed.headers["etag"] != etag
    assert api.client.get("/v1/health").status_code == 200
    assert api.client.get("/health").json()["api_version"] == "1.4.0"


def test_person_list_search_pagination_stats_and_media(api):
    client = api.client
    everyone = client.get("/v1/persons").json()
    assert [person["full_name"] for person in everyone["persons"]] == [
        "Ada Lovelace", "Charles Babbage"
    ]
    assert everyone["page"] == {"total": 2, "offset": 0, "limit": None, "has_more": False, "next_cursor": None}
    assert all(person["hidden"] is False for person in everyone["persons"])

    searched = client.get("/v1/persons", params={"q": "babbage"}).json()
    assert [person["person_id"] for person in searched["persons"]] == ["person-charles"]
    paged = client.get("/v1/persons", params={"limit": 1, "offset": 1, "sort": "name"}).json()
    assert [person["person_id"] for person in paged["persons"]] == ["person-charles"]
    assert paged["page"]["has_more"] is False and paged["page"]["total"] == 2
    by_count = client.get("/v1/persons", params={"sort": "face_count"}).json()
    assert by_count["persons"][0]["person_id"] == "person-ada"
    assert client.get("/v1/persons", params={"limit": 0}).status_code == 422
    assert client.get("/v1/persons", params={"sort": "invalid"}).status_code == 422

    stats = client.get("/v1/persons/person-ada/stats").json()
    assert stats["face_count"] == 3  # 2 embedded + 1 metadata-only
    assert stats["image_count"] == 1
    assert stats["first_seen"] == "2026-01-01T00:00:00"
    assert stats["last_seen"] == "2026-01-02T00:00:02"
    assert stats["average_quality"] == 0.85
    assert stats["recognition_states"]["recognition_unavailable"] == 1
    assert client.get("/v1/persons/person-unknown/stats").status_code == 404

    media = client.get("/v1/persons/person-ada/media").json()
    assert media["total"] == 1
    assert media["media"][0]["image_path"] == str(api.photo_a)
    assert client.get("/v1/persons/person-unknown/media").status_code == 404


def test_person_metadata_update_records_history_and_rejects_bad_input(api):
    client = api.client
    response = client.patch(
        "/v1/persons/person-ada",
        json={
            "full_name": "Ada Byron",
            "birth_date": "1815-12-10",
            "notes": "Mathematician",
            "actor": "reviewer",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["full_name"] == "Ada Byron" and body["face_count"] == 3
    faces = client.get("/v1/persons/person-ada/faces").json()
    assert all(face["person_name"] == "Ada Byron" for face in faces["faces"])
    stored = api.store.get_face_by_id("face_a_0")["metadata"]
    assert stored["birth_date"] == "1815-12-10"
    assert stored["notes"] == "Mathematician"
    history = json.loads(stored["assignment_history"])
    assert history[-1]["action"] == "updated_person"
    assert history[-1]["actor"] == "reviewer"
    sidecar_meta = api.store.detected_face_store.get_face("side_a_0")["metadata"]
    assert sidecar_meta["full_name"] == "Ada Byron"
    assert sidecar_meta["birth_date"] == "1815-12-10"
    read_back = client.get("/v1/persons/person-ada").json()
    assert read_back["full_name"] == "Ada Byron"
    assert read_back["first_name"] == "Ada" and read_back["last_name"] == "Byron"
    assert read_back["birth_date"] == "1815-12-10"
    assert read_back["notes"] == "Mathematician"
    assert read_back["hidden"] is False
    listed = client.get("/v1/persons", params={"q": "byron"}).json()["persons"]
    assert listed[0]["notes"] == "Mathematician"

    assert client.patch("/v1/persons/person-ada", json={"unknown": "x"}).status_code == 422
    assert client.patch("/v1/persons/person-ada", json={}).status_code == 422
    assert client.patch("/v1/persons/person-ada", json={"full_name": ["x"]}).status_code == 422
    assert client.patch("/v1/persons/person-unknown", json={"notes": "x"}).status_code == 404
    assert client.patch("/v1/persons/person-ada", json={"full_name": "  "}).status_code == 422


def test_person_hide_restore_split_merge_and_undo(api):
    client = api.client
    hidden = client.post("/v1/persons/person-charles/hide", json={"actor": "tester"})
    assert hidden.status_code == 200 and hidden.json()["hidden"] is True
    visible_ids = [p["person_id"] for p in client.get("/v1/persons").json()["persons"]]
    assert "person-charles" not in visible_ids
    with_hidden = client.get("/v1/persons", params={"include_hidden": "true"}).json()
    assert "person-charles" in {p["person_id"] for p in with_hidden["persons"]}
    assert client.get("/v1/persons/person-charles").status_code == 200
    listed_faces = client.get("/v1/faces", params={"limit": 50}).json()
    assert "face_b_0" not in {f["face_id"] for f in listed_faces["faces"]}
    restored = client.post("/v1/persons/person-charles/restore")
    assert restored.status_code == 200 and restored.json()["hidden"] is False
    assert "person-charles" in {
        p["person_id"] for p in client.get("/v1/persons").json()["persons"]
    }

    merged = client.post(
        "/v1/persons/merge",
        json={"source_person_id": "person-charles", "target_person_id": "person-ada"},
    )
    assert merged.status_code == 200
    merge_body = merged.json()
    assert merge_body["success"] is True and merge_body["merged_faces"] == 1
    assert client.get("/v1/persons/person-charles").status_code == 404
    ada_faces = client.get("/v1/persons/person-ada/faces").json()["faces"]
    assert "face_b_0" in {face["face_id"] for face in ada_faces}

    undone = client.post(
        "/v1/persons/merge/undo",
        json={
            "source_person_id": "person-charles",
            "target_person_id": "person-ada",
            "merged_at": merge_body["merged_at"],
        },
    )
    assert undone.status_code == 200 and undone.json()["success"] is True
    assert client.get("/v1/persons/person-charles").status_code == 200
    assert client.post(
        "/v1/persons/merge",
        json={"source_person_id": "person-ada", "target_person_id": "person-ada"},
    ).status_code == 422

    split = client.post(
        "/v1/persons/person-ada/split", json={"face_ids": ["face_a_1", "not-a-face"]}
    )
    assert split.status_code == 200
    split_body = split.json()
    assert split_body["removed_face_ids"] == ["face_a_1"]
    assert split_body["skipped_face_ids"] == ["not-a-face"]
    assert api.service.get_face("face_a_1").person_id is None
    remaining = {face.face_id for face in api.service.faces_of_person("person-ada")}
    assert "face_a_1" not in remaining
    assert client.post("/v1/persons/person-ada/split", json={"face_ids": []}).status_code == 422
    assert client.post("/v1/persons/person-unknown/split", json={"face_ids": ["x"]}).status_code == 404


def test_faces_filters_paging_unassign_and_changes(api):
    client = api.client
    page = client.get(
        "/v1/faces", params={"limit": 2, "offset": 0, "sort_by": "added_at"}
    ).json()
    assert page["page"]["total"] == 6 and page["page"]["has_more"] is True
    assert len(page["faces"]) == 2
    second = client.get(
        "/v1/faces", params={"limit": 2, "offset": 2, "sort_by": "added_at"}
    ).json()
    assert {f["face_id"] for f in page["faces"]}.isdisjoint(
        {f["face_id"] for f in second["faces"]}
    )
    ascending = client.get("/v1/faces", params={"limit": 50}).json()["faces"]
    descending = client.get(
        "/v1/faces", params={"limit": 50, "descending": "true"}
    ).json()["faces"]
    assert [f["face_id"] for f in descending] == list(
        reversed([f["face_id"] for f in ascending])
    )
    unnamed = client.get("/v1/faces", params={"unnamed": "true"}).json()
    assert {f["face_id"] for f in unnamed["faces"]} == {"face_b_1", "face_c_0"}
    by_media = client.get("/v1/faces", params={"image_path": str(api.photo_a)}).json()
    assert {f["face_id"] for f in by_media["faces"]} == {"face_a_0", "face_a_1", "side_a_0"}
    by_person = client.get("/v1/faces", params={"person_id": "person-ada"}).json()
    assert by_person["page"]["total"] == 3
    assert client.get("/v1/faces", params={"sort_by": "embedding"}).status_code == 422
    assert client.get("/v1/faces", params={"limit": 0}).status_code == 422

    unassigned = client.delete("/v1/faces/face_b_0/name", params={"actor": "tester"})
    assert unassigned.status_code == 200 and unassigned.json()["unassigned"] is True
    assert api.service.get_face("face_b_0").person_id is None
    assert client.delete("/v1/faces/face-unknown/name").status_code == 404

    # Updating a person stamps several faces with one timestamp; the keyset
    # cursor must still return every changed face across small pages.
    patched = client.patch("/v1/persons/person-ada", json={"notes": "sync tie"})
    assert patched.status_code == 200
    since = "2026-01-01T12:00:00"
    cursor = None
    collected: list[str] = []
    remaining = None
    for _ in range(10):
        params = {"since": since, "limit": 2}
        if cursor:
            params["after"] = cursor
        response = client.get("/v1/faces/changes", params=params)
        assert response.status_code == 200
        body = response.json()
        if remaining is None:
            remaining = body["total"]
            assert remaining == 6
        assert body["total"] == remaining
        assert body["after"] == cursor
        ids = [face["face_id"] for face in body["faces"]]
        assert set(ids).isdisjoint(collected)
        collected.extend(ids)
        remaining -= len(ids)
        assert "|" in body["cursor"]
        if not body["has_more"]:
            break
        cursor = body["cursor"]
    assert remaining == 0 and len(collected) == len(set(collected)) == 6
    assert {"face_a_0", "face_a_1", "side_a_0"} <= set(collected)
    assert client.get("/v1/faces/changes").status_code == 422
    assert client.get(
        "/v1/faces/changes", params={"since": "not-a-date"}
    ).status_code == 422
    assert client.get(
        "/v1/faces/changes", params={"since": since, "after": "bad-token"}
    ).status_code == 422


def test_person_candidates_only_return_unassigned_visible_faces(api):
    hits = api.client.get(
        "/v1/persons/person-ada/candidates", params={"limit": 5, "min_similarity": 0.4}
    ).json()["hits"]
    assert hits and hits[0]["face_id"] == "face_c_0"
    assert all(hit["person_id"] is None for hit in hits)

    api.store.update_face_metadata("face_c_0", {
        "person_id": "person-other", "full_name": "Other Person",
        "first_name": "Other", "last_name": "Person",
    })
    api.store.update_face_metadata("face_d_0", {
        "person_id": "person-charles", "full_name": "Charles Babbage",
        "first_name": "Charles", "last_name": "Babbage",
    })
    after = api.client.get(
        "/v1/persons/person-ada/candidates", params={"limit": 5, "min_similarity": 0.4}
    ).json()["hits"]
    assert "face_c_0" not in {hit["face_id"] for hit in after}
    assert all(hit["person_id"] is None for hit in after)


def test_media_endpoints_for_files_and_persons(api):
    client = api.client
    media_file = client.get("/v1/media/faces", params={"path": str(api.photo_a)})
    assert media_file.status_code == 200
    body = media_file.json()
    assert body["indexed"] is True and body["face_count"] == 3
    assert body["embedded_faces"] == 2 and body["unembedded_faces"] == 1
    assert body["people"] == [
        {"person_id": "person-ada", "full_name": "Ada Lovelace", "face_count": 3}
    ]
    assert {face["face_id"] for face in body["faces"]} == {"face_a_0", "face_a_1", "side_a_0"}
    assert client.get("/v1/media/faces").status_code == 422

    batch = client.post(
        "/v1/media/batch",
        json={"paths": [str(api.photo_a), str(api.photo_b), "/not/indexed.jpg"]},
    )
    assert batch.status_code == 200
    results = {item["image_path"]: item for item in batch.json()["results"]}
    assert results[str(api.photo_a)]["status"] == "indexed"
    assert results[str(api.photo_b)]["face_count"] == 2
    assert results[str(api.photo_b)]["people"][0]["person_id"] == "person-charles"
    assert results["/not/indexed.jpg"]["status"] == "not_indexed"
    assert results["/not/indexed.jpg"]["indexed"] is False
    assert "faces" not in results[str(api.photo_a)]
    with_faces = client.post(
        "/v1/media/batch",
        json={"paths": [str(api.photo_b)], "include_faces": True},
    ).json()
    assert len(with_faces["results"][0]["faces"]) == 2
    assert client.post("/v1/media/batch", json={"paths": []}).status_code == 422
    assert client.post("/v1/media/batch", json={"paths": ["x"] * 501}).status_code == 422

    by_people = client.get("/v1/media", params={"person_ids": "person-ada"}).json()
    assert by_people["total"] == 1
    assert by_people["media"][0]["image_path"] == str(api.photo_a)
    both = client.get(
        "/v1/media", params={"person_ids": "person-ada,person-charles", "match": "any"}
    ).json()
    assert both["total"] == 2
    none_both = client.get(
        "/v1/media", params={"person_ids": "person-ada,person-charles", "match": "all"}
    ).json()
    assert none_both["total"] == 0
    assert client.get("/v1/media").status_code == 422
    assert client.get("/v1/media", params={"person_ids": "a", "match": "most"}).status_code == 422


def test_thumbnails_return_jpeg_and_handle_unknown_ids(api):
    client = api.client
    face = client.get("/v1/faces/face_a_0/thumbnail", params={"size": 64})
    assert face.status_code == 200
    assert face.headers["content-type"].startswith("image/jpeg")
    assert face.content[:2] == b"\xff\xd8"
    assert face.headers.get("cache-control")
    person = client.get("/v1/persons/person-ada/thumbnail", params={"size": 64})
    assert person.status_code == 200 and person.content[:2] == b"\xff\xd8"
    assert client.get("/v1/faces/face-unknown/thumbnail").status_code == 404
    assert client.get("/v1/persons/person-unknown/thumbnail").status_code == 404
    assert client.get("/v1/faces/face_a_0/thumbnail", params={"size": 4}).status_code == 422


def test_system_endpoints_capabilities_status_and_errors(api):
    client = api.client
    capabilities = client.get("/v1/capabilities")
    assert capabilities.status_code == 200
    body = capabilities.json()
    assert "models" in body and "profiles" in body
    assert "person_management" in body["service"]["features"]
    status = client.get("/v1/processing/status")
    assert status.status_code == 200
    status_body = status.json()
    assert status_body["health"]["ok"] is True
    assert status_body["counts"]["total_faces"] == 6
    assert status_body["counts"]["embedded_faces"] == 5
    assert status_body["counts"]["unembedded_faces"] == 1
    assert "detection_rescan" in status_body
    errors = client.get("/v1/processing/errors").json()
    assert errors["count"] >= 1
    assert any(
        item["face_id"] == "side_a_0"
        and item["processing_errors"] == "insufficient_quality"
        for item in errors["errors"]
    )
    assert client.get("/v1/processing/errors", params={"limit": 0}).status_code == 422


def test_reprocess_face_requests_rescan_for_the_media_file(api):
    calls: list[dict] = []

    def fake_rescan(**kwargs):
        calls.append(kwargs)
        return {"status": "started", "job": "detection_rescan"}

    api.service.start_detection_rescan = fake_rescan  # type: ignore[method-assign]
    response = api.client.post("/v1/faces/face_a_0/reprocess", json={"apply": True})
    assert response.status_code == 200
    assert response.json()["status"] == "started"
    assert calls == [
        {"paths": [str(api.photo_a)], "preview": False, "apply": True}
    ]
    assert api.client.post("/v1/faces/face-unknown/reprocess").status_code == 404


def test_token_guard_covers_versioned_rest_endpoints_but_not_health(api):
    from fastapi.testclient import TestClient

    from face_service.http_api import create_app

    guarded = TestClient(create_app(api.service, api_token="secret-token"))
    assert guarded.get("/v1/persons").status_code == 401
    assert guarded.get("/v1/capabilities").status_code == 401
    assert guarded.get("/v1/health").status_code == 200
    assert guarded.get("/ping").status_code == 200
    authorized = guarded.get(
        "/v1/persons", headers={"Authorization": "Bearer secret-token"}
    )
    assert authorized.status_code == 200
    assert guarded.get("/persons").status_code == 401


def test_service_level_new_management_methods(api):
    service = api.service
    with pytest.raises(FaceNotFoundError):
        service.update_person("nope", {"notes": "x"})
    with pytest.raises(FaceNotFoundError):
        service.merge_persons("nope", "person-ada")
    person = service.update_person("person-ada", {"notes": "via library"})
    assert person.person_id == "person-ada"
    hidden = service.hide_person("person-charles")
    assert hidden.hidden is True
    assert service.get_person("person-charles").hidden is True
    restored = service.restore_person("person-charles")
    assert restored.hidden is False
    page = service.list_faces_page(limit=2, sort_by="image_path")
    assert page["total"] == 6 and len(page["faces"]) == 2
    assert set(api.client.get("/v1/persons/person-ada/stats").json()) >= {
        "face_count", "image_count", "average_quality"
    }


def test_list_faces_page_uses_store_pagination_not_full_scan(api):
    """The service must not call get_all_faces_metadata when paging is supported."""
    calls = {"all": 0}
    original = api.store.get_all_faces_metadata

    def spy():
        calls["all"] += 1
        return original()

    api.store.get_all_faces_metadata = spy  # type: ignore[method-assign]
    api.service.list_faces(limit=2)
    api.service.list_faces(limit=2, sort_by="image_path", person_id="person-ada")
    assert calls["all"] == 0
