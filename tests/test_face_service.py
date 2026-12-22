"""Tests for the embeddable face_service library and its HTTP API.

Fake engine/store doubles implement the duck-typed interfaces used by
FaceService, so these tests need no model weights, no real photos and
(no network). HTTP tests are skipped when the optional service extra
(fastapi/httpx) is not installed.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

import pytest

from face_service import (
    FaceService,
    FaceServiceConfig,
    FaceNotFoundError,
    NoFaceDetectedError,
)

ROOT = Path(__file__).resolve().parents[1]


class FakeEngine:
    primary_model = "Buffalo_L"

    def __init__(self):
        self.processed: list[str] = []

    def process_image(self, path):
        path = Path(path)
        self.processed.append(path.name)
        if "broken" in path.name:
            return {"error": "decode failed", "image_path": str(path), "preserve_existing": True}
        if "noface" in path.name:
            return {"image_path": str(path), "faces": [], "face_count": 0}
        return {
            "image_path": str(path),
            "face_count": 1,
            "faces": [
                {
                    "face_id": f"face_{path.stem}_0",
                    "location": (10, 110, 110, 10),
                    "embedding": [0.1, 0.2],
                }
            ],
        }

    def detect_faces(self, image):
        if isinstance(image, str) and image == "EMPTY":
            return []
        return [(10, 110, 110, 10)]

    def extract_face_embedding(self, image, box):
        return [0.1, 0.2]


class FakeStore:
    def __init__(self):
        self.rows: dict[str, dict] = {}
        self.deleted_paths: list[str] = []
        self.last_person_data = None

    def add_face_embeddings_batch(self, face_ids, embeddings, metadatas):
        for face_id, embedding, metadata in zip(face_ids, embeddings, metadatas):
            self.rows[face_id] = {"embedding": embedding, "metadata": dict(metadata)}
        return len(face_ids)

    def delete_faces_by_image_path(self, image_path):
        self.deleted_paths.append(image_path)
        doomed = [fid for fid, r in self.rows.items() if r["metadata"].get("image_path") == image_path]
        for fid in doomed:
            del self.rows[fid]
        return len(doomed)

    def search_similar_faces(self, embedding, n_results=10, min_similarity=0.4):
        rows = [
            {
                "face_id": "face_a_0",
                "similarity": 0.91,
                "metadata": {"image_path": "/photos/a.jpg", "location": "1,2,3,4", "full_name": "Ada Lovelace"},
            },
            {
                "face_id": "face_b_0",
                "similarity": 0.55,
                "metadata": {"image_path": "/photos/b.jpg", "location": "5,6,7,8"},
            },
            {
                "face_id": "face_c_0",
                "similarity": 0.20,
                "metadata": {"image_path": "/photos/c.jpg", "location": "9,10,11,12"},
            },
        ]
        kept = [r for r in rows if r["similarity"] >= min_similarity]
        return kept[:n_results]

    def get_face_by_id(self, face_id):
        row = self.rows.get(face_id)
        if row is None:
            # Known preset faces for similar_to_face / name tests.
            if face_id == "face_a_0":
                return {
                    "face_id": face_id,
                    "embedding": [0.1, 0.2],
                    "metadata": {"image_path": "/photos/a.jpg", "location": "1,2,3,4"},
                }
            return None
        return {"face_id": face_id, "embedding": row["embedding"], "metadata": row["metadata"]}

    def get_all_faces_metadata(self):
        return [
            {"face_id": fid, "metadata": r["metadata"]} for fid, r in self.rows.items()
        ]

    def assign_person_name(self, face_id, person_data, actor="local-user"):
        self.last_person_data = person_data
        if face_id not in self.rows and face_id != "face_a_0":
            return None
        name = " ".join(
            part for part in (
                person_data.get("first_name", ""),
                person_data.get("middle_names", ""),
                person_data.get("last_name", ""),
            ) if part
        )
        self.rows.setdefault(
            face_id,
            {"embedding": [0.1], "metadata": {"image_path": "/photos/a.jpg", "location": "1,2,3,4"}},
        )
        self.rows[face_id]["metadata"]["full_name"] = name
        self.rows[face_id]["metadata"]["person_id"] = "person-1"
        return "person-1"

    def remove_person_name(self, face_id, actor="local-user"):
        if face_id in self.rows:
            self.rows[face_id]["metadata"].pop("full_name", None)
            return True
        return False

    def delete_face(self, face_id):
        return self.rows.pop(face_id, None) is not None

    def get_collection_stats(self):
        return {"total_faces": len(self.rows), "unique_images": 3}

    def get_embedding_pipeline_status(self):
        return {"compatible": True, "stored_version": "test-v1", "reindex_required": False}

    # -- persons / grouping doubles --------------------------------------------
    def get_all_persons(self):
        persons: dict[str, dict] = {}
        for face_id, row in self.rows.items():
            meta = row["metadata"]
            pid = meta.get("person_id")
            if not pid:
                continue
            entry = persons.setdefault(
                pid,
                {
                    "person_id": pid,
                    "full_name": meta.get("full_name", ""),
                    "face_count": 0,
                    "face_ids": [],
                },
            )
            entry["face_count"] += 1
            entry["face_ids"].append(face_id)
        return list(persons.values())

    def get_faces_by_person_id(self, person_id):
        return [
            {"face_id": fid, "metadata": r["metadata"], "embedding": r["embedding"]}
            for fid, r in self.rows.items()
            if r["metadata"].get("person_id") == person_id
        ]

    def search_faces_by_name(self, search_term):
        term = search_term.casefold()
        return [
            {"face_id": fid, "metadata": r["metadata"]}
            for fid, r in self.rows.items()
            if term in (r["metadata"].get("full_name") or "").casefold()
        ]

    def get_face_groups(self, threshold=None, margin=0.04, min_size=2):
        unnamed = [
            (fid, r) for fid, r in self.rows.items() if not r["metadata"].get("person_id")
        ]
        groups = []
        if len(unnamed) >= min_size:
            groups.append(
                {
                    "face_ids": [fid for fid, _ in unnamed],
                    "faces": [
                        {"face_id": fid, "metadata": r["metadata"], "group_similarity": 0.8}
                        for fid, r in unnamed
                    ],
                    "size": len(unnamed),
                    "mean_similarity": 0.7,
                    "min_similarity": 0.5,
                    "suggested_person": None,
                }
            )
        return {
            "groups": groups,
            "unnamed_faces": len(unnamed),
            "grouped_faces": sum(g["size"] for g in groups),
            "singletons": len(unnamed) - sum(g["size"] for g in groups),
            "threshold": 0.35 if threshold is None else threshold,
            "margin": margin,
        }


@pytest.fixture()
def service(tmp_path):
    engine, store = FakeEngine(), FakeStore()
    svc = FaceService(FaceServiceConfig(data_dir=tmp_path), engine=engine, store=store)
    return svc, engine, store


def _png_bytes() -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), (200, 100, 50)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_config_defaults_and_env(tmp_path, monkeypatch):
    monkeypatch.delenv("FACE_DATA_DIR", raising=False)  # conftest sets one globally
    config = FaceServiceConfig()
    assert config.similarity_threshold == 0.40
    assert config.resolve_data_dir().name == "data"
    from_env = FaceServiceConfig.from_env({"FACE_DATA_DIR": str(tmp_path / "x")})
    assert from_env.db_path == tmp_path / "x" / "face_vectors.db"
    with pytest.raises(ValueError):
        FaceServiceConfig(similarity_threshold=1.5)


def test_index_image_stores_faces_with_location_string(service, tmp_path):
    svc, _, store = service
    target = tmp_path / "photo.jpg"
    target.write_bytes(b"x" * 200)
    result = svc.index_image(target)
    assert result.ok and result.faces_detected == 1 and result.faces_indexed == 1
    row = store.rows["face_photo_0"]
    assert row["metadata"]["location"] == "10,110,110,10"
    assert row["metadata"]["image_path"] == str(target)


def test_index_image_without_faces_removes_old_rows(service, tmp_path):
    svc, _, store = service
    target = tmp_path / "noface.jpg"
    target.write_bytes(b"x" * 200)
    store.rows["face_old_0"] = {
        "embedding": [0.1],
        "metadata": {"image_path": str(target), "location": "1,2,3,4"},
    }
    result = svc.index_image(target)
    assert result.ok and result.faces_indexed == 0
    assert str(target) in store.deleted_paths
    assert "face_old_0" not in store.rows


def test_index_image_error_preserves_existing_rows(service, tmp_path):
    svc, _, store = service
    target = tmp_path / "broken.jpg"
    target.write_bytes(b"x" * 200)
    result = svc.index_image(target)
    assert not result.ok and "decode failed" in (result.error or "")
    assert store.deleted_paths == []


def test_index_image_missing_file(service, tmp_path):
    svc, engine, _ = service
    result = svc.index_image(tmp_path / "missing.jpg")
    assert not result.ok
    assert engine.processed == []


def test_index_directory_recursive_and_flat(service, tmp_path):
    svc, _, _ = service
    (tmp_path / "a.jpg").write_bytes(b"x" * 200)
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "b.jpg").write_bytes(b"x" * 200)
    (tmp_path / "note.txt").write_text("ignore me", encoding="utf-8")
    flat = svc.index_directory(tmp_path, recursive=False)
    assert [Path(r.image_path).name for r in flat] == ["a.jpg"]
    deep = svc.index_directory(tmp_path, recursive=True)
    assert [Path(r.image_path).name for r in deep] == ["a.jpg", "b.jpg"]


def test_search_by_image_bytes_returns_ranked_hits(service):
    svc, _, _ = service
    hits = svc.search_by_image(_png_bytes(), limit=5)
    assert [hit.face_id for hit in hits] == ["face_a_0", "face_b_0"]  # 0.55 kept, 0.20 filtered
    assert hits[0].score == pytest.approx(0.91)
    assert hits[0].person_name == "Ada Lovelace"
    assert hits[0].box is not None and hits[0].box.to_tuple() == (1, 2, 3, 4)
    assert hits[0].to_dict()["box"] == {"top": 1, "right": 2, "bottom": 3, "left": 4}


def test_search_by_image_no_face_and_bad_index(service, tmp_path):
    engine, store = FakeEngine(), FakeStore()
    empty = FaceService(
        FaceServiceConfig(data_dir=tmp_path),
        engine=engine,
        store=store,
        image_loader=lambda path: "EMPTY",
    )
    with pytest.raises(NoFaceDetectedError):
        empty.search_by_image(tmp_path / "whatever.jpg")
    svc, _, _ = service
    with pytest.raises(ValueError, match="face_index"):
        svc.search_by_image(_png_bytes(), face_index=3)


def test_search_by_embedding_threshold_validation(service):
    svc, _, _ = service
    hits = svc.search_by_embedding([0.1, 0.2], min_similarity=0.95)
    assert hits == []
    with pytest.raises(ValueError):
        svc.search_by_embedding([0.1], min_similarity=1.5)


def test_similar_to_face_excludes_self_and_unknown_raises(service):
    svc, _, _ = service
    hits = svc.similar_to_face("face_a_0")
    assert all(hit.face_id != "face_a_0" for hit in hits)
    with pytest.raises(FaceNotFoundError):
        svc.similar_to_face("face_unknown_0")


def test_assign_name_splits_name_and_validates(service, tmp_path):
    svc, _, store = service
    target = tmp_path / "photo.jpg"
    target.write_bytes(b"x" * 200)
    svc.index_image(target)
    person_id = svc.assign_name("face_photo_0", "Ada Byron Lovelace", actor="api")
    assert person_id == "person-1"
    assert store.last_person_data == {
        "first_name": "Ada",
        "middle_names": "Byron",
        "last_name": "Lovelace",
    }
    with pytest.raises(FaceNotFoundError):
        svc.assign_name("face_nope_0", "Nobody")


def test_health_reports_model_and_pipeline(service):
    svc, _, _ = service
    health = svc.health()
    assert health.ok and health.model == "Buffalo_L"
    assert health.pipeline_version == "test-v1"
    assert health.faces == 0
    assert health.to_dict()["ok"] is True


def test_index_image_bytes_is_content_addressed(service, tmp_path):
    svc, _, store = service
    data = _png_bytes()
    first = svc.index_image_bytes(data, filename="me.png")
    second = svc.index_image_bytes(data, filename="me.png")
    assert first.image_path == second.image_path
    assert Path(first.image_path).name == f"{hashlib.sha256(data).hexdigest()}.png"
    uploads = list((tmp_path / "images" / "uploads").glob("*"))
    assert len(uploads) == 1
    assert store.rows  # faces were indexed from the stored upload


def test_version_matches_pyproject():
    if sys.version_info < (3, 11):
        pytest.skip("tomllib needs Python 3.11+")
    import tomllib

    import face_service

    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["version"] == face_service.__version__


def test_main_accepts_optional_serve_subcommand():
    from face_service.__main__ import main as service_main

    with pytest.raises(SystemExit) as excinfo:
        service_main(["serve", "--help"])
    assert excinfo.value.code == 0


def _indexed_named_person(service, tmp_path):
    svc, _, _ = service
    target = tmp_path / "photo.jpg"
    target.write_bytes(b"x" * 200)
    svc.index_image(target)
    svc.assign_name("face_photo_0", "Ada Lovelace")
    return svc


def test_persons_crud_and_search_by_name(service, tmp_path):
    svc = _indexed_named_person(service, tmp_path)
    persons = svc.list_persons()
    assert [p.full_name for p in persons] == ["Ada Lovelace"]
    assert persons[0].face_count == 1
    assert svc.get_person("person-1").full_name == "Ada Lovelace"
    assert svc.get_person("person-unknown") is None

    faces = svc.faces_of_person("person-1")
    assert [f.face_id for f in faces] == ["face_photo_0"]
    with pytest.raises(FaceNotFoundError):
        svc.faces_of_person("person-unknown")

    assert [f.face_id for f in svc.search_by_name("ada")] == ["face_photo_0"]
    assert [f.face_id for f in svc.search_by_name("LOVELACE")] == ["face_photo_0"]
    assert svc.search_by_name("nobody") == []
    with pytest.raises(ValueError):
        svc.search_by_name("  ")


def test_candidates_for_person_excludes_assigned(service, tmp_path):
    svc = _indexed_named_person(service, tmp_path)
    candidates = svc.candidates_for_person("person-1", limit=5)
    ids = [hit.face_id for hit in candidates]
    assert "face_photo_0" not in ids  # already assigned to this person
    assert ids == ["face_a_0", "face_b_0"]  # preset similarities 0.91 / 0.55
    with pytest.raises(FaceNotFoundError):
        svc.candidates_for_person("person-unknown")


def test_suggest_face_groups_clusters_unnamed(service, tmp_path):
    svc, _, _ = service
    for name in ("one.jpg", "two.jpg"):
        target = tmp_path / name
        target.write_bytes(b"x" * 200)
        svc.index_image(target)
    clusters = svc.suggest_face_groups()
    assert len(clusters) == 1
    cluster = clusters[0]
    assert cluster.size == 2
    assert set(cluster.face_ids) == {"face_one_0", "face_two_0"}
    assert cluster.cluster_id.startswith("cluster_")
    assert cluster.to_dict()["suggested_person"] is None
    # Deterministic id across calls (stable for clients to cache against).
    assert svc.cluster_unnamed_faces()[0].cluster_id == cluster.cluster_id


def test_cluster_embeddings_stateless():
    clusters = FaceService.cluster_embeddings(
        [[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]], threshold=0.35
    )
    assert [c.size for c in clusters] == [2, 1]
    assert set(clusters[0].indices) == {0, 1}
    assert clusters[1].indices == (2,)
    assert FaceService.cluster_embeddings([]) == []
    legacy = FaceService.cluster_embeddings(
        [[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]], threshold=0.35, engine="greedy"
    )
    assert [c.size for c in legacy] == [2, 1]
    only_multi = FaceService.cluster_embeddings(
        [[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]], threshold=0.35, min_size=2
    )
    assert [c.size for c in only_multi] == [2]
    with pytest.raises(ValueError):
        FaceService.cluster_embeddings([[1.0, 0.0], [1.0]])
    with pytest.raises(ValueError):
        FaceService.cluster_embeddings([[1.0]], threshold=2.0)
    with pytest.raises(ValueError):
        FaceService.cluster_embeddings([[1.0]], engine="unknown")
    with pytest.raises(ValueError):
        FaceService.cluster_embeddings([[1.0]], min_size=0)
    with pytest.raises(ValueError):
        FaceService.cluster_embeddings([[1.0]], core_min_size=0)
    with pytest.raises(ValueError):
        FaceService.cluster_embeddings([[1.0]], margin=1.0)


def test_search_by_images_merges_and_dedupes(service):
    svc, _, _ = service
    hits = svc.search_by_images([_png_bytes(), _png_bytes()], limit=5)
    assert [h.face_id for h in hits] == ["face_a_0", "face_b_0"]


def test_shared_vector_store_is_singleton_under_concurrency(tmp_path):
    """Concurrent first sessions must not race ChromaDB client creation.

    Regression test: two simultaneous Streamlit sessions used to fail with
    KeyError/tenant errors when each created its own FaceVectorStore for
    the same path at the same time.
    """
    import threading

    from face_core.vector_store import get_shared_vector_store

    db_path = str(tmp_path / "face_vectors.db")
    results: list = []
    errors: list[Exception] = []

    def grab():
        try:
            results.append(get_shared_vector_store(db_path=db_path))
        except Exception as exc:  # noqa: BLE001 - collected and asserted below
            errors.append(exc)

    threads = [threading.Thread(target=grab) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert len(results) == 8
    assert all(store is results[0] for store in results)
    # A different path yields a different shared store.
    other = get_shared_vector_store(db_path=str(tmp_path / "other.db"))
    assert other is not results[0]


def test_list_faces_sorting(service, tmp_path):
    svc, _, _ = service
    for name in ("b.jpg", "a.jpg"):
        target = tmp_path / name
        target.write_bytes(b"x" * 200)
        svc.index_image(target)
    by_path = svc.list_faces(sort_by="image_path")
    assert [f.face_id for f in by_path] == ["face_a_0", "face_b_0"]
    reversed_rows = svc.list_faces(sort_by="image_path", descending=True)
    assert [f.face_id for f in reversed_rows] == ["face_b_0", "face_a_0"]
    with pytest.raises(ValueError):
        svc.list_faces(sort_by="embedding")


# -- HTTP API -----------------------------------------------------------------

pytest.importorskip("fastapi", reason="service extra not installed")
pytest.importorskip("httpx", reason="TestClient needs httpx")


@pytest.fixture()
def client(tmp_path):
    from fastapi.testclient import TestClient

    from face_service.http_api import create_app

    engine, store = FakeEngine(), FakeStore()
    faces = FaceService(FaceServiceConfig(data_dir=tmp_path), engine=engine, store=store)
    target = tmp_path / "photo.jpg"
    target.write_bytes(b"x" * 200)
    faces.index_image(target)
    app = create_app(faces)
    return TestClient(app), faces, store, tmp_path


def test_http_health_and_unknown_face(client):
    http, _, _, _ = client
    health = http.get("/health")
    assert health.status_code == 200
    assert health.json()["model"] == "Buffalo_L"
    assert http.get("/faces/face_unknown_0").status_code == 404


def test_http_search_image_upload(client):
    http, _, _, _ = client
    response = http.post(
        "/search/image",
        files={"file": ("query.png", _png_bytes(), "image/png")},
        data={"limit": "5"},
    )
    assert response.status_code == 200, response.text
    hits = response.json()["hits"]
    assert hits and hits[0]["face_id"] == "face_a_0"
    assert "embedding" not in hits[0]  # biometric vectors are never exposed


def test_http_index_images_and_name_flow(client):
    http, faces, store, tmp_path = client
    other = tmp_path / "other.jpg"
    other.write_bytes(b"x" * 200)
    indexed = http.post("/index/images", json={"paths": [str(other), str(tmp_path / "missing.jpg")]})
    assert indexed.status_code == 200
    results = indexed.json()["results"]
    assert results[0]["faces_indexed"] == 1
    assert results[1]["error"]

    named = http.put("/faces/face_photo_0/name", json={"name": "Grace Hopper"})
    assert named.status_code == 200 and named.json()["person_id"] == "person-1"
    fetched = http.get("/faces/face_photo_0")
    assert fetched.json()["person_name"] == "Grace Hopper"

    deleted = http.delete("/faces/face_photo_0")
    assert deleted.status_code == 200 and deleted.json()["deleted"] is True
    assert http.get("/faces/face_photo_0").status_code == 404


def test_immich_predict_contract(client):
    http, _, _, _ = client
    assert http.get("/ping").text == "pong"
    assert http.get("/").json() == {"message": "Immich ML"}

    entries = [{
        "facial-recognition": {
            "detection": {"modelName": "buffalo_l", "options": {"minScore": 0.7}},
            "recognition": {"modelName": "buffalo_l"},
        }
    }]
    response = http.post(
        "/predict",
        files={"image": ("photo.png", _png_bytes(), "image/png")},
        data={"entries": json.dumps(entries)},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["imageHeight"] == 32 and payload["imageWidth"] == 32
    faces = payload["facial-recognition"]
    assert faces[0]["boundingBox"] == {"x1": 10, "y1": 10, "x2": 110, "y2": 110}
    assert json.loads(faces[0]["embedding"]) == pytest.approx([0.1, 0.2])
    assert faces[0]["score"] == 1.0

    # Unsupported tasks get a clear error instead of a silent empty answer.
    clip_entries = [{"clip": {"visual": {"modelName": "ViT-B-32"}}}]
    unsupported = http.post(
        "/predict",
        files={"image": ("photo.png", _png_bytes(), "image/png")},
        data={"entries": json.dumps(clip_entries)},
    )
    assert unsupported.status_code == 422


def test_http_token_guard(tmp_path):
    from fastapi.testclient import TestClient

    from face_service.http_api import create_app

    faces = FaceService(
        FaceServiceConfig(data_dir=tmp_path), engine=FakeEngine(), store=FakeStore()
    )
    http = TestClient(create_app(faces, api_token="secret"))
    assert http.get("/health").status_code == 200  # health stays open
    assert http.get("/faces").status_code == 401
    assert http.get("/faces", headers={"Authorization": "Bearer secret"}).status_code == 200


def test_http_persons_groups_and_clustering(client):
    http, faces, _, tmp_path = client
    # client fixture indexed face_photo_0 unnamed; name it via API, index another.
    named = http.put("/faces/face_photo_0/name", json={"name": "Ada Lovelace"})
    assert named.status_code == 200
    other = tmp_path / "other.jpg"
    other.write_bytes(b"x" * 200)
    http.post("/index/images", json={"paths": [str(other)]})

    persons = http.get("/persons")
    assert persons.status_code == 200
    assert persons.json()["persons"][0]["full_name"] == "Ada Lovelace"

    person_faces = http.get("/persons/person-1/faces")
    assert person_faces.status_code == 200
    assert [f["face_id"] for f in person_faces.json()["faces"]] == ["face_photo_0"]
    assert http.get("/persons/person-unknown/faces").status_code == 404

    by_name = http.get("/search/name", params={"q": "ada"})
    assert [f["face_id"] for f in by_name.json()["faces"]] == ["face_photo_0"]
    assert http.get("/search/name").status_code == 422

    candidates = http.get("/persons/person-1/candidates")
    assert candidates.status_code == 200
    assert [h["face_id"] for h in candidates.json()["hits"]] == ["face_a_0", "face_b_0"]

    # Unnamed faces: only face_other_0 remains. A single face is its own group
    # by default, while min_size=2 returns only repeated faces.
    groups = http.get("/faces/groups")
    assert groups.status_code == 200
    assert groups.json()["clusters"][0]["face_ids"] == ["face_other_0"]
    repeated = http.get("/faces/groups", params={"min_size": 2})
    assert repeated.json()["clusters"] == []

    clustered = http.post(
        "/cluster/embeddings",
        json={"embeddings": [[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]], "threshold": 0.35},
    )
    assert clustered.status_code == 200
    sizes = [c["size"] for c in clustered.json()["clusters"]]
    assert sizes == [2, 1]
    assert http.post("/cluster/embeddings", json={"embeddings": "nope"}).status_code == 422

    sorted_faces = http.get("/faces", params={"sort_by": "image_path", "descending": "true"})
    assert sorted_faces.status_code == 200
    paths = [f["image_path"] for f in sorted_faces.json()["faces"]]
    assert paths == sorted(paths, reverse=True)


def test_immich_predict_returns_detector_confidence_when_available(tmp_path):
    from fastapi.testclient import TestClient

    from face_service.http_api import create_app

    class ScoredEngine(FakeEngine):
        def detect_faces_with_scores(self, image):
            return [((10, 110, 110, 10), 0.87)]

    faces = FaceService(
        FaceServiceConfig(data_dir=tmp_path),
        engine=ScoredEngine(),
        store=FakeStore(),
    )
    http = TestClient(create_app(faces))
    entries = [{
        "facial-recognition": {
            "detection": {"modelName": "buffalo_l"},
            "recognition": {"modelName": "buffalo_l"},
        }
    }]
    response = http.post(
        "/predict",
        files={"image": ("photo.png", _png_bytes(), "image/png")},
        data={"entries": json.dumps(entries)},
    )
    assert response.status_code == 200, response.text
    assert response.json()["facial-recognition"][0]["score"] == pytest.approx(0.87)


def test_immich_predict_rejects_unsupported_or_inactive_models(client):
    http, _, _, _ = client
    unsupported_entries = [{
        "facial-recognition": {
            "detection": {"modelName": "antelopev2"},
            "recognition": {"modelName": "antelopev2"},
        }
    }]
    response = http.post(
        "/predict",
        files={"image": ("photo.png", _png_bytes(), "image/png")},
        data={"entries": json.dumps(unsupported_entries)},
    )
    assert response.status_code == 422
    assert "Unsupported facial recognition model" in response.text

    inactive_entries = [{
        "facial-recognition": {
            "detection": {"modelName": "buffalo_l"},
            "recognition": {"modelName": "arcface"},
        }
    }]
    response = http.post(
        "/predict",
        files={"image": ("photo.png", _png_bytes(), "image/png")},
        data={"entries": json.dumps(inactive_entries)},
    )
    assert response.status_code == 422
    assert "not active" in response.text


def test_immich_predict_min_score_detection_only_and_request_errors(tmp_path):
    from fastapi.testclient import TestClient

    from face_service.http_api import create_app

    class MultiFaceEngine(FakeEngine):
        def __init__(self):
            super().__init__()
            self.extracted: list[object] = []

        def detect_faces_with_scores(self, image):
            return [
                ((10, 110, 110, 10), 0.92),
                ((20, 60, 60, 20), 0.55),
            ]

        def extract_face_embedding(self, image, box):
            self.extracted.append(box)
            return [0.1, 0.2]

    engine = MultiFaceEngine()
    faces = FaceService(
        FaceServiceConfig(data_dir=tmp_path),
        engine=engine,
        store=FakeStore(),
    )
    http = TestClient(create_app(faces))

    def predict(entries, image_bytes=None):
        return http.post(
            "/predict",
            files={"image": ("photo.png", image_bytes or _png_bytes(), "image/png")},
            data={"entries": json.dumps(entries)},
        )

    recognition = [{
        "facial-recognition": {
            "detection": {"modelName": "buffalo_l"},
            "recognition": {"modelName": "buffalo_l"},
        }
    }]
    default = predict(recognition)
    assert default.status_code == 200, default.text
    default_faces = default.json()["facial-recognition"]
    # Default minScore 0.7 filters the 0.55 face before embedding extraction.
    assert len(default_faces) == 1
    assert default_faces[0]["score"] == pytest.approx(0.92)
    assert len(engine.extracted) == 1

    custom = predict([{
        "facial-recognition": {
            "detection": {"modelName": "buffalo_l", "options": {"minScore": 0.5}},
            "recognition": {"modelName": "buffalo_l"},
        }
    }])
    assert custom.status_code == 200, custom.text
    assert [
        face["score"] for face in custom.json()["facial-recognition"]
    ] == [pytest.approx(0.92), pytest.approx(0.55)]

    engine.extracted.clear()
    detection_only = predict([{
        "facial-recognition": {"detection": {"modelName": "buffalo_l"}}
    }])
    assert detection_only.status_code == 200, detection_only.text
    detection_faces = detection_only.json()["facial-recognition"]
    assert len(detection_faces) == 1
    assert detection_faces[0]["embedding"] == ""
    assert engine.extracted == []

    mixed_task = predict([{
        "facial-recognition": {"detection": {"modelName": "buffalo_l"}},
        "clip": {"visual": {"modelName": "ViT-B-32"}},
    }])
    assert mixed_task.status_code == 422
    recognition_only = predict([{
        "facial-recognition": {"recognition": {"modelName": "buffalo_l"}}
    }])
    assert recognition_only.status_code == 400
    invalid_score = predict([{
        "facial-recognition": {
            "detection": {
                "modelName": "buffalo_l",
                "options": {"minScore": "not-a-number"},
            }
        }
    }])
    assert invalid_score.status_code == 422

    limited = FaceService(
        FaceServiceConfig(data_dir=tmp_path, max_image_bytes=10),
        engine=MultiFaceEngine(),
        store=FakeStore(),
    )
    limited_http = TestClient(create_app(limited))
    too_large = limited_http.post(
        "/predict",
        files={"image": ("photo.png", _png_bytes(), "image/png")},
        data={"entries": json.dumps(recognition)},
    )
    assert too_large.status_code == 413
    assert too_large.json()["detail"]["code"] == "upload_too_large"


def test_http_faces_assign_endpoint_dry_run_apply_and_validation(tmp_path):
    import numpy as np
    from fastapi.testclient import TestClient

    from face_core.vector_store import FaceVectorStore
    from face_service.http_api import create_app

    rng = np.random.default_rng(7)
    matrix, _ = np.linalg.qr(rng.normal(size=(16, 6)))
    basis = matrix.T.astype(np.float32)
    variation = lambda base, cosine, ortho: (
        np.float32(cosine) * base + np.sqrt(1 - cosine**2) * ortho
    ).astype(np.float32)
    store = FaceVectorStore(
        db_path=str(tmp_path / "assign-vectors"),
        collection_name="assign-test",
    )
    for face_id, vector, quality in (
        ("A0", basis[0], 0.9),
        ("A1", variation(basis[0], 0.86, basis[2]), 0.85),
    ):
        store.add_face_embedding(face_id, vector, {
            "face_id": face_id,
            "image_path": f"/synthetic/{face_id}.jpg",
            "location": "10,210,210,10",
            "quality_score": quality,
        })
    store.assign_person_name(
        "A0", {"first_name": "Anna", "middle_names": "", "last_name": "Test"},
        person_id="person-a",
    )
    store.assign_person_name(
        "A1", {"first_name": "Anna", "middle_names": "", "last_name": "Test"},
        person_id="person-a",
    )
    store.add_face_embedding("NEW", variation(basis[0], 0.86, basis[3]), {
        "face_id": "NEW",
        "image_path": "/synthetic/NEW.jpg",
        "location": "10,210,210,10",
        "quality_score": 0.9,
    })
    faces = FaceService(
        FaceServiceConfig(data_dir=tmp_path), engine=FakeEngine(), store=store
    )
    http = TestClient(create_app(faces))
    payload = {
        "face_ids": ["NEW"],
        "policy": {"base_threshold": 0.60, "margin": 0.05},
    }
    dry = http.post("/faces/assign", json=payload)
    assert dry.status_code == 200, dry.text
    body = dry.json()
    assert body["applied"] is False
    assert body["assigned"] == 0
    assert body["planned_assignments"] == 1
    assert body["decisions"][0]["confidence_tier"] in {"high", "provisional"}
    assert store.get_face_by_id("NEW")["metadata"].get("person_id") is None

    applied = http.post("/faces/assign", json={**payload, "apply": True})
    assert applied.status_code == 200, applied.text
    applied_body = applied.json()
    assert applied_body["assigned"] == 1
    assert applied_body["assigned_tier_counts"]
    metadata = store.get_face_by_id("NEW")["metadata"]
    assert metadata["person_id"] == "person-a"
    history = json.loads(metadata["assignment_history"])
    assert history[-1]["source"] == "incremental_identity"
    assert history[-1]["reviewed"] is False
    assert history[-1]["confidence_tier"] in {"high", "provisional"}

    assert http.post("/faces/assign", json={"policy": {"unknown": 1}}).status_code == 422
    assert http.post("/faces/assign", json={"policy": {"base_threshold": 2}}).status_code == 422
    assert http.post("/faces/assign", json={"face_ids": "NEW"}).status_code == 422
    assert http.post("/faces/assign", json={"limit": -1}).status_code == 422
    # Grouping parameters are exposed through the HTTP API too.
    groups = http.get("/faces/groups", params={"weak_threshold": 0.36, "k_neighbors": 20})
    assert groups.status_code == 200, groups.text
    hybrid = http.post(
        "/cluster/embeddings",
        json={"embeddings": [[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]], "engine": "greedy"},
    )
    assert hybrid.status_code == 200
    assert [c["size"] for c in hybrid.json()["clusters"]] == [2, 1]
    assert http.post(
        "/cluster/embeddings",
        json={"embeddings": [[1.0, 0.0]], "engine": "nope"},
    ).status_code == 422
