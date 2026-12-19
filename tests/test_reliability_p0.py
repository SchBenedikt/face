"""Regression tests for lost detections and incomplete biometric deletion."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import face_core.face_recognition_engine as engine_module
from face_core.face_recognition_engine import FaceRecognitionEngine
from face_core.vector_store import FaceDeletionError, FaceVectorStore


def _unit(index: int, size: int = 8) -> np.ndarray:
    vector = np.zeros(size, dtype=np.float32)
    vector[index % size] = 1.0
    return vector


def test_five_detections_stay_visible_when_two_embeddings_fail(monkeypatch):
    engine = FaceRecognitionEngine()
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    boxes = [
        (5, 25, 25, 5),
        (25, 45, 45, 25),
        (45, 65, 65, 45),
        (65, 85, 85, 65),
        (85, 105, 105, 85),
    ]
    embedding_failures = {(5, 25, 25, 5), (25, 45, 45, 25)}

    monkeypatch.setattr(engine_module, "load_and_preprocess_image", lambda path: image)
    monkeypatch.setattr(engine, "detect_faces", lambda img: list(boxes))

    def fake_embed(img, box):
        if box in embedding_failures:
            raise RuntimeError("encoder unavailable")
        return _unit(box[0])

    def fake_crop(img, box):
        if box == boxes[2]:
            raise RuntimeError("alignment failed")
        return image

    calls = {"quality": 0}

    def selective_quality(crop, *, detection_confidence=None, face_box_size=None):
        calls["quality"] += 1
        if calls["quality"] == 4:
            raise RuntimeError("quality failed")
        return {"quality_score": 0.8, "flags": []}

    def fake_landmarks(img, box):
        if box == boxes[1]:
            raise RuntimeError("landmarks failed")
        return None

    monkeypatch.setattr(engine, "extract_face_embedding", fake_embed)
    monkeypatch.setattr(engine, "get_face_crop", fake_crop)
    monkeypatch.setattr(engine, "get_face_landmarks", fake_landmarks)
    monkeypatch.setattr(engine_module, "assess_face_quality", selective_quality)

    result = engine.process_image(Path("photo.jpg"))

    assert "error" not in result
    assert result["face_count"] == 5
    assert result["faces_detected"] == 5
    assert result["faces_embedded"] == 3
    assert result["faces_unembedded"] == 2
    assert result["embedding_failures"] == 2
    assert len(result["faces"]) == 5
    assert result["detection_diagnostics"]["faces_detected"] == 5
    assert result["detection_diagnostics"]["faces_embedded"] == 3
    assert result["detection_diagnostics"]["embedding_failures"] == 2

    by_location = {face["location"]: face for face in result["faces"]}
    for failed_box in embedding_failures:
        assert by_location[failed_box]["embedding"] is None
        assert by_location[failed_box]["recognition_state"] == "recognition_unavailable"
        assert "embedding" in by_location[failed_box]["processing_errors"]
    assert by_location[boxes[2]]["alignment_state"] == "failed"
    assert "alignment" in by_location[boxes[2]]["processing_errors"]
    assert by_location[boxes[1]]["landmarks"] is None
    assert "landmarks" in by_location[boxes[1]]["processing_errors"]
    # Quality failure still leaves a face record with fallback quality data.
    assert all(face["location"] in by_location for face in result["faces"])
    assert any("quality" in face["processing_errors"] for face in result["faces"])


def _make_store(tmp_path):
    return FaceVectorStore(
        db_path=str(tmp_path / "vectors"),
        collection_name="reliability_p0",
    )


def test_failed_vector_deletion_raises_and_retry_removes_face(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    face_id = "delete-fail-0"
    assert store.add_face_embedding(
        face_id,
        _unit(0, 16),
        {"face_id": face_id, "image_path": "/photos/a.jpg", "location": "1,2,3,4"},
    )
    original_delete = store.collection.delete

    def failing_delete(*args, **kwargs):
        raise RuntimeError("chroma unavailable")

    monkeypatch.setattr(store.collection, "delete", failing_delete)
    with pytest.raises(FaceDeletionError) as caught:
        store.delete_face(face_id)
    assert face_id in caught.value.remaining_ids
    # Failure must not be reported as success while data remains searchable.
    assert store.collection.get(ids=[face_id], include=[])["ids"] == [face_id]

    monkeypatch.setattr(store.collection, "delete", original_delete)
    assert store.delete_face(face_id) is True
    assert store.collection.get(ids=[face_id], include=[])["ids"] == []
    assert store.collection.count() == 0


def test_partial_deletion_is_idempotent_and_recoverable(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    face_id = "delete-partial-0"
    assert store.add_face_embedding(
        face_id,
        _unit(0, 16),
        {"face_id": face_id, "image_path": "/photos/a.jpg", "location": "1,2,3,4"},
    )
    store.store_detected_faces(
        "/photos/a.jpg",
        [{
            "face_id": face_id,
            "location": "1,2,3,4",
            "embedding": None,
            "embedding_status": "unavailable",
        }],
    )
    original_sidecar_delete = store.detected_face_store.delete_face

    def failing_sidecar_delete(_face_id):
        raise RuntimeError("sidecar locked")

    monkeypatch.setattr(store.detected_face_store, "delete_face", failing_sidecar_delete)
    with pytest.raises(FaceDeletionError):
        store.delete_face(face_id)
    # The vector row may already be gone; retry finishes the sidecar row.
    monkeypatch.setattr(store.detected_face_store, "delete_face", original_sidecar_delete)
    assert store.delete_face(face_id) is True
    assert store.detected_face_store.get_face(face_id) is None
    assert store.collection.get(ids=[face_id], include=[])["ids"] == []


def test_delete_by_image_path_reports_failure(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    face_id = "image-delete-0"
    assert store.add_face_embedding(
        face_id,
        _unit(0, 16),
        {"face_id": face_id, "image_path": "/photos/b.jpg", "location": "1,2,3,4"},
    )

    def failing_delete(*args, **kwargs):
        raise RuntimeError("chroma unavailable")

    monkeypatch.setattr(store.collection, "delete", failing_delete)
    with pytest.raises(FaceDeletionError):
        store.delete_faces_by_image_path("/photos/b.jpg")
    assert store.collection.get(ids=[face_id], include=[])["ids"] == [face_id]


def test_http_delete_reports_incomplete_deletion(tmp_path, monkeypatch):
    pytest.importorskip("fastapi", reason="service extra not installed")
    pytest.importorskip("httpx", reason="TestClient needs httpx")
    from fastapi.testclient import TestClient

    from face_service import FaceService, FaceServiceConfig
    from face_service.http_api import create_app

    store = _make_store(tmp_path)
    face_id = "http-delete-0"
    assert store.add_face_embedding(
        face_id,
        _unit(0, 16),
        {"face_id": face_id, "image_path": "/photos/c.jpg", "location": "1,2,3,4"},
    )
    service = FaceService(FaceServiceConfig(data_dir=tmp_path), store=store)
    client = TestClient(create_app(service))

    def failing_delete(*args, **kwargs):
        raise RuntimeError("vector delete failed")

    monkeypatch.setattr(store.collection, "delete", failing_delete)
    response = client.delete(f"/faces/{face_id}")
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "deletion_incomplete"
    assert store.collection.get(ids=[face_id], include=[])["ids"] == [face_id]
