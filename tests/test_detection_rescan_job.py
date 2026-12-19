"""Tests for missed-face rescan preview/apply, preservation and sidecar storage."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import face_core.detection_rescan_job as rescan
import face_core.utils as utils
from face_core.detection_rescan_job import DetectionRescanJobManager, run_detection_rescan


class FakeStore:
    def __init__(self, tmp_path):
        self.db_path = str(tmp_path / "face_vectors.db")
        self.rows = {
            "face_existing_0": {
                "face_id": "face_existing_0",
                "metadata": {
                    "image_path": "/photos/group.jpg",
                    "location": "10,60,60,10",
                    "full_name": "Ada Lovelace",
                    "person_id": "person-ada",
                },
            }
        }
        self.sidecar: list[dict] = []
        self.added_batches: list[tuple] = []

    def get_all_faces_metadata(self):
        return list(self.rows.values()) + [
            {"face_id": face["face_id"], "metadata": face["metadata"]}
            for face in self.sidecar
        ]

    def add_face_embeddings_batch(self, face_ids, embeddings, metadatas):
        self.added_batches.append((list(face_ids), list(embeddings), list(metadatas)))
        for face_id, embedding, metadata in zip(face_ids, embeddings, metadatas):
            self.rows[face_id] = {
                "face_id": face_id,
                "metadata": dict(metadata),
                "embedding": embedding,
            }
        return len(face_ids)

    def store_detected_faces(self, image_path, faces):
        for face in faces:
            metadata = {
                "image_path": image_path,
                "face_id": face["face_id"],
                "location": ",".join(str(int(part)) for part in face["location"]),
                "embedding_status": "unavailable",
                "recognition_state": "recognition_unavailable",
                "detected_but_unrecognized": True,
            }
            self.sidecar.append({"face_id": face["face_id"], "metadata": metadata})
        return len(faces)


class FakeEngine:
    def __init__(self, embedding_available=True):
        self.embedding_available = embedding_available
        self.detect_calls = 0

    def detect_faces_detailed(self, image, policy=None):
        self.detect_calls += 1
        detections = [
            SimpleNamespace(
                location=(10, 60, 60, 10), confidence=0.9,
                landmarks=None, backend="retinaface", crop=None,
            ),
            SimpleNamespace(
                location=(100, 140, 140, 100), confidence=0.8,
                landmarks=[(110, 110), (130, 110), (120, 125), (112, 135), (128, 135)],
                backend="retinaface", crop=None,
            ),
        ]
        return detections, {"accepted": 2, "passes": [{"name": "original"}]}

    def extract_face_embedding(self, image, box):
        if not self.embedding_available:
            return None
        return np.ones(4, dtype=np.float32)

    def get_face_crop(self, image, box):
        return np.full((40, 40, 3), 128, dtype=np.uint8)

    def get_detection_confidence(self, image, box):
        return 0.8


@pytest.fixture(autouse=True)
def fake_image_loader(monkeypatch):
    monkeypatch.setattr(
        utils, "load_and_preprocess_image",
        lambda path: np.zeros((200, 200, 3), dtype=np.uint8),
    )


def test_preview_reports_plan_without_writing(tmp_path):
    store = FakeStore(tmp_path)
    engine = FakeEngine()
    result = run_detection_rescan(
        store, engine, paths=["/photos/group.jpg"], preview=True, apply=False
    )
    assert result["preview"] is True
    assert result["summary"]["matched_existing"] == 1
    assert result["summary"]["preserved_existing"] == 1
    assert result["summary"]["new_detections"] == 1
    assert store.added_batches == []
    assert store.sidecar == []
    action = result["actions"][0]
    assert action["matched_existing"][0]["face_id"] == "face_existing_0"
    assert len(action["new_faces"]) == 1


def test_apply_adds_only_unmatched_detection_and_preserves_existing_id(tmp_path):
    store = FakeStore(tmp_path)
    result = run_detection_rescan(
        store, FakeEngine(), paths=["/photos/group.jpg"], preview=False, apply=True
    )
    assert result["applied"] is True
    assert result["summary"]["added_embeddings"] == 1
    assert len(store.added_batches) == 1
    face_ids, _embeddings, metadatas = store.added_batches[0]
    assert face_ids != ["face_existing_0"]
    assert metadatas[0]["location"] == "100,140,140,100"
    assert metadatas[0]["embedding_status"] == "embedded"
    assert metadatas[0]["detection_state"] == "detected"
    assert "face_existing_0" in store.rows
    assert store.rows["face_existing_0"]["metadata"]["full_name"] == "Ada Lovelace"
    assert len(store.rows) == 2


def test_apply_stores_unrecognized_detection_in_sidecar_not_vector_index(tmp_path):
    store = FakeStore(tmp_path)
    result = run_detection_rescan(
        store, FakeEngine(embedding_available=False),
        paths=["/photos/group.jpg"], preview=False, apply=True,
    )
    assert result["summary"]["added_embeddings"] == 0
    assert result["summary"]["added_unembedded"] == 1
    assert store.added_batches == []
    assert len(store.sidecar) == 1
    assert store.sidecar[0]["metadata"]["embedding_status"] == "unavailable"


def test_checkpoint_resume_skips_processed_images(tmp_path):
    import json

    store = FakeStore(tmp_path)
    engine = FakeEngine()
    checkpoint_path = tmp_path / "detection_rescan_checkpoint.json"
    checkpoint_path.write_text(
        json.dumps({"processed_paths": ["/photos/group.jpg", "/photos/other.jpg"], "actions": [], "completed": False}),
        encoding="utf-8",
    )
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    result = run_detection_rescan(
        store, engine,
        paths=["/photos/group.jpg", "/photos/other.jpg"],
        preview=True, checkpoint=checkpoint,
    )
    assert result["summary"]["processed_images"] == 0
    assert result["summary"]["skipped_resumed"] == 2
    assert engine.detect_calls == 0
    assert result["completed"] is True


def test_background_manager_persists_status_and_rejects_duplicate(tmp_path):
    store = FakeStore(tmp_path)
    manager = DetectionRescanJobManager()
    job = manager.start(store, FakeEngine(), paths=["/photos/group.jpg"], preview=True)
    assert job is not None
    status = job.wait(5)
    assert status["state"] == "done"
    assert status["processed"] == 1
    persisted = manager.status(store)
    assert persisted["state"] == "done"
    assert (tmp_path / "detection_rescan_job.json").is_file()
