"""Detected but unrecognized faces stay visible without invalid vector rows."""
from __future__ import annotations

from pathlib import Path

import pytest

from face_core.vector_store import FaceVectorStore
from face_service import FaceService, FaceServiceConfig


class UnembeddedEngine:
    primary_model = "Buffalo_L"

    def process_image(self, path):
        return {
            "image_path": str(path),
            "face_count": 2,
            "faces": [
                {
                    "face_id": "face_unembedded_0",
                    "location": (10, 70, 70, 10),
                    "embedding": None,
                    "embedding_size": 0,
                    "detection_confidence": 0.8,
                    "detection_state": "detected",
                    "alignment_state": "aligned",
                    "embedding_status": "unavailable",
                    "embedding_trust": "none",
                    "recognition_state": "recognition_unavailable",
                    "detected_but_unrecognized": True,
                    "quality_score": 0.2,
                    "quality_flags": "small,blurry",
                },
                {
                    "face_id": "face_unembedded_1",
                    "location": (100, 180, 180, 100),
                    "embedding": [0.1, 0.2, 0.3],
                    "embedding_size": 3,
                    "detection_confidence": 0.9,
                    "detection_state": "detected",
                    "alignment_state": "aligned",
                    "embedding_status": "embedded",
                    "embedding_trust": "normal",
                    "recognition_state": "unassigned",
                    "detected_but_unrecognized": False,
                    "quality_score": 0.8,
                    "quality_flags": "",
                },
            ],
            "detection_diagnostics": {"accepted": 2, "faces_embedded": 1, "faces_unrecognized": 1},
        }

    def detect_faces(self, image):
        return [(10, 70, 70, 10)]


def test_unembedded_face_is_visible_named_and_not_in_vector_index(tmp_path):
    store = FaceVectorStore(db_path=str(tmp_path / "face_vectors.db"))
    service = FaceService(
        FaceServiceConfig(data_dir=tmp_path), engine=UnembeddedEngine(), store=store
    )
    image = tmp_path / "photo.jpg"
    image.write_bytes(b"x" * 200)
    result = service.index_image(image)
    assert result.ok
    assert result.faces_detected == 2
    assert result.faces_indexed == 1
    assert result.faces_unembedded == 1
    assert store.collection.count() == 1
    assert store.detected_face_store.count() == 1
    assert store.get_face_by_id("face_unembedded_0")["embedding"] is None
    assert store.get_face_by_id("face_unembedded_1")["embedding"] is not None

    records = service.list_faces(limit=10)
    by_id = {record.face_id: record for record in records}
    assert "face_unembedded_0" in by_id
    assert by_id["face_unembedded_0"].embedding_status == "unavailable"
    assert by_id["face_unembedded_0"].recognition_state == "recognition_unavailable"
    assert by_id["face_unembedded_1"].embedding_status == "embedded"
    assert by_id["face_unembedded_0"].to_dict()["quality_flags"] == "small,blurry"

    person_id = service.assign_name("face_unembedded_0", "Ada Lovelace")
    assert person_id
    assert service.get_face("face_unembedded_0").person_name == "Ada Lovelace"
    assert any(person.full_name == "Ada Lovelace" for person in service.list_persons())
    assert [face.face_id for face in service.faces_of_person(person_id)] == ["face_unembedded_0"]
    assert [face.face_id for face in service.search_by_name("ada")] == ["face_unembedded_0"]
    assert service.stats()["unembedded_faces"] == 1

    assert service.delete_face("face_unembedded_0") is True
    assert store.detected_face_store.count() == 0
    assert store.collection.count() == 1
