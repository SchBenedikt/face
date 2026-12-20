"""Settings must reach the engine, not just the settings file."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import face_core.face_recognition_engine as face_recognition_engine
import face_core.settings_store as settings_store
from face_core.face_recognition_engine import FaceRecognitionEngine


@pytest.fixture
def isolated_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(settings_store.config, "DATA_DIR", tmp_path)
    return tmp_path / settings_store.SETTINGS_FILENAME


def test_detection_model_is_validated_and_persisted(isolated_settings):
    saved, errors = settings_store.save_settings({"detection_model": "hog"})

    assert saved, errors
    assert settings_store.load_settings()["detection_model"] == "hog"

    saved, errors = settings_store.save_settings({"detection_model": "retinaface"})

    assert not saved
    assert "detection_model" in errors
    assert settings_store.load_settings()["detection_model"] == "hog"


def test_engine_reads_the_saved_detection_model(isolated_settings, monkeypatch):
    settings_store.save_settings({"detection_model": "hog"})
    engine = FaceRecognitionEngine()
    engine.set_detection_policy(
        engine.detection_policy.with_overrides(fallback_detectors=True)
    )

    captured = {}

    class FakeFaceRecognition:
        @staticmethod
        def face_locations(image, number_of_times_to_upsample=0, model="hog"):
            captured["model"] = model
            return []

    monkeypatch.setattr(face_recognition_engine, "face_recognition", FakeFaceRecognition)
    engine.detect_faces(np.zeros((32, 32, 3), dtype=np.uint8))

    assert engine.detection_model == "hog"
    assert captured["model"] == "hog"


def test_deepface_aligned_crop_is_used_for_embedding(monkeypatch):
    engine = FaceRecognitionEngine()
    image = np.zeros((120, 120, 3), dtype=np.uint8)
    aligned_crop = np.full((64, 64, 3), 173, dtype=np.uint8)
    captured = {}

    class FakeDeepFace:
        @staticmethod
        def extract_faces(**kwargs):
            captured["extract_kwargs"] = kwargs
            return [{
                "facial_area": {"x": 30, "y": 25, "w": 55, "h": 58},
                "confidence": 0.99,
                "face": aligned_crop,
            }]

    monkeypatch.setattr(face_recognition_engine, "DeepFace", FakeDeepFace)
    monkeypatch.setattr(face_recognition_engine, "face_recognition", None)

    def capture_embedding(face_image, model_name):
        captured.setdefault("face_images", []).append(face_image.copy())
        captured["model_name"] = model_name
        return np.ones(512, dtype=np.float32)

    monkeypatch.setattr(engine, "_extract_single_model_embedding", capture_embedding)
    locations = engine.detect_faces(image)
    assert locations == [(25, 85, 83, 30)]
    np.testing.assert_array_equal(engine.get_face_crop(image, locations[0]), aligned_crop)

    embedding = engine.extract_face_embedding(image, locations[0])
    repeated_embedding = engine.extract_face_embedding(image, locations[0])

    assert embedding is not None
    assert repeated_embedding is not None
    assert len(captured["face_images"]) == 2
    np.testing.assert_array_equal(captured["face_images"][0], aligned_crop)
    np.testing.assert_array_equal(captured["face_images"][1], aligned_crop)
    assert captured["model_name"] == engine.primary_model
    assert captured["extract_kwargs"]["align"] is True
    assert captured["extract_kwargs"]["color_face"] == "rgb"
    assert captured["extract_kwargs"]["normalize_face"] is False


def test_invalid_primary_detection_does_not_block_deepface_fallback(monkeypatch):
    engine = FaceRecognitionEngine()
    image = np.zeros((120, 120, 3), dtype=np.uint8)

    class FakeFaceRecognition:
        @staticmethod
        def face_locations(image, number_of_times_to_upsample=0, model="hog"):
            return [(0, 10, 10, 0)]  # Below the configured minimum size.

    class FakeDeepFace:
        @staticmethod
        def extract_faces(**kwargs):
            return [{
                "facial_area": {"x": 30, "y": 25, "w": 55, "h": 58},
                "confidence": 0.99,
                "face": np.full((64, 64, 3), 173, dtype=np.uint8),
            }]

    monkeypatch.setattr(face_recognition_engine, "face_recognition", FakeFaceRecognition)
    monkeypatch.setattr(face_recognition_engine, "DeepFace", FakeDeepFace)

    assert engine.detect_faces(image) == [(25, 85, 83, 30)]


def test_deepface_edge_face_keeps_its_aligned_crop(monkeypatch):
    engine = FaceRecognitionEngine()
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    aligned_crop = np.full((64, 64, 3), 211, dtype=np.uint8)

    class FakeFaceRecognition:
        @staticmethod
        def face_locations(image, number_of_times_to_upsample=0, model="hog"):
            return []

    class FakeDeepFace:
        @staticmethod
        def extract_faces(**kwargs):
            return [{
                "facial_area": {"x": -5, "y": -4, "w": 50, "h": 55},
                "confidence": 0.99,
                "face": aligned_crop,
            }]

    monkeypatch.setattr(face_recognition_engine, "face_recognition", FakeFaceRecognition)
    monkeypatch.setattr(face_recognition_engine, "DeepFace", FakeDeepFace)
    captured = {}

    def capture_embedding(face_image, model_name):
        captured["face_image"] = face_image.copy()
        return np.ones(512, dtype=np.float32)

    monkeypatch.setattr(engine, "_extract_single_model_embedding", capture_embedding)
    locations = engine.detect_faces(image)

    assert locations == [(0, 45, 51, 0)]
    assert engine.extract_face_embedding(image, locations[0]) is not None
    np.testing.assert_array_equal(captured["face_image"], aligned_crop)


def test_embedding_failure_keeps_detected_face_as_unrecognized(monkeypatch, tmp_path):
    engine = FaceRecognitionEngine()
    image = np.zeros((120, 120, 3), dtype=np.uint8)
    monkeypatch.setattr(
        face_recognition_engine,
        "load_and_preprocess_image",
        lambda path: image,
    )
    monkeypatch.setattr(engine, "detect_faces", lambda loaded_image: [(20, 90, 90, 20)])
    monkeypatch.setattr(engine, "extract_face_embedding", lambda loaded_image, location: None)

    result = engine.process_image(tmp_path / "existing.jpg")

    assert "error" not in result
    assert result["face_count"] == 1
    face = result["faces"][0]
    assert face["embedding"] is None
    assert face["detection_state"] == "detected"
    assert face["embedding_status"] == "unavailable"
    assert face["recognition_state"] == "recognition_unavailable"
    assert face["detected_but_unrecognized"] is True
    assert result["faces_unembedded"] == 1
    assert result["detection_diagnostics"]["faces_unrecognized"] == 1


def test_engine_exposes_detection_confidence_and_face_quality(monkeypatch):
    engine = FaceRecognitionEngine()
    image = np.zeros((120, 120, 3), dtype=np.uint8)
    aligned_crop = np.zeros((64, 64, 3), dtype=np.uint8)
    aligned_crop[8:56, 8:56] = 180
    aligned_crop[20:40, 20:40] = 20

    class FakeDeepFace:
        @staticmethod
        def extract_faces(**kwargs):
            return [{
                "facial_area": {"x": 30, "y": 25, "w": 55, "h": 58},
                "confidence": 0.93,
                "face": aligned_crop,
            }]

    monkeypatch.setattr(face_recognition_engine, "DeepFace", FakeDeepFace)
    monkeypatch.setattr(face_recognition_engine, "face_recognition", None)
    monkeypatch.setattr(
        engine,
        "_extract_single_model_embedding",
        lambda face_image, model_name: np.linspace(0.1, 0.9, 512, dtype=np.float32),
    )

    locations = engine.detect_faces(image)
    assert locations == [(25, 85, 83, 30)]
    scores = engine.detect_faces_with_scores(image)
    assert scores == [((25, 85, 83, 30), pytest.approx(0.93))]

    from pathlib import Path
    import tempfile

    from PIL import Image

    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "face.jpg"
        Image.fromarray(image).save(path)
        result = engine.process_image(path)
    assert not result.get("error"), result
    face = result["faces"][0]
    assert face["detection_confidence"] == pytest.approx(0.93)
    assert 0.0 <= face["quality_score"] <= 1.0
    assert face["quality"]["quality_score"] == pytest.approx(face["quality_score"])
    assert face["quality"]["detection_confidence"] == pytest.approx(0.93)
