"""High-recall detection behavior: multi-pass, tiling, diagnostics, states."""
from __future__ import annotations

import numpy as np
import pytest

import face_core.face_recognition_engine as engine_module
from face_core.detection_policy import DetectionPolicy
from face_core.face_recognition_engine import FaceRecognitionEngine


def _crop(value: int = 128) -> np.ndarray:
    return np.full((60, 60, 3), value, dtype=np.uint8)


def test_large_foreground_face_does_not_skip_tiled_background_search(monkeypatch):
    engine = FaceRecognitionEngine()
    engine.set_detection_policy(
        DetectionPolicy.from_dict(
            {
                "profile": "custom",
                "min_confidence": 0.45,
                "min_face_size": 10,
                "tiling": "auto",
                "min_tiled_image": 640,
                "tile_size": 768,
                "tile_overlap": 0.25,
                "upscale": "off",
                "secondary_mode": "off",
                "max_passes": 5,
            }
        )
    )
    image = np.zeros((1200, 1600, 3), dtype=np.uint8)
    image[100:400, 200:500] = 200  # large foreground face
    image[700:720, 1000:1020] = 255  # tiny background face
    full_shape = image.shape[:2]

    class FakeDeepFace:
        calls = []

        @staticmethod
        def extract_faces(**kwargs):
            view = np.asarray(kwargs["img_path"])
            FakeDeepFace.calls.append(view.shape[:2])
            if view.shape[:2] == full_shape:
                return [{
                    "facial_area": {"x": 1100, "y": 80, "w": 340, "h": 340},
                    "confidence": 0.95,
                    "face": _crop(150),
                }]
            if view.shape[:2] == (768, 768):
                # Tiles containing the tiny marker each report it; the
                # overlapping duplicates must be merged.
                marker = np.argwhere(view[..., 0] > 200)
                if marker.size:
                    local_y, local_x = (int(value) for value in marker.min(axis=0))
                    return [{
                        "facial_area": {
                            "x": max(0, local_x - 15),
                            "y": max(0, local_y - 15),
                            "w": 40,
                            "h": 40,
                        },
                        "confidence": 0.70,
                        "face": _crop(90),
                    }]
            return []

    monkeypatch.setattr(engine_module, "DeepFace", FakeDeepFace)
    monkeypatch.setattr(engine_module, "face_recognition", None)

    detections, diagnostics = engine.detect_faces_detailed(image)
    locations = [item.location for item in detections]
    assert len(detections) == 2, locations
    assert any(right > 1400 for _t, right, _b, _l in locations)
    assert any(left > 900 for _t, _r, _b, left in locations)
    assert any(record["name"] == "tiled" for record in diagnostics["passes"])
    assert diagnostics["tiles"] > 0
    assert diagnostics["deduplicated"] >= 1
    assert diagnostics["accepted"] == 2
    assert diagnostics["candidates_raw"] >= 3
    assert diagnostics["elapsed_ms"] >= 0
    assert diagnostics["policy"]["profile"] == "custom"


def test_min_confidence_and_min_face_size_are_configurable_with_diagnostics(monkeypatch):
    engine = FaceRecognitionEngine()
    engine.set_detection_policy(
        DetectionPolicy.from_dict(
            {
                "profile": "custom",
                "min_confidence": 0.70,
                "min_face_size": 18,
                "tiling": "off",
                "upscale": "off",
                "secondary_mode": "off",
            }
        )
    )
    image = np.zeros((200, 200, 3), dtype=np.uint8)

    class FakeDeepFace:
        @staticmethod
        def extract_faces(**kwargs):
            return [
                {"facial_area": {"x": 10, "y": 10, "w": 30, "h": 30}, "confidence": 0.60, "face": _crop()},
                {"facial_area": {"x": 60, "y": 60, "w": 12, "h": 12}, "confidence": 0.95, "face": _crop()},
                {"facial_area": {"x": 100, "y": 100, "w": 40, "h": 40}, "confidence": 0.80, "face": _crop()},
                {"facial_area": {"x": 250, "y": 10, "w": 30, "h": 30}, "confidence": 0.90, "face": _crop()},
            ]

    monkeypatch.setattr(engine_module, "DeepFace", FakeDeepFace)
    monkeypatch.setattr(engine_module, "face_recognition", None)
    detections, diagnostics = engine.detect_faces_detailed(image)
    assert [item.location for item in detections] == [(100, 140, 140, 100)]
    assert diagnostics["rejected_confidence"] == 1
    assert diagnostics["rejected_size"] == 1
    assert diagnostics["rejected_bounds"] == 1
    assert diagnostics["accepted"] == 1


def test_upscale_also_runs_when_a_larger_face_was_already_found(monkeypatch):
    engine = FaceRecognitionEngine()
    engine.set_detection_policy(
        DetectionPolicy.from_dict(
            {
                "profile": "custom",
                "min_confidence": 0.40,
                "min_face_size": 8,
                "tiling": "off",
                "min_tiled_image": 500,
                "upscale": "auto",
                "secondary_mode": "off",
            }
        )
    )
    image = np.zeros((100, 120, 3), dtype=np.uint8)

    class FakeDeepFace:
        @staticmethod
        def extract_faces(**kwargs):
            view = np.asarray(kwargs["img_path"])
            if view.shape[:2] == (200, 240):
                return [{
                    "facial_area": {"x": 20, "y": 40, "w": 20, "h": 20},
                    "confidence": 0.85,
                    "face": _crop(),
                }]
            return [{
                "facial_area": {"x": 80, "y": 40, "w": 10, "h": 10},
                "confidence": 0.90,
                "face": _crop(),
            }]

    monkeypatch.setattr(engine_module, "DeepFace", FakeDeepFace)
    monkeypatch.setattr(engine_module, "face_recognition", None)
    detections, diagnostics = engine.detect_faces_detailed(image)
    assert len(detections) == 2
    assert any(record["name"] == "upscaled" for record in diagnostics["passes"])


def test_selective_upscale_recovers_small_image_faces_and_maps_coordinates(monkeypatch):
    engine = FaceRecognitionEngine()
    engine.set_detection_policy(
        DetectionPolicy.from_dict(
            {
                "profile": "custom",
                "min_confidence": 0.40,
                "min_face_size": 8,
                "tiling": "off",
                "min_tiled_image": 500,
                "upscale": "1.5",
                "secondary_mode": "off",
            }
        )
    )
    image = np.zeros((100, 120, 3), dtype=np.uint8)

    class FakeDeepFace:
        @staticmethod
        def extract_faces(**kwargs):
            view = np.asarray(kwargs["img_path"])
            if view.shape[:2] == (150, 180):
                return [{
                    "facial_area": {"x": 15, "y": 30, "w": 45, "h": 45},
                    "confidence": 0.85,
                    "face": _crop(),
                }]
            return []

    monkeypatch.setattr(engine_module, "DeepFace", FakeDeepFace)
    monkeypatch.setattr(engine_module, "face_recognition", None)
    detections, diagnostics = engine.detect_faces_detailed(image)
    assert [item.location for item in detections] == [(20, 40, 50, 10)]
    assert any(record["name"] == "upscaled" for record in diagnostics["passes"])


def test_secondary_detector_recovers_missed_face(monkeypatch):
    engine = FaceRecognitionEngine()
    engine.detection_backends = ["retinaface"]
    engine.set_detection_policy(
        DetectionPolicy.from_dict(
            {
                "profile": "custom",
                "min_confidence": 0.4,
                "min_face_size": 10,
                "tiling": "off",
                "upscale": "off",
                "secondary_mode": "on_miss",
                "secondary_backend": "mtcnn",
            }
        )
    )
    image = np.zeros((160, 160, 3), dtype=np.uint8)

    class FakeDeepFace:
        @staticmethod
        def extract_faces(**kwargs):
            if kwargs["detector_backend"] == "mtcnn":
                return [{
                    "facial_area": {"x": 40, "y": 40, "w": 60, "h": 60},
                    "confidence": 0.75,
                    "face": _crop(),
                }]
            return []

    monkeypatch.setattr(engine_module, "DeepFace", FakeDeepFace)
    monkeypatch.setattr(engine_module, "face_recognition", None)
    detections, diagnostics = engine.detect_faces_detailed(image)
    assert len(detections) == 1
    assert detections[0].backend == "mtcnn"
    assert "mtcnn" in diagnostics["detectors_used"]
    assert any(record["name"] == "secondary" for record in diagnostics["passes"])


def test_low_quality_embedding_gets_distinct_state(monkeypatch, tmp_path):
    engine = FaceRecognitionEngine()
    image = np.zeros((120, 120, 3), dtype=np.uint8)
    # A flat, tiny, low-contrast crop with a valid vector is marked low trust.
    crop = np.full((20, 20, 3), 128, dtype=np.uint8)

    class FakeDeepFace:
        @staticmethod
        def extract_faces(**kwargs):
            return [{
                "facial_area": {"x": 30, "y": 25, "w": 20, "h": 20},
                "confidence": 0.99,
                "face": crop,
            }]

    monkeypatch.setattr(engine_module, "DeepFace", FakeDeepFace)
    monkeypatch.setattr(engine_module, "face_recognition", None)
    monkeypatch.setattr(engine_module, "load_and_preprocess_image", lambda path: image)
    monkeypatch.setattr(
        engine,
        "_extract_single_model_embedding",
        lambda face_image, model_name: np.linspace(0.1, 0.9, 512, dtype=np.float32),
    )
    result = engine.process_image(tmp_path / "flat.jpg")
    assert result["face_count"] == 1
    face = result["faces"][0]
    assert face["embedding"] is not None
    assert face["embedding_status"] == "low_quality"
    assert face["embedding_trust"] == "low"
    assert face["recognition_state"] == "low_quality_embedding"
    assert result["detection_diagnostics"]["faces_low_quality"] == 1


def test_tile_shifted_duplicate_boxes_merge_but_neighbours_do_not():
    from face_core.face_recognition_engine import _boxes_are_same_face

    original = (161, 593, 211, 554)
    tile_shifted = (158, 607, 213, 568)
    adjacent_face = (165, 635, 215, 596)
    assert _boxes_are_same_face(original, tile_shifted) is True
    assert _boxes_are_same_face(original, adjacent_face) is False
