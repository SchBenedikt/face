"""Regression tests for false face detections on non-face images."""
from __future__ import annotations

import numpy as np

import face_core.face_recognition_engine as engine_module
from face_core import settings_store
from face_core.config import FACE_DETECTION_BACKENDS
from face_core.detection_policy import DetectionPolicy
from face_core.face_recognition_engine import (
    FaceDetection,
    FaceRecognitionEngine,
    _verify_face_geometry,
)
from face_service import FaceService, FaceServiceConfig


def test_geometry_guard_accepts_plausible_face() -> None:
    box = (100, 300, 400, 100)
    landmarks = [
        (180.0, 180.0),  # left eye
        (230.0, 180.0),  # right eye
        (205.0, 230.0),  # nose
        (180.0, 290.0),  # left mouth corner
        (230.0, 290.0),  # right mouth corner
    ]
    assert _verify_face_geometry(box, landmarks) == (True, "")

    # Detections without landmarks stay compatible with test doubles and
    # alternative detectors.
    assert _verify_face_geometry(box, None) == (True, "")
    # A partial face at the image border may have landmarks outside the frame;
    # it is not rejected by the full in-image geometry check.
    assert _verify_face_geometry(
        box,
        [(-5.0, 180.0), (30.0, 180.0), (15.0, 220.0), (5.0, 260.0), (30.0, 260.0)],
        (400, 300),
    ) == (True, "")


def test_geometry_guard_rejects_impossible_landmarks() -> None:
    box = (100, 300, 400, 100)
    mouth_above_eyes = [
        (180.0, 220.0),
        (230.0, 220.0),
        (205.0, 200.0),
        (180.0, 180.0),
        (230.0, 180.0),
    ]
    valid, reason = _verify_face_geometry(box, mouth_above_eyes)
    assert valid is False
    assert reason == "mouth_above_eyes" or reason == "implausible_nose_position"

    outside = [
        (10.0, 180.0),
        (230.0, 180.0),
        (205.0, 230.0),
        (180.0, 290.0),
        (230.0, 290.0),
    ]
    assert _verify_face_geometry(box, outside)[0] is False
    # An extremely wide box is not a face even without landmarks.
    assert _verify_face_geometry((100, 500, 200, 100), None)[0] is False


def _crop() -> np.ndarray:
    return np.full((60, 60, 3), 128, dtype=np.uint8)


def test_auto_detector_backends_prefer_scrfd_with_retinaface_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(settings_store.config, "DATA_DIR", tmp_path)
    assert FACE_DETECTION_BACKENDS == ["scrfd", "retinaface"]
    assert settings_store.active_detector_backends() == ["scrfd", "retinaface"]


def test_unverified_fallback_detectors_are_opt_in(monkeypatch):
    engine = FaceRecognitionEngine()
    engine.set_detection_policy(
        DetectionPolicy.from_dict(
            {
                "profile": "custom",
                "min_confidence": 0.5,
                "min_face_size": 10,
                "tiling": "off",
                "upscale": "off",
                "secondary_mode": "off",
            }
        )
    )
    called: list[bool] = []

    def fake_fallback(image, policy, diagnostics):
        called.append(True)
        return [
            FaceDetection(
                location=(20, 80, 80, 20),
                confidence=0.0,
                backend="opencv_haar",
                source_pass="fallback",
            )
        ]

    class FakeDeepFace:
        @staticmethod
        def extract_faces(**kwargs):
            return []

    monkeypatch.setattr(engine, "_detect_with_fallback_detectors", fake_fallback)
    monkeypatch.setattr(engine_module, "DeepFace", FakeDeepFace)
    image = np.zeros((120, 120, 3), dtype=np.uint8)

    assert engine.detect_faces(image) == []
    assert called == []

    engine.set_detection_policy(
        engine.detection_policy.with_overrides(fallback_detectors=True)
    )
    assert engine.detect_faces(image) == [(20, 80, 80, 20)]
    assert called == [True]
    assert engine.detect_faces_with_scores(image) == [((20, 80, 80, 20), 0.0)]


def test_opencv_detections_without_eye_landmarks_are_rejected(monkeypatch):
    engine = FaceRecognitionEngine()
    engine.set_detector_backend("opencv")
    engine.set_detection_policy(
        DetectionPolicy.from_dict(
            {
                "profile": "custom",
                "min_confidence": 0.45,
                "min_face_size": 10,
                "tiling": "off",
                "upscale": "off",
                "secondary_mode": "off",
            }
        )
    )

    class FakeDeepFace:
        @staticmethod
        def extract_faces(**kwargs):
            return [
                {
                    "facial_area": {"x": 10, "y": 10, "w": 40, "h": 40},
                    "confidence": 0.97,
                    "face": _crop(),
                },
                {
                    "facial_area": {
                        "x": 60,
                        "y": 60,
                        "w": 40,
                        "h": 40,
                        "left_eye": (70, 80),
                        "right_eye": (90, 80),
                    },
                    "confidence": 0.93,
                    "face": _crop(),
                },
            ]

    monkeypatch.setattr(engine_module, "DeepFace", FakeDeepFace)
    monkeypatch.setattr(engine_module, "face_recognition", None)
    image = np.zeros((150, 150, 3), dtype=np.uint8)

    detections, diagnostics = engine.detect_faces_detailed(image)
    assert [item.location for item in detections] == [(60, 100, 100, 60)]
    assert diagnostics["rejected_unverified"] == 1


def test_unavailable_secondary_detector_does_not_fall_back_to_mtcnn(monkeypatch):
    engine = FaceRecognitionEngine()
    engine.set_detector_backend("retinaface")
    engine.set_detection_policy(
        DetectionPolicy.from_dict(
            {
                "profile": "custom",
                "min_confidence": 0.45,
                "min_face_size": 10,
                "tiling": "off",
                "upscale": "off",
                "secondary_mode": "on_miss",
                "secondary_backend": "scrfd",
            }
        )
    )
    calls: list[str | None] = []

    class FakeDeepFace:
        @staticmethod
        def extract_faces(**kwargs):
            backend = kwargs.get("detector_backend")
            calls.append(backend)
            if backend == "mtcnn":
                return [{
                    "facial_area": {"x": 20, "y": 20, "w": 30, "h": 30},
                    "confidence": 0.95,
                    "face": _crop(),
                }]
            return []

    class FakeScrfd:
        def status(self):
            return {"available": False, "backend": "scrfd"}

    monkeypatch.setattr(engine_module, "DeepFace", FakeDeepFace)
    monkeypatch.setattr(engine_module, "face_recognition", None)
    monkeypatch.setattr(
        engine_module, "get_scrfd_detector", lambda *args, **kwargs: FakeScrfd()
    )

    detections, diagnostics = engine.detect_faces_detailed(
        np.zeros((120, 120, 3), dtype=np.uint8)
    )
    assert detections == []
    assert calls == ["retinaface"]
    assert diagnostics.get("secondary_unavailable") is True


def test_opt_in_fallback_detection_is_filtered_by_min_score(monkeypatch, tmp_path):
    class FallbackEngine:
        def detect_faces(self, image):
            return [(10, 110, 110, 10)]

        def detect_faces_with_scores(self, image):
            return [((10, 110, 110, 10), 0.0)]

        def extract_face_embedding(self, image, box):
            return [0.1, 0.2]

    service = FaceService(
        FaceServiceConfig(data_dir=tmp_path), engine=FallbackEngine()
    )
    image = np.zeros((160, 160, 3), dtype=np.uint8)
    filtered = service.detect_faces_with_embeddings(
        image, include_embeddings=False, min_score=0.5
    )
    assert filtered["faces"] == []
