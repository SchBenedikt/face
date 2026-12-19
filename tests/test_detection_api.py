"""REST API parity tests for detection configuration, diagnostics and rescan."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest

from face_service import FaceService, FaceServiceConfig

pytest.importorskip("fastapi", reason="service extra not installed")
pytest.importorskip("httpx", reason="TestClient needs httpx")


class ApiEngine:
    primary_model = "Buffalo_L"

    def __init__(self):
        self.policy = None

    def detect_faces(self, image):
        return [(10, 110, 110, 10)]

    def detect_faces_with_scores(self, image):
        return [((10, 110, 110, 10), 0.87)]

    def extract_face_embedding(self, image, box):
        return [0.1, 0.2, 0.3]

    def get_face_crop(self, image, box):
        return np.full((40, 40, 3), 128, dtype=np.uint8)

    def set_detection_policy(self, policy):
        self.policy = policy


def _png_bytes() -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (160, 160), (200, 100, 50)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture()
def client(tmp_path):
    from fastapi.testclient import TestClient

    from face_service.http_api import create_app

    engine = ApiEngine()
    service = FaceService(FaceServiceConfig(data_dir=tmp_path), engine=engine)
    http = TestClient(create_app(service))
    return http, service, engine


def test_detection_capabilities_and_configure(client):
    http, _service, engine = client
    response = http.get("/detection/capabilities")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert "maximum_accuracy" in payload["profiles"]
    assert "custom" in payload["profiles"]
    assert payload["detectors"]["scrfd"]["available"] in (True, False)
    assert payload["models"]["buffalo_l"]["embedding_dimension"] == 512
    assert "embedding_status" in payload["states"]

    configured = http.post(
        "/detection/configure",
        json={"profile": "custom", "min_confidence": 0.3, "min_face_size": 8, "scales": [1.0, 1.5]},
    )
    assert configured.status_code == 200, configured.text
    policy = configured.json()["policy"]
    assert policy["profile"] == "custom"
    assert policy["min_confidence"] == pytest.approx(0.3)
    assert policy["min_face_size"] == 8
    assert policy["scales"] == [1.0, 1.5]
    assert engine.policy is not None

    invalid = http.post("/detection/configure", json={"min_confidence": 0.99})
    assert invalid.status_code == 422


def test_detect_endpoint_returns_diagnostics_and_omits_embeddings_by_default(client):
    http, _service, _engine = client
    response = http.post(
        "/detect",
        files={"file": ("face.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["width"] == 160 and payload["height"] == 160
    face = payload["faces"][0]
    assert face["location"] == [10, 110, 110, 10]
    assert face["box"] == {"top": 10, "right": 110, "bottom": 110, "left": 10}
    assert face["detection_confidence"] == pytest.approx(0.87)
    assert face["detection_state"] == "detected"
    assert face["alignment_state"] == "aligned"
    assert "quality" in face and "quality_score" in face
    assert "embedding" not in face

    with_vectors = http.post(
        "/detect",
        files={"file": ("face.png", _png_bytes(), "image/png")},
        data={"include_embeddings": "true"},
    )
    assert with_vectors.status_code == 200
    assert with_vectors.json()["faces"][0]["embedding"] == pytest.approx([0.1, 0.2, 0.3])


def test_reprocess_endpoint_requires_paths_and_rescan_status_is_available(client):
    http, _service, _engine = client
    missing = http.post("/images/reprocess", json={"preview": True})
    assert missing.status_code == 422
    status = http.get("/detection/refine/status")
    assert status.status_code == 200
    assert "state" in status.json()
    cancel = http.post("/detection/refine/cancel")
    assert cancel.status_code == 200
    assert cancel.json()["cancelled"] in (True, False)
