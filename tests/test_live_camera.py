"""Regression tests for the live camera matching and page behavior."""
from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app_pages.live_camera import (
    MAX_LIVE_FRAME_DATA_URL_CHARS,
    analyze_live_frame,
    decode_camera_frame,
)
from face_core.vector_store import FaceVectorStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_FILE = PROJECT_ROOT / "app.py"


def _basis(size: int = 512, count: int = 8) -> np.ndarray:
    rng = np.random.default_rng(20261225)
    matrix, _ = np.linalg.qr(rng.normal(size=(size, count)))
    return matrix.T.astype(np.float32)


def _make_store(tmp_path, faces, named):
    store = FaceVectorStore(
        db_path=str(tmp_path / "live-camera-vectors"),
        collection_name="live-camera-test",
    )
    for face_id, embedding in faces.items():
        assert store.add_face_embedding(face_id, embedding, {
            "face_id": face_id,
            "image_path": f"/synthetic/{face_id}.jpg",
            "location": "10,110,110,10",
        })
    for face_id, (person_id, first_name, last_name) in named.items():
        store.assign_person_name(
            face_id,
            {
                "first_name": first_name,
                "middle_names": "",
                "last_name": last_name,
            },
            person_id=person_id,
        )
    return store


class FakeEngine:
    def __init__(self, boxes, embeddings, *, detect_error=None, extract_error=None):
        self.boxes = list(boxes)
        self.embeddings = list(embeddings)
        self.detect_error = detect_error
        self.extract_error = extract_error
        self.detect_calls = 0
        self.extract_calls = 0

    def detect_faces(self, image):
        self.detect_calls += 1
        if self.detect_error is not None:
            raise self.detect_error
        return list(self.boxes)

    def extract_face_embedding(self, image, location):
        self.extract_calls += 1
        if self.extract_error is not None:
            raise self.extract_error
        index = self.extract_calls - 1
        if index >= len(self.embeddings):
            return None
        return self.embeddings[index]


def _jpeg_data_url(width: int = 64, height: int = 48) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (120, 140, 160)).save(buffer, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def test_live_frame_shows_stored_name_and_no_name_for_unnamed_faces(tmp_path):
    basis = _basis()
    store = _make_store(
        tmp_path,
        faces={"A0": basis[0], "U0": basis[1]},
        named={"A0": ("person-anna", "Anna", "Test")},
    )
    engine = FakeEngine(
        boxes=[(10, 100, 100, 20), (120, 220, 220, 130)],
        embeddings=[basis[0], basis[1]],
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    result = analyze_live_frame(
        frame, engine, store, threshold=0.60, ambiguity_margin=0.05
    )

    assert result["error"] is None
    assert result["pipeline_compatible"] is True
    assert result["detected"] == 2
    assert len(result["faces"]) == 2

    named_face, unnamed_face = result["faces"]
    assert named_face["status"] == "named"
    assert named_face["name"] == "Anna Test"
    assert named_face["person_id"] == "person-anna"
    assert named_face["label"] == "Anna Test"
    assert named_face["similarity"] == pytest.approx(1.0, abs=1e-3)
    assert named_face["location"] == [10, 100, 100, 20]
    assert named_face["box"] == pytest.approx(
        [20 / 320, 10 / 240, 100 / 320, 100 / 240], abs=1e-5
    )

    # The second face matches an indexed row, but that row has no stored name.
    assert unnamed_face["status"] == "unknown"
    assert unnamed_face["name"] is None
    assert unnamed_face["person_id"] is None
    assert unnamed_face["label"] == "No stored name"


def test_live_frame_marks_ambiguous_close_people_without_name(tmp_path):
    basis = _basis()
    store = _make_store(
        tmp_path,
        faces={"A0": basis[0], "B0": basis[0]},
        named={
            "A0": ("person-anna", "Anna", "Test"),
            "B0": ("person-berta", "Berta", "Test"),
        },
    )
    engine = FakeEngine(boxes=[(10, 100, 100, 20)], embeddings=[basis[0]])
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    result = analyze_live_frame(
        frame, engine, store, threshold=0.60, ambiguity_margin=0.05
    )

    face = result["faces"][0]
    assert face["status"] == "ambiguous"
    assert face["name"] is None
    assert face["person_id"] is None
    assert face["label"] == "Unclear match"
    assert {candidate["name"] for candidate in face["candidates"]} == {
        "Anna Test", "Berta Test"
    }


def test_live_frame_detects_faces_but_pauses_names_without_compatible_pipeline(tmp_path):
    basis = _basis()
    store = _make_store(
        tmp_path,
        faces={"A0": basis[0]},
        named={"A0": ("person-anna", "Anna", "Test")},
    )
    store.collection.modify(metadata={
        "embedding_pipeline_version": "legacy-pipeline-v1",
        "embedding_pipeline_complete": True,
    })
    store._pipeline_status_cache = None
    engine = FakeEngine(boxes=[(10, 100, 100, 20)], embeddings=[basis[0]])
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    result = analyze_live_frame(
        frame, engine, store, threshold=0.60, ambiguity_margin=0.05
    )

    assert result["pipeline_compatible"] is False
    assert result["error"] == "pipeline_mismatch"
    assert result["detected"] == 1
    assert len(result["faces"]) == 1
    assert result["faces"][0]["status"] == "names_paused"
    assert result["faces"][0]["label"] == "Names paused"
    assert result["faces"][0]["name"] is None
    assert engine.detect_calls == 1
    assert engine.extract_calls == 0


def test_live_frame_keeps_going_when_embedding_detection_or_search_fails(tmp_path, monkeypatch):
    basis = _basis()
    store = _make_store(
        tmp_path,
        faces={"A0": basis[0]},
        named={"A0": ("person-anna", "Anna", "Test")},
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    no_embedding_engine = FakeEngine(
        boxes=[(10, 100, 100, 20), (120, 220, 220, 130)],
        embeddings=[None, basis[0]],
    )
    partial = analyze_live_frame(
        frame, no_embedding_engine, store, threshold=0.60
    )
    assert partial["faces"][0]["status"] == "no_embedding"
    assert partial["faces"][0]["name"] is None
    assert partial["faces"][1]["status"] == "named"
    assert partial["faces"][1]["name"] == "Anna Test"

    broken_engine = FakeEngine(
        boxes=[(10, 100, 100, 20)],
        embeddings=[basis[0]],
        detect_error=RuntimeError("detector unavailable"),
    )
    failed = analyze_live_frame(frame, broken_engine, store, threshold=0.60)
    assert failed["error"] == "detection_failed"
    assert failed["faces"] == []
    assert failed["detected"] == 0

    def broken_search(*args, **kwargs):
        raise RuntimeError("index unavailable")

    monkeypatch.setattr(store, "search_similar_faces", broken_search)
    search_engine = FakeEngine(boxes=[(10, 100, 100, 20)], embeddings=[basis[0]])
    search_failed = analyze_live_frame(
        frame, search_engine, store, threshold=0.60
    )
    assert search_failed["error"] is None
    assert search_failed["faces"][0]["status"] == "search_failed"
    assert search_failed["faces"][0]["name"] is None


def test_decode_camera_frame_accepts_browser_jpeg_and_rejects_bad_payloads():
    frame = decode_camera_frame({"frame_id": 1, "image": _jpeg_data_url()})
    assert frame is not None
    assert frame.shape == (48, 64, 3)
    assert frame.dtype == np.uint8

    assert decode_camera_frame(None) is None
    assert decode_camera_frame({}) is None
    assert decode_camera_frame({"image": "not-a-data-url"}) is None
    assert decode_camera_frame({"image": "data:text/plain;base64,aGVsbG8="}) is None
    assert decode_camera_frame({"image": "data:image/jpeg;base64,!!!!"}) is None
    assert decode_camera_frame({
        "image": "data:image/jpeg;base64,"
        + base64.b64encode(b"not an image").decode("ascii")
    }) is None
    assert decode_camera_frame({
        "image": "data:image/jpeg;base64," + "A" * (MAX_LIVE_FRAME_DATA_URL_CHARS + 1)
    }) is None


def test_live_camera_page_renders_controls(seeded_data):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_FILE, default_timeout=180)
    at.run()
    assert not at.exception, [str(element.value) for element in at.exception]
    at.sidebar.selectbox[0].set_value("live_camera").run()
    assert not at.exception, [str(element.value) for element in at.exception]

    assert any("Live camera" in header.value for header in at.header), [
        header.value for header in at.header
    ]
    text = " ".join(
        str(element.value)
        for name in ("markdown", "caption", "info", "warning")
        for element in getattr(at, name)
    )
    assert "not added to the library" in text
    assert "shows the stored name automatically" in text
    slider = next(
        element for element in at.slider
        if element.label == "Minimum cosine similarity"
    )
    assert 0.30 <= slider.value <= 0.90
    toggle = next(
        element for element in at.toggle
        if element.label == "Live name recognition"
    )
    assert toggle.value is True


def test_live_camera_page_shows_stored_name_for_camera_frame(seeded_data):
    from streamlit.testing.v1 import AppTest

    from face_core.vector_store import FaceVectorStore

    store = FaceVectorStore()
    known_face = store.get_face_by_id("face_0_0")
    assert known_face["metadata"]["full_name"] == "Erika Mustermann"
    embedding = np.asarray(known_face["embedding"], dtype=np.float32)

    class FakeEngine:
        def detect_faces(self, image):
            return [(10, 100, 100, 20)]

        def extract_face_embedding(self, image, location):
            return embedding

    at = AppTest.from_file(APP_FILE, default_timeout=180)
    at.run()
    at.sidebar.selectbox[0].set_value("live_camera").run()
    assert not at.exception, [str(element.value) for element in at.exception]

    at.session_state["face_engine"] = FakeEngine()
    at.session_state["live_camera_widget"] = {
        "frame_id": 1,
        "image": _jpeg_data_url(320, 240),
    }
    at.run()
    assert not at.exception, [str(element.value) for element in at.exception]

    assert any(
        "Erika Mustermann" in str(message.value)
        for message in at.success
    ), [str(message.value) for message in at.success]
    captions = " ".join(str(element.value) for element in at.caption)
    assert "1 face(s) detected - 1 matched to a stored name" in captions, captions

    toggle = next(
        element for element in at.toggle
        if element.label == "Live name recognition"
    )
    toggle.set_value(False).run()
    assert not at.exception, [str(element.value) for element in at.exception]
    captions = " ".join(str(element.value) for element in at.caption)
    assert "Live name recognition is turned off" in captions, captions
