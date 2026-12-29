"""Regression tests for the live camera matching, stream and page behavior."""
from __future__ import annotations

import asyncio
import io
import json
import socket
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import face_core.live_pipeline as live_pipeline
from app_pages.live_camera import analyze_live_frame
from app_pages.live_camera_stream import (
    LiveCameraServer,
    MAX_LIVE_JPEG_BYTES,
    decode_frame_message,
    encode_frame_message,
    get_live_camera_server,
    new_live_session_token,
)
from face_core.live_pipeline import FastLiveEngine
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


class CroppingFakeEngine(FakeEngine):
    """Test double that exposes the real engine's crop embedding method."""

    def __init__(self, boxes, embeddings, *, crop_embeddings=None, **kwargs):
        super().__init__(boxes, embeddings, **kwargs)
        self.crop_embeddings = list(crop_embeddings or [])
        self.crop_calls = 0
        self.crop_shapes = []
        self.crop_box_sizes = []

    def extract_embedding_from_crop(self, face_image, face_box_size=None):
        self.crop_calls += 1
        self.crop_shapes.append(tuple(face_image.shape))
        self.crop_box_sizes.append(face_box_size)
        index = self.crop_calls - 1
        if index >= len(self.crop_embeddings):
            return None
        return self.crop_embeddings[index]


class FakeYuNetDetector:
    def __init__(self, rows):
        self.rows = rows
        self.input_sizes = []

    def setInputSize(self, size):
        self.input_sizes.append(tuple(size))

    def detect(self, image):
        if not self.rows:
            return 1, None
        return 1, np.asarray(self.rows, dtype=np.float32)


def _base_row(
    x=40.0, y=20.0, width=60.0, height=80.0, score=0.95
) -> list[float]:
    return [
        x, y, width, height,
        x + width * 0.3, y + height * 0.35,
        x + width * 0.7, y + height * 0.35,
        x + width * 0.5, y + height * 0.55,
        x + width * 0.35, y + height * 0.75,
        x + width * 0.65, y + height * 0.75,
        score,
    ]


def _jpeg_bytes(width: int = 64, height: int = 48) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (120, 140, 160)).save(buffer, format="JPEG")
    return buffer.getvalue()


async def _stream_round_trip(port: int, token: str, messages: list[bytes]) -> list[dict]:
    from websockets.asyncio.client import connect

    replies: list[dict] = []
    async with connect(
        f"ws://127.0.0.1:{port}/live/{token}",
        max_size=None,
        open_timeout=10,
    ) as websocket:
        for message in messages:
            await websocket.send(message)
            raw = await asyncio.wait_for(websocket.recv(), timeout=15)
            replies.append(json.loads(raw))
    return replies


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


def test_encode_and_decode_frame_message_accepts_jpeg_and_rejects_bad_payloads():
    frame_id, frame = decode_frame_message(
        encode_frame_message(7, _jpeg_bytes(64, 48))
    )
    assert frame_id == 7
    assert frame is not None
    assert frame.shape == (48, 64, 3)
    assert frame.dtype == np.uint8

    assert decode_frame_message(None) == (None, None)
    assert decode_frame_message(b"") == (None, None)
    assert decode_frame_message(b"\x00\x00") == (None, None)

    frame_id, frame = decode_frame_message(
        encode_frame_message(8, b"not an image")
    )
    assert frame_id == 8
    assert frame is None

    frame_id, frame = decode_frame_message(
        encode_frame_message(9, b"\xff" * (MAX_LIVE_JPEG_BYTES + 1))
    )
    assert frame_id == 9
    assert frame is None


def test_fast_live_engine_delegates_to_wrapped_engine_without_crop_support():
    basis = _basis()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    engine = FakeEngine(
        boxes=[(10, 100, 100, 20)],
        embeddings=[basis[0]],
    )
    fast = FastLiveEngine(engine)

    assert fast.detect_faces(frame) == [(10, 100, 100, 20)]
    assert engine.detect_calls == 1
    embedding = fast.extract_face_embedding(frame, (10, 100, 100, 20))
    np.testing.assert_array_equal(embedding, basis[0])
    assert engine.extract_calls == 1


def test_fast_live_engine_uses_yunet_crops_and_aligned_embedding(monkeypatch, tmp_path):
    basis = _basis()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    detector = FakeYuNetDetector([
        _base_row(),
        _base_row(x=200.0, y=100.0, width=40.0, height=40.0, score=0.50),
    ])
    engine = CroppingFakeEngine(
        boxes=[], embeddings=[], crop_embeddings=[basis[0], basis[0]]
    )
    model_path = tmp_path / "yunet.onnx"
    model_path.write_bytes(b"fake")
    fast = FastLiveEngine(engine, yunet_model_path=model_path)
    created = {}

    def create_detector(path):
        created["path"] = path
        return detector

    monkeypatch.setattr(fast, "_create_detector", create_detector)

    locations = fast.detect_faces(frame)

    # The low-confidence row is dropped; the remaining box is clamped ints.
    assert locations == [(20, 100, 100, 40)]
    assert detector.input_sizes == [(320, 240)]
    assert created["path"] == model_path
    assert fast.detector_backend == "yunet"

    embedding = fast.extract_face_embedding(frame, locations[0])
    np.testing.assert_array_equal(embedding, basis[0])
    # One probe extraction during automatic warmup, one for the live face.
    assert engine.crop_calls == 2
    assert engine.crop_shapes == [(112, 112, 3), (112, 112, 3)]
    assert engine.crop_box_sizes == [(112, 112), (60, 80)]


def test_fast_live_engine_falls_back_when_yunet_is_missing_or_fails(monkeypatch, tmp_path):
    basis = _basis()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    engine = CroppingFakeEngine(
        boxes=[(10, 100, 100, 20)],
        embeddings=[basis[0]],
        crop_embeddings=[basis[0]],
    )
    monkeypatch.setattr(live_pipeline, "discover_yunet_model_path", lambda: None)
    fast = FastLiveEngine(engine)
    assert fast.detect_faces(frame) == [(10, 100, 100, 20)]
    assert fast.detector_backend == "engine"
    assert engine.detect_calls == 1

    class BrokenDetector:
        def setInputSize(self, size):
            pass

        def detect(self, image):
            raise RuntimeError("detector broken")

    broken_engine = CroppingFakeEngine(
        boxes=[(12, 102, 102, 22)],
        embeddings=[basis[0]],
        crop_embeddings=[basis[0]],
    )
    model_path = tmp_path / "yunet.onnx"
    model_path.write_bytes(b"fake")
    broken = FastLiveEngine(broken_engine, yunet_model_path=model_path)
    monkeypatch.setattr(broken, "_create_detector", lambda path: BrokenDetector())
    assert broken.detect_faces(frame) == [(12, 102, 102, 22)]
    assert broken_engine.detect_calls == 1


def test_fast_live_engine_warmup_runs_once_and_warms_search(monkeypatch, tmp_path):
    basis = _basis()
    engine = CroppingFakeEngine(boxes=[], embeddings=[], crop_embeddings=[basis[0]])
    detector = FakeYuNetDetector([])
    model_path = tmp_path / "yunet.onnx"
    model_path.write_bytes(b"fake")
    fast = FastLiveEngine(engine, yunet_model_path=model_path)
    created = []

    def create_detector(path):
        created.append(path)
        return detector

    monkeypatch.setattr(fast, "_create_detector", create_detector)

    assert fast.warmup() is True
    assert fast.warmup() is True
    assert len(created) == 1
    assert engine.crop_calls == 1

    calls = []

    class FakeStore:
        def __init__(self, compatible=True):
            self.compatible = compatible

        def get_embedding_pipeline_status(self):
            return {"compatible": self.compatible}

        def search_similar_faces(self, embedding, n_results=10, min_similarity=0.4):
            calls.append((np.asarray(embedding).shape, n_results, min_similarity))
            return []

    fast.warmup_search(FakeStore())
    assert calls == [((512,), 1, pytest.approx(1.01))]
    fast.warmup_search(FakeStore(compatible=False))
    assert len(calls) == 1


def test_fast_live_engine_analyze_matches_stored_name(monkeypatch, tmp_path):
    basis = _basis()
    store = _make_store(
        tmp_path,
        faces={"A0": basis[0]},
        named={"A0": ("person-anna", "Anna", "Test")},
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    engine = CroppingFakeEngine(
        boxes=[], embeddings=[], crop_embeddings=[basis[0], basis[0]]
    )
    detector = FakeYuNetDetector([_base_row()])
    model_path = tmp_path / "yunet.onnx"
    model_path.write_bytes(b"fake")
    fast = FastLiveEngine(engine, yunet_model_path=model_path)
    monkeypatch.setattr(fast, "_create_detector", lambda path: detector)

    result = analyze_live_frame(
        frame, fast, store, threshold=0.60, ambiguity_margin=0.05
    )

    assert result["error"] is None
    face = result["faces"][0]
    assert face["status"] == "named"
    assert face["name"] == "Anna Test"
    assert face["similarity"] == pytest.approx(1.0, abs=1e-3)


def test_live_stream_server_round_trip_names_stored_person(tmp_path):
    basis = _basis()
    store = _make_store(
        tmp_path,
        faces={"A0": basis[0]},
        named={"A0": ("person-anna", "Anna", "Test")},
    )
    engine = FakeEngine(boxes=[(10, 100, 100, 20)], embeddings=[basis[0]])
    server = LiveCameraServer()
    try:
        port = server.ensure_started()
        assert port
        token = new_live_session_token()
        server.register_session(
            token,
            engine=engine,
            store=store,
            threshold=0.60,
            ambiguity_margin=0.05,
            enabled=True,
        )

        replies = asyncio.run(_stream_round_trip(
            int(port),
            token,
            [
                encode_frame_message(3, _jpeg_bytes(320, 240)),
                encode_frame_message(4, b"not a jpeg"),
            ],
        ))

        named, invalid = replies
        assert named["frame_id"] == 3
        assert named["width"] == 320
        assert named["height"] == 240
        assert named["error"] is None
        assert named["faces"][0]["status"] == "named"
        assert named["faces"][0]["name"] == "Anna Test"
        assert named["faces"][0]["box"] == pytest.approx(
            [20 / 320, 10 / 240, 100 / 320, 100 / 240], abs=1e-5
        )
        assert invalid["frame_id"] == 4
        assert invalid["error"] == "invalid_frame"
        assert invalid["faces"] == []
        assert engine.detect_calls == 1
    finally:
        server.stop()


def test_live_stream_server_rejects_unknown_session():
    from websockets.exceptions import ConnectionClosed

    server = LiveCameraServer()
    try:
        port = server.ensure_started()
        assert port

        async def run():
            from websockets.asyncio.client import connect

            async with connect(
                f"ws://127.0.0.1:{port}/live/unknown-token",
                open_timeout=10,
            ) as websocket:
                with pytest.raises(ConnectionClosed) as excinfo:
                    await asyncio.wait_for(websocket.recv(), timeout=5)
                return excinfo.value

        error = asyncio.run(run())
        assert error.rcvd is not None
        assert error.rcvd.code == 4404
    finally:
        server.stop()


def test_live_stream_token_path_parsing():
    assert LiveCameraServer._token_from_path("/live/abc123") == "abc123"
    assert LiveCameraServer._token_from_path("/live/abc123?x=1") == "abc123"
    assert LiveCameraServer._token_from_path("/live/") is None
    assert LiveCameraServer._token_from_path("/other/abc") is None
    assert LiveCameraServer._token_from_path("") is None


def test_live_stream_server_uses_configured_bind_port(monkeypatch):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    monkeypatch.setenv("FACE_LIVE_CAMERA_HOST", "127.0.0.1")
    monkeypatch.setenv("FACE_LIVE_CAMERA_PORT", str(port))
    server = LiveCameraServer()
    try:
        assert server.ensure_started() == port
    finally:
        server.stop()


def test_live_camera_component_times_out_a_hung_websocket_connection():
    component = (PROJECT_ROOT / "app_pages/live_camera_component/index.html").read_text()

    assert "CONNECT_TIMEOUT_MS" in component
    assert "socketConnectingSince" in component
    assert "Date.now() - socketConnectingSince <= CONNECT_TIMEOUT_MS" in component
    assert "ws.close()" in component


def test_live_camera_component_uses_same_origin_websocket_for_https_domains():
    component = (PROJECT_ROOT / "app_pages/live_camera_component/index.html").read_text()
    stream_url = component.split("function streamUrl() {", 1)[1].split(
        "function handleStreamMessage", 1
    )[0]

    assert 'window.location.protocol === "https:"' in stream_url
    assert 'window.location.host +' in stream_url
    assert '"/live/"' in stream_url
    assert "String(args.stream_port)" in stream_url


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
    token = at.session_state["live_camera_session_token"]
    server = get_live_camera_server()
    assert server.port or server.ensure_started()
    session = server.get_session(str(token))
    assert session is not None
    assert session.enabled is True


def test_live_camera_page_streams_stored_name_for_camera_frame(seeded_data):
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
    at.run()
    assert not at.exception, [str(element.value) for element in at.exception]

    token = str(at.session_state["live_camera_session_token"])
    server = get_live_camera_server()
    port = server.port or server.ensure_started()
    assert port

    replies = asyncio.run(_stream_round_trip(
        int(port),
        token,
        [encode_frame_message(1, _jpeg_bytes(320, 240))],
    ))
    reply = replies[0]
    assert reply["faces"][0]["status"] == "named"
    assert reply["faces"][0]["name"] == "Erika Mustermann"
    assert reply["faces"][0]["similarity"] == pytest.approx(1.0, abs=1e-3)

    toggle = next(
        element for element in at.toggle
        if element.label == "Live name recognition"
    )
    toggle.set_value(False).run()
    assert not at.exception, [str(element.value) for element in at.exception]
    captions = " ".join(str(element.value) for element in at.caption)
    assert "Live name recognition is turned off" in captions, captions
    session = server.get_session(token)
    assert session is not None
    assert session.enabled is False
