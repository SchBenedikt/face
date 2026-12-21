"""Unit tests for the optional SCRFD ONNX adapter (no model weights needed)."""
from __future__ import annotations

import numpy as np
import pytest

from face_core.scrfd_detector import (
    SCRFDDetector,
    _decode_scrfd_outputs,
    _letterbox,
    align_crop_with_landmarks,
    nms_indices,
)


def _outputs_for_stride(input_size: int, score_value: float = 0.9):
    outputs = []
    for stride in (8, 16, 32):
        feature = input_size // stride
        count = feature * feature * 2
        scores = np.zeros((1, count, 1), dtype=np.float32)
        bbox = np.zeros((1, count, 4), dtype=np.float32)
        kps = np.zeros((1, count, 10), dtype=np.float32)
        # Put one confident anchor far from the origin.
        target = count - 1
        scores[0, target, 0] = score_value if stride == 8 else 0.1
        bbox[0, target] = [1.0, 1.0, 1.0, 1.0]
        kps[0, target] = [0.0, 0.0, 1.0, 0.0, 0.5, 0.5, 0.2, 0.8, 0.8, 0.8]
        outputs.extend([scores, bbox, kps])
    return outputs


def test_letterbox_mapping_and_alignment():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    canvas, scale, pad_x, pad_y = _letterbox(image, 640)
    assert canvas.shape == (640, 640, 3)
    assert scale == 3.2
    assert pad_y > 0 and pad_x == 0
    landmarks = [(40, 50), (80, 50), (60, 70), (45, 90), (75, 90)]
    crop = align_crop_with_landmarks(image, landmarks)
    assert crop is not None and crop.shape == (112, 112, 3)


def test_decode_and_nms_keep_distinct_nearby_faces():
    outputs = _outputs_for_stride(64)
    boxes, scores, keypoints = _decode_scrfd_outputs(outputs, 64)
    assert boxes.shape[1] == 4 and keypoints.shape[1:] == (5, 2)
    confident = scores >= 0.5
    assert confident.sum() == 1
    # Two touching but distinct boxes must not suppress each other.
    test_boxes = np.array([
        [10, 10, 50, 50],
        [55, 10, 95, 50],
        [11, 11, 51, 51],
    ], dtype=np.float32)
    test_scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    kept = nms_indices(test_boxes, test_scores, 0.4)
    assert sorted(kept) == [0, 1]


def test_scrfd_detector_runs_with_injected_session_and_reports_status():
    class FakeInput:
        name = "input.1"
        shape = [1, 3, 64, 64]

    class FakeSession:
        def get_inputs(self):
            return [FakeInput()]

        def run(self, _outputs, feed):
            blob = next(iter(feed.values()))
            assert blob.shape == (1, 3, 64, 64)
            return _outputs_for_stride(64)

    detector = SCRFDDetector(session=FakeSession(), input_size=64)
    assert detector.available() is True
    assert detector.status()["available"] is True
    image = np.zeros((128, 64, 3), dtype=np.uint8)
    found = detector.detect(image, min_confidence=0.5)
    assert len(found) == 1
    top, right, bottom, left = found[0].location
    assert 0 <= top < bottom <= 128
    assert 0 <= left < right <= 64
    assert found[0].landmarks is not None and len(found[0].landmarks) == 5


def test_scrfd_without_weights_reports_unavailable_without_crashing(monkeypatch):
    monkeypatch.delenv("FACE_SCRFD_MODEL_PATH", raising=False)
    detector = SCRFDDetector(model_path="/nonexistent/scrfd.onnx")
    assert detector.available() is False
    assert detector.status()["available"] is False
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    assert detector.detect(image) == []


def test_decode_supports_insightface_grouped_output_layout():
    """buffalo_l det_10g emits 3 scores, 3 bboxes, 3 keypoint tensors."""
    interleaved = _outputs_for_stride(64)
    scores = interleaved[0::3]
    bboxes = interleaved[1::3]
    keypoints = interleaved[2::3]
    grouped = scores + bboxes + keypoints
    boxes_a, scores_a, _ = _decode_scrfd_outputs(interleaved, 64)
    boxes_b, scores_b, _ = _decode_scrfd_outputs(grouped, 64)
    assert np.allclose(boxes_a, boxes_b)
    assert np.allclose(scores_a, scores_b)
    assert (scores_b >= 0.5).sum() == 1


def test_scrfd_detect_accepts_dynamic_input_size_and_maps_boxes():
    class FakeInput:
        name = "input.1"
        shape = [1, 3, "?", "?"]

    class FakeSession:
        input_shape = None

        def get_inputs(self):
            return [FakeInput()]

        def run(self, _outputs, feed):
            blob = next(iter(feed.values()))
            FakeSession.input_shape = blob.shape
            # Return outputs matching the actual input size with one confident box.
            return _outputs_for_stride(blob.shape[2], score_value=0.9)

    detector = SCRFDDetector(session=FakeSession(), input_size=640)
    image = np.zeros((112, 112, 3), dtype=np.uint8)
    found = detector.detect(image, min_confidence=0.5, input_size=320)
    assert FakeSession.input_shape == (1, 3, 320, 320)
    assert len(found) == 1
    assert found[0].confidence == pytest.approx(0.9, abs=1e-6)
    top, right, bottom, left = found[0].location
    assert 0 <= top < bottom <= 112
    assert 0 <= left < right <= 112
    # The synthetic box spans 16 model pixels (2 * stride 8) and is clipped
    # at the 112 px image border after mapping back from the 320 px input.
    assert bottom - top == pytest.approx(112 / 320 * 16, abs=1.5)


def test_scrfd_model_auto_discovery_from_insightface_home(monkeypatch, tmp_path):
    model_dir = tmp_path / "models" / "buffalo_l"
    model_dir.mkdir(parents=True)
    model = model_dir / "det_10g.onnx"
    model.write_bytes(b"not-a-real-model")
    monkeypatch.delenv("FACE_SCRFD_MODEL_PATH", raising=False)
    monkeypatch.setenv("INSIGHTFACE_HOME", str(tmp_path))
    from face_core.scrfd_detector import discover_scrfd_model_path

    assert discover_scrfd_model_path() == model
    detector = SCRFDDetector()
    assert detector.model_path == model


def test_scrfd_static_input_size_ignores_override():
    class FakeInput:
        name = "input.1"
        shape = [1, 3, 64, 64]

    class FakeSession:
        seen = None

        def get_inputs(self):
            return [FakeInput()]

        def run(self, _outputs, feed):
            FakeSession.seen = next(iter(feed.values())).shape
            return _outputs_for_stride(64)

    detector = SCRFDDetector(session=FakeSession(), input_size=64)
    detector.detect(np.zeros((64, 64, 3), dtype=np.uint8), input_size=320)
    assert FakeSession.seen == (1, 3, 64, 64)
