"""Unit tests for the optional SCRFD ONNX adapter (no model weights needed)."""
from __future__ import annotations

import numpy as np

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
