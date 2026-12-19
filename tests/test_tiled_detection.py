"""Tests for adaptive tiled small-face detection."""
from __future__ import annotations

import numpy as np
import pytest

import face_core.face_recognition_engine as face_recognition_engine
from face_core.face_recognition_engine import (
    FaceRecognitionEngine,
    _box_iou,
    _merge_face_detections,
    _tile_ranges,
)


def test_tile_ranges_cover_the_whole_axis_with_overlap():
    ranges = _tile_ranges(1600, 768, 192)
    assert ranges[0][0] == 0
    assert ranges[-1][1] == 1600
    assert all(end - start == 768 for start, end in ranges)
    for (_, previous_end), (next_start, _) in zip(ranges, ranges[1:]):
        assert next_start < previous_end
    assert _tile_ranges(500, 768, 192) == [(0, 500)]


def test_merge_face_detections_drops_overlapping_tiles():
    crop = np.zeros((20, 20, 3), dtype=np.uint8)
    primary = [((10, 60, 60, 10), crop, 0.8)]
    duplicate = [((12, 61, 61, 12), crop, 0.95)]
    separate = [((200, 260, 260, 200), crop, 0.9)]
    merged = _merge_face_detections(primary, duplicate + separate)
    assert len(merged) == 2
    assert merged[0][2] == pytest.approx(0.95)
    assert merged[1][0] == (200, 260, 260, 200)
    assert _box_iou((0, 10, 10, 0), (20, 30, 30, 20)) == 0.0


def test_large_image_without_full_frame_face_uses_tiled_fallback(monkeypatch):
    engine = FaceRecognitionEngine()
    engine.tiled_detection = "auto"
    image = np.zeros((1200, 1600, 3), dtype=np.uint8)
    image[700:720, 1000:1020] = 255
    crop = np.full((60, 60, 3), 128, dtype=np.uint8)

    class FakeDeepFace:
        @staticmethod
        def extract_faces(**kwargs):
            tile = np.asarray(kwargs["img_path"])
            if tile.shape[:2] == image.shape[:2]:
                return []
            marker = np.argwhere(tile[..., 0] > 200)
            if marker.size == 0:
                return []
            local_y, local_x = (int(value) for value in marker.min(axis=0))
            return [{
                "facial_area": {
                    "x": max(0, local_x - 30),
                    "y": max(0, local_y - 30),
                    "w": 60,
                    "h": 60,
                },
                "confidence": 0.9,
                "face": crop,
            }]

    monkeypatch.setattr(face_recognition_engine, "DeepFace", FakeDeepFace)
    monkeypatch.setattr(face_recognition_engine, "face_recognition", None)

    locations = engine.detect_faces(image)
    assert locations == [(670, 1030, 730, 970)]
    scores = engine.detect_faces_with_scores(image)
    assert scores == [((670, 1030, 730, 970), pytest.approx(0.9))]
    cached_crop = engine.get_face_crop(image, locations[0])
    assert cached_crop is not None and cached_crop.shape == (60, 60, 3)

    engine.tiled_detection = "off"
    assert engine.detect_faces(image) == []
