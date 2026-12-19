"""Tests for per-face quality assessment."""
from __future__ import annotations

import json

import numpy as np
import pytest

from face_core.face_quality import assess_face_quality, quality_weight


def _pattern(size: int = 128) -> np.ndarray:
    rng = np.random.default_rng(11)
    image = np.full((size, size, 3), 120, dtype=np.uint8)
    # High-contrast random texture -> sharp image.
    image[16:size - 16, 16:size - 16] = rng.integers(0, 255, (size - 32, size - 32, 3), dtype=np.uint8)
    return image


def test_sharp_large_face_scores_higher_than_blurry_small_face():
    sharp = _pattern(160)
    import cv2

    blurry = cv2.GaussianBlur(sharp, (31, 31), 0)
    blurry_small = cv2.resize(blurry, (28, 28))
    sharp_profile = assess_face_quality(sharp, detection_confidence=0.95)
    blurry_profile = assess_face_quality(blurry_small, detection_confidence=0.65)

    assert 0.0 <= sharp_profile["quality_score"] <= 1.0
    assert sharp_profile["quality_score"] > blurry_profile["quality_score"]
    assert sharp_profile["sharpness"] > blurry_profile["sharpness"]
    assert sharp_profile["size_score"] > blurry_profile["size_score"]
    assert "blurry" in blurry_profile["flags"]
    assert "small" in blurry_profile["flags"]
    json.dumps(sharp_profile)  # must be JSON-serializable for metadata/logging


def test_dark_and_bright_faces_are_flagged():
    dark = np.full((100, 100, 3), 5, dtype=np.uint8)
    bright = np.full((100, 100, 3), 250, dtype=np.uint8)
    assert "dark" in assess_face_quality(dark)["flags"]
    assert "bright" in assess_face_quality(bright)["flags"]
    assert "low_contrast" in assess_face_quality(dark)["flags"]


def test_quality_is_not_a_detection_confidence_copy():
    image = _pattern(128)
    low_conf = assess_face_quality(image, detection_confidence=0.1)
    high_conf = assess_face_quality(image, detection_confidence=1.0)
    assert low_conf["quality_score"] != low_conf["detection_confidence"]
    assert high_conf["quality_score"] >= low_conf["quality_score"]
    # Missing crop returns a safe empty profile.
    missing = assess_face_quality(None)
    assert missing["quality_score"] == 0.0
    assert "missing_crop" in missing["flags"]


def test_quality_weight_is_safe_and_bounded():
    assert quality_weight(0.8) == 0.8
    assert quality_weight(None) == 1.0
    assert quality_weight("bad") == 1.0
    assert quality_weight(-1.0) == 0.1
    assert quality_weight(5.0) == 1.0


def test_store_quality_summary_keeps_old_unscored_rows(tmp_path):
    from face_core.vector_store import FaceVectorStore

    store = FaceVectorStore(
        db_path=str(tmp_path / "face-vectors"),
        collection_name="quality-test",
    )
    embedding = np.ones(8, dtype=np.float32)
    store.add_face_embedding("good", embedding, {
        "face_id": "good",
        "image_path": "/synthetic/good.jpg",
        "quality_score": 0.9,
    })
    store.add_face_embedding("low", embedding, {
        "face_id": "low",
        "image_path": "/synthetic/low.jpg",
        "quality_score": 0.2,
        "quality_flags": "blurry,small",
    })
    store.add_face_embedding("old", embedding, {
        "face_id": "old",
        "image_path": "/synthetic/old.jpg",
    })

    summary = store.get_quality_summary()

    assert summary["total_faces"] == 3
    assert summary["scored_faces"] == 2
    assert summary["unscored_faces"] == 1
    assert summary["low_quality_faces"] == 1
    assert summary["average_quality"] == pytest.approx(0.55)
    assert summary["flag_counts"] == {"blurry": 1, "small": 1}


def test_quality_backfill_is_resumable_and_skips_missing_images(tmp_path):
    from PIL import Image

    from face_core.quality_backfill import backfill_quality_metadata
    from face_core.vector_store import FaceVectorStore

    store = FaceVectorStore(
        db_path=str(tmp_path / "face-vectors"),
        collection_name="backfill-test",
    )
    image_path = tmp_path / "face.jpg"
    image = np.full((200, 200, 3), 120, dtype=np.uint8)
    image[20:180, 20:180] = _pattern(160)
    Image.fromarray(image).save(image_path)
    embedding = np.ones(8, dtype=np.float32)
    store.add_face_embedding("score_me", embedding, {
        "face_id": "score_me",
        "image_path": str(image_path),
        "location": "20,180,180,20",
    })

    result = backfill_quality_metadata(store, limit=1)

    assert result["updated_faces"] == 1
    assert result["unscored_faces"] == 1
    assert result["remaining_unscored"] == 0
    scored = store.get_face_by_id("score_me")["metadata"]
    assert 0.0 <= scored["quality_score"] <= 1.0
    assert "quality_flags" in scored

    # Already scored rows are skipped on a repeated run.
    second = backfill_quality_metadata(store)
    assert second["updated_faces"] == 0
    assert second["unscored_faces"] == 0

    store.add_face_embedding("missing", embedding, {
        "face_id": "missing",
        "image_path": str(tmp_path / "gone.jpg"),
        "location": "20,180,180,20",
    })
    third = backfill_quality_metadata(store)
    assert third["updated_faces"] == 0
    assert third["skipped_missing_image"] == 1
    assert third["remaining_unscored"] == 0
