from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def fast_process_module(monkeypatch, tmp_path):
    # fast_process configures a file logger at import time; keep its log out of
    # the shared repository while exercising the update decision helper.
    monkeypatch.chdir(tmp_path)
    from scripts import fast_process

    return fast_process


def test_update_keeps_old_faces_when_processing_failed(fast_process_module):
    result = {
        "image_path": "/images/portrait.jpg",
        "error": "Could not extract embeddings",
        "preserve_existing": True,
    }

    assert not fast_process_module._should_remove_existing_faces(result)


def test_update_removes_old_faces_after_successful_no_face_result(fast_process_module):
    result = {"image_path": "/images/portrait.jpg", "face_count": 0}

    assert fast_process_module._should_remove_existing_faces(result)


def test_update_removes_old_faces_for_unreadable_source(fast_process_module):
    result = {
        "image_path": "/images/broken.jpg",
        "error": "Failed to load image",
        "source_unreadable": True,
    }

    assert fast_process_module._should_remove_existing_faces(result)


def test_face_metadata_stores_landmarks_as_json(fast_process_module):
    face = {
        "face_id": "face-1",
        "location": [10, 20, 30, 40],
        "landmarks": [
            (35.5, 34.5),
            (57.0, 34.0),
            (48.0, 46.5),
            (39.5, 58.5),
            (55.5, 58.0),
        ],
        "detection_confidence": 0.9,
    }

    metadata = fast_process_module._face_metadata(face, "/images/a.jpg")

    assert isinstance(metadata["landmarks"], str)
    assert json.loads(metadata["landmarks"])[0] == [35.5, 34.5]
    assert metadata["location"] == "10,20,30,40"


def test_duplicate_content_images_are_indexed_once(fast_process_module, tmp_path):
    first = tmp_path / "a.jpg"
    second = tmp_path / "b.jpg"
    other = tmp_path / "c.jpg"
    first.write_bytes(b"same-image")
    second.write_bytes(b"same-image")
    other.write_bytes(b"other-image")

    kept, skipped = fast_process_module.filter_duplicate_images(
        [first, second, other], processed_paths={str(second)}
    )
    assert kept == [second, other]
    assert skipped == 1

    os.utime(first, (1_000, 1_000))
    os.utime(second, (2_000, 2_000))
    newest_kept, newest_skipped = fast_process_module.filter_duplicate_images(
        [first, second, other]
    )
    assert newest_kept == [second, other]
    assert newest_skipped == 1
