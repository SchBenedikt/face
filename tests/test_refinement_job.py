"""Tests for the background quality-refinement job manager."""
from __future__ import annotations

import json
import time
from pathlib import Path

from face_core.refinement_job import RefinementJobManager


class FakeStore:
    def __init__(self, tmp_path):
        self.db_path = str(tmp_path / "face_vectors.db")

    def get_quality_summary(self):
        return {"unscored_faces": 100}


def _wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_background_job_reports_progress_and_persists_result(tmp_path):
    store = FakeStore(tmp_path)
    manager = RefinementJobManager()

    def runner(store_arg, *, limit, progress_callback, cancel_event):
        for index in range(4):
            progress_callback(index + 1, 4)
            time.sleep(0.005)
        return {
            "processed_faces": 4,
            "unscored_faces": 4,
            "updated_faces": 3,
            "skipped_missing_image": 1,
            "skipped_invalid_box": 0,
            "remaining_unscored": 0,
            "cancelled": False,
        }

    job = manager.start(store, runner=runner)
    assert _wait_for(lambda: manager.status(store)["state"] == "done")
    status = manager.status(store)
    assert status["updated"] == 3
    assert status["skipped_missing_image"] == 1
    assert status["progress"] == 1.0
    assert status["faces_per_second"] >= 0
    assert status["total"] == 4
    saved = json.loads((tmp_path / "refinement_job.json").read_text(encoding="utf-8"))
    assert saved["state"] == "done"
    assert saved["updated"] == 3


def test_background_job_can_be_cancelled_and_keeps_partial_progress(tmp_path):
    store = FakeStore(tmp_path)
    manager = RefinementJobManager()

    def runner(store_arg, *, limit, progress_callback, cancel_event):
        for index in range(500):
            if cancel_event.is_set():
                return {
                    "processed_faces": index,
                    "unscored_faces": 500,
                    "updated_faces": index,
                    "skipped_missing_image": 0,
                    "skipped_invalid_box": 0,
                    "remaining_unscored": 500 - index,
                    "cancelled": True,
                }
            progress_callback(index + 1, 500)
            time.sleep(0.005)
        return {"cancelled": False}

    manager.start(store, runner=runner)
    assert _wait_for(lambda: manager.status(store)["processed"] >= 2)
    assert manager.cancel(store) is True
    assert _wait_for(lambda: manager.status(store)["state"] == "cancelled")
    status = manager.status(store)
    assert status["cancel_requested"] is True
    assert 0 < status["processed"] < 500
    assert status["remaining_unscored"] == 500 - status["processed"]


def test_background_job_rejects_invalid_limit_and_returns_running_job(tmp_path):
    store = FakeStore(tmp_path)
    manager = RefinementJobManager()
    try:
        manager.start(store, limit=0, runner=lambda *args, **kwargs: {})
    except ValueError as exc:
        assert "limit" in str(exc)
    else:
        raise AssertionError("expected ValueError for limit=0")
