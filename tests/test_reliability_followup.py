"""Tests for search paging, resumable optimization, API limits and error codes."""
from __future__ import annotations

import time

import numpy as np
import pytest

from face_core.cluster_optimization_job import (
    ClusterOptimizationJobManager,
    load_checkpoint,
)
from face_core.vector_store import FaceDeletionError, FaceVectorStore
from face_service import FaceService, FaceServiceConfig
from face_service.errors import PathNotAllowedError, UploadTooLargeError


def _unit(index: int, size: int = 16) -> np.ndarray:
    vector = np.zeros(size, dtype=np.float32)
    vector[index % size] = 1.0
    return vector


def _make_store(tmp_path):
    return FaceVectorStore(
        db_path=str(tmp_path / "vectors"),
        collection_name="reliability_followup",
    )


def test_search_page_has_pagination_and_completeness_metadata(tmp_path):
    store = _make_store(tmp_path)
    query = _unit(0)
    for index in range(6):
        face_id = f"face-{index}"
        # All vectors are close to the query but with descending similarity.
        blend = 0.95 - index * 0.03
        vector = query * blend + _unit(index + 1) * float(np.sqrt(max(0.0, 1 - blend * blend)))
        assert store.add_face_embedding(
            face_id,
            vector,
            {
                "face_id": face_id,
                "image_path": f"/photos/{face_id}.jpg",
                "location": "1,2,3,4",
            },
        )

    first = store.search_similar_faces_page(
        query, n_results=2, min_similarity=0.5, offset=0
    )
    assert len(first["faces"]) == 2
    assert first["offset"] == 0 and first["limit"] == 2
    assert first["has_more"] is True
    assert first["complete"] is True
    assert first["candidate_cap_reached"] is False
    assert first["collection_size"] == 6
    assert first["scanned_candidates"] == 6

    second = store.search_similar_faces_page(
        query, n_results=2, min_similarity=0.5, offset=2
    )
    ids_first = [row["face_id"] for row in first["faces"]]
    ids_second = [row["face_id"] for row in second["faces"]]
    assert set(ids_first).isdisjoint(ids_second)
    assert first["faces"][-1]["similarity"] >= second["faces"][0]["similarity"]

    last = store.search_similar_faces_page(
        query, n_results=4, min_similarity=0.5, offset=4
    )
    assert last["returned"] == 2
    assert last["has_more"] is False

    # A small candidate cap is reported, never silently treated as complete.
    capped = store.search_similar_faces_page(
        query, n_results=1, min_similarity=0.5, offset=0, max_candidates=2
    )
    assert capped["candidate_cap_reached"] is True
    assert capped["complete"] is False
    assert capped["scanned_candidates"] == 2
    assert capped["has_more"] is True

    # The existing list API still works with the same paging options.
    rows = store.search_similar_faces(
        query, n_results=2, min_similarity=0.5, offset=2
    )
    assert [row["face_id"] for row in rows] == ids_second


def test_prune_missing_faces_reports_storage_failure(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    face_id = "stale-0"
    assert store.add_face_embedding(
        face_id,
        _unit(0),
        {"face_id": face_id, "image_path": "/definitely/missing/stale.jpg", "location": "1,2,3,4"},
    )
    original_delete = store.collection.delete

    def failing_delete(*args, **kwargs):
        raise RuntimeError("vector store unavailable")

    monkeypatch.setattr(store.collection, "delete", failing_delete)
    with pytest.raises(FaceDeletionError) as caught:
        store.prune_missing_faces()
    assert face_id in caught.value.remaining_ids

    monkeypatch.setattr(store.collection, "delete", original_delete)
    assert store.prune_missing_faces() == 1
    assert store.collection.count() == 0


class _ChunkedStore:
    def __init__(self, tmp_path, total: int = 3):
        self.db_path = str(tmp_path / "vectors")
        self.total = total
        self.calls: list[dict] = []

    def optimize_clusters(
        self,
        *,
        policy=None,
        apply_auto=False,
        apply_unassigned=False,
        reevaluate_unassigned=True,
        progress_callback=None,
        cancel_event=None,
        action_callback=None,
        candidate_state=None,
        candidate_max_lookups=None,
    ):
        state = dict(candidate_state or {})
        self.calls.append(
            {
                "state": dict(state),
                "max_lookups": candidate_max_lookups,
            }
        )
        lookups = int(state.get("lookups_done") or 0) + 1
        state.update(
            {
                "lookups_done": lookups,
                "total_lookups": self.total,
                "completed": lookups >= self.total,
                "pairs": [],
            }
        )
        if progress_callback:
            progress_callback(lookups, self.total)
        return {
            "success": True,
            "cancelled": False,
            "summary": {"candidate_scan_complete": bool(state["completed"])},
            "report": {"merge_proposals": [], "outlier_proposals": []},
            "applied_actions": [],
            "candidate_state": state,
            "candidate_complete": bool(state["completed"]),
            "unassigned_reevaluation": None,
        }


def _wait_for(manager, store, states=("done", "failed", "cancelled"), timeout=5.0):
    deadline = time.time() + timeout
    status = None
    while time.time() < deadline:
        status = manager.status(store)
        if status and status.get("state") in states:
            return status
        time.sleep(0.01)
    return status


def test_cluster_job_persists_and_resumes_candidate_state(tmp_path):
    store = _ChunkedStore(tmp_path, total=3)
    manager = ClusterOptimizationJobManager()
    manager.start(store, apply_auto=True)

    status = _wait_for(manager, store)
    assert status is not None and status["state"] == "done"
    assert [call["state"].get("lookups_done", 0) for call in store.calls] == [0, 1, 2]
    assert all(call["max_lookups"] for call in store.calls)
    assert status["candidate_scan_complete"] is True
    assert status["candidate_lookups_done"] == 3
    checkpoint = load_checkpoint(store)
    assert checkpoint["completed"] is True
    assert checkpoint["candidate_state"]["lookups_done"] == 3


def test_cluster_job_late_cancel_keeps_completed_state(tmp_path):
    store = _ChunkedStore(tmp_path, total=1)
    manager = ClusterOptimizationJobManager()

    def runner(**kwargs):
        # Simulate a cancel request that arrives after the final chunk has
        # already been processed but before the job stores its terminal state.
        manager.cancel(store)
        return {
            "success": True,
            "cancelled": False,
            "summary": {},
            "candidate_state": {
                "lookups_done": 1,
                "total_lookups": 1,
                "completed": True,
                "pairs": [],
            },
        }

    manager.start(store, apply_auto=False, runner=runner)
    status = _wait_for(manager, store)
    assert status is not None and status["state"] == "done"
    checkpoint = load_checkpoint(store)
    assert checkpoint["completed"] is True
    assert checkpoint["candidate_state"]["completed"] is True


def test_cluster_job_resumes_candidate_state_after_cancellation(tmp_path):
    store = _ChunkedStore(tmp_path, total=3)
    manager = ClusterOptimizationJobManager()
    job = manager.start(store, apply_auto=False)
    job.cancel()
    status = _wait_for(manager, store)
    assert status is not None and status["state"] in {"cancelled", "done"}
    checkpoint = load_checkpoint(store)
    if status["state"] == "cancelled":
        assert checkpoint["completed"] is False
        assert checkpoint["candidate_state"]["completed"] is False
        resumed_store = _ChunkedStore(tmp_path, total=3)
        # Keep the same database path so the checkpoint is reused.
        resumed_store.db_path = store.db_path
        resume_manager = ClusterOptimizationJobManager()
        resume_manager.start(resumed_store, apply_auto=False, resume=True)
        resumed_status = _wait_for(resume_manager, resumed_store)
        assert resumed_status is not None and resumed_status["state"] == "done"
        first_state = resumed_store.calls[0]["state"]
        assert int(first_state.get("lookups_done") or 0) >= 1
    else:  # job finished before cancellation reached it
        assert checkpoint["completed"] is True


# -- service and HTTP behaviour ------------------------------------------------


def test_service_path_allowlist_and_upload_limit(tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"x")
    svc = FaceService(
        FaceServiceConfig(
            data_dir=tmp_path / "data",
            max_image_bytes=10,
            allowed_roots=(allowed,),
        )
    )
    with pytest.raises(PathNotAllowedError) as caught:
        svc.index_image(outside)
    assert caught.value.code == "path_not_allowed"
    with pytest.raises(UploadTooLargeError):
        svc.index_image_bytes(b"x" * 11, filename="big.jpg")


def test_http_upload_limit_path_guard_and_structured_errors(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from face_service.http_api import create_app

    class FakeEngine:
        primary_model = "Buffalo_L"

        def detect_faces(self, image):
            return [(10, 110, 110, 10)]

        def extract_face_embedding(self, image, box):
            return [0.1, 0.2]

    class FakeStore:
        def get_face_by_id(self, face_id):
            return None

        def search_similar_faces(self, embedding, n_results=10, min_similarity=0.4):
            return [
                {
                    "face_id": f"face-{index}",
                    "similarity": 0.9 - index * 0.1,
                    "metadata": {"image_path": f"/p/{index}.jpg"},
                }
                for index in range(4)
            ][:n_results]

    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"x" * 200)
    svc = FaceService(
        FaceServiceConfig(
            data_dir=tmp_path / "data",
            max_image_bytes=32,
            allowed_roots=(allowed,),
        ),
        engine=FakeEngine(),
        store=FakeStore(),
    )
    http = TestClient(create_app(svc))

    too_large = http.post(
        "/search/image",
        files={"file": ("big.png", b"x" * 64, "image/png")},
    )
    assert too_large.status_code == 413
    assert too_large.json()["detail"]["code"] == "upload_too_large"

    denied = http.post("/index/images", json={"paths": [str(outside)]})
    assert denied.status_code == 403
    assert denied.json()["detail"]["code"] == "path_not_allowed"

    missing = http.get("/faces/unknown-id")
    assert missing.status_code == 404
    assert missing.json()["detail"]["code"] == "not_found"

    # Search pages expose offset/limit/has_more/completeness metadata.
    page = http.post(
        "/search/embedding",
        json={"embedding": [0.1, 0.2], "limit": 2, "offset": 1, "min_similarity": 0.4},
    )
    assert page.status_code == 200, page.text
    payload = page.json()
    assert [hit["face_id"] for hit in payload["hits"]] == ["face-1", "face-2"]
    assert payload["page"]["offset"] == 1
    assert payload["page"]["limit"] == 2
    assert payload["page"]["returned"] == 2
    assert payload["page"]["has_more"] is True
