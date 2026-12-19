"""Tests for the background cluster-optimization job, checkpoint and rollback."""
from __future__ import annotations

import time

from face_core.cluster_optimization_job import (
    ClusterOptimizationJobManager,
    ClusterOptimizationScheduler,
    CHECKPOINT_FILENAME,
    JOB_STATUS_FILENAME,
    REPORT_FILENAME,
    is_periodic_optimization_due,
    load_checkpoint,
    load_last_report,
    maybe_start_periodic_optimization,
)


class FakeStore:
    def __init__(self, tmp_path):
        self.db_path = str(tmp_path / "vectors")
        self.rolled_back = []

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
    ):
        if progress_callback:
            progress_callback(1, 2)
        action = {
            "type": "merge_persons",
            "source_person_id": "auto-b",
            "target_person_id": "auto-a",
            "merged_at": "2026-01-01T00:00:00",
            "merged_faces": 2,
            "similarity": 0.9,
            "reason": "high_confidence_duplicate_profile",
        }
        if apply_auto and action_callback:
            action_callback(action)
        if progress_callback:
            progress_callback(2, 2)
        return {
            "success": True,
            "cancelled": False,
            "summary": {
                "profiles": 2,
                "auto_merges_applied": 1 if apply_auto else 0,
                "merge_proposals": 1,
            },
            "applied_actions": [action] if apply_auto else [],
            "report": {"merge_proposals": [action], "outlier_proposals": []},
            "unassigned_reevaluation": None,
        }

    def rollback_cluster_optimization(self, actions, actor="local-user"):
        self.rolled_back.append((list(actions), actor))
        return {"success": True, "undone": len(actions), "skipped": 0, "errors": []}


def _wait_for_state(manager, store, wanted=("done", "failed", "cancelled"), timeout=5.0):
    deadline = time.time() + timeout
    status = None
    while time.time() < deadline:
        status = manager.status(store)
        if status and status.get("state") in wanted:
            return status
        time.sleep(0.01)
    return status


def test_background_optimization_reports_progress_checkpoint_and_rolls_back(tmp_path):
    store = FakeStore(tmp_path)
    manager = ClusterOptimizationJobManager()
    manager.start(store, apply_auto=True)

    status = _wait_for_state(manager, store)
    assert status is not None
    assert status["state"] == "done"
    assert status["actions_applied"] == 1
    assert status["progress"] == 1.0
    assert status["summary"]["auto_merges_applied"] == 1

    checkpoint = load_checkpoint(store)
    assert len(checkpoint["actions"]) == 1
    assert checkpoint["completed"] is True
    deadline = time.time() + 2.0
    while not (tmp_path / JOB_STATUS_FILENAME).is_file() and time.time() < deadline:
        time.sleep(0.01)
    assert (tmp_path / CHECKPOINT_FILENAME).is_file()
    assert (tmp_path / JOB_STATUS_FILENAME).is_file()
    report = load_last_report(store)
    assert report is not None
    assert report["summary"]["profiles"] == 2

    outcome = manager.rollback_last(store, actor="tester")
    assert outcome["success"] is True
    assert outcome["undone"] == 1
    assert store.rolled_back
    assert store.rolled_back[0][1] == "tester"
    assert load_checkpoint(store)["actions"] == []


def test_periodic_optimization_respects_interval_and_mode(tmp_path, monkeypatch):
    import face_core.settings_store as settings_store
    from face_core.cluster_optimization_job import cluster_optimization_jobs

    monkeypatch.setattr(settings_store.config, "DATA_DIR", tmp_path)
    store = FakeStore(tmp_path)
    manager = ClusterOptimizationJobManager()

    assert is_periodic_optimization_due(store, 1) is True
    assert maybe_start_periodic_optimization(
        store, mode="off", interval_hours=1, manager=manager
    ) is None

    job = maybe_start_periodic_optimization(
        store, mode="review", interval_hours=1, manager=manager
    )
    assert job is not None
    status = _wait_for_state(manager, store)
    assert status["state"] == "done"
    assert status["actions_applied"] == 0
    assert is_periodic_optimization_due(store, 1) is False
    assert is_periodic_optimization_due(store, 1, now=time.time() + 3601) is True
    assert maybe_start_periodic_optimization(
        store, mode="auto", interval_hours=1, manager=manager
    ) is None

    saved, errors = settings_store.save_settings({
        "cluster_optimization": "review",
        "cluster_optimization_interval_hours": 2,
    })
    assert saved, errors
    scheduler = ClusterOptimizationScheduler(check_interval_seconds=0.05)
    due_store = FakeStore(tmp_path / "scheduler")
    started = scheduler.tick(due_store)
    assert started is not None
    status = _wait_for_state(cluster_optimization_jobs, due_store)
    assert status["state"] == "done"


def test_job_without_auto_applies_no_actions(tmp_path):
    store = FakeStore(tmp_path)
    manager = ClusterOptimizationJobManager()
    manager.start(store, apply_auto=False)

    status = _wait_for_state(manager, store)
    assert status["state"] == "done"
    assert status["actions_applied"] == 0
    assert load_checkpoint(store)["actions"] == []
    assert load_last_report(store)["report"]["merge_proposals"]
