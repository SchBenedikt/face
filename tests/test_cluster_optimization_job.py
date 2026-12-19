"""Tests for the background cluster-optimization job, checkpoint and rollback."""
from __future__ import annotations

import time

from face_core.cluster_optimization_job import (
    ClusterOptimizationJobManager,
    CHECKPOINT_FILENAME,
    JOB_STATUS_FILENAME,
    REPORT_FILENAME,
    load_checkpoint,
    load_last_report,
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


def test_job_without_auto_applies_no_actions(tmp_path):
    store = FakeStore(tmp_path)
    manager = ClusterOptimizationJobManager()
    manager.start(store, apply_auto=False)

    status = _wait_for_state(manager, store)
    assert status["state"] == "done"
    assert status["actions_applied"] == 0
    assert load_checkpoint(store)["actions"] == []
    assert load_last_report(store)["report"]["merge_proposals"]
