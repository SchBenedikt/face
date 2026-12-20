"""Background cluster-optimization job with checkpoints and rollback.

The job runs inside a daemon thread, reports progress, can be cancelled and
persists its state next to the vector index as JSON. Every automatic action
is appended to a checkpoint so the last optimization run can be rolled back.
No embeddings or images are written to these files.
"""
from __future__ import annotations

import inspect
import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

JOB_STATUS_FILENAME = "cluster_optimization_job.json"
CHECKPOINT_FILENAME = "cluster_optimization_checkpoint.json"
REPORT_FILENAME = "cluster_optimization_report.json"


def _store_key(store: Any) -> str:
    path = getattr(store, "db_path", "")
    try:
        return str(Path(path).expanduser().resolve())
    except Exception:  # noqa: BLE001 - simple test doubles
        return str(path)


def _directory(store: Any) -> Optional[Path]:
    path = getattr(store, "db_path", "")
    if not path:
        return None
    try:
        return Path(path).expanduser().resolve().parent
    except Exception:  # noqa: BLE001
        return None


def _path(store: Any, filename: str) -> Optional[Path]:
    directory = _directory(store)
    return directory / filename if directory is not None else None


def _atomic_write(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_json(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001 - corrupt state is ignored
        return None


def load_checkpoint(store: Any) -> Dict[str, Any]:
    data = _read_json(_path(store, CHECKPOINT_FILENAME))
    if not data:
        return {"version": 1, "actions": [], "completed": True}
    if not isinstance(data.get("actions"), list):
        data["actions"] = []
    return data


def save_checkpoint(store: Any, checkpoint: Dict[str, Any]) -> None:
    path = _path(store, CHECKPOINT_FILENAME)
    if path is None:
        return
    try:
        _atomic_write(path, checkpoint)
    except OSError:
        pass


def load_last_report(store: Any) -> Optional[Dict[str, Any]]:
    return _read_json(_path(store, REPORT_FILENAME))


class ClusterOptimizationJob:
    """State and background runner for one optimization run."""

    def __init__(
        self,
        store: Any,
        *,
        policy: Any = None,
        apply_auto: bool = False,
        apply_unassigned: bool = False,
        reevaluate_unassigned: bool = True,
        resume: bool = True,
        runner: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> None:
        self.store = store
        self.key = _store_key(store)
        self.policy = policy
        self.apply_auto = bool(apply_auto)
        self.apply_unassigned = bool(apply_unassigned)
        self.reevaluate_unassigned = bool(reevaluate_unassigned)
        self.resume = bool(resume)
        self._runner = runner
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.state = "starting"
        self.total = 0
        self.processed = 0
        self.actions: List[Dict[str, Any]] = []
        self.summary: Dict[str, Any] = {}
        self.error: Optional[str] = None
        self.started_at = time.monotonic()
        self.finished_at: Optional[float] = None
        self.cancel_requested = False
        self.checkpoint = load_checkpoint(store)
        self.candidate_state: Dict[str, Any] = {}
        if self.resume and not self.checkpoint.get("completed", True):
            self.actions = list(self.checkpoint.get("actions") or [])
            saved_state = self.checkpoint.get("candidate_state")
            if isinstance(saved_state, dict):
                self.candidate_state = dict(saved_state)
        else:
            self.checkpoint = {
                "version": 1,
                "actions": [],
                "completed": False,
                "started_at": datetime.now().isoformat(),
            }

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._run, name="face-cluster-optimizer", daemon=True
        )
        self._thread.start()

    def _progress(self, processed: int, total: int) -> None:
        with self._lock:
            self.processed = int(processed)
            self.total = max(1, int(total))

    def _record_action(self, action: Dict[str, Any]) -> None:
        with self._lock:
            self.actions.append(dict(action))
            self.checkpoint["actions"] = list(self.actions)
            self.checkpoint["completed"] = False
            self.checkpoint["updated_at"] = datetime.now().isoformat()
            save_checkpoint(self.store, self.checkpoint)

    def _record_candidate_state(self, state: Any) -> None:
        if not isinstance(state, dict):
            return
        with self._lock:
            self.candidate_state = dict(state)
            self.checkpoint["candidate_state"] = dict(state)
            self.checkpoint["completed"] = False
            self.checkpoint["updated_at"] = datetime.now().isoformat()
            save_checkpoint(self.store, self.checkpoint)

    def _run(self) -> None:
        with self._lock:
            self.state = "running"
        try:
            runner = self._runner
            if runner is None:
                runner = self.store.optimize_clusters
            try:
                parameters = inspect.signature(runner).parameters
                accepts_var_kwargs = any(
                    parameter.kind == inspect.Parameter.VAR_KEYWORD
                    for parameter in parameters.values()
                )
            except (TypeError, ValueError):
                parameters = {}
                accepts_var_kwargs = False

            def supports(name: str) -> bool:
                return accepts_var_kwargs or name in parameters

            supports_state = supports("candidate_state")
            supports_chunk = supports("candidate_max_lookups")
            chunk_size = 250
            while True:
                call_kwargs: Dict[str, Any] = {
                    "policy": self.policy,
                    "apply_auto": self.apply_auto,
                    "apply_unassigned": self.apply_unassigned,
                    "reevaluate_unassigned": self.reevaluate_unassigned,
                    "progress_callback": self._progress,
                    "cancel_event": self._cancel,
                    "action_callback": self._record_action,
                }
                if supports_state:
                    call_kwargs["candidate_state"] = dict(self.candidate_state)
                if supports_chunk:
                    call_kwargs["candidate_max_lookups"] = chunk_size
                result = runner(**call_kwargs)
                returned_state = result.get("candidate_state") if isinstance(result, dict) else None
                if isinstance(returned_state, dict):
                    self._record_candidate_state(returned_state)
                if not isinstance(result, dict):
                    break
                if result.get("success") is False:
                    break
                if result.get("cancelled") or self.cancel_requested or self._cancel.is_set():
                    break
                if not supports_state or not isinstance(returned_state, dict):
                    break
                if returned_state.get("completed", True):
                    break
            result = result if isinstance(result, dict) else {}
            completed = (
                (not supports_state)
                or not isinstance(returned_state, dict)
                or bool(returned_state.get("completed", True))
            )
            cancel_requested = bool(
                result.get("cancelled") or self.cancel_requested or self._cancel.is_set()
            )
            with self._lock:
                if result.get("success") is False:
                    self.state = "failed"
                    self.error = str(result.get("error") or "Optimization failed")
                elif cancel_requested and not completed:
                    self.state = "cancelled"
                else:
                    # A cancel that arrives after the final chunk finished must
                    # not turn a completed run into a cancelled one.
                    self.state = "done"
                self.summary = dict(result.get("summary") or {})
                if self.candidate_state:
                    self.summary.setdefault(
                        "candidate_scan_complete",
                        bool(self.candidate_state.get("completed", True)),
                    )
                report = result.get("report")
                if isinstance(report, dict):
                    self.summary.setdefault("merge_proposals", len(report.get("merge_proposals") or []))
                    self.summary.setdefault("outlier_proposals", len(report.get("outlier_proposals") or []))
                    self.summary.setdefault("split_proposals", len(report.get("split_proposals") or []))
                self.finished_at = time.monotonic()
                # Persist a compact report without private metadata.
                report_payload = {
                    "completed_at": datetime.now().isoformat(),
                    "state": self.state,
                    "summary": self.summary,
                    "actions": self.actions,
                    "report": report if isinstance(report, dict) else None,
                    "unassigned_reevaluation": result.get("unassigned_reevaluation"),
                }
                report_path = _path(self.store, REPORT_FILENAME)
                if report_path is not None:
                    try:
                        _atomic_write(report_path, report_payload)
                    except OSError:
                        pass
                self.checkpoint["actions"] = list(self.actions)
                self.checkpoint["completed"] = self.state == "done"
                self.checkpoint["summary"] = self.summary
                if self.candidate_state:
                    self.checkpoint["candidate_state"] = dict(self.candidate_state)
                self.checkpoint["updated_at"] = datetime.now().isoformat()
                save_checkpoint(self.store, self.checkpoint)
                # Write the terminal snapshot while holding the lock so readers
                # cannot see a finished state before the status file exists.
                self._persist_status()
        except Exception as exc:  # noqa: BLE001 - report failure in job status
            with self._lock:
                self.state = "failed"
                self.error = f"{type(exc).__name__}: {exc}"
                self.finished_at = time.monotonic()
                self._persist_status()

    def _persist_status(self) -> None:
        path = _path(self.store, JOB_STATUS_FILENAME)
        if path is None:
            return
        try:
            _atomic_write(path, self.status())
        except OSError:
            pass

    def cancel(self) -> None:
        with self._lock:
            self.cancel_requested = True
            if self.state in {"starting", "running"}:
                self.state = "cancelling"
        self._cancel.set()

    def status(self) -> Dict[str, Any]:
        with self._lock:
            now = self.finished_at if self.finished_at is not None else time.monotonic()
            elapsed = max(0.0, now - self.started_at)
            total = max(1, int(self.total))
            progress = (
                1.0 if self.state == "done"
                else min(1.0, max(0.0, self.processed / total))
            )
            return {
                "state": self.state,
                "processed": self.processed,
                "total": self.total,
                "progress": progress,
                "elapsed_seconds": round(elapsed, 2),
                "cancel_requested": self.cancel_requested,
                "actions_applied": len(self.actions),
                "summary": dict(self.summary),
                "error": self.error,
                "started_at": datetime.fromtimestamp(time.time() - elapsed).isoformat(),
                "finished_at": (
                    datetime.fromtimestamp(
                        time.time() - (time.monotonic() - self.finished_at)
                    ).isoformat()
                    if self.finished_at is not None
                    else None
                ),
                "checkpoint_path": str(_path(self.store, CHECKPOINT_FILENAME) or ""),
                "candidate_scan_complete": bool(
                    self.candidate_state.get("completed", True)
                ) if self.candidate_state else True,
                "candidate_lookups_done": int(
                    self.candidate_state.get("lookups_done") or 0
                ),
                "candidate_lookups_total": int(
                    self.candidate_state.get("total_lookups") or 0
                ),
            }


class ClusterOptimizationJobManager:
    """At most one running optimization job per vector store."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, ClusterOptimizationJob] = {}

    def start(
        self,
        store: Any,
        *,
        policy: Any = None,
        apply_auto: bool = False,
        apply_unassigned: bool = False,
        reevaluate_unassigned: bool = True,
        resume: bool = True,
        runner: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> ClusterOptimizationJob:
        key = _store_key(store)
        with self._lock:
            existing = self._jobs.get(key)
            if existing is not None and existing.status()["state"] in {
                "starting", "running", "cancelling"
            }:
                return existing
            job = ClusterOptimizationJob(
                store,
                policy=policy,
                apply_auto=apply_auto,
                apply_unassigned=apply_unassigned,
                reevaluate_unassigned=reevaluate_unassigned,
                resume=resume,
                runner=runner,
            )
            self._jobs[key] = job
        job.start()
        return job

    def get(self, store: Any) -> Optional[ClusterOptimizationJob]:
        with self._lock:
            return self._jobs.get(_store_key(store))

    def status(self, store: Any) -> Optional[Dict[str, Any]]:
        job = self.get(store)
        if job is not None:
            return job.status()
        return _read_json(_path(store, JOB_STATUS_FILENAME))

    def cancel(self, store: Any) -> bool:
        job = self.get(store)
        if job is None:
            return False
        job.cancel()
        return True

    def rollback_last(self, store: Any, *, actor: str = "cluster_optimizer_undo") -> Dict[str, Any]:
        """Undo the actions stored in the latest checkpoint."""
        checkpoint = load_checkpoint(store)
        actions = list(checkpoint.get("actions") or [])
        if not actions:
            return {"success": True, "undone": 0, "skipped": 0, "errors": []}
        outcome = store.rollback_cluster_optimization(actions, actor=actor)
        if outcome.get("success"):
            checkpoint["actions"] = []
            checkpoint["completed"] = True
            checkpoint["rolled_back_at"] = datetime.now().isoformat()
            checkpoint["last_rollback"] = outcome
            save_checkpoint(store, checkpoint)
        return outcome


cluster_optimization_jobs = ClusterOptimizationJobManager()


def _parse_iso_timestamp(value: Any) -> Optional[float]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except (TypeError, ValueError):
        return None


def last_optimization_finished_at(store: Any) -> Optional[float]:
    """Return the Unix timestamp of the last finished optimization, if known."""
    timestamps: List[float] = []
    report = load_last_report(store)
    if report:
        finished = _parse_iso_timestamp(report.get("completed_at"))
        if finished is not None:
            timestamps.append(finished)
    status = _read_json(_path(store, JOB_STATUS_FILENAME))
    if status:
        finished = _parse_iso_timestamp(status.get("finished_at"))
        if finished is not None:
            timestamps.append(finished)
    return max(timestamps) if timestamps else None


def is_periodic_optimization_due(
    store: Any,
    interval_hours: float = 24,
    *,
    now: Optional[float] = None,
) -> bool:
    """Check whether the configured periodic optimization interval has elapsed."""
    last_finished = last_optimization_finished_at(store)
    if last_finished is None:
        return True
    current = time.time() if now is None else now
    return current - last_finished >= max(1.0, float(interval_hours) * 3600.0)


def maybe_start_periodic_optimization(
    store: Any,
    *,
    mode: str,
    interval_hours: float = 24,
    policy: Any = None,
    runner: Optional[Callable[..., Dict[str, Any]]] = None,
    now: Optional[float] = None,
    manager: Optional[ClusterOptimizationJobManager] = None,
) -> Optional[ClusterOptimizationJob]:
    """Start a background optimization run when enabled and due.

    ``mode`` is the ``cluster_optimization`` setting: ``off`` does nothing,
    ``review`` records proposals, ``auto`` also applies validated duplicate
    merges of unprotected groups. The last finished run is respected so a
    frequently restarted app does not rerun optimization on every start.
    """
    normalized = str(mode or "off").strip().lower()
    if normalized not in {"review", "auto"}:
        return None
    active_manager = manager or cluster_optimization_jobs
    existing = active_manager.get(store)
    if existing is not None and existing.status().get("state") in {
        "starting", "running", "cancelling"
    }:
        return existing
    if not is_periodic_optimization_due(store, interval_hours, now=now):
        return None
    return active_manager.start(
        store,
        policy=policy,
        apply_auto=(normalized == "auto"),
        apply_unassigned=False,
        reevaluate_unassigned=True,
        resume=False,
        runner=runner,
    )


class ClusterOptimizationScheduler:
    """Poll the settings and start periodic background optimization when due."""

    def __init__(self, check_interval_seconds: float = 60.0) -> None:
        self.check_interval_seconds = max(0.05, float(check_interval_seconds))
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._store: Any = None

    def ensure_started(self, store: Any) -> None:
        with self._lock:
            self._store = store
            if self._thread is not None and self._thread.is_alive():
                self._wake.set()
                return
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._loop, name="face-cluster-optimizer-scheduler", daemon=True
            )
            self._thread.start()

    def tick(self, store: Any, *, now: Optional[float] = None) -> Optional[ClusterOptimizationJob]:
        """One scheduler check; returns a started job or ``None``."""
        try:
            from face_core.settings_store import load_settings

            settings = load_settings()
        except Exception:  # noqa: BLE001 - settings must not stop the app
            return None
        mode = str(settings.get("cluster_optimization", "off")).lower()
        if mode not in {"review", "auto"}:
            return None
        interval = float(settings.get("cluster_optimization_interval_hours", 24) or 24)
        return maybe_start_periodic_optimization(
            store, mode=mode, interval_hours=interval, now=now
        )

    def _loop(self) -> None:
        while not self._stop.is_set():
            store = self._store
            if store is not None:
                try:
                    self.tick(store)
                except Exception:  # noqa: BLE001 - keep scheduler alive
                    pass
            self._wake.wait(self.check_interval_seconds)
            self._wake.clear()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)


cluster_optimization_scheduler = ClusterOptimizationScheduler()
