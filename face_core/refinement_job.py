"""Background refinement job manager for face-quality backfills.

The job runs in a daemon thread inside the application process, reports live
progress (processed/total, updated, speed, ETA), can be cancelled, and is
resumable: a new run skips faces that already have quality metadata. Job
status is also persisted next to the vector index as JSON so the last outcome
survives a restart. No images or embeddings are stored in the status file.
"""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from face_core.quality_backfill import backfill_quality_metadata

JOB_STATUS_FILENAME = "refinement_job.json"


def _store_key(store: Any) -> str:
    path = getattr(store, "db_path", "")
    try:
        return str(Path(path).expanduser().resolve())
    except Exception:  # noqa: BLE001 - fallback for simple test doubles
        return str(path)


def _status_path(store: Any) -> Optional[Path]:
    path = getattr(store, "db_path", "")
    if not path:
        return None
    try:
        return Path(path).expanduser().resolve().parent / JOB_STATUS_FILENAME
    except Exception:  # noqa: BLE001
        return None


class RefinementJob:
    """State for one background quality-refinement run."""

    def __init__(
        self,
        store: Any,
        *,
        limit: Optional[int],
        runner: Callable[..., Dict[str, Any]],
    ) -> None:
        self.store = store
        self.key = _store_key(store)
        self.limit = limit
        self._runner = runner
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.state = "starting"
        self.total = 0
        self.processed = 0
        self.updated = 0
        self.skipped_missing_image = 0
        self.skipped_invalid_box = 0
        self.remaining_unscored = 0
        self.error: Optional[str] = None
        self.started_at = time.monotonic()
        self.finished_at: Optional[float] = None
        self.cancel_requested = False
        # Initial candidate count from the store, when available.
        try:
            summary = store.get_quality_summary()
            unscored = int(summary.get("unscored_faces", 0))
            self.total = min(unscored, max(0, int(limit))) if limit else unscored
            self.remaining_unscored = unscored
        except Exception:  # noqa: BLE001 - count is best-effort
            self.total = 0

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._run, name="face-quality-refinement", daemon=True
        )
        self._thread.start()

    def _progress(self, processed: int, total: int) -> None:
        with self._lock:
            self.processed = int(processed)
            self.total = int(total)

    def _run(self) -> None:
        with self._lock:
            self.state = "running"
        try:
            result = self._runner(
                self.store,
                limit=self.limit,
                progress_callback=self._progress,
                cancel_event=self._cancel,
            )
            with self._lock:
                self.processed = int(result.get("processed_faces", self.processed))
                self.total = int(result.get("unscored_faces", self.total or self.processed))
                self.updated = int(result.get("updated_faces", 0))
                self.skipped_missing_image = int(result.get("skipped_missing_image", 0))
                self.skipped_invalid_box = int(result.get("skipped_invalid_box", 0))
                self.remaining_unscored = int(result.get("remaining_unscored", 0))
                self.state = "cancelled" if result.get("cancelled") else "done"
                self.finished_at = time.monotonic()
                # Write the terminal snapshot while holding the lock so readers
                # cannot see "done" before the status file exists.
                self._persist()
        except Exception as exc:  # noqa: BLE001 - report failure in job status
            with self._lock:
                self.state = "failed"
                self.error = f"{type(exc).__name__}: {exc}"
                self.finished_at = time.monotonic()
                self._persist()

    def _persist(self) -> None:
        path = _status_path(self.store)
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            snapshot = self.status()
            temporary = path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(snapshot, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            temporary.replace(path)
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
            rate = (self.processed / elapsed) if elapsed > 0 and self.processed else 0.0
            remaining = max(0, self.total - self.processed)
            eta = (remaining / rate) if rate > 0 and remaining else None
            if self.state == "done":
                progress = 1.0
            elif self.total > 0:
                progress = min(1.0, max(0.0, self.processed / self.total))
            else:
                progress = 0.0
            return {
                "state": self.state,
                "total": self.total,
                "processed": self.processed,
                "updated": self.updated,
                "skipped_missing_image": self.skipped_missing_image,
                "skipped_invalid_box": self.skipped_invalid_box,
                "remaining_unscored": self.remaining_unscored,
                "progress": progress,
                "elapsed_seconds": round(elapsed, 2),
                "faces_per_second": round(rate, 2),
                "eta_seconds": round(eta, 2) if eta is not None else None,
                "cancel_requested": self.cancel_requested,
                "error": self.error,
                "started_at": datetime.fromtimestamp(time.time() - elapsed).isoformat(),
                "finished_at": (
                    datetime.fromtimestamp(time.time() - (time.monotonic() - self.finished_at)).isoformat()
                    if self.finished_at is not None
                    else None
                ),
            }


class RefinementJobManager:
    """Keeps at most one running refinement job per vector store."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, RefinementJob] = {}

    def start(
        self,
        store: Any,
        *,
        limit: Optional[int] = None,
        runner: Callable[..., Dict[str, Any]] = backfill_quality_metadata,
    ) -> RefinementJob:
        key = _store_key(store)
        with self._lock:
            existing = self._jobs.get(key)
            if existing is not None and existing.status()["state"] in {
                "starting", "running", "cancelling"
            }:
                return existing
            if limit is not None and int(limit) < 1:
                raise ValueError("limit must be at least 1")
            job = RefinementJob(
                store,
                limit=int(limit) if limit is not None else None,
                runner=runner,
            )
            self._jobs[key] = job
        job.start()
        return job

    def get(self, store: Any) -> Optional[RefinementJob]:
        with self._lock:
            return self._jobs.get(_store_key(store))

    def status(self, store: Any) -> Optional[Dict[str, Any]]:
        job = self.get(store)
        if job is not None:
            return job.status()
        path = _status_path(store)
        if path is None or not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:  # noqa: BLE001 - corrupt status is ignored
            return None

    def cancel(self, store: Any) -> bool:
        job = self.get(store)
        if job is None:
            return False
        job.cancel()
        return True


refinement_jobs = RefinementJobManager()
