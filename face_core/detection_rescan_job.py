"""Detection refinement / missed-face recovery job.

Rescans already indexed images with the current high-recall detector without
deleting or rebuilding the whole index. Existing rows keep their face IDs,
person assignments and feedback: new detections are matched to existing boxes
by coordinate overlap, only unmatched detections are added. Preview mode
reports the plan without writing. Apply mode adds embeddings when possible and
stores metadata-only detections in the detected-face sidecar otherwise.

The job supports progress, cancellation, checkpoints and resume, and persists
a small status file next to the database.
"""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from face_core.detected_faces import metadata_from_face

JOB_STATUS_FILENAME = "detection_rescan_job.json"
CHECKPOINT_FILENAME = "detection_rescan_checkpoint.json"


def _store_base(store: Any) -> Optional[Path]:
    path = getattr(store, "db_path", "")
    if not path:
        return None
    try:
        resolved = Path(path).expanduser().resolve()
        return resolved.parent if resolved.suffix else resolved
    except Exception:  # noqa: BLE001
        return None


def _store_key(store: Any) -> str:
    base = _store_base(store)
    return str(base) if base else ""


def _write_json(path: Optional[Path], data: Dict[str, Any]) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        temporary.replace(path)
    except OSError:
        pass


def _read_json(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def status_path(store: Any) -> Optional[Path]:
    base = _store_base(store)
    return base / JOB_STATUS_FILENAME if base else None


def checkpoint_path(store: Any) -> Optional[Path]:
    base = _store_base(store)
    return base / CHECKPOINT_FILENAME if base else None


def _box(location: Any) -> Optional[Tuple[int, int, int, int]]:
    try:
        if isinstance(location, str):
            parts = [int(float(part.strip())) for part in location.split(",")]
        elif isinstance(location, dict):
            parts = [
                int(location["top"]), int(location["right"]),
                int(location["bottom"]), int(location["left"]),
            ]
        else:
            parts = [int(value) for value in location]
        return tuple(parts) if len(parts) == 4 else None  # type: ignore[return-value]
    except (KeyError, TypeError, ValueError):
        return None


def _iou(first: Tuple[int, int, int, int], second: Tuple[int, int, int, int]) -> float:
    top = max(first[0], second[0])
    right = min(first[1], second[1])
    bottom = min(first[2], second[2])
    left = max(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    if intersection <= 0:
        return 0.0
    first_area = max(0, first[1] - first[3]) * max(0, first[2] - first[0])
    second_area = max(0, second[1] - second[3]) * max(0, second[2] - second[0])
    union = first_area + second_area - intersection
    return float(intersection / union) if union > 0 else 0.0


def _next_face_index(existing_ids: List[str], image_path: str) -> int:
    used = set()
    for face_id in existing_ids:
        parts = str(face_id).rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            used.add(int(parts[1]))
    index = 0
    while index in used:
        index += 1
    return index


def _face_id_for(image_path: str, index: int, existing_ids: set[str]) -> str:
    from face_core.face_recognition_engine import build_face_id

    while True:
        candidate = build_face_id(image_path, index)
        if candidate not in existing_ids:
            return candidate
        index += 1


def _metadata_for_detection(
    face: Dict[str, Any],
    image_path: str,
    *,
    embedding_available: bool,
) -> Dict[str, Any]:
    location = face.get("location")
    if isinstance(location, (list, tuple)):
        location_str = ",".join(str(int(value)) for value in location)
    else:
        location_str = str(location or "")
    quality = face.get("quality") or {}
    quality_score = face.get("quality_score", quality.get("quality_score"))
    flags = face.get("quality_flags")
    if not flags and quality.get("flags"):
        flags = ",".join(quality["flags"])
    metadata: Dict[str, Any] = {
        "image_path": image_path,
        "location": location_str,
        "face_id": str(face.get("face_id") or ""),
        "detection_state": "detected",
        "alignment_state": "aligned" if face.get("crop") is not None else "unknown",
        "embedding_status": "embedded" if embedding_available else "unavailable",
        "embedding_trust": "normal" if embedding_available else "none",
        "recognition_state": "unassigned" if embedding_available else "recognition_unavailable",
        "detected_but_unrecognized": not embedding_available,
        "manual_confirmed": False,
    }
    if quality_score is not None:
        metadata["quality_score"] = float(quality_score)
    if flags:
        metadata["quality_flags"] = str(flags)
    if face.get("detection_confidence") is not None:
        metadata["detection_confidence"] = float(face["detection_confidence"])
    if face.get("detection_backend"):
        metadata["detection_backend"] = str(face["detection_backend"])
    if face.get("landmarks") is not None:
        metadata["landmarks"] = json.dumps(face["landmarks"], default=str)
    return metadata


def _existing_faces_for_image(store: Any, image_path: str) -> List[Dict[str, Any]]:
    rows = []
    getter = getattr(store, "get_all_faces_metadata", None)
    if callable(getter):
        for row in getter() or []:
            metadata = row.get("metadata") or row
            if str(metadata.get("image_path") or "") == str(image_path):
                rows.append({"face_id": str(row.get("face_id") or metadata.get("face_id") or ""), "metadata": metadata})
    return rows


def _existing_image_paths(store: Any) -> List[str]:
    paths = []
    seen = set()
    getter = getattr(store, "get_all_faces_metadata", None)
    if callable(getter):
        for row in getter() or []:
            metadata = row.get("metadata") or row
            path = str(metadata.get("image_path") or "")
            if path and path not in seen:
                seen.add(path)
                paths.append(path)
    return paths


def run_detection_rescan(
    store: Any,
    engine: Any,
    *,
    paths: Optional[List[str]] = None,
    preview: bool = True,
    apply: bool = False,
    limit: Optional[int] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    checkpoint: Optional[Dict[str, Any]] = None,
    checkpoint_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Run one rescan pass. ``apply=True`` writes, preview otherwise reads."""
    if preview and apply:
        preview = False
    image_paths = [str(path) for path in (paths or _existing_image_paths(store))]
    image_paths = list(dict.fromkeys(image_paths))
    if limit is not None:
        image_paths = image_paths[: max(0, int(limit))]
    checkpoint = dict(checkpoint or {})
    processed_paths = set(str(path) for path in checkpoint.get("processed_paths") or [])
    actions: List[Dict[str, Any]] = list(checkpoint.get("actions") or [])
    total = len(image_paths)
    results: List[Dict[str, Any]] = []
    stats = {
        "processed_images": 0,
        "skipped_resumed": 0,
        "skipped_unreadable": 0,
        "new_detections": 0,
        "added_embeddings": 0,
        "added_unembedded": 0,
        "matched_existing": 0,
        "preserved_existing": 0,
        "errors": 0,
    }
    cancelled = False
    apply_changes = bool(apply)

    # Import lazily so unit tests can pass fakes and avoid loading model code.
    from face_core.utils import load_and_preprocess_image

    for position, image_path in enumerate(image_paths):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break
        if image_path in processed_paths:
            stats["skipped_resumed"] += 1
            if progress_callback:
                progress_callback(position + 1, total)
            continue
        action: Dict[str, Any] = {
            "image_path": image_path,
            "new_faces": [],
            "matched_existing": [],
        }
        try:
            image = load_and_preprocess_image(image_path)
            if image is None:
                stats["skipped_unreadable"] += 1
                action["status"] = "unreadable"
                results.append(action)
                actions.append(action)
            else:
                detailed = getattr(engine, "detect_faces_detailed", None)
                detections: List[Dict[str, Any]] = []
                if callable(detailed):
                    found, diagnostics = detailed(image)
                    action["detection_diagnostics"] = diagnostics
                    for item in found:
                        detections.append(
                            {
                                "location": item.location,
                                "confidence": item.confidence,
                                "landmarks": item.landmarks,
                                "backend": item.backend,
                                "crop": item.crop,
                            }
                        )
                else:
                    for location in engine.detect_faces(image) or []:
                        detections.append({"location": tuple(location)})
                existing = _existing_faces_for_image(store, image_path)
                existing_boxes = [
                    (row, _box((row.get("metadata") or {}).get("location")))
                    for row in existing
                ]
                used_existing = set()
                unmatched: List[Dict[str, Any]] = []
                for detection in detections:
                    detected_box = _box(detection.get("location"))
                    best_index = -1
                    best_iou = 0.0
                    if detected_box is not None:
                        for index, (row, existing_box) in enumerate(existing_boxes):
                            if existing_box is None or index in used_existing:
                                continue
                            score = _iou(detected_box, existing_box)
                            if score > best_iou:
                                best_iou, best_index = score, index
                    if best_index >= 0 and best_iou >= 0.45:
                        used_existing.add(best_index)
                        row = existing_boxes[best_index][0]
                        action["matched_existing"].append(
                            {"face_id": row["face_id"], "iou": round(best_iou, 4)}
                        )
                    else:
                        unmatched.append(detection)
                action["matched_existing"] = action["matched_existing"]
                stats["matched_existing"] += len(action["matched_existing"])
                stats["preserved_existing"] += len(existing)
                action["new_faces"] = [
                    {
                        "location": detection.get("location"),
                        "detection_confidence": detection.get("confidence"),
                    }
                    for detection in unmatched
                ]
                stats["new_detections"] += len(unmatched)
                if apply_changes and unmatched:
                    existing_ids = {row["face_id"] for row in existing}
                    next_index = _next_face_index(list(existing_ids), image_path)
                    new_embedding_ids: List[str] = []
                    new_embeddings: List[Any] = []
                    new_metadatas: List[Dict[str, Any]] = []
                    unembedded_faces: List[Dict[str, Any]] = []
                    for detection in unmatched:
                        face_id = _face_id_for(image_path, next_index, existing_ids)
                        next_index += 1
                        existing_ids.add(face_id)
                        box = tuple(detection.get("location"))
                        embedding = None
                        extractor = getattr(engine, "extract_face_embedding", None)
                        if callable(extractor):
                            try:
                                embedding = extractor(image, box)
                            except Exception:  # noqa: BLE001 - keep detected face
                                embedding = None
                        if embedding is not None:
                            try:
                                import numpy as np

                                vector = np.asarray(embedding, dtype=np.float32).ravel()
                                if vector.size == 0 or not np.all(np.isfinite(vector)) or float(np.linalg.norm(vector)) <= 1e-8:
                                    embedding = None
                            except Exception:  # noqa: BLE001
                                embedding = None
                        crop = None
                        get_crop = getattr(engine, "get_face_crop", None)
                        if callable(get_crop):
                            try:
                                crop = get_crop(image, box)
                            except Exception:  # noqa: BLE001
                                crop = None
                        confidence = detection.get("confidence")
                        get_confidence = getattr(engine, "get_detection_confidence", None)
                        if confidence is None and callable(get_confidence):
                            confidence = get_confidence(image, box)
                        quality = {}
                        if crop is not None:
                            try:
                                from face_core.face_quality import assess_face_quality

                                quality = assess_face_quality(
                                    crop,
                                    detection_confidence=confidence,
                                    face_box_size=(box[1] - box[3], box[2] - box[0]),
                                )
                            except Exception:  # noqa: BLE001
                                quality = {}
                        face_data = {
                            "face_id": face_id,
                            "location": box,
                            "detection_confidence": confidence,
                            "detection_backend": detection.get("backend"),
                            "landmarks": detection.get("landmarks"),
                            "crop": crop,
                            "quality": quality,
                            "quality_score": quality.get("quality_score"),
                            "quality_flags": ",".join(quality.get("flags") or []),
                        }
                        if embedding is not None:
                            metadata = _metadata_for_detection(face_data, image_path, embedding_available=True)
                            new_embedding_ids.append(face_id)
                            new_embeddings.append(embedding)
                            new_metadatas.append(metadata)
                        else:
                            face_data["embedding"] = None
                            unembedded_faces.append(face_data)
                    if new_embedding_ids:
                        add_batch = getattr(store, "add_face_embeddings_batch", None)
                        if callable(add_batch):
                            add_batch(new_embedding_ids, new_embeddings, new_metadatas)
                            stats["added_embeddings"] += len(new_embedding_ids)
                    if unembedded_faces:
                        add_detected = getattr(store, "store_detected_faces", None)
                        if callable(add_detected):
                            add_detected(image_path, unembedded_faces)
                            stats["added_unembedded"] += len(unembedded_faces)
                    action["applied_embeddings"] = len(new_embedding_ids)
                    action["applied_unembedded"] = len(unembedded_faces)
                    action["added_face_ids"] = (
                        new_embedding_ids + [face["face_id"] for face in unembedded_faces]
                    )
                action["status"] = "planned" if not apply_changes else "applied"
                results.append(action)
                actions.append(action)
            stats["processed_images"] += 1
            processed_paths.add(image_path)
            checkpoint.update(
                {
                    "processed_paths": sorted(processed_paths),
                    "actions": actions,
                    "updated_at": datetime.now().isoformat(),
                    "completed": False,
                }
            )
            if checkpoint_callback:
                checkpoint_callback(dict(checkpoint))
        except Exception as exc:  # noqa: BLE001 - one image must not abort the job
            stats["errors"] += 1
            action["status"] = "error"
            action["error"] = str(exc)
            results.append(action)
            actions.append(action)
        if progress_callback:
            progress_callback(position + 1, total)

    completed = not cancelled and len(processed_paths) >= len(set(image_paths))
    checkpoint.update(
        {
            "processed_paths": sorted(processed_paths),
            "actions": actions,
            "completed": completed,
            "updated_at": datetime.now().isoformat(),
        }
    )
    if checkpoint_callback:
        checkpoint_callback(dict(checkpoint))
    return {
        "success": stats["errors"] == 0 or stats["processed_images"] > 0,
        "preview": bool(preview and not apply_changes),
        "applied": apply_changes,
        "cancelled": cancelled,
        "completed": completed,
        "summary": stats,
        "actions": results,
        "checkpoint": checkpoint,
    }


class DetectionRescanJob:
    """Threaded rescan job with persisted progress/checkpoint."""

    def __init__(
        self,
        store: Any,
        engine: Any,
        *,
        paths: Optional[List[str]] = None,
        preview: bool = True,
        apply: bool = False,
        limit: Optional[int] = None,
        resume: bool = False,
    ) -> None:
        self.store = store
        self.engine = engine
        self.paths = paths
        self.preview = bool(preview) and not bool(apply)
        self.apply = bool(apply)
        self.limit = limit
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.state = "starting"
        self.total = 0
        self.processed = 0
        self.summary: Dict[str, Any] = {}
        self.error: Optional[str] = None
        self.started_at = time.monotonic()
        self.finished_at: Optional[float] = None
        self.cancel_requested = False
        loaded_checkpoint = _read_json(checkpoint_path(store))
        if resume and loaded_checkpoint and not loaded_checkpoint.get("completed", False):
            self.checkpoint = loaded_checkpoint
        else:
            self.checkpoint = {"processed_paths": [], "actions": [], "completed": False}

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._run, name="face-detection-rescan", daemon=True
        )
        self._thread.start()

    def wait(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        if self._thread is not None:
            self._thread.join(timeout)
        return self.status()

    def _progress(self, processed: int, total: int) -> None:
        with self._lock:
            self.processed = int(processed)
            self.total = max(1, int(total))

    def _save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        with self._lock:
            self.checkpoint = checkpoint
            _write_json(checkpoint_path(self.store), checkpoint)

    def _persist(self) -> None:
        _write_json(status_path(self.store), self.status())

    def _run(self) -> None:
        with self._lock:
            self.state = "running"
        try:
            result = run_detection_rescan(
                self.store,
                self.engine,
                paths=self.paths,
                preview=self.preview,
                apply=self.apply,
                limit=self.limit,
                progress_callback=self._progress,
                cancel_event=self._cancel,
                checkpoint=self.checkpoint,
                checkpoint_callback=self._save_checkpoint,
            )
            with self._lock:
                self.processed = int(result.get("summary", {}).get("processed_images", self.processed))
                self.total = max(self.total, self.processed)
                self.summary = dict(result.get("summary") or {})
                if result.get("cancelled"):
                    self.state = "cancelled"
                elif result.get("success"):
                    self.state = "done"
                else:
                    self.state = "failed"
                    self.error = "Rescan finished with errors"
                self.finished_at = time.monotonic()
                self._persist()
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self.state = "failed"
                self.error = f"{type(exc).__name__}: {exc}"
                self.finished_at = time.monotonic()
                self._persist()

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
            progress = 1.0 if self.state == "done" else (
                min(1.0, self.processed / self.total) if self.total else 0.0
            )
            return {
                "state": self.state,
                "preview": self.preview,
                "apply": self.apply,
                "total": self.total,
                "processed": self.processed,
                "progress": progress,
                "elapsed_seconds": round(elapsed, 2),
                "eta_seconds": round(eta, 2) if eta is not None else None,
                "cancel_requested": self.cancel_requested,
                "summary": dict(self.summary),
                "error": self.error,
                "processed_paths": list(self.checkpoint.get("processed_paths") or []),
            }


class DetectionRescanJobManager:
    """Registry of the current rescan job per store."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: Dict[str, DetectionRescanJob] = {}

    def start(
        self,
        store: Any,
        engine: Any,
        *,
        paths: Optional[List[str]] = None,
        preview: bool = True,
        apply: bool = False,
        limit: Optional[int] = None,
        resume: bool = False,
    ) -> Optional[DetectionRescanJob]:
        key = _store_key(store)
        with self._lock:
            current = self._jobs.get(key)
            if current is not None and current.state in {"starting", "running", "cancelling"}:
                return None
            job = DetectionRescanJob(
                store, engine, paths=paths, preview=preview, apply=apply,
                limit=limit, resume=resume,
            )
            job.start()
            self._jobs[key] = job
            return job

    def get(self, store: Any) -> Optional[DetectionRescanJob]:
        with self._lock:
            job = self._jobs.get(_store_key(store))
            if job is not None:
                return job
        return None

    def status(self, store: Any) -> Dict[str, Any]:
        job = self.get(store)
        if job is not None:
            return job.status()
        persisted = _read_json(status_path(store))
        if persisted:
            return persisted
        return {"state": "idle", "summary": {}, "processed_paths": []}

    def cancel(self, store: Any) -> bool:
        job = self.get(store)
        if job is None or job.state not in {"starting", "running"}:
            return False
        job.cancel()
        return True


detection_rescan_jobs = DetectionRescanJobManager()
