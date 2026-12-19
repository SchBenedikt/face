"""Resumable backfill of face-quality metadata for older index rows.

New processing runs store a quality profile per face. Older rows lack it, so
prototype selection uses weight 1.0 for them. This module can fill the missing
fields from the original source images and the stored face boxes without
re-running detection or embedding extraction. It is resumable: scored rows are
skipped on the next run.

Quality is a reliability hint, not identity confidence. Images that are
missing or unreadable are skipped, never deleted.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from face_core.face_quality import assess_face_quality
from face_core.utils import load_and_preprocess_image


def _parse_box(value: Any) -> Optional[tuple[int, int, int, int]]:
    try:
        if isinstance(value, str):
            coordinates = [int(part.strip()) for part in value.split(",")]
        elif isinstance(value, (list, tuple)):
            coordinates = [int(part) for part in value]
        else:
            return None
        if len(coordinates) != 4:
            return None
        top, right, bottom, left = coordinates
        return (top, right, bottom, left) if right > left and bottom > top else None
    except (TypeError, ValueError):
        return None


def _missing_quality(metadata: Dict[str, Any]) -> bool:
    value = metadata.get("quality_score")
    if value is None:
        return True
    try:
        float(value)
    except (TypeError, ValueError):
        return True
    return False


def backfill_quality_metadata(
    store: Any,
    *,
    limit: Optional[int] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    cancel_event: Any = None,
) -> Dict[str, Any]:
    """Fill missing quality metadata from source images without re-embedding.

    ``store`` needs ``get_all_faces_metadata()`` and
    ``update_faces_metadata_batch()`` (both are on ``FaceVectorStore``).
    ``limit`` caps the number of unscored faces handled in this run. Progress is
    reported as ``(processed, total)``; setting ``cancel_event`` stops after the
    current image group and keeps already-written updates.
    """
    result: Dict[str, Any] = {
        "total_faces": 0,
        "unscored_faces": 0,
        "processed_faces": 0,
        "updated_faces": 0,
        "skipped_missing_image": 0,
        "skipped_invalid_box": 0,
        "skipped_empty_crop": 0,
        "cancelled": False,
        "remaining_unscored": 0,
    }
    rows = store.get_all_faces_metadata() or []
    by_image: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    unscored = 0
    for row in rows:
        result["total_faces"] += 1
        metadata = row.get("metadata") or {}
        if not _missing_quality(metadata):
            continue
        unscored += 1
        image_path = str(metadata.get("image_path") or "").strip()
        by_image[image_path].append(row)
    result["unscored_faces"] = unscored
    if limit is not None:
        scoped_total = min(unscored, max(0, int(limit)))
    else:
        scoped_total = unscored
    result["remaining_unscored"] = max(0, unscored - scoped_total)

    processed = 0
    updates: Dict[str, Dict[str, Any]] = {}

    def flush_updates() -> None:
        nonlocal updates
        if updates:
            result["updated_faces"] += store.update_faces_metadata_batch(updates)
            updates = {}

    for image_path, image_rows in by_image.items():
        if processed >= scoped_total:
            break
        if cancel_event is not None and getattr(cancel_event, "is_set", lambda: False)():
            result["cancelled"] = True
            break
        batch_rows = image_rows[: scoped_total - processed]
        if not image_path or not Path(image_path).is_file():
            result["skipped_missing_image"] += len(batch_rows)
            processed += len(batch_rows)
            if progress_callback:
                progress_callback(processed, scoped_total)
            continue
        image = load_and_preprocess_image(Path(image_path))
        if image is None:
            result["skipped_missing_image"] += len(batch_rows)
            processed += len(batch_rows)
            if progress_callback:
                progress_callback(processed, scoped_total)
            continue
        height, width = image.shape[:2]
        for row in batch_rows:
            face_id = str(row.get("face_id") or "")
            metadata = row.get("metadata") or {}
            box = _parse_box(metadata.get("location"))
            processed += 1
            if not face_id or box is None:
                result["skipped_invalid_box"] += 1
                continue
            top, right, bottom, left = box
            top = max(0, min(height, top))
            bottom = max(0, min(height, bottom))
            left = max(0, min(width, left))
            right = max(0, min(width, right))
            crop = image[top:bottom, left:right]
            if crop.size == 0:
                result["skipped_empty_crop"] += 1
                continue
            profile = assess_face_quality(
                crop,
                detection_confidence=metadata.get("detection_confidence"),
                face_box_size=(right - left, bottom - top),
            )
            updates[face_id] = {
                "quality_score": float(profile["quality_score"]),
                "quality_flags": ",".join(profile.get("flags") or []),
            }
            if len(updates) >= 500:
                flush_updates()
        result["processed_faces"] = processed
        if progress_callback:
            progress_callback(processed, scoped_total)

    flush_updates()
    result["processed_faces"] = processed
    result["remaining_unscored"] = max(0, unscored - processed)
    return result
