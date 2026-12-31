"""Sidecar storage for detected faces that have no valid embedding.

A face can be detected correctly while recognition is unavailable (too small,
blurred, failed encoder). Such faces stay visible in the face library and can
be manually named, but their invalid vectors must never enter the vector
index. This module stores their metadata in a small SQLite file next to the
vector database and keeps face IDs stable across rescans.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

SIDECAR_FILENAME = "detected_faces.db"
CORE_METADATA_FIELDS = (
    "image_path",
    "location",
    "face_id",
    "detection_confidence",
    "detection_backend",
    "detection_state",
    "alignment_state",
    "embedding_status",
    "embedding_trust",
    "recognition_state",
    "detected_but_unrecognized",
    "quality_score",
    "quality_flags",
    "landmarks",
    "manual_confirmed",
    "processing_errors",
)
PRESERVED_ASSIGNMENT_FIELDS = (
    "person_id",
    "first_name",
    "middle_names",
    "last_name",
    "full_name",
    "birth_date",
    "birth_place",
    "notes",
    "name_assigned_at",
    "assignment_history",
    "manual_confirmed",
)


def _json_dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _normalise_location(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)) and len(value) == 4:
        return ",".join(str(int(part)) for part in value)
    if isinstance(value, dict):
        try:
            return f"{int(value['top'])},{int(value['right'])},{int(value['bottom'])},{int(value['left'])}"
        except (KeyError, TypeError, ValueError):
            return ""
    return ""


def metadata_from_face(face: Dict[str, Any], image_path: str) -> Dict[str, Any]:
    """Build serializable metadata for one detected (unembedded) face."""
    face_id = str(face.get("face_id") or "")
    metadata: Dict[str, Any] = {
        "image_path": str(image_path),
        "location": _normalise_location(face.get("location")),
        "face_id": face_id,
        "detection_state": str(face.get("detection_state") or "detected"),
        "alignment_state": str(face.get("alignment_state") or "unavailable"),
        "embedding_status": str(face.get("embedding_status") or "unavailable"),
        "embedding_trust": str(face.get("embedding_trust") or "none"),
        "recognition_state": str(
            face.get("recognition_state") or "recognition_unavailable"
        ),
        "detected_but_unrecognized": True,
        "manual_confirmed": bool(face.get("manual_confirmed", False)),
    }
    if face.get("detection_confidence") is not None:
        metadata["detection_confidence"] = float(face["detection_confidence"])
    if face.get("detection_backend"):
        metadata["detection_backend"] = str(face["detection_backend"])
    if face.get("quality_score") is not None:
        metadata["quality_score"] = float(face["quality_score"])
    if face.get("quality_flags"):
        metadata["quality_flags"] = str(face["quality_flags"])
    if face.get("landmarks") is not None:
        metadata["landmarks"] = _json_dump(face["landmarks"])
    errors = face.get("processing_errors")
    if errors:
        metadata["processing_errors"] = (
            errors if isinstance(errors, str) else _json_dump(errors)
        )
    return metadata


class DetectedFaceStore:
    """SQLite sidecar for metadata-only face detections."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self._lock = threading.RLock()
        self._change_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None
        self._ensure_schema()

    def set_change_callback(
        self, callback: Optional[Callable[[str, Dict[str, Any]], None]]
    ) -> None:
        """Register an optional observer for sidecar metadata writes.

        Used by the store to keep the derived SQLite metadata index in sync.
        Callback failures are logged and never fail the sidecar write.
        """
        self._change_callback = callback

    def _notify(self, action: str, payload: Dict[str, Any]) -> None:
        callback = self._change_callback
        if callback is None:
            return
        try:
            callback(action, payload)
        except Exception as exc:  # noqa: BLE001 - observer must not break writes
            logger.warning("Sidecar change observer failed for %s: %s", action, exc)

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.db_path), timeout=15.0)
        connection.row_factory = sqlite3.Row
        return connection

    def _ensure_schema(self) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS detected_faces ("
                "face_id TEXT PRIMARY KEY, "
                "image_path TEXT NOT NULL, "
                "metadata TEXT NOT NULL, "
                "updated_at TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_detected_faces_image "
                "ON detected_faces(image_path)"
            )
            # Expression indexes turn the person and image-set lookups below
            # into index lookups instead of reading every sidecar row. They are
            # created idempotently on existing databases; no data is changed.
            try:
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_detected_faces_person "
                    "ON detected_faces(json_extract(metadata, '$.person_id'))"
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_detected_faces_image_person "
                    "ON detected_faces(image_path, json_extract(metadata, '$.person_id'))"
                )
            except sqlite3.OperationalError:
                # Very old SQLite builds without JSON1 keep working with the
                # Python-side fallback in the read methods below.
                pass

    def upsert_faces(self, image_path: str, faces: Iterable[Dict[str, Any]]) -> int:
        """Store unembedded faces for one image, preserving manual names."""
        rows = []
        changed_rows: List[Tuple[str, Dict[str, Any]]] = []
        now = datetime.now().isoformat()
        for face in faces:
            metadata = metadata_from_face(face, image_path)
            face_id = str(metadata.get("face_id") or "")
            if not face_id:
                continue
            existing = self.get_face(face_id)
            if existing:
                old_metadata = existing.get("metadata") or {}
                for key in PRESERVED_ASSIGNMENT_FIELDS:
                    if key in old_metadata:
                        metadata.setdefault(key, old_metadata[key])
                metadata["added_at"] = old_metadata.get("added_at") or now
            else:
                metadata["added_at"] = now
            metadata["updated_at"] = now
            rows.append((face_id, str(image_path), _json_dump(metadata), now))
            changed_rows.append((face_id, metadata))
        if not rows:
            return 0
        with self._lock, self._connect() as connection:
            connection.executemany(
                "INSERT INTO detected_faces(face_id, image_path, metadata, updated_at) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(face_id) DO UPDATE SET "
                "image_path=excluded.image_path, metadata=excluded.metadata, "
                "updated_at=excluded.updated_at",
                rows,
            )
        self._notify("upsert", {"rows": changed_rows})
        return len(rows)

    def delete_faces_by_image_path(self, image_path: str) -> int:
        with self._lock, self._connect() as connection:
            ids = [
                str(row["face_id"])
                for row in connection.execute(
                    "SELECT face_id FROM detected_faces WHERE image_path = ?",
                    (str(image_path),),
                ).fetchall()
            ]
            cursor = connection.execute(
                "DELETE FROM detected_faces WHERE image_path = ?", (str(image_path),)
            )
            removed = int(cursor.rowcount or 0)
        if ids:
            self._notify("delete", {"face_ids": ids})
        return removed

    def delete_face(self, face_id: str) -> bool:
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM detected_faces WHERE face_id = ?", (str(face_id),)
            )
            deleted = bool(cursor.rowcount)
        if deleted:
            self._notify("delete", {"face_ids": [str(face_id)]})
        return deleted

    def clear(self) -> None:
        """Remove all metadata-only detections (privacy delete)."""
        with self._lock, self._connect() as connection:
            ids = [
                str(row["face_id"])
                for row in connection.execute("SELECT face_id FROM detected_faces").fetchall()
            ]
            connection.execute("DELETE FROM detected_faces")
        with self._lock, self._connect() as connection:
            try:
                connection.execute("PRAGMA secure_delete=ON")
                connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                connection.execute("VACUUM")
                connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.OperationalError:
                pass
        if ids:
            self._notify("clear", {"face_ids": ids})

    def get_face(self, face_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT face_id, metadata FROM detected_faces WHERE face_id = ?",
                (str(face_id),),
            ).fetchone()
        if row is None:
            return None
        return {
            "face_id": row["face_id"],
            "embedding": None,
            "metadata": json.loads(row["metadata"] or "{}"),
        }

    def get_all_faces_metadata(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT face_id, metadata FROM detected_faces ORDER BY face_id"
            ).fetchall()
        return [
            {"face_id": row["face_id"], "metadata": json.loads(row["metadata"] or "{}")}
            for row in rows
        ]

    def get_faces_for_image(self, image_path: str) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT face_id, metadata FROM detected_faces WHERE image_path = ?",
                (str(image_path),),
            ).fetchall()
        return [
            {"face_id": row["face_id"], "metadata": json.loads(row["metadata"] or "{}")}
            for row in rows
        ]

    def update_face_metadata(self, face_id: str, updates: Dict[str, Any]) -> bool:
        existing = self.get_face(face_id)
        if existing is None:
            return False
        metadata = dict(existing.get("metadata") or {})
        metadata.update(updates)
        metadata["updated_at"] = datetime.now().isoformat()
        with self._lock, self._connect() as connection:
            connection.execute(
                "UPDATE detected_faces SET metadata = ?, updated_at = ? WHERE face_id = ?",
                (_json_dump(metadata), metadata["updated_at"], str(face_id)),
            )
        self._notify("update", {"face_id": str(face_id), "metadata": metadata})
        return True

    def get_faces_by_person_id(self, person_id: str) -> List[Dict[str, Any]]:
        """Return metadata-only faces of one person (indexed SQL lookup)."""
        target = str(person_id or "")
        try:
            with self._lock, self._connect() as connection:
                rows = connection.execute(
                    "SELECT face_id, metadata FROM detected_faces "
                    "WHERE json_extract(metadata, '$.person_id') = ? "
                    "ORDER BY face_id",
                    (target,),
                ).fetchall()
            return [
                {
                    "face_id": row["face_id"],
                    "metadata": json.loads(row["metadata"] or "{}"),
                    "embedding": None,
                }
                for row in rows
            ]
        except sqlite3.OperationalError:
            pass
        return [
            {
                "face_id": row["face_id"],
                "metadata": row["metadata"],
                "embedding": None,
            }
            for row in self.get_all_faces_metadata()
            if str((row.get("metadata") or {}).get("person_id") or "") == target
        ]

    def get_faces_for_images(self, image_paths: Iterable[str]) -> List[Dict[str, Any]]:
        """Return metadata-only faces for a set of image paths."""
        paths = sorted({str(path) for path in image_paths if path})
        if not paths:
            return []
        matches: List[Dict[str, Any]] = []
        try:
            with self._lock, self._connect() as connection:
                for start in range(0, len(paths), 200):
                    chunk = paths[start:start + 200]
                    placeholders = ",".join("?" for _ in chunk)
                    rows = connection.execute(
                        "SELECT face_id, metadata FROM detected_faces "
                        f"WHERE image_path IN ({placeholders}) ORDER BY face_id",
                        chunk,
                    ).fetchall()
                    matches.extend(
                        {
                            "face_id": row["face_id"],
                            "metadata": json.loads(row["metadata"] or "{}"),
                            "embedding": None,
                        }
                        for row in rows
                    )
            return matches
        except sqlite3.OperationalError:
            pass
        wanted = set(paths)
        return [
            {"face_id": row["face_id"], "metadata": row["metadata"], "embedding": None}
            for row in self.get_all_faces_metadata()
            if str((row.get("metadata") or {}).get("image_path") or "") in wanted
        ]

    def search_faces_by_name(self, search_term: str) -> List[Dict[str, Any]]:
        """Return metadata-only faces whose person name contains the term."""
        from face_core.metadata_index import fold_name

        term = fold_name(search_term)
        if not term:
            return []
        matched = []
        for row in self.get_all_faces_metadata():
            metadata = row.get("metadata") or {}
            names = (
                fold_name(metadata.get("full_name")),
                fold_name(metadata.get("first_name")),
                fold_name(metadata.get("last_name")),
            )
            if any(term in value for value in names):
                matched.append({
                    "face_id": row["face_id"],
                    "metadata": metadata,
                    "embedding": None,
                })
        matched.sort(key=lambda row: str(row.get("face_id") or ""))
        return matched

    def get_faces_with_errors(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return metadata-only detections that recorded processing errors."""
        bounded = max(1, min(int(limit), 1000))
        try:
            with self._lock, self._connect() as connection:
                rows = connection.execute(
                    "SELECT face_id, metadata FROM detected_faces "
                    "WHERE COALESCE(json_extract(metadata, '$.processing_errors'), '') <> '' "
                    "ORDER BY updated_at DESC, face_id LIMIT ?",
                    (bounded,),
                ).fetchall()
            return [
                {
                    "face_id": row["face_id"],
                    "metadata": json.loads(row["metadata"] or "{}"),
                    "embedding": None,
                }
                for row in rows
            ]
        except sqlite3.OperationalError:
            pass
        return [
            {"face_id": row["face_id"], "metadata": row["metadata"], "embedding": None}
            for row in self.get_all_faces_metadata()
            if str((row.get("metadata") or {}).get("processing_errors") or "")
        ][:bounded]

    def count(self) -> int:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS total FROM detected_faces"
            ).fetchone()
        return int(row["total"] if row else 0)

    def count_for_image(self, image_path: str) -> int:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS total FROM detected_faces WHERE image_path = ?",
                (str(image_path),),
            ).fetchone()
        return int(row["total"] if row else 0)

    def get_person_ids(self) -> List[str]:
        try:
            with self._lock, self._connect() as connection:
                rows = connection.execute(
                    "SELECT DISTINCT json_extract(metadata, '$.person_id') AS pid "
                    "FROM detected_faces WHERE pid IS NOT NULL AND pid <> '' ORDER BY pid"
                ).fetchall()
            return [str(row["pid"]).strip() for row in rows if str(row["pid"]).strip()]
        except sqlite3.OperationalError:
            pass
        person_ids = set()
        for row in self.get_all_faces_metadata():
            person_id = str((row.get("metadata") or {}).get("person_id") or "").strip()
            if person_id:
                person_ids.add(person_id)
        return sorted(person_ids)
