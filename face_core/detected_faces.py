"""Sidecar storage for detected faces that have no valid embedding.

A face can be detected correctly while recognition is unavailable (too small,
blurred, failed encoder). Such faces stay visible in the face library and can
be manually named, but their invalid vectors must never enter the vector
index. This module stores their metadata in a small SQLite file next to the
vector database and keeps face IDs stable across rescans.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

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
        self._ensure_schema()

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

    def upsert_faces(self, image_path: str, faces: Iterable[Dict[str, Any]]) -> int:
        """Store unembedded faces for one image, preserving manual names."""
        rows = []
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
        return len(rows)

    def delete_faces_by_image_path(self, image_path: str) -> int:
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM detected_faces WHERE image_path = ?", (str(image_path),)
            )
            return int(cursor.rowcount or 0)

    def delete_face(self, face_id: str) -> bool:
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM detected_faces WHERE face_id = ?", (str(face_id),)
            )
            return bool(cursor.rowcount)

    def clear(self) -> None:
        """Remove all metadata-only detections (privacy delete)."""
        with self._lock, self._connect() as connection:
            connection.execute("DELETE FROM detected_faces")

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
        return True

    def get_faces_by_person_id(self, person_id: str) -> List[Dict[str, Any]]:
        matches = []
        for row in self.get_all_faces_metadata():
            metadata = row.get("metadata") or {}
            if str(metadata.get("person_id") or "") == str(person_id):
                matches.append(
                    {
                        "face_id": row["face_id"],
                        "metadata": metadata,
                        "embedding": None,
                    }
                )
        return matches

    def search_faces_by_name(self, search_term: str) -> List[Dict[str, Any]]:
        term = str(search_term or "").casefold()
        return [
            row
            for row in self.get_all_faces_metadata()
            if term in str((row.get("metadata") or {}).get("full_name") or "").casefold()
        ]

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
        person_ids = set()
        for row in self.get_all_faces_metadata():
            person_id = str((row.get("metadata") or {}).get("person_id") or "").strip()
            if person_id:
                person_ids.add(person_id)
        return sorted(person_ids)
