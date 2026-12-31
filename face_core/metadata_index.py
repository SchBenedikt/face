"""Indexed SQLite metadata layer for fast face, person and media queries.

ChromaDB stores vectors and metadata together, but it cannot sort or filter
large metadata sets cheaply. This module keeps a derived, denormalized SQLite
copy of face metadata next to the vector store. It is never the source of
truth: it can be rebuilt from ChromaDB and the detected-face sidecar at any
time, and the store falls back to its bounded scans when the index is off or
unavailable.

Design notes
------------
* One narrow table ``faces`` holds indexed scalar columns plus the complete
  metadata JSON, so returned records stay identical to ChromaDB metadata.
* Names are normalized with Unicode NFKD, combining marks removed and
  casefolded. ``Muller`` matches ``Müller`` and Cyrillic/other scripts match
  by case. Queries use ``instr()`` over normalized columns.
* Sort and lookup combinations have targeted composite indexes (see
  ``_SCHEMA_SQL``). ``scripts/benchmark_metadata_index.py`` and the docs in
  ``docs/DATABASE.md`` record EXPLAIN plans and measured timings.
* Deleted faces leave a tombstone row in ``deleted_faces`` for incremental
  synchronization. Re-adding the same face ID clears its tombstone.
* ``schema_version`` in ``meta`` controls safe schema upgrades: an older
  derived table is dropped and rebuilt from the source stores.

No embeddings or pixels are stored here.
"""
from __future__ import annotations

import base64
import json
import math
import os
import sqlite3
import threading
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

METADATA_INDEX_FILENAME = "face_metadata.db"
SCHEMA_VERSION = 2
SORT_COLUMNS = {
    None: "face_id",
    "face_id": "face_id",
    "added_at": "added_at",
    "image_path": "image_path",
    "person_name": "person_name",
}

_SCHEMA_SQL = (
    """
    CREATE TABLE IF NOT EXISTS faces (
        face_id TEXT PRIMARY KEY,
        image_path TEXT NOT NULL DEFAULT '',
        person_id TEXT NOT NULL DEFAULT '',
        first_name TEXT NOT NULL DEFAULT '',
        middle_names TEXT NOT NULL DEFAULT '',
        last_name TEXT NOT NULL DEFAULT '',
        full_name TEXT NOT NULL DEFAULT '',
        person_name TEXT NOT NULL DEFAULT '',
        full_name_folded TEXT NOT NULL DEFAULT '',
        first_name_folded TEXT NOT NULL DEFAULT '',
        last_name_folded TEXT NOT NULL DEFAULT '',
        birth_date TEXT NOT NULL DEFAULT '',
        birth_place TEXT NOT NULL DEFAULT '',
        notes TEXT NOT NULL DEFAULT '',
        added_at TEXT NOT NULL DEFAULT '',
        updated_at TEXT NOT NULL DEFAULT '',
        changed_at TEXT NOT NULL DEFAULT '',
        location TEXT NOT NULL DEFAULT '',
        quality_score REAL,
        detection_confidence REAL,
        recognition_state TEXT NOT NULL DEFAULT '',
        embedding_status TEXT NOT NULL DEFAULT '',
        hidden INTEGER NOT NULL DEFAULT 0,
        source TEXT NOT NULL DEFAULT 'vector',
        metadata_json TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS deleted_faces (
        face_id TEXT PRIMARY KEY,
        deleted_at TEXT NOT NULL,
        person_id TEXT NOT NULL DEFAULT ''
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS person_names (
        person_id TEXT PRIMARY KEY,
        full_name_folded TEXT NOT NULL DEFAULT '',
        first_name_folded TEXT NOT NULL DEFAULT '',
        last_name_folded TEXT NOT NULL DEFAULT ''
    )
    """,
    # Person and media lookups: filter by media, person or hidden state.
    "CREATE INDEX IF NOT EXISTS idx_faces_image_person ON faces(image_path, person_id)",
    "CREATE INDEX IF NOT EXISTS idx_faces_person_hidden ON faces(person_id, hidden)",
    ("CREATE INDEX IF NOT EXISTS idx_faces_person_added "
     "ON faces(person_id, hidden, added_at, face_id)"),
    "CREATE INDEX IF NOT EXISTS idx_faces_hidden_face_id ON faces(hidden, face_id)",
    # Sorted and filtered pages: leading hidden flag supports default listings.
    "CREATE INDEX IF NOT EXISTS idx_faces_added ON faces(hidden, added_at, face_id)",
    "CREATE INDEX IF NOT EXISTS idx_faces_image ON faces(hidden, image_path, face_id)",
    "CREATE INDEX IF NOT EXISTS idx_faces_name ON faces(hidden, person_name, face_id)",
    # Unassigned-face queries (partial index keeps the unnamed subset small).
    ("CREATE INDEX IF NOT EXISTS idx_faces_unnamed ON faces(hidden, added_at, face_id) "
    "WHERE person_id = ''"),
    # Incremental sync and deletion tombstones.
    "CREATE INDEX IF NOT EXISTS idx_faces_changed ON faces(changed_at, face_id)",
    "CREATE INDEX IF NOT EXISTS idx_deleted_changed ON deleted_faces(deleted_at, face_id)",
)


def fold_name(value: Any) -> str:
    """Normalize a name for accent- and case-insensitive substring search."""
    text = unicodedata.normalize("NFKD", str(value or ""))
    stripped = "".join(ch for ch in text if not unicodedata.combining(ch))
    return " ".join(stripped.casefold().split())


def clean_person_id(raw: Any) -> str:
    """Normalize a stored person id (handles legacy list-string values)."""
    if raw is None:
        return ""
    person_id = str(raw).strip()
    if person_id.startswith("[") and person_id.endswith("]"):
        inner = person_id[1:-1].strip()
        if inner:
            person_id = inner.split(",")[0].strip().strip("'\"")
    if not person_id or person_id.lower() in {"none", "null", "nan"}:
        return ""
    return person_id


def encode_cursor(values: Sequence[str]) -> str:
    """Encode a small keyset cursor as URL-safe base64 JSON."""
    raw = json.dumps(list(values), ensure_ascii=False).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def decode_cursor(token: str) -> list[str]:
    """Decode a cursor produced by :func:`encode_cursor`."""
    text = str(token or "").strip()
    if not text:
        raise ValueError("cursor must not be empty")
    try:
        padded = text + "=" * (-len(text) % 4)
        value = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except Exception as exc:
        raise ValueError("invalid cursor") from exc
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError("invalid cursor")
    return value


def validate_iso_timestamp(value: str, name: str = "since") -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{name} must be an ISO 8601 timestamp")
    try:
        datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{name} must be an ISO 8601 timestamp") from exc
    return text


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _values_equal(left: Any, right: Any) -> bool:
    """Compare metadata values, tolerating float32 storage rounding.

    ChromaDB returns metadata numbers with float32 precision while SQLite may
    hold the original Python float. A tiny relative/absolute tolerance keeps
    deep integrity checks useful without hiding real metadata changes.
    """
    if left == right:
        return True
    if isinstance(left, bool) or isinstance(right, bool):
        return False
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(float(left), float(right), rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _values_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _values_equal(a, b) for a, b in zip(left, right)
        )
    return False


def build_row(face_id: str, metadata: dict[str, Any], source: str) -> dict[str, Any]:
    """Extract indexed columns from one face metadata dictionary."""
    meta = dict(metadata or {})
    first_name = str(meta.get("first_name") or "")
    middle_names = str(meta.get("middle_names") or "")
    last_name = str(meta.get("last_name") or "")
    full_name = str(meta.get("full_name") or "")
    person_id = clean_person_id(meta.get("person_id"))
    added_at = str(meta.get("added_at") or "")
    updated_at = str(meta.get("updated_at") or "")
    person_name = full_name or str(meta.get("person_name") or "")
    location = meta.get("location")
    if isinstance(location, (list, tuple)):
        location = ",".join(str(int(part)) for part in location[:4]) if len(location) >= 4 else ""
    elif isinstance(location, dict):
        try:
            location = (
                f"{int(location['top'])},{int(location['right'])},"
                f"{int(location['bottom'])},{int(location['left'])}"
            )
        except (KeyError, TypeError, ValueError):
            location = ""
    return {
        "face_id": str(face_id),
        "image_path": str(meta.get("image_path") or ""),
        "person_id": person_id,
        "first_name": first_name,
        "middle_names": middle_names,
        "last_name": last_name,
        "full_name": full_name,
        "person_name": person_name,
        "full_name_folded": fold_name(full_name or person_name),
        "first_name_folded": fold_name(first_name),
        "last_name_folded": fold_name(last_name),
        "birth_date": str(meta.get("birth_date") or ""),
        "birth_place": str(meta.get("birth_place") or ""),
        "notes": str(meta.get("notes") or ""),
        "added_at": added_at,
        "updated_at": updated_at,
        "changed_at": updated_at or added_at,
        "location": str(location or ""),
        "quality_score": _as_float(meta.get("quality_score")),
        "detection_confidence": _as_float(meta.get("detection_confidence")),
        "recognition_state": str(meta.get("recognition_state") or ""),
        "embedding_status": str(meta.get("embedding_status") or ""),
        "hidden": 1 if meta.get("hidden") else 0,
        "source": "sidecar" if str(source) == "sidecar" else "vector",
        "metadata_json": json.dumps(meta, ensure_ascii=False, default=str),
    }


_COLUMNS = (
    "face_id", "image_path", "person_id", "first_name", "middle_names",
    "last_name", "full_name", "person_name", "full_name_folded",
    "first_name_folded", "last_name_folded", "birth_date", "birth_place",
    "notes", "added_at", "updated_at", "changed_at", "location",
    "quality_score", "detection_confidence", "recognition_state",
    "embedding_status", "hidden", "source", "metadata_json",
)
_UPSERT_SQL = (
    f"INSERT INTO faces ({', '.join(_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in _COLUMNS)}) "
    "ON CONFLICT(face_id) DO UPDATE SET "
    + ", ".join(f"{column}=excluded.{column}" for column in _COLUMNS if column != "face_id")
)
_INSERT_SQL = (
    f"INSERT OR REPLACE INTO faces ({', '.join(_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in _COLUMNS)})"
)


def _fts_value(person_id: str, full: str, first: str, last: str) -> tuple[str, str, str, str] | None:
    """Return one FTS row, skipping name parts already contained in full_name."""
    if first and first in full:
        first = ""
    if last and last in full:
        last = ""
    if not (full or first or last):
        return None
    return (person_id, full, first, last)


def _person_name_map(rows: Iterable[dict[str, Any]]) -> dict[str, tuple[str, str, str]]:
    """Collect the latest folded name values per non-empty person_id."""
    names: dict[str, tuple[str, str, str]] = {}
    for row in rows:
        person_id = str(row.get("person_id") or "")
        if not person_id:
            continue
        names[person_id] = (
            str(row.get("full_name_folded") or row.get("person_name") or ""),
            str(row.get("first_name_folded") or ""),
            str(row.get("last_name_folded") or ""),
        )
    return names


class FaceMetadataIndex:
    """SQLite metadata index derived from the vector store and sidecar."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self._lock = threading.RLock()
        self._fts_available = False
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    # -- connection / schema -------------------------------------------------
    def _open(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.db_path), timeout=15.0)
        connection.row_factory = sqlite3.Row
        return connection

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            connection = self._open()
            try:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute("PRAGMA synchronous=NORMAL")
                yield connection
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                connection.close()

    @contextmanager
    def _reader(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            connection = self._open()
            try:
                yield connection
            finally:
                connection.close()

    def _ensure_schema(self) -> None:
        with self._transaction() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            row = connection.execute(
                "SELECT value FROM meta WHERE key = 'schema_version'"
            ).fetchone()
            if row is not None and str(row["value"]) != str(SCHEMA_VERSION):
                # Derived data only: an older schema is dropped and rebuilt
                # from the authoritative stores by ensure_synced().
                connection.execute("DROP TABLE IF EXISTS faces")
                connection.execute("DROP TABLE IF EXISTS deleted_faces")
                connection.execute("DROP TABLE IF EXISTS person_names")
                for legacy_table in ("faces_fts", "person_names_fts"):
                    try:
                        connection.execute(f"DROP TABLE IF EXISTS {legacy_table}")
                    except sqlite3.OperationalError:
                        pass
            for statement in _SCHEMA_SQL:
                connection.execute(statement)
            connection.execute(
                "INSERT INTO meta(key, value) VALUES ('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(SCHEMA_VERSION),),
            )
            self._fts_available = False
            try:
                connection.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS person_names_fts USING fts5("
                    "person_id UNINDEXED, full_name_folded, first_name_folded, "
                    "last_name_folded, tokenize='trigram')"
                )
                self._fts_available = True
            except sqlite3.OperationalError:
                # SQLite without the FTS5 trigram tokenizer: substring search
                # falls back to instr() over the normalized columns.
                self._fts_available = False

    def _sync_person_names(self, connection: sqlite3.Connection, rows: list[dict[str, Any]]) -> None:
        """Update the deduplicated per-person name table and its FTS5 index."""
        names = _person_name_map(rows)
        if not names:
            return
        ids = list(names)
        existing: dict[str, tuple[str, str, str]] = {}
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            placeholders = ",".join("?" for _ in chunk)
            for row in connection.execute(
                "SELECT person_id, full_name_folded, first_name_folded, last_name_folded "
                f"FROM person_names WHERE person_id IN ({placeholders})",
                chunk,
            ).fetchall():
                existing[str(row[0])] = (str(row[1]), str(row[2]), str(row[3]))
        changed: list[tuple[str, str, str, str]] = []
        for person_id, value in names.items():
            if existing.get(person_id) == value:
                continue
            changed.append((person_id, value[0], value[1], value[2]))
        if not changed:
            return
        connection.executemany(
            "INSERT INTO person_names(person_id, full_name_folded, first_name_folded, last_name_folded) "
            "VALUES (?, ?, ?, ?) ON CONFLICT(person_id) DO UPDATE SET "
            "full_name_folded=excluded.full_name_folded, "
            "first_name_folded=excluded.first_name_folded, "
            "last_name_folded=excluded.last_name_folded",
            changed,
        )
        if not self._fts_available:
            return
        for start in range(0, len(changed), 500):
            chunk = changed[start:start + 500]
            placeholders = ",".join("?" for _ in chunk)
            connection.execute(
                f"DELETE FROM person_names_fts WHERE person_id IN ({placeholders})",
                [item[0] for item in chunk],
            )
            fts_values = [
                value
                for item in chunk
                if (value := _fts_value(item[0], item[1], item[2], item[3])) is not None
            ]
            if fts_values:
                connection.executemany(
                    "INSERT INTO person_names_fts(person_id, full_name_folded, "
                    "first_name_folded, last_name_folded) VALUES (?, ?, ?, ?)",
                    fts_values,
                )

    @staticmethod
    def _bump_write_revision(connection: sqlite3.Connection) -> None:
        """Increment a shared write counter visible to other store instances."""
        connection.execute(
            "INSERT INTO meta(key, value) VALUES ('write_revision', '1') "
            "ON CONFLICT(key) DO UPDATE SET value = "
            "CAST(CAST(excluded.value AS INTEGER) + 1 AS TEXT)"
        )

    def write_revision(self) -> int:
        """Return the shared write counter stored in the index metadata."""
        try:
            value = self._meta_value("write_revision") or "0"
            return int(value)
        except (TypeError, ValueError):
            return 0

    # -- writes --------------------------------------------------------------
    def upsert_many(self, items: Iterable[tuple[str, dict[str, Any], str]]) -> int:
        """Insert or replace rows and clear matching deletion tombstones."""
        rows = [
            build_row(str(face_id), metadata, source)
            for face_id, metadata, source in items
            if str(face_id)
        ]
        if not rows:
            return 0
        values = [tuple(row[column] for column in _COLUMNS) for row in rows]
        ids = [(row["face_id"],) for row in rows]
        with self._transaction() as connection:
            connection.executemany(_UPSERT_SQL, values)
            connection.executemany("DELETE FROM deleted_faces WHERE face_id = ?", ids)
            self._sync_person_names(connection, rows)
            self._bump_write_revision(connection)
        return len(rows)

    def upsert_one(self, face_id: str, metadata: dict[str, Any], source: str = "vector") -> bool:
        return bool(self.upsert_many([(face_id, metadata, source)]))

    def delete_faces(
        self,
        face_ids: Iterable[str],
        *,
        tombstone: bool = True,
        deleted_at: str | None = None,
    ) -> int:
        """Remove rows from the index and record sync tombstones."""
        ids = sorted({str(face_id) for face_id in face_ids if str(face_id)})
        if not ids:
            return 0
        now = deleted_at or datetime.now().isoformat()
        removed = 0
        with self._transaction() as connection:
            for start in range(0, len(ids), 500):
                chunk = ids[start:start + 500]
                placeholders = ",".join("?" for _ in chunk)
                existing = connection.execute(
                    f"SELECT face_id, person_id FROM faces WHERE face_id IN ({placeholders})",
                    chunk,
                ).fetchall()
                person_ids = {row["face_id"]: row["person_id"] for row in existing}
                cursor = connection.execute(
                    f"DELETE FROM faces WHERE face_id IN ({placeholders})", chunk
                )
                removed += int(cursor.rowcount or 0)
                if tombstone:
                    connection.executemany(
                        "INSERT INTO deleted_faces(face_id, deleted_at, person_id) VALUES (?, ?, ?) "
                        "ON CONFLICT(face_id) DO UPDATE SET deleted_at=excluded.deleted_at, "
                        "person_id=excluded.person_id",
                        [(face_id, now, person_ids.get(face_id, "")) for face_id in chunk],
                    )
            if tombstone:
                self._prune_tombstones(connection)
            self._bump_write_revision(connection)
        return removed

    @staticmethod
    def _retention_days() -> int:
        raw = os.environ.get("FACE_TOMBSTONE_RETENTION_DAYS", "30").strip()
        try:
            return int(raw)
        except ValueError:
            return 30

    def _prune_tombstones(self, connection: sqlite3.Connection) -> int:
        days = self._retention_days()
        if days <= 0:
            return 0
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()
        cursor = connection.execute(
            "DELETE FROM deleted_faces WHERE deleted_at < ?", (cutoff,)
        )
        return int(cursor.rowcount or 0)

    def prune_tombstones(self, retention_days: int | None = None) -> int:
        """Drop deletion tombstones older than the retention window."""
        days = self._retention_days() if retention_days is None else int(retention_days)
        if days <= 0:
            return 0
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()
        with self._transaction() as connection:
            cursor = connection.execute(
                "DELETE FROM deleted_faces WHERE deleted_at < ?", (cutoff,)
            )
            pruned = int(cursor.rowcount or 0)
        return pruned

    def clear_all(self, *, clear_tombstones: bool = True) -> None:
        """Remove every derived row and compact the file (privacy deletion)."""
        with self._transaction() as connection:
            connection.execute("DELETE FROM faces")
            connection.execute("DELETE FROM person_names")
            if clear_tombstones:
                connection.execute("DELETE FROM deleted_faces")
            if self._fts_available:
                connection.execute("DELETE FROM person_names_fts")
            self._bump_write_revision(connection)
        with self._lock:
            connection = self._open()
            try:
                connection.execute("PRAGMA secure_delete=ON")
                connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                connection.execute("VACUUM")
                connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.OperationalError:
                pass
            finally:
                connection.close()

    def rebuild(
        self,
        vector_items: Iterable[tuple[str, dict[str, Any]]],
        sidecar_items: Iterable[dict[str, Any]],
    ) -> dict[str, int]:
        """Recreate the index from authoritative face rows."""
        rows: list[dict[str, Any]] = []
        counts = {"vector": 0, "sidecar": 0}
        for item in vector_items:
            face_id, metadata = item[0], item[1]
            if not str(face_id):
                continue
            rows.append(build_row(str(face_id), metadata, "vector"))
            counts["vector"] += 1
        for item in sidecar_items:
            if isinstance(item, dict):
                face_id = item.get("face_id")
                metadata = item.get("metadata") or {}
            else:
                face_id, metadata = item[0], item[1]
            if not str(face_id or ""):
                continue
            rows.append(build_row(str(face_id), metadata, "sidecar"))
            counts["sidecar"] += 1
        with self._transaction() as connection:
            connection.execute("DELETE FROM faces")
            connection.execute("DELETE FROM person_names")
            if self._fts_available:
                try:
                    connection.execute("DELETE FROM person_names_fts")
                except sqlite3.OperationalError:
                    self._fts_available = False
            for start in range(0, len(rows), 1000):
                chunk = rows[start:start + 1000]
                connection.executemany(
                    _INSERT_SQL,
                    [tuple(row[column] for column in _COLUMNS) for row in chunk],
                )
            names = _person_name_map(rows)
            name_rows = [(pid, *value) for pid, value in names.items()]
            for start in range(0, len(name_rows), 1000):
                connection.executemany(
                    "INSERT INTO person_names(person_id, full_name_folded, first_name_folded, last_name_folded) "
                    "VALUES (?, ?, ?, ?)",
                    name_rows[start:start + 1000],
                )
            if self._fts_available:
                fts_values = [
                    value
                    for pid, full, first, last in name_rows
                    if (value := _fts_value(pid, full, first, last)) is not None
                ]
                for start in range(0, len(fts_values), 1000):
                    connection.executemany(
                        "INSERT INTO person_names_fts(person_id, full_name_folded, "
                        "first_name_folded, last_name_folded) VALUES (?, ?, ?, ?)",
                        fts_values[start:start + 1000],
                    )
            connection.execute(
                "INSERT INTO meta(key, value) VALUES ('last_rebuild_at', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (datetime.now().isoformat(),),
            )
            self._bump_write_revision(connection)
        return counts

    def ensure_synced(
        self,
        *,
        vector_count: int,
        sidecar_count: int,
        rebuild: Any,
    ) -> bool:
        """Rebuild the index when counts differ or the file is damaged."""
        try:
            with self._reader() as connection:
                quick = connection.execute("PRAGMA quick_check").fetchone()
                sqlite_ok = quick is not None and str(quick[0]) == "ok"
                if self._fts_available:
                    try:
                        fts_count = int(
                            connection.execute(
                                "SELECT COUNT(*) FROM person_names_fts"
                            ).fetchone()[0]
                        )
                        named_count = int(
                            connection.execute(
                                "SELECT COUNT(*) FROM person_names WHERE "
                                "full_name_folded <> '' OR first_name_folded <> '' "
                                "OR last_name_folded <> ''"
                            ).fetchone()[0]
                        )
                        fts_ok = fts_count == named_count
                    except sqlite3.OperationalError:
                        fts_ok = False
                else:
                    fts_ok = True
        except sqlite3.Error:
            sqlite_ok = False
            fts_ok = False
        counts = self.source_counts()
        if (
            sqlite_ok
            and fts_ok
            and counts.get("vector", 0) == int(vector_count)
            and counts.get("sidecar", 0) == int(sidecar_count)
        ):
            return False
        rebuild()
        return True

    # -- reads ---------------------------------------------------------------
    def source_counts(self) -> dict[str, int]:
        with self._reader() as connection:
            rows = connection.execute(
                "SELECT source, COUNT(*) AS total FROM faces GROUP BY source"
            ).fetchall()
        counts = {"vector": 0, "sidecar": 0}
        for row in rows:
            counts[str(row["source"])] = int(row["total"])
        return counts

    def _meta_value(self, key: str) -> str | None:
        with self._reader() as connection:
            row = connection.execute(
                "SELECT value FROM meta WHERE key = ?", (key,)
            ).fetchone()
        return str(row["value"]) if row is not None else None

    def integrity(
        self,
        *,
        vector_count: int,
        sidecar_count: int,
        vector_ids: Iterable[str] | None = None,
        sidecar_ids: Iterable[str] | None = None,
        expected_rows: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Report whether the derived index matches the source stores.

        With ``vector_ids``/``sidecar_ids`` the face ID sets are compared.
        With ``expected_rows`` (built from the source metadata) the indexed
        scalar columns and metadata JSON are also compared, so a same-count
        row with stale person or name values is reported.
        """
        with self._reader() as connection:
            quick = connection.execute("PRAGMA quick_check").fetchone()
            quick_result = str(quick[0]) if quick is not None else "unknown"
        counts = self.source_counts()
        expected = {"vector": int(vector_count), "sidecar": int(sidecar_count)}
        report: dict[str, Any] = {
            "ok": quick_result == "ok" and counts == expected,
            "sqlite_ok": quick_result == "ok",
            "schema_version": self._meta_value("schema_version"),
            "last_rebuild_at": self._meta_value("last_rebuild_at"),
            "db_bytes": self.db_path.stat().st_size if self.db_path.exists() else 0,
            "schema_counts": counts,
            "source_counts": expected,
            "counts_match": counts == expected,
        }
        if vector_ids is not None or sidecar_ids is not None or expected_rows is not None:
            with self._reader() as connection:
                rows = connection.execute("SELECT * FROM faces").fetchall()
            indexed = {str(row["face_id"]): row for row in rows}
            expected_ids: dict[str, str] = {}
            for source, ids in (("vector", vector_ids or ()), ("sidecar", sidecar_ids or ())):
                for face_id in ids:
                    if str(face_id):
                        expected_ids[str(face_id)] = source
            if expected_rows is not None:
                for face_id in expected_rows:
                    if str(face_id):
                        expected_ids.setdefault(str(face_id), "")
            missing = sorted(set(expected_ids) - set(indexed))
            orphans = sorted(set(indexed) - set(expected_ids))
            stale: list[str] = []
            if expected_rows is not None:
                for face_id, expected_row in expected_rows.items():
                    stored = indexed.get(str(face_id))
                    if stored is None:
                        continue
                    mismatched = any(
                        not _values_equal(stored[column], expected_row.get(column))
                        for column in _COLUMNS
                        if column not in {"metadata_json", "source"}
                    )
                    if not mismatched:
                        mismatched = not _values_equal(
                            self._decode_metadata(stored["metadata_json"]),
                            self._decode_metadata(expected_row.get("metadata_json")),
                        )
                    if mismatched:
                        stale.append(str(face_id))
                stale.sort()
            report["deep"] = {
                "checked": True,
                "missing_count": len(missing),
                "orphan_count": len(orphans),
                "missing_sample": missing[:20],
                "orphan_sample": orphans[:20],
            }
            if expected_rows is not None:
                report["deep"]["stale_count"] = len(stale)
                report["deep"]["stale_sample"] = stale[:20]
            report["ok"] = (
                report["ok"] and not missing and not orphans and not stale
            )
        return report

    @staticmethod
    def _decode_metadata(raw: Any) -> dict[str, Any]:
        try:
            value = json.loads(raw or "{}")
        except (TypeError, ValueError):
            value = {}
        return value if isinstance(value, dict) else {}

    def _face_rows(self, rows: Iterable[sqlite3.Row], *, include_embedding: bool = False) -> list[dict[str, Any]]:
        result = []
        for row in rows:
            item: dict[str, Any] = {
                "face_id": str(row["face_id"]),
                "metadata": self._decode_metadata(row["metadata_json"]),
            }
            if include_embedding:
                item["embedding"] = None
            result.append(item)
        return result

    def page_faces(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        sort_by: str | None = None,
        descending: bool = False,
        person_id: str | None = None,
        image_path: str | None = None,
        unnamed: bool | None = None,
        include_hidden: bool = False,
        after: str | None = None,
    ) -> dict[str, Any]:
        """Filtered, sorted face page with offset or keyset cursor paging."""
        limit = int(limit)
        offset = int(offset)
        if limit < 1 or offset < 0:
            raise ValueError("limit must be >= 1 and offset must be >= 0")
        if sort_by not in SORT_COLUMNS:
            raise ValueError(f"unsupported sort_by: {sort_by!r}")
        column = SORT_COLUMNS[sort_by]
        direction = "DESC" if descending else "ASC"

        filters: list[str] = []
        params: list[Any] = []
        if not include_hidden:
            filters.append("hidden = 0")
        if person_id is not None:
            filters.append("person_id = ?")
            params.append(clean_person_id(person_id))
        if image_path is not None:
            filters.append("image_path = ?")
            params.append(str(image_path))
        if unnamed is True:
            filters.append("person_id = ''")
        elif unnamed is False:
            filters.append("person_id <> ''")

        boundary_filters: list[str] = []
        boundary_params: list[Any] = []
        boundary_set = False
        if after is not None and str(after).strip():
            values = decode_cursor(str(after))
            if len(values) != 2:
                raise ValueError("invalid cursor")
            sort_value, face_id = values
            boundary_set = True
            if column == "face_id":
                boundary_filters.append(f"face_id {'<' if descending else '>'} ?")
                boundary_params.append(face_id)
            else:
                operator = "<" if descending else ">"
                boundary_filters.append(
                    f"({column} {operator} ? OR ({column} = ? AND face_id {operator} ?))"
                )
                boundary_params.extend([sort_value, sort_value, face_id])

        where_all = " AND ".join(filters) if filters else "1=1"
        where_page = where_all
        if boundary_set:
            where_page = f"({where_all}) AND " + " AND ".join(boundary_filters)
        order = f"{column} {direction}" if column == "face_id" else (
            f"{column} {direction}, face_id {direction}"
        )
        page_offset = 0 if boundary_set else offset
        with self._reader() as connection:
            total = int(
                connection.execute(
                    f"SELECT COUNT(*) AS total FROM faces WHERE {where_all}", params
                ).fetchone()["total"]
            )
            rows = connection.execute(
                f"SELECT face_id, metadata_json, {column} AS sort_value FROM faces "
                f"WHERE {where_page} ORDER BY {order} LIMIT ? OFFSET ?",
                [*params, *boundary_params, limit + 1, page_offset],
            ).fetchall()
        has_more = len(rows) > limit
        page_rows = rows[:limit]
        faces = self._face_rows(page_rows)
        next_cursor = None
        if has_more and page_rows:
            last = page_rows[-1]
            sort_value = str(last["sort_value"] if last["sort_value"] is not None else "")
            next_cursor = encode_cursor([sort_value, str(last["face_id"])])
        return {
            "faces": faces,
            "total": total,
            "offset": page_offset,
            "limit": limit,
            "has_more": has_more,
            "sort_by": sort_by,
            "descending": bool(descending),
            "next_cursor": next_cursor,
        }

    def search_faces_by_name(self, search_term: str) -> list[dict[str, Any]]:
        """Faces whose assigned person name contains the folded search term."""
        term = fold_name(search_term)
        if not term:
            return []
        if self._fts_available and len(term) >= 3:
            escaped = term.replace('"', '""')
            try:
                with self._reader() as connection:
                    rows = connection.execute(
                        "SELECT f.face_id, f.metadata_json FROM person_names_fts AS fts "
                        "JOIN faces AS f ON f.person_id = fts.person_id "
                        "WHERE person_names_fts MATCH ? AND f.person_id <> '' AND ("
                        "instr(f.full_name_folded, ?) > 0 OR "
                        "instr(f.first_name_folded, ?) > 0 OR "
                        "instr(f.last_name_folded, ?) > 0"
                        ") ORDER BY f.face_id",
                        (f'"{escaped}"', term, term, term),
                    ).fetchall()
                return self._face_rows(rows, include_embedding=True)
            except sqlite3.OperationalError:
                pass
        with self._reader() as connection:
            rows = connection.execute(
                "SELECT face_id, metadata_json FROM faces "
                "WHERE person_id <> '' AND ("
                "instr(full_name_folded, ?) > 0 OR "
                "instr(first_name_folded, ?) > 0 OR "
                "instr(last_name_folded, ?) > 0"
                ") ORDER BY face_id",
                (term, term, term),
            ).fetchall()
        return self._face_rows(rows, include_embedding=True)

    def changed_since(
        self,
        since: str,
        *,
        limit: int = 500,
        after: str | None = None,
        include_hidden: bool = True,
    ) -> dict[str, Any]:
        """Keyset page of faces added or updated after an ISO timestamp."""
        since_text = validate_iso_timestamp(since, "since")
        limit = int(limit)
        if limit < 1:
            raise ValueError("limit must be >= 1")
        after_text = ""
        after_ts = ""
        after_id = ""
        if after is not None and str(after).strip():
            after_text = str(after).strip()
            if "|" not in after_text:
                raise ValueError("after must be a cursor returned by this endpoint")
            after_ts, after_id = after_text.split("|", 1)
            validate_iso_timestamp(after_ts, "after")
        if after_text:
            boundary_sql = "(changed_at > ? OR (changed_at = ? AND face_id > ?))"
            boundary_params: list[Any] = [after_ts, after_ts, after_id]
        else:
            boundary_sql = "changed_at > ?"
            boundary_params = [since_text]
        hidden_sql = "" if include_hidden else " AND hidden = 0"
        where = f"{boundary_sql}{hidden_sql}"
        with self._reader() as connection:
            total = int(
                connection.execute(
                    f"SELECT COUNT(*) AS total FROM faces WHERE {where}", boundary_params
                ).fetchone()["total"]
            )
            rows = connection.execute(
                f"SELECT face_id, metadata_json, changed_at FROM faces WHERE {where} "
                "ORDER BY changed_at ASC, face_id ASC LIMIT ?",
                [*boundary_params, limit + 1],
            ).fetchall()
        has_more = len(rows) > limit
        page_rows = rows[:limit]
        faces = []
        for row in page_rows:
            faces.append({
                "face_id": str(row["face_id"]),
                "metadata": self._decode_metadata(row["metadata_json"]),
                "changed_at": str(row["changed_at"]),
            })
        if page_rows:
            cursor = f"{page_rows[-1]['changed_at']}|{page_rows[-1]['face_id']}"
        else:
            cursor = after_text or since_text
        return {
            "faces": faces,
            "total": total,
            "limit": limit,
            "has_more": has_more,
            "since": since_text,
            "after": after_text or None,
            "cursor": cursor,
        }

    def deleted_since(
        self,
        since: str,
        *,
        limit: int = 500,
        after: str | None = None,
    ) -> dict[str, Any]:
        """Keyset page of face deletion tombstones after an ISO timestamp."""
        since_text = validate_iso_timestamp(since, "since")
        limit = int(limit)
        if limit < 1:
            raise ValueError("limit must be >= 1")
        after_text = ""
        after_ts = ""
        after_id = ""
        if after is not None and str(after).strip():
            after_text = str(after).strip()
            if "|" not in after_text:
                raise ValueError("after must be a cursor returned by this endpoint")
            after_ts, after_id = after_text.split("|", 1)
            validate_iso_timestamp(after_ts, "after")
        if after_text:
            boundary_sql = "(deleted_at > ? OR (deleted_at = ? AND face_id > ?))"
            boundary_params: list[Any] = [after_ts, after_ts, after_id]
        else:
            boundary_sql = "deleted_at > ?"
            boundary_params = [since_text]
        with self._reader() as connection:
            total = int(
                connection.execute(
                    f"SELECT COUNT(*) AS total FROM deleted_faces WHERE {boundary_sql}",
                    boundary_params,
                ).fetchone()["total"]
            )
            rows = connection.execute(
                f"SELECT face_id, deleted_at FROM deleted_faces WHERE {boundary_sql} "
                "ORDER BY deleted_at ASC, face_id ASC LIMIT ?",
                [*boundary_params, limit + 1],
            ).fetchall()
        has_more = len(rows) > limit
        page_rows = rows[:limit]
        deleted = [
            {"face_id": str(row["face_id"]), "deleted_at": str(row["deleted_at"])}
            for row in page_rows
        ]
        if page_rows:
            cursor = f"{page_rows[-1]['deleted_at']}|{page_rows[-1]['face_id']}"
        else:
            cursor = after_text or since_text
        return {
            "deleted": deleted,
            "total": total,
            "limit": limit,
            "has_more": has_more,
            "since": since_text,
            "after": after_text or None,
            "cursor": cursor,
        }

    def explain(self, sql: str, params: Sequence[Any] = ()) -> list[str]:
        """Return SQLite EXPLAIN QUERY PLAN lines for diagnostics/benchmarks."""
        with self._reader() as connection:
            rows = connection.execute(f"EXPLAIN QUERY PLAN {sql}", tuple(params)).fetchall()
        return [str(row["detail"]) for row in rows]
