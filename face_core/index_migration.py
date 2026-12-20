"""Shadow-index migration with validation and atomic collection switching.

A pipeline change (embedding model or detector) makes old rows incompatible
with the active search version. Instead of deleting and rebuilding in place,
a migration writes new rows into a separate shadow collection while the live
index stays searchable. Only after the shadow collection passes validation is
it promoted with a rename sequence; the previous collection is kept as a
backup for rollback.
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

from face_core.similarity import normalise_embedding

MIGRATION_FILENAME = "index_migration.json"
SHADOW_SUFFIX = "__shadow_migration"
BACKUP_SUFFIX = "__backup_"
_MIGRATION_LOCK = threading.RLock()


class IndexMigrationError(RuntimeError):
    """Raised when a shadow index cannot be built, promoted or rolled back."""

    code = "index_migration_error"


def migration_state_path(store: Any) -> Path:
    path = Path(getattr(store, "db_path", "data/face_vectors.db")).expanduser()
    if path.suffix:
        return path.parent / MIGRATION_FILENAME
    return path / MIGRATION_FILENAME


def load_migration_state(store: Any) -> Dict[str, Any]:
    path = migration_state_path(store)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001 - corrupt state is treated as absent
        return {}


def _save_migration_state(store: Any, state: Mapping[str, Any]) -> None:
    path = migration_state_path(store)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(state)
    payload["updated_at"] = datetime.now().isoformat()
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _sanitize_collection_segment(value: Any, fallback: str) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or ""))
    text = re.sub(r"\.{2,}", ".", text).strip("._-")
    return text or fallback


def _fit_collection_name(base: Any, suffix: Any, limit: int = 63) -> str:
    """Build a Chroma-compatible collection name within the 63-char limit."""
    head = _sanitize_collection_segment(base, "face")
    tail = _sanitize_collection_segment(suffix, "index")
    max_head = limit - len(tail) - 1
    if max_head < 3:
        tail = tail[: max(1, limit - 4)].rstrip("._-") or "idx"
        max_head = limit - len(tail) - 1
    head = head[: max(3, max_head)].rstrip("._-") or "fac"
    name = f"{head}_{tail}"[:limit].rstrip("._-")
    if len(name) < 3:
        name = (name + "_idx")[:limit]
    if not name[0].isalnum():
        name = ("f" + name)[:limit]
    if not name[-1].isalnum():
        name = (name[:-1] + "0")[:limit]
    return name


def _normalise_collection_name(value: Any, fallback: str = "shadow") -> str:
    """Sanitize an explicit collection name to Chroma's naming rules."""
    text = _sanitize_collection_segment(value, fallback)
    if len(text) > 63:
        text = _fit_collection_name(text[:31], text[-31:])
    if len(text) < 3:
        text = (text + "_" + fallback)[:63]
    if not text[0].isalnum():
        text = ("f" + text)[:63]
    if not text[-1].isalnum():
        text = (text[:-1] + "0")[:63]
    return text


def _shadow_name(store: Any, target_version: str) -> str:
    base = str(getattr(store, "collection_name", "face_embeddings"))
    version = _sanitize_collection_segment(str(target_version or "new")[:24], "new")
    return _fit_collection_name(base, f"{SHADOW_SUFFIX.strip('_')}_{version}")


def _collect_existing_by_ids(store: Any, ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    found: Dict[str, Dict[str, Any]] = {}
    collection = store.collection
    for start in range(0, len(ids), 500):
        batch = list(ids[start:start + 500])
        try:
            rows = collection.get(ids=batch, include=["metadatas"])
        except Exception:  # noqa: BLE001 - optional preservation
            continue
        for face_id, metadata in zip(rows.get("ids") or [], rows.get("metadatas") or []):
            found[str(face_id)] = dict(metadata or {})
    return found


def _normalise_rows(rows: Iterable[Any]) -> List[Dict[str, Any]]:
    normalised: List[Dict[str, Any]] = []
    for row in rows:
        if isinstance(row, Mapping):
            face_id = str(row.get("face_id") or row.get("id") or "").strip()
            embedding = row.get("embedding")
            metadata = row.get("metadata")
        else:
            try:
                face_id, embedding, metadata = row
            except (TypeError, ValueError):
                continue
            face_id = str(face_id or "").strip()
        if not face_id or embedding is None:
            continue
        vector = normalise_embedding(embedding)
        if vector.size == 0 or not np.all(np.isfinite(vector)) or not np.any(vector):
            raise IndexMigrationError(
                f"row {face_id} has an invalid or zero embedding; migration aborted"
            )
        normalised.append({
            "face_id": face_id,
            "embedding": vector,
            "metadata": dict(metadata or {}),
        })
    return normalised


def build_shadow_index(
    store: Any,
    rows: Iterable[Any],
    *,
    target_pipeline_version: Optional[str] = None,
    target_pipeline_metadata: Optional[Mapping[str, Any]] = None,
    shadow_name: Optional[str] = None,
    overwrite: bool = False,
    batch_size: int = 500,
    allow_partial: bool = False,
) -> Dict[str, Any]:
    """Write new-pipeline rows into a shadow collection without touching live data.

    Person metadata (names, notes, assignment history) is carried over from
    the live index by matching face ids and, across detector changes, by
    one-to-one image/box matching. The live collection is never modified here.
    """
    from face_core.vector_store import (
        _inherit_matched_person_metadata,
        _preserve_face_metadata,
    )

    target_version = str(
        target_pipeline_version
        or getattr(store, "_embedding_pipeline_version", "")
        or "unknown"
    )
    target_meta = dict(
        target_pipeline_metadata
        or getattr(store, "_embedding_pipeline_metadata", {})
        or {}
    )
    normalised = _normalise_rows(rows)
    if not normalised:
        raise IndexMigrationError("no valid rows supplied for the shadow index")
    dimensions = {int(item["embedding"].size) for item in normalised}
    if len(dimensions) != 1:
        raise IndexMigrationError(
            "all shadow rows must have the same embedding dimension: "
            + ", ".join(str(value) for value in sorted(dimensions))
        )

    face_ids = [item["face_id"] for item in normalised]
    if len(set(face_ids)) != len(face_ids):
        duplicates = sorted(
            face_id for face_id, count in Counter(face_ids).items() if count > 1
        )[:10]
        raise IndexMigrationError(f"duplicate face ids in shadow rows: {duplicates}")

    existing_by_id = _collect_existing_by_ids(store, face_ids)
    incoming_metadatas = [dict(item["metadata"]) for item in normalised]
    for index, item in enumerate(normalised):
        existing = existing_by_id.get(item["face_id"])
        if existing:
            preserved = _preserve_face_metadata(existing, incoming_metadatas[index])
            incoming_metadatas[index] = {**preserved, **incoming_metadatas[index]}
    image_paths = sorted({
        str(metadata.get("image_path"))
        for metadata in incoming_metadatas
        if metadata.get("image_path")
    })
    if image_paths:
        existing_images: List[Dict[str, Any]] = []
        getter = getattr(store, "_metadata_for_images", None)
        if callable(getter):
            try:
                existing_images = list(getter(image_paths) or [])
            except Exception:  # noqa: BLE001 - metadata preservation is best effort
                existing_images = []
        if existing_images:
            incoming_metadatas = _inherit_matched_person_metadata(
                incoming_metadatas, existing_images
            )

    for index, item in enumerate(normalised):
        metadata = incoming_metadatas[index]
        metadata.update(target_meta)
        metadata.update({
            "face_id": item["face_id"],
            "embedding_dimension": int(item["embedding"].size),
            "embedding_pipeline_version": target_version,
        })
        if not metadata.get("added_at"):
            metadata["added_at"] = datetime.now().isoformat()
        item["metadata"] = metadata

    with _MIGRATION_LOCK:
        name = (
            _normalise_collection_name(shadow_name, "shadow")
            if shadow_name
            else _shadow_name(store, target_version)
        )
        client = store.client
        if name == store.collection_name:
            raise IndexMigrationError("shadow collection name must differ from the active collection")
        try:
            existing_shadow = client.get_collection(name=name)
        except Exception:  # noqa: BLE001 - collection does not exist
            existing_shadow = None
        if existing_shadow is not None:
            if not overwrite:
                raise IndexMigrationError(
                    f"shadow collection {name} already exists; pass overwrite=True or discard it first"
                )
            client.delete_collection(name=name)
        shadow = client.create_collection(
            name=name,
            configuration={"hnsw": {"space": "l2"}},
            metadata={
                "description": "Face migration shadow index",
                **target_meta,
                "embedding_pipeline_version": target_version,
                "embedding_pipeline_complete": False,
                "migration_source_version": str(
                    getattr(store, "_embedding_pipeline_version", "") or ""
                ),
            },
        )
        step = max(1, int(batch_size))
        try:
            for start in range(0, len(normalised), step):
                batch = normalised[start:start + step]
                shadow.add(
                    ids=[item["face_id"] for item in batch],
                    embeddings=[item["embedding"].tolist() for item in batch],
                    metadatas=[item["metadata"] for item in batch],
                )
        except Exception as exc:  # noqa: BLE001 - remove partial shadow
            try:
                client.delete_collection(name=name)
            except Exception:  # noqa: BLE001 - cleanup is best effort
                pass
            raise IndexMigrationError(f"could not write shadow index: {exc}") from exc

        count = int(shadow.count())
        if count != len(normalised):
            client.delete_collection(name=name)
            raise IndexMigrationError(
                f"shadow index validation failed: expected {len(normalised)} rows, found {count}"
            )
        metadata = dict(shadow.metadata or {})
        if not allow_partial:
            metadata["embedding_pipeline_complete"] = True
            shadow.modify(metadata=metadata)
        state = {
            "status": "ready_partial" if allow_partial else "ready",
            "partial": bool(allow_partial),
            "source_collection": store.collection_name,
            "source_version": str(
                getattr(store, "_embedding_pipeline_version", "") or ""
            ),
            "target_version": target_version,
            "shadow_collection": name,
            "backup_collection": None,
            "expected_rows": len(normalised),
            "shadow_rows": count,
            "dimension": next(iter(dimensions)),
            "started_at": datetime.now().isoformat(),
        }
        _save_migration_state(store, state)
        return state


def build_shadow_from_engine(
    store: Any,
    engine: Any,
    image_paths: Sequence[str | Path],
    *,
    target_pipeline_version: Optional[str] = None,
    target_pipeline_metadata: Optional[Mapping[str, Any]] = None,
    shadow_name: Optional[str] = None,
    overwrite: bool = False,
    progress_callback: Any = None,
    allow_partial: bool = False,
) -> Dict[str, Any]:
    """Reprocess source images with ``engine`` and build a shadow index.

    A partial shadow (some images failed) is never promoted: errors abort by
    default, and ``allow_partial=True`` only keeps a ``ready_partial`` shadow
    for inspection; it must be discarded and rebuilt before migration.
    """
    rows: List[Dict[str, Any]] = []
    errors: List[str] = []
    total = len(image_paths)
    for index, image_path in enumerate(image_paths, start=1):
        try:
            result = engine.process_image(Path(image_path)) or {}
        except Exception as exc:  # noqa: BLE001 - record per-image failure
            errors.append(f"{image_path}: {exc}")
            result = {}
        if result.get("error"):
            errors.append(f"{image_path}: {result.get('error')}")
        for face in result.get("faces") or []:
            embedding = face.get("embedding")
            if embedding is None:
                continue
            face_id = str(face.get("face_id") or "").strip()
            if not face_id:
                continue
            location = face.get("location")
            if isinstance(location, (list, tuple)):
                location = ",".join(str(int(value)) for value in location)
            metadata = {
                key: value
                for key, value in face.items()
                if key not in {"embedding", "location"} and value is not None
            }
            metadata["image_path"] = str(result.get("image_path") or image_path)
            metadata["location"] = location or ""
            metadata["face_id"] = face_id
            rows.append({"face_id": face_id, "embedding": embedding, "metadata": metadata})
        if callable(progress_callback):
            progress_callback(index, total)
    if errors and not rows:
        raise IndexMigrationError("shadow reprocessing failed: " + "; ".join(errors[:5]))
    if errors and not allow_partial:
        raise IndexMigrationError(
            "shadow reprocessing failed for "
            f"{len(errors)} image/item(s): " + "; ".join(errors[:5])
            + "; pass allow_partial=True to keep a partial shadow for inspection"
        )
    state = build_shadow_index(
        store,
        rows,
        target_pipeline_version=target_pipeline_version,
        target_pipeline_metadata=target_pipeline_metadata,
        shadow_name=shadow_name,
        overwrite=overwrite,
        allow_partial=bool(errors and allow_partial),
    )
    state["reprocess_errors"] = errors[:100]
    state["reprocess_error_count"] = len(errors)
    _save_migration_state(store, state)
    return state


def promote_shadow_index(store: Any) -> Dict[str, Any]:
    """Validate the shadow collection and atomically rename it to active."""
    with _MIGRATION_LOCK:
        state = load_migration_state(store)
        if state.get("status") != "ready":
            raise IndexMigrationError(
                f"no ready shadow index to promote (status: {state.get('status') or 'none'})"
            )
        shadow_name = str(state.get("shadow_collection") or "")
        target_version = str(state.get("target_version") or "")
        active_name = str(getattr(store, "collection_name", ""))
        if not shadow_name or not active_name or shadow_name == active_name:
            raise IndexMigrationError("migration state has invalid collection names")
        client = store.client
        try:
            shadow = client.get_collection(name=shadow_name)
        except Exception as exc:  # noqa: BLE001
            raise IndexMigrationError(f"shadow collection is missing: {exc}") from exc
        expected_rows = int(state.get("expected_rows") or 0)
        if expected_rows <= 0 or int(shadow.count()) != expected_rows:
            raise IndexMigrationError(
                "shadow index validation failed: "
                f"expected {expected_rows} rows, found {shadow.count()}"
            )
        shadow_metadata = dict(shadow.metadata or {})
        if shadow_metadata.get("embedding_pipeline_version") != target_version:
            raise IndexMigrationError("shadow index pipeline metadata does not match target")
        if not shadow_metadata.get("embedding_pipeline_complete"):
            raise IndexMigrationError("shadow index is not marked complete")

        backup_name = _fit_collection_name(active_name, f"backup_{int(time.time())}")
        source_version = str(state.get("source_version") or "")
        renamed_active = False
        try:
            store.collection.modify(name=backup_name)
            renamed_active = True
            shadow.modify(name=active_name)
        except Exception as exc:  # noqa: BLE001 - restore active name
            if renamed_active:
                try:
                    restored = client.get_collection(name=backup_name)
                    restored.modify(name=active_name)
                    store.collection = client.get_collection(name=active_name)
                except Exception:  # noqa: BLE001 - keep original error
                    pass
            raise IndexMigrationError(f"atomic switch failed: {exc}") from exc

        store.collection = client.get_collection(name=active_name)
        store._embedding_pipeline_version = target_version
        merged_pipeline_metadata = dict(
            getattr(store, "_embedding_pipeline_metadata", {}) or {}
        )
        merged_pipeline_metadata.update({
            key: value for key, value in shadow_metadata.items()
            if key in {
                "embedding_model", "detector_backend", "embedding_dimension",
                "embedding_preprocessing", "embedding_pipeline_version",
            }
        })
        merged_pipeline_metadata["embedding_pipeline_version"] = target_version
        store._embedding_pipeline_metadata = merged_pipeline_metadata
        if hasattr(store, "_pipeline_status_cache"):
            store._pipeline_status_cache = None
        if hasattr(store, "invalidate_stats_cache"):
            store.invalidate_stats_cache()
        state.update({
            "status": "promoted",
            "backup_collection": backup_name,
            "promoted_at": datetime.now().isoformat(),
            "source_version": source_version,
        })
        _save_migration_state(store, state)
        return state


def rollback_promoted_migration(store: Any) -> Dict[str, Any]:
    """Switch back to the backup collection after a promotion."""
    with _MIGRATION_LOCK:
        state = load_migration_state(store)
        if state.get("status") != "promoted":
            raise IndexMigrationError(
                f"no promoted migration to roll back (status: {state.get('status') or 'none'})"
            )
        backup_name = str(state.get("backup_collection") or "")
        active_name = str(getattr(store, "collection_name", ""))
        if not backup_name or not active_name:
            raise IndexMigrationError("migration state has no backup collection")
        client = store.client
        try:
            backup = client.get_collection(name=backup_name)
        except Exception as exc:  # noqa: BLE001
            raise IndexMigrationError(f"backup collection is missing: {exc}") from exc
        failed_name = _fit_collection_name(active_name, f"rolled_back_{int(time.time())}")
        renamed_active = False
        try:
            store.collection.modify(name=failed_name)
            renamed_active = True
            backup.modify(name=active_name)
        except Exception as exc:  # noqa: BLE001 - restore the active name on failure
            if renamed_active:
                try:
                    restored = client.get_collection(name=failed_name)
                    restored.modify(name=active_name)
                    store.collection = client.get_collection(name=active_name)
                except Exception:
                    pass
            raise IndexMigrationError(f"rollback switch failed: {exc}") from exc
        store.collection = client.get_collection(name=active_name)
        source_version = str(state.get("source_version") or "")
        store._embedding_pipeline_version = source_version
        merged_pipeline_metadata = dict(
            getattr(store, "_embedding_pipeline_metadata", {}) or {}
        )
        merged_pipeline_metadata.update({
            key: value
            for key, value in dict(store.collection.metadata or {}).items()
            if key in {
                "embedding_model", "detector_backend", "embedding_dimension",
                "embedding_preprocessing", "embedding_pipeline_version",
            }
        })
        merged_pipeline_metadata["embedding_pipeline_version"] = source_version
        store._embedding_pipeline_metadata = merged_pipeline_metadata
        if hasattr(store, "_pipeline_status_cache"):
            store._pipeline_status_cache = None
        if hasattr(store, "invalidate_stats_cache"):
            store.invalidate_stats_cache()
        state.update({
            "status": "rolled_back",
            "rolled_back_at": datetime.now().isoformat(),
            "rolled_back_collection": failed_name,
        })
        _save_migration_state(store, state)
        return state


def finalize_migration(store: Any, *, keep_backup: bool = False) -> Dict[str, Any]:
    """Clean up migration collections after promotion or rollback."""
    with _MIGRATION_LOCK:
        state = load_migration_state(store)
        status = state.get("status")
        if status not in {"promoted", "rolled_back"}:
            raise IndexMigrationError(
                f"no promoted or rolled-back migration to finalize (status: {status or 'none'})"
            )
        client = store.client
        removed: List[str] = []
        if not keep_backup:
            collection_name = (
                str(state.get("backup_collection") or "")
                if status == "promoted"
                else str(state.get("rolled_back_collection") or "")
            )
            if collection_name:
                try:
                    client.delete_collection(name=collection_name)
                    removed.append(collection_name)
                except Exception as exc:  # noqa: BLE001
                    label = "backup" if status == "promoted" else "rolled-back"
                    raise IndexMigrationError(
                        f"could not delete {label} collection: {exc}"
                    ) from exc
            if status == "promoted":
                state["backup_collection"] = None
            else:
                state["rolled_back_collection"] = None
                # After rollback the backup collection is active again.
                state["backup_collection"] = None
        state["status"] = "finalized"
        state["finalized_at"] = datetime.now().isoformat()
        state["removed_collections"] = removed
        _save_migration_state(store, state)
        return state


def discard_shadow_index(store: Any) -> Dict[str, Any]:
    """Delete a ready shadow index without touching the live collection."""
    with _MIGRATION_LOCK:
        state = load_migration_state(store)
        shadow_name = str(state.get("shadow_collection") or "")
        if state.get("status") not in {"ready", "ready_partial", "failed"}:
            raise IndexMigrationError(
                f"no ready shadow index to discard (status: {state.get('status') or 'none'})"
            )
        if shadow_name:
            try:
                store.client.delete_collection(name=shadow_name)
            except Exception as exc:  # noqa: BLE001 - absent collection is fine
                if "does not exist" not in str(exc).lower() and "not found" not in str(exc).lower():
                    raise IndexMigrationError(f"could not delete shadow collection: {exc}") from exc
        state.update({
            "status": "discarded",
            "discarded_at": datetime.now().isoformat(),
            "shadow_collection": None,
        })
        _save_migration_state(store, state)
        return state
