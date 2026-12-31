"""
Vector Store for fast face similarity search using ChromaDB
"""
# Disable ChromaDB telemetry before any imports
import os
os.environ['ANONYMIZED_TELEMETRY'] = 'False'
os.environ['CHROMA_CLIENT_DISABLE_TELEMETRY'] = 'True'
os.environ['CHROMA_DISABLE_TELEMETRY'] = '1'

import chromadb
import heapq
import numpy as np
from pathlib import Path
from typing import Iterable, List, Dict, Any, Optional, Tuple
import logging
import json
import sqlite3
import tempfile
import threading
from datetime import datetime
import uuid

from face_core.metadata_index import (
    METADATA_INDEX_FILENAME,
    FaceMetadataIndex,
    SORT_COLUMNS,
    build_row,
    decode_cursor,
    encode_cursor,
    validate_iso_timestamp,
)
from face_core.config import (
    VECTOR_DB_PATH,
    COLLECTION_NAME,
    SIMILARITY_THRESHOLD,
    FACE_GROUPING_MARGIN,
    FACE_AUTO_ASSIGN_THRESHOLD,
    FACE_AUTO_ASSIGN_AMBIGUITY_MARGIN,
)
from face_core.face_grouping import (
    DEFAULT_CORE_MIN_SIZE,
    DEFAULT_NEIGHBOR_COUNT,
    centroid_of,
    group_embeddings,
    group_embeddings_staged,
    propose_cluster_merges,
    propose_cluster_splits,
)
from face_core.image_provenance import read_image_provenance
from face_core.identity_matching import (
    DEFAULT_MAX_PROTOTYPES,
    build_prototype_model,
    match_person,
    match_person_matrix,
    profile_selection_indices,
)
from face_core.face_quality import quality_weight
from face_core.identity_feedback import (
    clear_feedback,
    feedback_path_for_db,
    load_feedback,
    record_different,
    record_different_between,
    record_same,
    remove_face_ids,
)
from face_core.incremental_identity import (
    DEFAULT_POLICY as DEFAULT_INCREMENTAL_POLICY,
    IncrementalPolicy,
    assignment_trust_weight,
    select_identity,
)
from face_core.cluster_optimizer import (
    DEFAULT_POLICY as DEFAULT_OPTIMIZATION_POLICY,
    OptimizationPolicy,
    build_cluster_profile,
    find_candidate_pairs_indexed,
    optimize_clusters as build_optimization_report,
)
from face_core.settings_store import (
    active_embedding_pipeline_metadata,
    active_embedding_pipeline_version,
    active_grouping_margin,
    active_grouping_threshold,
)
from face_core.similarity import (
    cosine_from_chroma_distance,
    normalise_embedding,
    similarity_from_chroma_distance,
)
from face_core.detected_faces import (
    SIDECAR_FILENAME,
    DetectedFaceStore,
    metadata_from_face,
)

# Additional telemetry suppression after imports
try:
    import chromadb.telemetry.product.posthog as posthog_telemetry
    # Monkey patch the capture method to do nothing
    def no_op_capture(*args, **kwargs):
        pass
    posthog_telemetry.Posthog.capture = no_op_capture
except (ImportError, AttributeError):
    pass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_PERSON_METADATA_FIELDS = (
    "person_id",
    "first_name",
    "middle_names",
    "last_name",
    "full_name",
    "birth_date",
    "birth_place",
    "notes",
    "name_assigned_at",
)
_PERSON_CARRY_FIELDS = (
    "assignment_history",
    "manual_confirmed",
    "name_removed_at",
)
_PERSON_IDENTITY_FIELDS = _PERSON_METADATA_FIELDS + _PERSON_CARRY_FIELDS


def _metadata_field_has_value(field: str, value: Any) -> bool:
    """Return True when a person/history field carries real information."""
    if value is None:
        return False
    if field == "assignment_history":
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return False
            try:
                value = json.loads(text)
            except (TypeError, ValueError):
                return True
        if isinstance(value, (list, tuple, dict)):
            return bool(value)
        return True
    if field == "manual_confirmed":
        if isinstance(value, str):
            return value.strip().lower() not in {"", "false", "0", "none"}
        return bool(value)
    return bool(value)


def _has_identity_metadata(metadata: Any) -> bool:
    if not isinstance(metadata, dict):
        return False
    return any(
        _metadata_field_has_value(field, metadata.get(field))
        for field in _PERSON_IDENTITY_FIELDS
    )


def _face_box(value: Any) -> Optional[Tuple[int, int, int, int]]:
    """Parse a face box stored as ``top,right,bottom,left``."""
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


def _face_box_iou(
    first: Optional[Tuple[int, int, int, int]],
    second: Optional[Tuple[int, int, int, int]],
) -> float:
    """Return intersection-over-union for two ``top,right,bottom,left`` boxes."""
    if first is None or second is None:
        return 0.0
    top = max(first[0], second[0])
    right = min(first[1], second[1])
    bottom = min(first[2], second[2])
    left = max(first[3], second[3])
    intersection = max(0, bottom - top) * max(0, right - left)
    if not intersection:
        return 0.0
    first_area = (first[2] - first[0]) * (first[1] - first[3])
    second_area = (second[2] - second[0]) * (second[1] - second[3])
    return intersection / float(first_area + second_area - intersection)


def _face_box_area(box: Optional[Tuple[int, int, int, int]]) -> int:
    if box is None:
        return 0
    top, right, bottom, left = box
    return max(0, bottom - top) * max(0, right - left)


def _face_box_match_score(
    first: Optional[Tuple[int, int, int, int]],
    second: Optional[Tuple[int, int, int, int]],
) -> float:
    """Detector-independent match score for two boxes of the same image.

    IoU alone drops below typical thresholds when two detectors place boxes
    slightly differently (or one box is tighter). The score combines IoU,
    normalized center distance and area ratio, so the same face still matches
    across detector changes while a different face in the same image does not.
    """
    if first is None or second is None:
        return 0.0
    iou = _face_box_iou(first, second)
    first_area = _face_box_area(first)
    second_area = _face_box_area(second)
    if first_area <= 0 or second_area <= 0:
        return 0.0
    area_ratio = min(first_area, second_area) / float(max(first_area, second_area))
    first_cx = (first[3] + first[1]) / 2.0
    first_cy = (first[0] + first[2]) / 2.0
    second_cx = (second[3] + second[1]) / 2.0
    second_cy = (second[0] + second[2]) / 2.0
    distance = ((first_cx - second_cx) ** 2 + (first_cy - second_cy) ** 2) ** 0.5
    first_diag = ((first[1] - first[3]) ** 2 + (first[2] - first[0]) ** 2) ** 0.5
    second_diag = ((second[1] - second[3]) ** 2 + (second[2] - second[0]) ** 2) ** 0.5
    max_diag = max(first_diag, second_diag, 1.0)
    proximity = max(0.0, 1.0 - distance / (0.75 * max_diag))
    return float(0.45 * iou + 0.35 * proximity + 0.20 * area_ratio)


def _preserve_face_metadata(
    existing: Dict[str, Any], incoming: Dict[str, Any]
) -> Dict[str, Any]:
    """Keep a saved name only when the refreshed detection is the same face."""
    preserved = dict(existing)
    if not _has_identity_metadata(preserved):
        return preserved

    match_score = _face_box_match_score(
        _face_box(existing.get("location")),
        _face_box(incoming.get("location")),
    )
    if match_score < 0.50:
        for field in _PERSON_IDENTITY_FIELDS:
            preserved.pop(field, None)
        logger.warning(
            "Discarded stale person metadata for a reused face ID because its "
            "new box did not match the old box (match score %.3f)",
            match_score,
        )
    return preserved


def _chroma_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Return metadata with complex values encoded for ChromaDB.

    ChromaDB metadata accepts only strings, numbers and booleans. Lists,
    tuples and dicts (for example five-point landmarks or processing errors)
    are stored as JSON text so one complex field cannot make a whole face
    batch write fail.
    """
    clean: Dict[str, Any] = {}
    for key, value in (metadata or {}).items():
        if isinstance(value, (list, tuple, dict)):
            clean[key] = json.dumps(value, default=str)
        elif isinstance(value, (float, np.floating)):
            # ChromaDB stores metadata numbers as float32. Round once before
            # writing both ChromaDB and the derived SQLite index so the two
            # copies compare equal in deep integrity checks.
            clean[key] = float(np.float32(value))
        else:
            clean[key] = value
    return clean


def _inherit_matched_person_metadata(
    incoming_metadatas: List[Dict[str, Any]],
    existing_metadatas: List[Dict[str, Any]],
    minimum_match: float = 0.50,
) -> List[Dict[str, Any]]:
    """Carry names across detector reordering using one-to-one box matches.

    Matching uses :func:`_face_box_match_score` (IoU + center proximity +
    area ratio), so reordered or slightly shifted boxes from another detector
    keep their person metadata. Ambiguous matches are skipped.
    """
    updated = [dict(metadata or {}) for metadata in incoming_metadatas]
    incoming_by_image: Dict[str, List[int]] = {}
    existing_by_image: Dict[str, List[int]] = {}
    for index, metadata in enumerate(updated):
        image_path = str(metadata.get("image_path") or "")
        if image_path:
            incoming_by_image.setdefault(image_path, []).append(index)
    for index, metadata in enumerate(existing_metadatas):
        image_path = str(metadata.get("image_path") or "")
        if image_path and _has_identity_metadata(metadata):
            existing_by_image.setdefault(image_path, []).append(index)

    for image_path, incoming_indices in incoming_by_image.items():
        existing_indices = existing_by_image.get(image_path, [])
        pairs = []
        for old_index in existing_indices:
            old_box = _face_box(existing_metadatas[old_index].get("location"))
            for new_index in incoming_indices:
                if _has_identity_metadata(updated[new_index]):
                    continue
                new_box = _face_box(updated[new_index].get("location"))
                score = _face_box_match_score(old_box, new_box)
                if score >= minimum_match:
                    pairs.append((score, old_index, new_index))

        old_scores: Dict[int, List[float]] = {}
        new_scores: Dict[int, List[float]] = {}
        for score, old_index, new_index in pairs:
            old_scores.setdefault(old_index, []).append(score)
            new_scores.setdefault(new_index, []).append(score)

        def is_ambiguous(scores: List[float]) -> bool:
            ranked = sorted(scores, reverse=True)
            return len(ranked) > 1 and ranked[0] - ranked[1] < 0.10

        ambiguous_old = {
            index for index, scores in old_scores.items() if is_ambiguous(scores)
        }
        ambiguous_new = {
            index for index, scores in new_scores.items() if is_ambiguous(scores)
        }
        used_old = set()
        used_new = set()
        for _score, old_index, new_index in sorted(pairs, reverse=True):
            if old_index in ambiguous_old or new_index in ambiguous_new:
                continue
            if old_index in used_old or new_index in used_new:
                continue
            old_metadata = existing_metadatas[old_index]
            for field in _PERSON_IDENTITY_FIELDS:
                if _metadata_field_has_value(field, old_metadata.get(field)) and not _metadata_field_has_value(
                    field, updated[new_index].get(field)
                ):
                    updated[new_index][field] = old_metadata[field]
            used_old.add(old_index)
            used_new.add(new_index)

    return updated


_SHARED_STORE_LOCK = threading.Lock()
_SHARED_STORES: Dict[Tuple[str, str], "FaceVectorStore"] = {}


def get_shared_vector_store(
    db_path: str = VECTOR_DB_PATH,
    collection_name: str = COLLECTION_NAME,
) -> "FaceVectorStore":
    """Return the process-wide FaceVectorStore for a database path.

    Creating a second ChromaDB PersistentClient for the same path from
    concurrent threads (e.g. two Streamlit sessions starting at once)
    races ChromaDB's internal client cache and fails with KeyError or
    tenant-connection errors. The web app therefore shares exactly one
    store per (path, collection) in this process, created under a lock.
    Direct ``FaceVectorStore(...)`` construction remains available and
    unchanged for CLI tools and tests that need an isolated instance.
    """
    key = (str(Path(db_path).expanduser().resolve()), collection_name)
    with _SHARED_STORE_LOCK:
        store = _SHARED_STORES.get(key)
        if store is None:
            store = FaceVectorStore(db_path=db_path, collection_name=collection_name)
            _SHARED_STORES[key] = store
        else:
            # The embedding model can be changed in Settings between
            # sessions; re-sync the cached pipeline version with the
            # persisted settings instead of keeping the first-seen one.
            store.refresh_embedding_pipeline_version()
        return store


class FaceDeletionError(RuntimeError):
    """Raised when biometric data could not be removed completely.

    ``remaining_ids`` lists known rows that still exist. Retrying the same
    delete operation is safe: partial deletions are idempotent.
    """

    def __init__(
        self,
        message: str,
        *,
        remaining_ids: Optional[List[str]] = None,
        errors: Optional[List[str]] = None,
    ) -> None:
        super().__init__(message)
        self.remaining_ids = list(remaining_ids or [])
        self.errors = list(errors or [])


class _ReverseOrder:
    """Wrap a sort key so a min-heap keeps the largest retained keys."""

    __slots__ = ("key",)

    def __init__(self, key: Any) -> None:
        self.key = key

    def __lt__(self, other: "_ReverseOrder") -> bool:
        return self.key > other.key


class FaceVectorStore:
    """
    Vector database for storing and searching face embeddings
    """
    
    def __init__(self, db_path: str = VECTOR_DB_PATH, collection_name: str = COLLECTION_NAME):
        self.db_path = db_path
        self.collection_name = collection_name
        self._identity_feedback_path = feedback_path_for_db(db_path)
        
        # Cache for expensive stats calculation
        self._stats_cache = None
        self._last_face_count = None
        self._cache_timestamp = None
        # Person directory cache (no face ids, keyed by collection size).
        self._people_cache_lock = threading.RLock()
        self._persons_cache: Optional[List[Dict[str, Any]]] = None
        self._persons_cache_count: Optional[int] = None
        self._pipeline_status_cache = None
        self._embedding_pipeline_version = active_embedding_pipeline_version()
        self._embedding_pipeline_metadata = active_embedding_pipeline_metadata()
        self._detected_face_sidecar: Optional[DetectedFaceStore] = None
        # Monotonic write revision used for cheap conditional-request tokens.
        self._revision = 0
        self._revision_lock = threading.Lock()
        self._metadata_index: Optional[FaceMetadataIndex] = None
        self._metadata_index_last_error: Optional[str] = None
        self._metadata_index_enabled = (
            os.environ.get("FACE_METADATA_INDEX", "on").strip().lower()
            not in {"0", "off", "false", "no"}
        )
        
        # Check for cache reset marker
        self._check_cache_reset_marker()
        
        # Initialize ChromaDB client (telemetry already disabled globally)
        try:
            from chromadb.config import Settings
            settings = Settings(anonymized_telemetry=False)
            self.client = chromadb.PersistentClient(path=db_path, settings=settings)
        except (ImportError, AttributeError):
            # Fallback to basic client if Settings not available
            self.client = chromadb.PersistentClient(path=db_path)
        
        # Get or create collection
        try:
            self.collection = self.client.get_collection(name=collection_name)
            existing_metadata = dict(self.collection.metadata or {})
            if existing_metadata.get("embedding_pipeline_version") == self._embedding_pipeline_version:
                existing_metadata.update(self._embedding_pipeline_metadata)
                self.collection.modify(metadata=existing_metadata)
            logger.info(f"Loaded existing collection: {collection_name}")
        except Exception:
            self.collection = self.client.create_collection(
                name=collection_name,
                configuration={"hnsw": {"space": "l2"}},
                metadata={
                    "description": "Face embeddings for similarity search",
                    **self._embedding_pipeline_metadata,
                    "embedding_pipeline_version": self._embedding_pipeline_version,
                    "embedding_pipeline_complete": True,
                }
            )
            logger.info(f"Created new collection: {collection_name}")

        self._init_metadata_index()

    # -- derived SQLite metadata index -----------------------------------------
    def _scoped_store_filename(self, default_name: str) -> str:
        """Keep the default filename, suffix other collections by name."""
        if str(self.collection_name) == str(COLLECTION_NAME):
            return default_name
        safe = "".join(
            ch if ch.isalnum() or ch in {"_", "-", "."} else "_"
            for ch in str(self.collection_name)
        ).strip(".")
        safe = safe[:64] or "collection"
        stem, dot, extension = default_name.rpartition(".")
        if not dot:
            return f"{default_name}_{safe}"
        return f"{stem}_{safe}.{extension}"

    def _metadata_index_path(self) -> Path:
        base = Path(self.db_path).expanduser().resolve()
        directory = base.parent if base.suffix else base
        return directory / self._scoped_store_filename(METADATA_INDEX_FILENAME)

    def metadata_index_available(self) -> bool:
        """Whether this store currently uses the derived metadata index."""
        return self._metadata_index is not None

    def _init_metadata_index(self) -> None:
        """Open the derived metadata index and reconcile it with the stores."""
        if not self._metadata_index_enabled:
            return
        try:
            index = FaceMetadataIndex(self._metadata_index_path())
            self._metadata_index = index
            sidecar = self.detected_face_store
            sidecar.set_change_callback(self._on_sidecar_change)
            index.ensure_synced(
                vector_count=int(self.collection.count()),
                sidecar_count=int(sidecar.count()),
                rebuild=lambda: index.rebuild(
                    self._iter_metadata_chunks(), sidecar.get_all_faces_metadata()
                ),
            )
        except Exception as exc:  # noqa: BLE001 - scans stay available as fallback
            logger.warning("Metadata index unavailable; using store scans: %s", exc)
            self._metadata_index = None
            self._metadata_index_last_error = str(exc)

    def _on_sidecar_change(self, action: str, payload: Dict[str, Any]) -> None:
        """Keep the derived metadata index in sync with sidecar writes."""
        index = self._metadata_index
        if index is None:
            return
        try:
            if action == "upsert":
                rows = payload.get("rows") or []
                index.upsert_many((str(fid), meta, "sidecar") for fid, meta in rows)
            elif action == "update":
                index.upsert_one(str(payload.get("face_id") or ""), payload.get("metadata") or {}, "sidecar")
            elif action in {"delete", "clear"}:
                face_ids = [
                    str(face_id) for face_id in (payload.get("face_ids") or [])
                    if str(face_id)
                ]
                if face_ids:
                    # A sidecar row can be removed while the same face ID still
                    # lives in ChromaDB (re-indexing deletes old sidecar rows
                    # after writing the new vectors). Never drop or tombstone
                    # an ID that the vector store still owns.
                    try:
                        present = set(self._vector_ids_present(face_ids))
                    except Exception as exc:  # noqa: BLE001 - skip unsafe delete
                        logger.warning(
                            "Metadata index sidecar sync skipped delete; "
                            "could not check vector store: %s", exc,
                        )
                        return
                    remaining = [
                        face_id for face_id in face_ids if face_id not in present
                    ]
                    if present:
                        # Refresh retained rows from the authoritative vector
                        # metadata so a stale sidecar copy cannot linger.
                        try:
                            fetched = self.collection.get(
                                ids=list(present), include=["metadatas"]
                            )
                            vector_rows = [
                                (str(face_id), dict(metadata or {}), "vector")
                                for face_id, metadata in zip(
                                    fetched.get("ids") or [],
                                    fetched.get("metadatas") or [],
                                )
                            ]
                            if vector_rows:
                                index.upsert_many(vector_rows)
                        except Exception as exc:  # noqa: BLE001 - leave fresh row
                            logger.warning(
                                "Metadata index sidecar sync could not refresh "
                                "vector rows: %s", exc,
                            )
                    if remaining:
                        index.delete_faces(
                            remaining, tombstone=(action == "delete")
                        )
        except Exception as exc:  # noqa: BLE001 - observer failures are logged
            logger.warning("Metadata index sidecar sync failed (%s): %s", action, exc)
            return
        self.invalidate_stats_cache()

    def _index_upsert_many(self, rows: Iterable[Tuple[str, Dict[str, Any], str]]) -> None:
        index = self._metadata_index
        if index is None:
            return
        try:
            index.upsert_many(rows)
        except Exception as exc:  # noqa: BLE001 - source store stays authoritative
            logger.warning("Metadata index upsert failed: %s", exc)

    def _index_delete(self, face_ids: Iterable[str], *, tombstone: bool = True) -> None:
        index = self._metadata_index
        if index is None:
            return
        try:
            index.delete_faces(face_ids, tombstone=tombstone)
        except Exception as exc:  # noqa: BLE001 - source store stays authoritative
            logger.warning("Metadata index delete failed: %s", exc)

    def _metadata_index_clear(self, *, clear_tombstones: bool = True) -> None:
        index = self._metadata_index
        if index is None:
            return
        try:
            index.clear_all(clear_tombstones=clear_tombstones)
            self._metadata_index_last_error = None
        except Exception as exc:  # noqa: BLE001 - recorded for privacy checks
            self._metadata_index_last_error = str(exc)
            logger.warning("Metadata index clear failed: %s", exc)

    def get_revision(self) -> int:
        """Return a counter that changes on every store mutation."""
        return int(self._revision)

    @property
    def detected_face_store(self) -> DetectedFaceStore:
        """Lazy sidecar store for detected faces without valid embeddings."""
        if self._detected_face_sidecar is None:
            base = Path(self.db_path).expanduser().resolve()
            sidecar_dir = base.parent if base.suffix else base
            self._detected_face_sidecar = DetectedFaceStore(
                sidecar_dir / self._scoped_store_filename(SIDECAR_FILENAME)
            )
        return self._detected_face_sidecar

    def store_detected_faces(self, image_path: str, faces: List[Dict[str, Any]]) -> int:
        """Keep metadata for detected faces that could not be embedded."""
        return self.detected_face_store.upsert_faces(str(image_path), faces)

    def replace_detected_faces(self, image_path: str, faces: List[Dict[str, Any]]) -> int:
        """Replace sidecar rows for one image while keeping manual labels."""
        old_rows = {
            str(row.get("face_id") or ""): dict(row.get("metadata") or {})
            for row in self.detected_face_store.get_faces_for_image(str(image_path))
        }
        preserved = []
        for face in faces:
            copy_face = dict(face)
            old = old_rows.get(str(copy_face.get("face_id") or ""))
            if old:
                for key in (
                    "person_id", "first_name", "middle_names", "last_name",
                    "full_name", "birth_date", "birth_place", "notes",
                    "name_assigned_at", "assignment_history", "manual_confirmed",
                ):
                    if old.get(key) and not copy_face.get(key):
                        copy_face[key] = old[key]
            preserved.append(copy_face)
        self.detected_face_store.delete_faces_by_image_path(str(image_path))
        return self.detected_face_store.upsert_faces(str(image_path), preserved)

    def get_unembedded_faces(self) -> List[Dict[str, Any]]:
        """List metadata-only detected faces (no vector rows)."""
        return self.detected_face_store.get_all_faces_metadata()

    def store_detection_result(self, result: Dict[str, Any]) -> int:
        """Convenience helper for processing results from an engine."""
        image_path = str(result.get("image_path") or "")
        if not image_path:
            return 0
        unembedded = [
            face for face in (result.get("faces") or [])
            if face.get("embedding") is None
        ]
        return self.store_detected_faces(image_path, unembedded)

    def refresh_embedding_pipeline_version(self) -> None:
        """Refresh the active pipeline id after runtime settings are saved."""
        version = active_embedding_pipeline_version()
        if version != self._embedding_pipeline_version:
            self._embedding_pipeline_version = version
            self._embedding_pipeline_metadata = active_embedding_pipeline_metadata()
            self._pipeline_status_cache = None

    def get_embedding_pipeline_status(self) -> Dict[str, Any]:
        """Describe whether the stored index matches the active embedding pipeline."""
        if (
            self._pipeline_status_cache is not None
            and self._pipeline_status_cache.get("current_version") == self._embedding_pipeline_version
        ):
            return dict(self._pipeline_status_cache)
        try:
            metadata = dict(self.collection.metadata or {})
            stored_version = metadata.get("embedding_pipeline_version")
            total_faces = int(self.collection.count())
            compatible = stored_version == self._embedding_pipeline_version
            complete = compatible and bool(metadata.get("embedding_pipeline_complete"))
            pending_faces = 0
            if compatible and not complete and total_faces:
                current_rows = self.collection.get(
                    where={"embedding_pipeline_version": self._embedding_pipeline_version},
                    include=[],
                )
                pending_faces = max(0, total_faces - len(current_rows.get("ids") or []))
                if pending_faces == 0:
                    self.mark_embedding_pipeline_complete()
                    complete = True
            status = {
                "total_faces": total_faces,
                "stored_version": stored_version,
                "current_version": self._embedding_pipeline_version,
                "compatible": compatible,
                "complete": complete,
                "reindex_required": total_faces > 0 and not compatible,
                "reindex_in_progress": compatible and not complete,
                "pending_faces": pending_faces,
            }
            self._pipeline_status_cache = dict(status)
            return status
        except Exception as exc:  # noqa: BLE001 - status must not prevent app startup
            logger.warning("Could not read embedding pipeline status: %s", exc)
            status = {
                "total_faces": 0,
                "stored_version": None,
                "current_version": self._embedding_pipeline_version,
                "compatible": False,
                "complete": False,
                "reindex_required": False,
                "reindex_in_progress": False,
                "error": str(exc),
            }
            self._pipeline_status_cache = dict(status)
            return status

    def _mark_pipeline_write(self) -> None:
        """Tag new rows and make legacy rows invisible to current searches."""
        metadata = dict(self.collection.metadata or {})
        old_version = metadata.get("embedding_pipeline_version")
        was_complete = (
            old_version == self._embedding_pipeline_version
            and bool(metadata.get("embedding_pipeline_complete"))
        )
        metadata.update({
            **self._embedding_pipeline_metadata,
            "embedding_pipeline_version": self._embedding_pipeline_version,
            "embedding_pipeline_complete": was_complete,
        })
        self.collection.modify(metadata=metadata)
        self._pipeline_status_cache = None

    def mark_embedding_pipeline_complete(self) -> None:
        """Mark the index complete after every available source image is reprocessed."""
        metadata = dict(self.collection.metadata or {})
        metadata.update({
            **self._embedding_pipeline_metadata,
            "embedding_pipeline_version": self._embedding_pipeline_version,
            "embedding_pipeline_complete": True,
        })
        self.collection.modify(metadata=metadata)
        self._pipeline_status_cache = None

    def _metadata_for_existing_ids(self, face_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """Read metadata that should survive an embedding refresh for stable IDs."""
        if not face_ids:
            return {}
        try:
            rows = self.collection.get(ids=face_ids, include=['metadatas'])
            return {
                str(face_id): dict(metadata or {})
                for face_id, metadata in zip(
                    rows.get('ids') or [], rows.get('metadatas') or []
                )
            }
        except Exception as exc:  # noqa: BLE001 - a metadata read must not block indexing
            logger.warning("Could not preserve metadata for refreshed faces: %s", exc)
            return {}

    def _metadata_for_images(self, image_paths: List[str]) -> List[Dict[str, Any]]:
        """Read old face metadata for images being refreshed, for box matching."""
        paths = sorted({str(path) for path in image_paths if path})
        if not paths:
            return []
        try:
            rows = self.collection.get(
                where={"image_path": {"$in": paths}}, include=["metadatas"]
            )
            return [dict(metadata or {}) for metadata in rows.get("metadatas") or []]
        except Exception as exc:  # noqa: BLE001 - old labels are optional
            logger.warning("Could not load old face boxes for label matching: %s", exc)
            return []
    
    def add_face_embedding(
        self, 
        face_id: str, 
        embedding: np.ndarray, 
        metadata: Dict[str, Any]
    ) -> bool:
        """
        Add a face embedding to the vector store
        
        Args:
            face_id: Unique identifier for the face
            embedding: Face embedding vector
            metadata: Additional metadata (image_path, location, etc.)
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Chroma uses squared L2 distance by default, so all stored and
            # queried vectors must be unit length for cosine scoring to hold.
            vector = normalise_embedding(embedding)
            if vector.size == 0 or not np.all(np.isfinite(vector)) or not np.any(vector):
                raise ValueError("Embedding must be a finite, non-zero vector")
            embedding_list = vector.tolist()
            
            existing_metadata = self._metadata_for_existing_ids([face_id])
            preserved_metadata = _preserve_face_metadata(
                existing_metadata.get(face_id, {}), metadata
            )
            provenance = read_image_provenance(metadata.get("image_path", ""))
            full_metadata = {
                **preserved_metadata,
                **metadata,
                **provenance,
                **self._embedding_pipeline_metadata,
                "added_at": datetime.now().isoformat(),
                "embedding_dimension": len(vector),
                "embedding_pipeline_version": self._embedding_pipeline_version,
            }
            
            # Add or replace the row; re-adding a face must not fail.
            stored_metadata = _chroma_metadata(full_metadata)
            self.collection.upsert(
                embeddings=[embedding_list],
                metadatas=[stored_metadata],
                ids=[face_id]
            )
            self._mark_pipeline_write()
            self._index_upsert_many([(face_id, stored_metadata, "vector")])
            self.invalidate_stats_cache()
            
            return True
            
        except Exception as e:
            logger.error(f"Error adding face embedding {face_id}: {e}")
            return False
    
    def add_face_embeddings_batch(
        self, 
        face_ids: List[str], 
        embeddings: List[np.ndarray], 
        metadatas: List[Dict[str, Any]]
    ) -> int:
        """Write a batch of faces, replacing earlier rows for the same images.

        ``upsert`` makes a second run update the existing ids instead of
        failing. Rows that still point at the same image path but have a
        different id (written by the old stem-based scheme) are removed, so a
        reprocessed image never appears twice.

        Returns the number of written embeddings, or 0 on failure.
        """
        try:
            if len(face_ids) != len(embeddings) or len(face_ids) != len(metadatas):
                raise ValueError("Lists must have the same length")
            
            vectors = [normalise_embedding(embedding) for embedding in embeddings]
            if any(
                vector.size == 0 or not np.all(np.isfinite(vector)) or not np.any(vector)
                for vector in vectors
            ):
                raise ValueError("Embeddings must be finite, non-zero vectors")
            dimensions = {int(vector.size) for vector in vectors}
            if len(dimensions) != 1:
                raise ValueError("All embeddings in a batch must have the same dimension")
            embedding_lists = [vector.tolist() for vector in vectors]
            
            image_paths = {
                str(metadata.get("image_path"))
                for metadata in metadatas
                if metadata.get("image_path")
            }
            existing_metadata = self._metadata_for_existing_ids(face_ids)
            existing_image_metadata = self._metadata_for_images(list(image_paths))
            refreshed_metadatas = _inherit_matched_person_metadata(
                metadatas, existing_image_metadata
            )
            full_metadatas = []
            for face_id, metadata, vector in zip(face_ids, refreshed_metadatas, vectors):
                preserved_metadata = _preserve_face_metadata(
                    existing_metadata.get(str(face_id), {}), metadata
                )
                provenance = read_image_provenance(metadata.get("image_path", ""))
                full_metadata = {
                    **preserved_metadata,
                    **metadata,
                    **provenance,
                    **self._embedding_pipeline_metadata,
                    "added_at": datetime.now().isoformat(),
                    "embedding_dimension": int(vector.size),
                    "embedding_pipeline_version": self._embedding_pipeline_version,
                }
                full_metadatas.append(_chroma_metadata(full_metadata))
            
            # Add or update the new rows first. Only delete stale rows after a
            # successful write, so a failed reprocess keeps the old data.
            self.collection.upsert(
                embeddings=embedding_lists,
                metadatas=full_metadatas,
                ids=face_ids
            )
            self._mark_pipeline_write()

            self._delete_stale_faces_for_images(image_paths, set(face_ids))
            self._index_upsert_many(
                (str(face_id), metadata, "vector")
                for face_id, metadata in zip(face_ids, full_metadatas)
            )
            self.invalidate_stats_cache()
            
            logger.info(f"Wrote {len(face_ids)} face embeddings to vector store")
            return len(face_ids)
            
        except Exception as e:
            logger.error(f"Error adding batch embeddings: {e}")
            return 0

    def _delete_stale_faces_for_images(
        self, image_paths, keep_ids: set
    ) -> int:
        """Remove rows for ``image_paths`` that are not part of ``keep_ids``."""
        paths = sorted({str(path) for path in image_paths if path})
        if not paths:
            return 0

        try:
            # A batch can contain hundreds of source images. Querying Chroma
            # once per path makes indexing scale with the number of images in
            # Python/DB round trips. `$in` keeps replacement cleanup bounded.
            existing = self.collection.get(
                where={"image_path": {"$in": paths}},
                include=[],
            )
            stale = [
                face_id
                for face_id in (existing.get("ids") or [])
                if face_id not in keep_ids
            ]
        except Exception as exc:  # noqa: BLE001 - cleanup must not fail the write
            # Retain compatibility with Chroma versions that lack `$in` filters.
            logger.debug("Batch stale-face lookup failed; using path lookups: %s", exc)
            stale = []
            for image_path in paths:
                try:
                    existing = self.collection.get(
                        where={"image_path": image_path},
                        include=[],
                    )
                    stale.extend(
                        face_id
                        for face_id in (existing.get("ids") or [])
                        if face_id not in keep_ids
                    )
                except Exception as path_exc:  # noqa: BLE001 - cleanup must not fail the write
                    logger.warning("Could not clean old faces for %s: %s", image_path, path_exc)

        for start in range(0, len(stale), 500):
            self.collection.delete(ids=stale[start:start + 500])
        if stale:
            self._pipeline_status_cache = None
            self._index_delete(stale, tombstone=True)
        return len(stale)

    def prune_missing_faces(self, root_directory: Optional[str | Path] = None) -> int:
        """Delete embeddings whose source image no longer exists.

        Returns the number of removed rows. This makes the database usable
        again after files were removed outside the app. When a root directory
        is supplied, rows outside it are left untouched.
        """
        try:
            total = self.collection.count()
            if total == 0:
                return 0

            root = (
                Path(root_directory).expanduser().resolve()
                if root_directory is not None
                else None
            )

            stale: List[str] = []
            offset = 0
            chunk_size = 2000
            while offset < total:
                chunk = self.collection.get(
                    limit=min(chunk_size, total - offset),
                    offset=offset,
                    include=['metadatas'],
                )
                ids = chunk.get("ids") or []
                for index, metadata in enumerate(chunk.get("metadatas") or []):
                    image_path = (metadata or {}).get("image_path")
                    if not image_path:
                        if root is not None:
                            # A directory-scoped job cannot identify ownership
                            # of rows that have no recorded source path.
                            continue
                        is_stale = True
                    else:
                        source_path = Path(str(image_path)).expanduser().resolve()
                        if root is not None:
                            try:
                                source_path.relative_to(root)
                            except ValueError:
                                continue
                        is_stale = not source_path.is_file()
                    if is_stale and index < len(ids):
                        stale.append(ids[index])
                offset += chunk_size

            for face_id in stale:
                self.delete_face(face_id)

            self.invalidate_stats_cache()
            self._pipeline_status_cache = None
            logger.info(f"Pruned {len(stale)} face(s) with missing image files")
            return len(stale)
        except FaceDeletionError:
            raise
        except Exception as e:
            logger.error(f"Error pruning missing faces: {e}")
            raise FaceDeletionError(
                f"Could not prune missing faces: {e}",
                remaining_ids=[],
                errors=[str(e)],
            ) from e
    
    def search_similar_faces(
        self,
        query_embedding: np.ndarray,
        n_results: int = 10,
        min_similarity: float = SIMILARITY_THRESHOLD,
        *,
        offset: int = 0,
        max_candidates: int = 500,
    ) -> List[Dict[str, Any]]:
        """Find faces similar to a query embedding (ranked list)."""
        page = self.search_similar_faces_page(
            query_embedding,
            n_results=n_results,
            min_similarity=min_similarity,
            offset=offset,
            max_candidates=max_candidates,
        )
        return page["faces"]

    def search_similar_faces_page(
        self,
        query_embedding: np.ndarray,
        n_results: int = 10,
        min_similarity: float = SIMILARITY_THRESHOLD,
        *,
        offset: int = 0,
        max_candidates: int = 500,
    ) -> Dict[str, Any]:
        """Search similar faces with pagination and completeness metadata.

        Embeddings are stored unit-normalised, so ChromaDB's L2 distance maps
        directly onto cosine similarity. Only the nearest candidates are
        requested and no embeddings are transferred back, which keeps a search
        in the low milliseconds instead of several seconds.

        Result keys: ``faces`` (the requested page), ``offset``, ``limit``,
        ``returned``, ``has_more``, ``complete`` (the whole compatible index
        was scanned), ``scanned_candidates``, ``collection_size``,
        ``candidate_cap``, ``candidate_cap_reached``, ``error`` and
        ``pipeline_compatible``. Scores are approximate nearest-neighbour
        results when the index is larger than ``candidate_cap``.
        """
        offset = max(0, int(offset))
        n_results = max(1, int(n_results))
        max_candidates = max(1, int(max_candidates))
        empty_page: Dict[str, Any] = {
            "faces": [],
            "offset": offset,
            "limit": n_results,
            "returned": 0,
            "has_more": False,
            "complete": True,
            "scanned_candidates": 0,
            "collection_size": 0,
            "candidate_cap": max_candidates,
            "candidate_cap_reached": False,
            "pipeline_compatible": True,
            "error": None,
        }
        try:
            query_list = normalise_embedding(query_embedding)
            if not np.any(query_list):
                logger.warning("Query embedding has zero norm")
                return {**empty_page, "error": "zero_norm_query"}

            try:
                collection_size = self.collection.count()
            except Exception:
                collection_size = 0
            empty_page["collection_size"] = collection_size
            if collection_size == 0:
                return empty_page

            status = self.get_embedding_pipeline_status()
            if not status["compatible"]:
                logger.warning(
                    "Search blocked: index pipeline %r does not match active pipeline %r",
                    status.get("stored_version"),
                    self._embedding_pipeline_version,
                )
                return {
                    **empty_page,
                    "pipeline_compatible": False,
                    "error": "pipeline_mismatch",
                }

            collection_metadata = dict(self.collection.metadata or {})
            collection_configuration = getattr(self.collection, "configuration", {}) or {}
            index_configuration = (
                collection_configuration.get("hnsw")
                or collection_configuration.get("spann")
                or {}
            )
            index_type = (
                "hnsw" if collection_configuration.get("hnsw")
                else "spann" if collection_configuration.get("spann")
                else None
            )
            distance_space = str(
                index_configuration.get("space")
                or collection_metadata.get("hnsw:space")
                or "l2"
            ).lower()
            if distance_space not in {"l2", "cosine", "ip"}:
                logger.error("Unsupported Chroma distance space %r; refusing to mis-score results", distance_space)
                return {**empty_page, "error": "unsupported_distance_space"}

            # Fetch enough near neighbours for the requested page. The cap is
            # explicit and reported back so callers can tell when a result
            # covers the whole index or only the top candidates.
            needed = offset + n_results
            search_n = int(
                min(max(needed * 3, needed, 50), max_candidates, collection_size)
            )

            # HNSW's default ef_search is 100. Requests for larger candidate
            # sets can otherwise return fewer useful neighbors than requested,
            # lowering recall on large indexes. Increase the per-collection
            # search breadth only when needed, and never lower an existing value.
            target_search_ef = min(search_n, collection_size)
            current_search_ef = int(index_configuration.get("ef_search", 100))
            if index_type and target_search_ef > current_search_ef:
                updates = {"ef_search": target_search_ef}
                if index_type == "spann":
                    current_probe = int(index_configuration.get("search_nprobe", 1))
                    if target_search_ef > current_probe:
                        updates["search_nprobe"] = target_search_ef
                try:
                    self.collection.modify(configuration={index_type: updates})
                except Exception as exc:  # noqa: BLE001 - still run search with persisted settings
                    logger.warning(
                        "Could not raise Chroma %s search breadth to %d: %s",
                        index_type,
                        target_search_ef,
                        exc,
                    )

            results = self.collection.query(
                query_embeddings=[query_list.tolist()],
                n_results=search_n,
                include=['metadatas', 'distances'],
                where={"embedding_pipeline_version": self._embedding_pipeline_version},
            )

            ids = results.get('ids') or [[]]
            distances = results.get('distances') or [[]]
            metadatas = results.get('metadatas') or [[]]

            similar_faces: List[Dict[str, Any]] = []
            for index, face_id in enumerate(ids[0]):
                try:
                    distance = float(distances[0][index])
                    cosine_similarity = cosine_from_chroma_distance(distance, distance_space)
                    similarity = similarity_from_chroma_distance(distance, distance_space)
                    if similarity < min_similarity:
                        continue

                    euclidean_distance = float(np.sqrt(max(0.0, 2.0 - 2.0 * cosine_similarity)))

                    similar_faces.append({
                        'face_id': face_id,
                        'similarity': similarity,
                        'similarity_percentage': similarity * 100,
                        'ranking_score': similarity,
                        'cosine_similarity': cosine_similarity,
                        'euclidean_distance': euclidean_distance,
                        'chroma_distance': distance,
                        'metadata': metadatas[0][index] or {},
                        'similarity_metrics': {
                            'cosine_similarity': cosine_similarity,
                            'euclidean_distance': euclidean_distance,
                            'chroma_distance': distance,
                            'primary_similarity': similarity,
                        },
                    })
                except Exception as e:
                    logger.debug(f"Skipping malformed search hit: {e}")
                    continue

            similar_faces.sort(key=lambda face: face['similarity'], reverse=True)
            top_score = similar_faces[0]['similarity_percentage'] if similar_faces else 0.0
            logger.debug(
                f"Found {len(similar_faces)} similar faces above {min_similarity:.2f} "
                f"(top: {top_score:.1f}%)"
            )
            page_faces = similar_faces[offset: offset + n_results]
            complete = search_n >= collection_size
            cap_reached = search_n >= max_candidates and collection_size > search_n
            has_more = len(similar_faces) > offset + n_results or (
                not complete and len(similar_faces) > offset
            )
            return {
                **empty_page,
                "faces": page_faces,
                "returned": len(page_faces),
                "has_more": bool(has_more),
                "complete": bool(complete),
                "scanned_candidates": search_n,
                "collection_size": collection_size,
                "candidate_cap_reached": bool(cap_reached),
            }

        except Exception as e:
            logger.error(f"Error searching similar faces: {e}")
            return {**empty_page, "error": f"search_failed: {e}"}
    def _calculate_enhanced_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> Dict[str, float]:
        """
        Calculate similarity metrics for two embeddings.

        ``primary_similarity`` is the raw cosine similarity clipped to 0..1.
        Earlier versions pushed cosine through a piecewise curve that lifted
        unrelated faces to roughly 0.55, so a threshold of 0.4 matched almost
        everything. The additional metrics are kept because existing callers and
        tests read them, but they no longer influence ranking.
        """
        try:
            left = normalise_embedding(embedding1)
            right = normalise_embedding(embedding2)
            if not np.any(left) or not np.any(right):
                return self._get_zero_similarity_metrics()

            cosine = float(np.clip(np.dot(left, right), -1.0, 1.0))
            euclidean_distance = float(np.linalg.norm(left - right))
            euclidean_similarity = max(0.0, 1.0 - (euclidean_distance / 2.0))
            manhattan_distance = float(np.sum(np.abs(left - right)))
            manhattan_similarity = max(0.0, 1.0 - (manhattan_distance / (2.0 * len(left))))

            try:
                correlation = float(np.corrcoef(left, right)[0, 1])
                if np.isnan(correlation):
                    correlation = 0.0
            except Exception:
                correlation = 0.0

            angular_similarity = 1.0 - float(np.arccos(cosine)) / np.pi
            primary_similarity = max(0.0, cosine)

            return {
                'cosine_similarity': cosine,
                'euclidean_distance': euclidean_distance,
                'euclidean_similarity': euclidean_similarity,
                'dot_product': cosine,
                'correlation_similarity': correlation,
                'angular_similarity': angular_similarity,
                'manhattan_similarity': manhattan_similarity,
                'primary_similarity': primary_similarity,
                'ensemble_score': primary_similarity,
                'normalized_embedding1': left,
                'normalized_embedding2': right,
            }

        except Exception as e:
            logger.error(f"Error calculating enhanced similarity: {e}")
            return self._get_zero_similarity_metrics()
    def _get_zero_similarity_metrics(self) -> Dict[str, float]:
        """Return zero similarity metrics for error cases"""
        return {
            'cosine_similarity': 0.0,
            'euclidean_distance': 2.0,
            'euclidean_similarity': 0.0,
            'dot_product': 0.0,
            'correlation_similarity': 0.0,
            'angular_similarity': 0.0,
            'manhattan_similarity': 0.0,
            'primary_similarity': 0.0,
            'ensemble_score': 0.0
        }
    
    def _calculate_confidence_score(self, similarity_metrics: Dict[str, float]) -> float:
        """
        Return a legacy score alias; this value is not calibrated confidence.

        The method remains for API compatibility. New callers should use the
        explicitly named cosine similarity or ranking score.
        """
        try:
            similarity = float(similarity_metrics.get('primary_similarity', 0.0))
            return float(max(0.0, min(1.0, similarity)))
        except Exception as e:
            logger.error(f"Error calculating confidence score: {e}")
            return 0.0
    def _calculate_cosine_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two embeddings
        
        Args:
            embedding1: First embedding (should be normalized)
            embedding2: Second embedding
            
        Returns:
            Cosine similarity (-1 to 1, where 1 is most similar)
        """
        try:
            # Normalize both embeddings to unit length
            norm1 = np.linalg.norm(embedding1)
            norm2 = np.linalg.norm(embedding2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
                
            embedding1_normalized = embedding1 / norm1
            embedding2_normalized = embedding2 / norm2
            
            # Calculate cosine similarity (dot product of normalized vectors)
            similarity = np.dot(embedding1_normalized, embedding2_normalized)
            
            # Ensure result is in [-1, 1] range
            similarity = np.clip(similarity, -1.0, 1.0)
            
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Error calculating cosine similarity: {e}")
            return 0.0
    
    def get_face_by_id(self, face_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a specific face by ID
        
        Args:
            face_id: Face identifier
            
        Returns:
            Face data or None if not found
        """
        try:
            results = self.collection.get(
                ids=[face_id],
                include=['embeddings', 'metadatas']
            )
            
            if results['ids'] and len(results['ids']) > 0:
                return {
                    'face_id': results['ids'][0],
                    'embedding': np.array(results['embeddings'][0]),
                    'metadata': results['metadatas'][0]
                }

            sidecar_face = self.detected_face_store.get_face(face_id)
            return sidecar_face
            
        except Exception as e:
            logger.error(f"Error getting face {face_id}: {e}")
            return None
    
    def update_face_metadata(self, face_id: str, metadata: Dict[str, Any]) -> bool:
        """
        Update metadata for a face
        
        Args:
            face_id: Face identifier
            metadata: New metadata
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Get existing face
            existing_face = self.get_face_by_id(face_id)
            if not existing_face:
                return False

            if existing_face.get('embedding') is None:
                updated = self.detected_face_store.update_face_metadata(face_id, metadata)
                if updated:
                    self.invalidate_stats_cache()
                return updated
            
            # Update metadata
            updated_metadata = {
                **existing_face['metadata'],
                **metadata,
                "updated_at": datetime.now().isoformat()
            }
            
            # Update in collection
            stored_metadata = _chroma_metadata(updated_metadata)
            self.collection.update(
                ids=[face_id],
                metadatas=[stored_metadata]
            )
            self._index_upsert_many([(face_id, stored_metadata, "vector")])
            # Names and other metadata changed: drop cached statistics and the
            # person directory so list endpoints never serve stale values.
            self.invalidate_stats_cache()
            
            return True
            
        except Exception as e:
            logger.error(f"Error updating face metadata {face_id}: {e}")
            return False
    
    def update_faces_metadata_batch(
        self, updates: Dict[str, Dict[str, Any]]
    ) -> int:
        """Merge new metadata fields into many faces in chunks.

        Existing metadata is preserved; only the supplied keys change. Returns
        the number of rows updated. Useful for backfilling optional fields like
        quality scores without re-embedding faces.
        """
        if not updates:
            return 0
        updated = 0
        ids = list(updates)
        now = datetime.now().isoformat()
        try:
            for start in range(0, len(ids), 500):
                chunk_ids = ids[start:start + 500]
                rows = self.collection.get(ids=chunk_ids, include=["metadatas"])
                row_ids = rows.get("ids") or []
                metadatas = rows.get("metadatas") or []
                merged_ids: List[str] = []
                merged_metadatas: List[Dict[str, Any]] = []
                pending_index: List[Tuple[str, Dict[str, Any], str]] = []
                for row_id, metadata in zip(row_ids, metadatas):
                    change = updates.get(str(row_id))
                    if not change:
                        continue
                    stored = _chroma_metadata({
                        **(metadata or {}),
                        **change,
                        "updated_at": now,
                    })
                    merged_ids.append(str(row_id))
                    merged_metadatas.append(stored)
                    pending_index.append((str(row_id), stored, "vector"))
                if merged_ids:
                    self.collection.update(
                        ids=merged_ids, metadatas=merged_metadatas
                    )
                    self._index_upsert_many(pending_index)
                    updated += len(merged_ids)
            if updated:
                self.invalidate_stats_cache()
            return updated
        except Exception as exc:  # noqa: BLE001 - batch update must report failure
            logger.error(f"Error updating face metadata batch: {exc}")
            return updated

    def _invalidate_after_delete(self, removed_ids: Iterable[str]) -> None:
        """Drop every cache that could still expose a deleted face."""
        self.invalidate_stats_cache()
        self._pipeline_status_cache = None
        try:
            remove_face_ids(
                removed_ids, path=self._identity_feedback_path
            )
        except Exception as exc:  # noqa: BLE001 - deletion already enforced
            logger.warning("Could not prune feedback for deleted faces: %s", exc)
        try:
            from face_core.thumbnail_cache import clear_all_caches

            clear_all_caches()
        except Exception as exc:  # noqa: BLE001 - cache clearing is best effort
            logger.debug("Could not clear thumbnail cache: %s", exc)
        try:
            from face_core.ui_cache import clear_thumbnail_cache

            clear_thumbnail_cache()
        except Exception as exc:  # noqa: BLE001 - UI may not be installed
            logger.debug("Could not clear UI thumbnail cache: %s", exc)

    def _vector_ids_present(self, ids: Iterable[str]) -> List[str]:
        wanted = [str(face_id) for face_id in ids if str(face_id)]
        if not wanted:
            return []
        rows = self.collection.get(ids=wanted, include=[])
        return [str(value) for value in (rows.get("ids") or [])]

    def delete_face(self, face_id: str) -> bool:
        """Delete one face from vectors, sidecar and derived data.

        Raises :class:`FaceDeletionError` when a storage backend fails or a
        row remains after deletion. The operation is idempotent, so a retry
        after a partial failure completes the remaining deletions.
        """
        face_id = str(face_id)
        if not face_id:
            raise ValueError("face_id must not be empty")
        errors: List[str] = []
        vector_present: List[str] = []
        sidecar_present = False
        try:
            vector_present = self._vector_ids_present([face_id])
        except Exception as exc:  # noqa: BLE001 - report storage failure
            errors.append(f"vector inspection failed: {exc}")
        try:
            sidecar_present = self.detected_face_store.get_face(face_id) is not None
        except Exception as exc:  # noqa: BLE001 - report storage failure
            errors.append(f"sidecar inspection failed: {exc}")
        if errors:
            self._invalidate_after_delete([face_id])
            raise FaceDeletionError(
                f"Could not inspect face {face_id} before deletion: "
                + "; ".join(errors),
                remaining_ids=[face_id],
                errors=errors,
            )
        existed = bool(vector_present) or sidecar_present
        if existed:
            if vector_present:
                try:
                    self.collection.delete(ids=[face_id])
                except Exception as exc:  # noqa: BLE001 - report storage failure
                    errors.append(f"vector delete failed: {exc}")
            if sidecar_present:
                try:
                    self.detected_face_store.delete_face(face_id)
                except Exception as exc:  # noqa: BLE001 - report storage failure
                    errors.append(f"sidecar delete failed: {exc}")

        remaining: List[str] = []
        try:
            remaining.extend(self._vector_ids_present([face_id]))
        except Exception as exc:  # noqa: BLE001 - report verification failure
            errors.append(f"vector verification failed: {exc}")
            remaining.append(face_id)
        try:
            if self.detected_face_store.get_face(face_id) is not None:
                remaining.append(face_id)
        except Exception as exc:  # noqa: BLE001 - report verification failure
            errors.append(f"sidecar verification failed: {exc}")
            remaining.append(face_id)

        self._invalidate_after_delete([face_id])
        if errors or remaining:
            unique_remaining = sorted(set(remaining))
            logger.error(
                "Deletion of face %s incomplete; remaining=%s errors=%s",
                face_id, unique_remaining, errors,
            )
            raise FaceDeletionError(
                f"Deletion of face {face_id} was incomplete; retry the delete",
                remaining_ids=unique_remaining,
                errors=errors,
            )
        if existed:
            self._index_delete([face_id], tombstone=True)
            logger.info(f"Deleted face {face_id}")
        return existed
    
    def delete_faces_by_image_path(self, image_path: str) -> int:
        """Delete every face whose metadata points at ``image_path``.

        Raises :class:`FaceDeletionError` if vector or sidecar deletion fails
        or rows remain. Retrying completes a partial deletion.
        """
        image_path = str(image_path)
        errors: List[str] = []
        ids: List[str] = []
        try:
            existing = self.collection.get(
                where={"image_path": image_path},
                include=[],
            )
            ids = [str(value) for value in (existing.get("ids") or [])]
        except Exception as exc:  # noqa: BLE001 - report storage failure
            self._invalidate_after_delete([])
            raise FaceDeletionError(
                f"Could not inspect faces for image {image_path}: {exc}",
                errors=[str(exc)],
            ) from exc

        sidecar_rows = []
        try:
            sidecar_rows = self.detected_face_store.get_faces_for_image(image_path)
        except Exception as exc:  # noqa: BLE001 - report storage failure
            errors.append(f"sidecar inspection failed: {exc}")
        sidecar_ids = [str(row.get("face_id") or "") for row in sidecar_rows]

        if ids:
            try:
                self.collection.delete(ids=ids)
            except Exception as exc:  # noqa: BLE001 - report storage failure
                errors.append(f"vector delete failed: {exc}")
        if sidecar_ids:
            try:
                self.detected_face_store.delete_faces_by_image_path(image_path)
            except Exception as exc:  # noqa: BLE001 - report storage failure
                errors.append(f"sidecar delete failed: {exc}")

        remaining: List[str] = []
        try:
            existing = self.collection.get(
                where={"image_path": image_path}, include=[]
            )
            remaining.extend(str(value) for value in (existing.get("ids") or []))
        except Exception as exc:  # noqa: BLE001 - report verification failure
            errors.append(f"vector verification failed: {exc}")
        try:
            remaining.extend(
                str(row.get("face_id") or "")
                for row in self.detected_face_store.get_faces_for_image(image_path)
            )
        except Exception as exc:  # noqa: BLE001 - report verification failure
            errors.append(f"sidecar verification failed: {exc}")

        removed_ids = set(ids) | set(sidecar_ids)
        self._invalidate_after_delete(removed_ids)
        if errors or any(remaining):
            unique_remaining = sorted({value for value in remaining if value})
            logger.error(
                "Deletion for image %s incomplete; remaining=%s errors=%s",
                image_path, unique_remaining, errors,
            )
            raise FaceDeletionError(
                f"Deletion for image {image_path} was incomplete; retry the delete",
                remaining_ids=unique_remaining,
                errors=errors,
            )
        if removed_ids:
            self._index_delete(removed_ids, tombstone=True)
            logger.info(f"Deleted {len(removed_ids)} face(s) for image {image_path}")
        return len(removed_ids)

    def invalidate_stats_cache(self) -> None:
        """Drop the in-memory and on-disk statistics cache."""
        with self._revision_lock:
            self._revision = int(getattr(self, "_revision", 0)) + 1
        self._stats_cache = None
        self._last_face_count = None
        self._cache_timestamp = None
        with self._people_cache_lock:
            self._persons_cache = None
            self._persons_cache_count = None
            self._persons_cache_index_revision = None
        try:
            self._stats_cache_file().unlink(missing_ok=True)
        except OSError as exc:
            logger.debug(f"Could not remove stats cache: {exc}")

    def _stats_cache_file(self) -> Path:
        """Location of the on-disk statistics cache (next to the vector DB)."""
        return Path(self.db_path).parent / ".stats_cache.json"

    def _load_stats_disk_cache(self) -> Optional[Dict[str, Any]]:
        try:
            cache_file = self._stats_cache_file()
            if not cache_file.exists():
                return None
            with open(cache_file, "r", encoding="utf-8") as handle:
                return json.load(handle)
        except Exception as e:
            logger.debug(f"Could not read stats cache: {e}")
            return None

    def _save_stats_disk_cache(self, stats: Dict[str, Any]) -> None:
        try:
            cache_file = self._stats_cache_file()
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_file, "w", encoding="utf-8") as handle:
                json.dump({
                    "total_faces": stats.get("total_faces", 0),
                    "unique_images": stats.get("unique_images", 0),
                    "named_faces": stats.get("named_faces", 0),
                    "avg_embedding_dimension": stats.get("avg_embedding_dimension", 0),
                    "cached_at": datetime.now().isoformat(),
                }, handle)
        except Exception as e:
            logger.debug(f"Could not write stats cache: {e}")

    def get_collection_stats(self, force_refresh: bool = False) -> Dict[str, Any]:
        """
        Get statistics about the collection with intelligent caching.

        Counting unique images means walking the metadata of every face, so the
        result is cached in memory and on disk (``data/.stats_cache.json``).
        Restarting the app therefore no longer re-scans the whole collection,
        which used to stall the first page load on large databases.
        """
        try:
            collection_count = self.collection.count()

            cache_valid = (
                not force_refresh
                and self._stats_cache is not None
                and self._last_face_count == collection_count
                and self._cache_timestamp is not None
                and (datetime.now() - self._cache_timestamp).total_seconds() < 600
            )
            if cache_valid:
                return self._stats_cache

            sidecar_count = 0
            try:
                sidecar_count = int(self.detected_face_store.count())
            except Exception:  # noqa: BLE001 - diagnostics only
                sidecar_count = 0
            stats: Dict[str, Any] = {
                "total_faces": collection_count + sidecar_count,
                "embedded_faces": collection_count,
                "unembedded_faces": sidecar_count,
                "collection_name": self.collection_name,
                "db_path": self.db_path,
            }

            if collection_count == 0:
                stats.update({
                    "unique_images": 0, "named_faces": 0, "avg_embedding_dimension": 0,
                })
                if sidecar_count:
                    sidecar_rows = self.detected_face_store.get_all_faces_metadata()
                    sidecar_images = {
                        (row.get("metadata") or {}).get("image_path")
                        for row in sidecar_rows
                        if (row.get("metadata") or {}).get("image_path")
                    }
                    stats["unique_images"] = len(sidecar_images)
                    stats["named_faces"] = sum(
                        1 for row in sidecar_rows
                        if str((row.get("metadata") or {}).get("full_name") or "").strip()
                        or str((row.get("metadata") or {}).get("person_id") or "").strip()
                    )
            else:
                cached = None if force_refresh else self._load_stats_disk_cache()
                # Disk caches written before named_faces existed must not be
                # trusted: their "0 named" would be a guess, not a measurement.
                if (
                    cached
                    and cached.get("total_faces") == collection_count
                    and "named_faces" in cached
                ):
                    stats.update({
                        "unique_images": int(cached.get("unique_images", 0)),
                        "named_faces": int(cached.get("named_faces", 0) or 0),
                        "avg_embedding_dimension": float(cached.get("avg_embedding_dimension", 0) or 0),
                    })
                    logger.info(f"Using stored stats for {collection_count} faces")
                else:
                    unique_images = set()
                    named_faces = 0
                    dimension_sum = 0
                    dimension_count = 0
                    chunk_size = 2000
                    offset = 0

                    while offset < collection_count:
                        chunk = self.collection.get(
                            limit=min(chunk_size, collection_count - offset),
                            offset=offset,
                            include=['metadatas'],
                        )
                        for metadata in chunk.get('metadatas') or []:
                            if not metadata:
                                continue
                            if str(metadata.get('full_name') or '').strip() or str(
                                metadata.get('person_id') or ''
                            ).strip():
                                named_faces += 1
                            image_path = metadata.get('image_path')
                            if image_path:
                                unique_images.add(image_path)
                            dimension = metadata.get('embedding_dimension')
                            if dimension:
                                dimension_sum += int(dimension)
                                dimension_count += 1
                        offset += chunk_size

                    stats.update({
                        "unique_images": len(unique_images),
                        "named_faces": named_faces,
                        "avg_embedding_dimension": (dimension_sum / dimension_count) if dimension_count else 0,
                    })
                    self._save_stats_disk_cache(stats)
                    logger.info(f"Stats calculated: {collection_count} faces, {len(unique_images)} unique images")

            self._stats_cache = stats
            self._last_face_count = collection_count
            self._cache_timestamp = datetime.now()
            return stats

        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {"error": str(e)}

    def get_quality_summary(self) -> Dict[str, Any]:
        """Summarize stored face-quality metadata without touching embeddings.

        Older rows without ``quality_score`` are counted as unscored and are
        never treated as low quality. The scores are reliability heuristics,
        not identity probabilities.
        """
        summary: Dict[str, Any] = {
            "total_faces": 0,
            "scored_faces": 0,
            "unscored_faces": 0,
            "low_quality_faces": 0,
            "average_quality": None,
            "flag_counts": {},
        }
        try:
            total = self.collection.count()
            summary["total_faces"] = int(total)
            if total == 0:
                return summary
            score_total = 0.0
            flag_counts: Dict[str, int] = {}
            offset = 0
            chunk_size = 2000
            while offset < total:
                chunk = self.collection.get(
                    limit=min(chunk_size, total - offset),
                    offset=offset,
                    include=["metadatas"],
                )
                for metadata in chunk.get("metadatas") or []:
                    metadata = metadata or {}
                    score = metadata.get("quality_score")
                    try:
                        value = float(score)
                    except (TypeError, ValueError):
                        summary["unscored_faces"] += 1
                        continue
                    if not np.isfinite(value):
                        summary["unscored_faces"] += 1
                        continue
                    value = max(0.0, min(1.0, value))
                    summary["scored_faces"] += 1
                    score_total += value
                    if value < 0.35:
                        summary["low_quality_faces"] += 1
                    flags = str(metadata.get("quality_flags") or "")
                    for flag in flags.replace("[", "").replace("]", "").replace("'", "").split(","):
                        flag = flag.strip()
                        if flag:
                            flag_counts[flag] = flag_counts.get(flag, 0) + 1
                offset += chunk_size
            if summary["scored_faces"]:
                summary["average_quality"] = score_total / summary["scored_faces"]
            summary["flag_counts"] = flag_counts
            return summary
        except Exception as exc:  # noqa: BLE001 - diagnostics must stay optional
            logger.warning(f"Could not summarize face quality: {exc}")
            summary["error"] = str(exc)
            return summary

    def _check_cache_reset_marker(self):
        """Check if cache should be reset due to cleanup operations"""
        try:
            cache_reset_file = Path(self.db_path).parent / ".cache_reset_marker"
            if cache_reset_file.exists():
                logger.info("Cache reset marker found - clearing stats cache")
                self._stats_cache = None
                self._last_face_count = None 
                self._cache_timestamp = None
                
                # Remove the marker file
                cache_reset_file.unlink()
                logger.info("Stats cache cleared and reset marker removed")
        except Exception as e:
            logger.debug(f"Cache reset marker check failed: {e}")
    
    def clear_collection(self) -> bool:
        """
        Clear all data from the collection
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Delete the collection
            self.client.delete_collection(self.collection_name)
            self._pipeline_status_cache = None
            
            # Recreate the collection
            self.collection = self.client.create_collection(
                name=self.collection_name,
                configuration={"hnsw": {"space": "l2"}},
                metadata={
                    "description": "Face embeddings for similarity search",
                    "embedding_pipeline_version": self._embedding_pipeline_version,
                    "embedding_pipeline_complete": True,
                }
            )
            try:
                self.detected_face_store.clear()
            except Exception as sidecar_exc:  # noqa: BLE001
                logger.warning("Could not clear detected-face sidecar: %s", sidecar_exc)
            self._metadata_index_last_error = None
            self._metadata_index_clear(clear_tombstones=True)
            self.invalidate_stats_cache()
            
            logger.info(f"Cleared collection {self.collection_name}")
            return True
            
        except Exception as e:
            logger.error(f"Error clearing collection: {e}")
            return False
    
    def get_all_faces_metadata(self) -> List[Dict[str, Any]]:
        """Return every face as ``{"face_id", "metadata"}`` with one scan.

        The gallery used to paginate in the database, which made filtering and
        sorting impossible: it can only sort and slice what it has loaded. A
        single chunked read is then cached by the UI, so a page change does not
        touch the database again.
        """
        faces: List[Dict[str, Any]] = []
        try:
            total = self.collection.count()
            offset = 0
            chunk_size = 2000
            while offset < total:
                chunk = self.collection.get(
                    limit=min(chunk_size, total - offset),
                    offset=offset,
                    include=['metadatas'],
                )
                ids = chunk.get("ids") or []
                for index, metadata in enumerate(chunk.get("metadatas") or []):
                    if not metadata:
                        continue
                    face_id = metadata.get("face_id") or (ids[index] if index < len(ids) else "")
                    if not face_id:
                        continue
                    faces.append({"face_id": str(face_id), "metadata": dict(metadata)})
                offset += chunk_size
            known_ids = {str(row.get("face_id")) for row in faces}
            for row in self.detected_face_store.get_all_faces_metadata():
                if str(row.get("face_id")) not in known_ids:
                    faces.append(row)
            logger.info(f"Loaded metadata for {len(faces)} faces")
            return faces
        except Exception as e:
            logger.error(f"Error loading all face metadata: {e}")
            return faces

    def get_face_gallery_page(
        self,
        search_term: str = "",
        min_face_size: int = 0,
        sort_by: str = "Newest",
        page: int = 1,
        page_size: int = 50,
        chunk_size: int = 1000,
    ) -> Dict[str, Any]:
        """Stream face metadata to a temporary SQLite index and return one page.

        The gallery needs substring search and global sorting, which Chroma's
        metadata filters do not provide. Scanning metadata in chunks and
        sorting it in a temporary disk database keeps the full collection out
        of Streamlit session memory. No embeddings or image bytes are copied.
        """
        page_size = max(1, min(int(page_size), 500))
        chunk_size = max(1, min(int(chunk_size), 5000))
        requested_page = max(1, int(page))
        search = str(search_term or "").casefold().strip()
        sort_key = sort_by if sort_by in {"Newest", "Image name", "Face ID"} else "Newest"
        sort_direction = "DESC" if sort_key == "Newest" else "ASC"

        try:
            with tempfile.TemporaryDirectory(prefix="face-gallery-") as temp_dir:
                database_path = Path(temp_dir) / "gallery.sqlite3"
                with sqlite3.connect(database_path) as connection:
                    connection.execute(
                        "CREATE TABLE matches ("
                        "face_id TEXT NOT NULL, sort_value TEXT NOT NULL, metadata TEXT NOT NULL)"
                    )
                    total = int(self.collection.count())
                    offset = 0
                    while offset < total:
                        chunk = self.collection.get(
                            limit=min(chunk_size, total - offset),
                            offset=offset,
                            include=["metadatas"],
                        )
                        ids = chunk.get("ids") or []
                        metadatas = chunk.get("metadatas") or []
                        rows = []
                        for index, raw_metadata in enumerate(metadatas):
                            metadata = dict(raw_metadata or {})
                            face_id = str(
                                metadata.get("face_id")
                                or (ids[index] if index < len(ids) else "")
                            )
                            if not face_id:
                                continue

                            image_path = str(metadata.get("image_path") or "")
                            if search and search not in " ".join((
                                face_id,
                                image_path,
                                Path(image_path).name,
                                str(metadata.get("full_name") or ""),
                            )).casefold():
                                continue

                            if min_face_size:
                                box = _face_box(metadata.get("location"))
                                if box is None:
                                    continue
                                top, right, bottom, left = box
                                if min(right - left, bottom - top) < min_face_size:
                                    continue

                            if sort_key == "Newest":
                                sort_value = str(metadata.get("added_at") or "")
                            elif sort_key == "Image name":
                                sort_value = Path(image_path).name.casefold()
                            else:
                                sort_value = face_id.casefold()
                            rows.append((face_id, sort_value, json.dumps(metadata)))

                        if rows:
                            connection.executemany(
                                "INSERT INTO matches(face_id, sort_value, metadata) VALUES (?, ?, ?)",
                                rows,
                            )
                        offset += max(1, len(ids))

                    # Add metadata-only detections to the same gallery view.
                    sidecar_rows = []
                    for row in self.detected_face_store.get_all_faces_metadata():
                        face_id = str(row.get("face_id") or "")
                        metadata = dict(row.get("metadata") or {})
                        if not face_id:
                            continue
                        image_path = str(metadata.get("image_path") or "")
                        if search and search not in " ".join((
                            face_id, image_path, Path(image_path).name,
                            str(metadata.get("full_name") or ""),
                        )).casefold():
                            continue
                        if min_face_size:
                            box = _face_box(metadata.get("location"))
                            if box is None:
                                continue
                            top, right, bottom, left = box
                            if min(right - left, bottom - top) < min_face_size:
                                continue
                        if sort_key == "Newest":
                            sort_value = str(metadata.get("added_at") or "")
                        elif sort_key == "Image name":
                            sort_value = Path(image_path).name.casefold()
                        else:
                            sort_value = face_id.casefold()
                        sidecar_rows.append((face_id, sort_value, json.dumps(metadata)))
                    if sidecar_rows:
                        connection.executemany(
                            "INSERT INTO matches(face_id, sort_value, metadata) VALUES (?, ?, ?)",
                            sidecar_rows,
                        )

                    connection.execute(
                        "CREATE INDEX matches_sort_idx ON matches(sort_value, face_id)"
                    )
                    filtered_total = int(
                        connection.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
                    )
                    total_pages = max(1, (filtered_total + page_size - 1) // page_size)
                    current_page = min(requested_page, total_pages)
                    page_offset = (current_page - 1) * page_size
                    result_rows = connection.execute(
                        "SELECT face_id, metadata FROM matches "
                        f"ORDER BY sort_value {sort_direction}, face_id ASC LIMIT ? OFFSET ?",
                        (page_size, page_offset),
                    ).fetchall()

                return {
                    "faces": [
                        {"face_id": face_id, "metadata": json.loads(metadata)}
                        for face_id, metadata in result_rows
                    ],
                    "total": filtered_total,
                    "total_faces": total,
                    "total_pages": total_pages,
                    "page": current_page,
                }
        except Exception as exc:  # noqa: BLE001 - keep the gallery usable on read failures
            logger.exception("Could not load a face gallery page")
            return {"faces": [], "total": 0, "total_faces": 0, "total_pages": 1, "page": 1, "error": str(exc)}

    def get_faces_paginated(self, offset: int = 0, limit: int = 50) -> Dict[str, Any]:
        """
        Robust paginated retrieval of faces with error handling
        
        Args:
            offset: Number of faces to skip
            limit: Maximum number of faces to return
            
        Returns:
            Dictionary with faces data or empty result on error
        """
        try:
            # First try normal pagination
            try:
                results = self.collection.get(
                    limit=limit,
                    offset=offset,
                    include=['metadatas']
                )
                
                if results and results.get('metadatas'):
                    return results
                    
            except Exception as direct_error:
                logger.warning(f"Direct pagination failed: {direct_error}")
                
                # Fallback approach: get a larger chunk and slice
                try:
                    chunk_size = min(offset + limit + 100, 2000)  # Get reasonable chunk
                    all_results = self.collection.get(
                        limit=chunk_size,
                        include=['metadatas']
                    )
                    
                    if all_results and all_results.get('metadatas'):
                        # Manually slice the results
                        metadatas = all_results.get('metadatas', [])
                        embeddings = all_results.get('embeddings', [])
                        documents = all_results.get('documents', [])
                        ids = all_results.get('ids', [])
                        
                        if len(metadatas) > offset:
                            end_idx = min(offset + limit, len(metadatas))
                            
                            return {
                                'ids': ids[offset:end_idx] if ids else [],
                                'metadatas': metadatas[offset:end_idx],
                                'embeddings': embeddings[offset:end_idx] if embeddings else [],
                                'documents': documents[offset:end_idx] if documents else []
                            }
                            
                except Exception as fallback_error:
                    logger.error(f"Fallback pagination failed: {fallback_error}")
            
            # Return empty result if all methods fail
            return {
                'ids': [],
                'metadatas': [],
                'embeddings': [],
                'documents': []
            }
            
        except Exception as e:
            logger.error(f"Error in get_faces_paginated: {e}")
            return {
                'ids': [],
                'metadatas': [],
                'embeddings': [],
                'documents': []
            }
    
    # Person Name Assignment Functions
    
    def assign_person_name(
        self,
        face_id: str,
        person_data: Dict[str, str],
        person_id: Optional[str] = None,
        *,
        allow_reassignment: bool = False,
        assignment_source: str = "manual_review",
        suggested_similarity: Optional[float] = None,
        actor: str = "local-user",
        reviewed: bool = True,
        confidence_tier: Optional[str] = None,
    ) -> Optional[str]:
        """
        Assign extended person data to a face
        
        Args:
            face_id: Face identifier
            person_data: Dictionary with person information:
                - first_name: First name (required)
                - middle_names: Middle names (optional)
                - last_name: Last name (required)
                - birth_date: Birth date (optional)
                - birth_place: Birth place (optional)
                - notes: Additional notes (optional)
            person_id: Unique person ID (if None, creates new one)
            
        Returns:
            person_id if successful, None if failed
        """
        try:
            # Generate person_id if not provided
            if not person_id:
                person_id = str(uuid.uuid4())
            
            # Extract and validate person data
            first_name = person_data.get('first_name', '').strip()
            middle_names = person_data.get('middle_names', '').strip()
            last_name = person_data.get('last_name', '').strip()
            birth_date = person_data.get('birth_date', '').strip()
            birth_place = person_data.get('birth_place', '').strip()
            notes = person_data.get('notes', '').strip()
            
            # Build full name
            name_parts = [first_name]
            if middle_names:
                name_parts.append(middle_names)
            if last_name:
                name_parts.append(last_name)
            full_name = ' '.join(name_parts)
            
            # Keep a per-face, append-only record of identity edits. Chroma
            # metadata accepts strings but not nested lists, so serialize the
            # event list as JSON. This records the previous value as well as
            # the user-reviewed replacement and supports later manual undo.
            existing_face = self.get_face_by_id(face_id)
            if not existing_face:
                return None
            existing_metadata = existing_face.get("metadata") or {}
            current_person_id = str(existing_metadata.get("person_id", "") or "")
            if current_person_id and current_person_id != person_id and not allow_reassignment:
                logger.warning(
                    "Refused person reassignment for %s without explicit confirmation",
                    face_id,
                )
                return None
            try:
                history = json.loads(existing_metadata.get("assignment_history", "[]"))
            except (TypeError, ValueError):
                history = []
            if not isinstance(history, list):
                history = []
            now = datetime.now().isoformat()
            tracked_person_fields = (
                "first_name", "middle_names", "last_name", "full_name",
                "birth_date", "birth_place", "notes",
            )
            from_fields = {
                key: str(existing_metadata.get(key, "") or "")
                for key in tracked_person_fields
            }
            to_fields = {
                "first_name": first_name,
                "middle_names": middle_names,
                "last_name": last_name,
                "full_name": full_name,
                "birth_date": birth_date,
                "birth_place": birth_place,
                "notes": notes,
            }
            # Prevent accidentally creating a second person record when the
            # same identifying name and birth details are entered again. A
            # shared name by itself is not sufficient: different people may
            # legitimately have the same name.
            if not self.get_faces_by_person_id(str(person_id)):
                duplicate_rows = self.collection.get(
                    where={"full_name": full_name},
                    include=["metadatas"],
                )
                has_identifying_details = bool(birth_date or birth_place)
                for duplicate_metadata in duplicate_rows.get("metadatas") or []:
                    duplicate_metadata = duplicate_metadata or {}
                    if (
                        has_identifying_details
                        and str(duplicate_metadata.get("birth_date", "") or "") == birth_date
                        and str(duplicate_metadata.get("birth_place", "") or "") == birth_place
                    ):
                        logger.warning(
                            "Refused duplicate person identity for face %s", face_id
                        )
                        return None
            # A person ID is a shared identity key. Reject edits that would
            # silently split one person's name or details across face rows.
            for person_face in self.get_faces_by_person_id(str(person_id)):
                other_metadata = person_face.get("metadata") or {}
                if any(
                    str(other_metadata.get(key, "") or "") != value
                    for key, value in to_fields.items()
                ):
                    logger.warning(
                        "Refused inconsistent details for person %s on face %s",
                        person_id,
                        face_id,
                    )
                    return None

            if suggested_similarity is not None:
                suggested_similarity = float(suggested_similarity)
                if not np.isfinite(suggested_similarity):
                    suggested_similarity = None
            history.append({
                "action": "assigned",
                "actor": str(actor or "local-user")[:254],
                "at": now,
                "source": str(assignment_source),
                "suggested_similarity": suggested_similarity,
                "from_person_id": existing_metadata.get("person_id", ""),
                "from_name": existing_metadata.get("full_name", ""),
                "from_fields": from_fields,
                "to_person_id": person_id,
                "to_name": full_name,
                "to_fields": to_fields,
                "reviewed": bool(reviewed),
                "confidence_tier": (
                    str(confidence_tier)[:32] if confidence_tier is not None else None
                ),
            })

            # A manual reassignment is a permanent correction: remember that
            # this face differs from the old person's other faces so later
            # incremental assignment never puts it back.
            if current_person_id and current_person_id != person_id:
                old_other_ids = [
                    str(other.get("face_id") or "")
                    for other in self.get_faces_by_person_id(current_person_id)
                    if str(other.get("face_id") or "") != str(face_id)
                ]
                if old_other_ids:
                    try:
                        record_different_between(
                            [str(face_id)],
                            old_other_ids,
                            source="manual_correction",
                            actor=actor,
                            path=self._identity_feedback_path,
                        )
                    except Exception as exc:  # noqa: BLE001 - assignment already succeeded
                        logger.warning("Could not record reassignment correction: %s", exc)

            # Update face metadata with extended person info
            person_metadata = {
                'person_id': person_id,
                'first_name': first_name,
                'middle_names': middle_names,
                'last_name': last_name,
                'full_name': full_name,
                'birth_date': birth_date,
                'birth_place': birth_place,
                'notes': notes,
                'name_assigned_at': now,
                'assignment_history': json.dumps(history, ensure_ascii=False),
            }
            
            success = self.update_face_metadata(face_id, person_metadata)
            return person_id if success else None
            
        except Exception as e:
            logger.error(f"Error assigning person data to {face_id}: {e}")
            return None

    def assign_person_name_with_auto_matching(
        self,
        face_id: str,
        person_data: Dict[str, str],
        person_id: Optional[str] = None,
        similarity_threshold: float = FACE_AUTO_ASSIGN_THRESHOLD,
        ambiguity_margin: float = FACE_AUTO_ASSIGN_AMBIGUITY_MARGIN,
    ) -> Dict[str, Any]:
        """Assign one reviewed face and return similar faces as suggestions.

        The legacy method name is retained for callers, but similarity alone
        never propagates a person's name. Every other face must be reviewed and
        assigned separately by an explicit user action.
        """
        try:
            assigned_person_id = self.assign_person_name(face_id, person_data, person_id)
            if not assigned_person_id:
                return {
                    "success": False,
                    "error": "Failed to assign name to the selected face",
                    "total_assigned": 0,
                    "similar_faces": [],
                    "skipped_ambiguous": 0,
                }

            original = self.get_face_by_id(face_id)
            if not original or original.get("embedding") is None:
                return {
                    "success": True,
                    "person_id": assigned_person_id,
                    "total_assigned": 1,
                    "similar_faces": [],
                    "skipped_ambiguous": 0,
                    "warning": "No embedding was available to suggest similar faces.",
                }

            matches = self.search_similar_faces(
                original["embedding"], n_results=100, min_similarity=similarity_threshold
            )
            other_people = self._person_prototypes(
                exclude_person_id=assigned_person_id
            )
            suggestions = []
            skipped_ambiguous = 0
            for match in matches:
                candidate_id = str(match.get("id", match.get("face_id", "")))
                if not candidate_id or candidate_id == face_id:
                    continue
                metadata = match.get("metadata") or {}
                if metadata.get("person_id") and metadata.get("full_name"):
                    continue
                candidate_embedding = None
                try:
                    row = self.collection.get(ids=[candidate_id], include=["embeddings"])
                    vectors = row.get("embeddings") or []
                    if vectors:
                        candidate_embedding = normalise_embedding(vectors[0])
                except Exception as exc:  # noqa: BLE001 - suggestions remain available
                    logger.debug("Could not inspect suggestion %s: %s", candidate_id, exc)
                ambiguous = False
                if candidate_embedding is not None and other_people:
                    other_best = max(
                        match_person(
                            candidate_embedding,
                            person_model.get("prototypes") or [],
                            person_model.get("centroid"),
                        )["score"]
                        for person_model in other_people.values()
                    )
                    ambiguous = other_best >= float(match.get("similarity", 0)) - ambiguity_margin
                if ambiguous:
                    skipped_ambiguous += 1
                suggestions.append({
                    "face_id": candidate_id,
                    "similarity": float(match.get("similarity", 0)),
                    "ambiguous": ambiguous,
                    "metadata": metadata,
                })

            return {
                "success": True,
                "person_id": assigned_person_id,
                "total_assigned": 1,
                "similar_faces": suggestions,
                "suggested_faces": len(suggestions),
                "skipped_ambiguous": skipped_ambiguous,
                "similarity_threshold": similarity_threshold,
                "requires_review": bool(suggestions),
            }
        except Exception as exc:  # noqa: BLE001 - keep storage API errors structured
            logger.exception("Error generating person assignment suggestions")
            return {
                "success": False,
                "error": str(exc),
                "total_assigned": 0,
                "similar_faces": [],
                "skipped_ambiguous": 0,
            }

    def assign_person_name_to_group(
        self,
        face_id: str,
        person_data: Dict[str, str],
        person_id: Optional[str] = None,
        *,
        threshold: Optional[float] = None,
        allow_reassignment: bool = False,
        assignment_source: str = "face_group",
        actor: str = "local-user",
    ) -> Dict[str, Any]:
        """Assign one reviewed face and all faces in its automatic face group.

        The groups are computed among unassigned faces before the clicked face
        receives a name. The user's assignment is the review decision for the
        whole displayed group, so every face in it gets the same person.
        If the clicked face already has a name, only that face changes and the
        caller must pass ``allow_reassignment=True``.
        """
        empty: Dict[str, Any] = {
            "success": False,
            "error": "Face not found",
            "person_id": None,
            "assigned": [],
            "total_assigned": 0,
            "group_size": 0,
        }
        existing = self.get_face_by_id(face_id)
        if not existing:
            return empty
        metadata = existing.get("metadata") or {}
        already_named = bool(str(metadata.get("person_id", "") or "").strip())
        group_members: List[tuple] = []
        if not already_named:
            groups = self.get_face_groups(threshold=threshold)
            if not groups.get("error"):
                for group in groups.get("groups", []):
                    if face_id in group.get("face_ids", []):
                        group_members = [
                            (member["face_id"], member.get("group_similarity"))
                            for member in group.get("faces", [])
                        ]
                        break
        if not group_members:
            group_members = [(face_id, None)]

        assigned: List[str] = []
        assigned_person_id: Optional[str] = None
        for member_face_id, similarity in group_members:
            target_person_id = person_id if person_id is not None else assigned_person_id
            result = self.assign_person_name(
                member_face_id,
                person_data,
                target_person_id,
                allow_reassignment=(
                    allow_reassignment if member_face_id == face_id else False
                ),
                assignment_source=assignment_source,
                suggested_similarity=similarity,
                actor=actor,
            )
            if result:
                if assigned_person_id is None:
                    assigned_person_id = result
                if result == assigned_person_id:
                    assigned.append(member_face_id)

        if not assigned:
            empty["error"] = "Could not assign the person to the face group"
            empty["group_size"] = len(group_members)
            return empty
        return {
            "success": True,
            "person_id": assigned_person_id,
            "assigned": assigned,
            "total_assigned": len(assigned),
            "group_size": len(group_members),
        }

    def remove_person_name(self, face_id: str, *, actor: str = "local-user") -> bool:
        """
        Remove person name assignment from a face
        
        Args:
            face_id: Face identifier
            
        Returns:
            True if successful, False otherwise
        """
        try:
            existing_face = self.get_face_by_id(face_id)
            if not existing_face:
                return False
            metadata = existing_face.get("metadata") or {}
            old_person_id = str(metadata.get("person_id") or "").strip()
            if old_person_id:
                old_other_ids = [
                    str(other.get("face_id") or "")
                    for other in self.get_faces_by_person_id(old_person_id)
                    if str(other.get("face_id") or "") != str(face_id)
                ]
                if old_other_ids:
                    try:
                        record_different_between(
                            [str(face_id)],
                            old_other_ids,
                            source="manual_correction",
                            actor=actor,
                            path=self._identity_feedback_path,
                        )
                    except Exception as exc:  # noqa: BLE001 - removal already succeeded
                        logger.warning("Could not record removal correction: %s", exc)
            try:
                history = json.loads(metadata.get("assignment_history", "[]"))
            except (TypeError, ValueError):
                history = []
            if not isinstance(history, list):
                history = []
            history.append({
                "action": "removed",
                "actor": str(actor or "local-user")[:254],
                "at": datetime.now().isoformat(),
                "from_person_id": metadata.get("person_id", ""),
                "from_name": metadata.get("full_name", ""),
                "from_fields": {
                    key: str(metadata.get(key, "") or "")
                    for key in (
                        "first_name", "middle_names", "last_name", "full_name",
                        "birth_date", "birth_place", "notes",
                    )
                },
                "to_person_id": "",
                "to_name": "",
                "to_fields": {},
                "reviewed": True,
            })
            # Remove all person-related metadata (use empty strings instead of None for ChromaDB compatibility)
            removal_metadata = {
                'person_id': '',
                'first_name': '',
                'middle_names': '',
                'last_name': '',
                'full_name': '',
                'birth_date': '',
                'birth_place': '',
                'notes': '',
                'name_assigned_at': '',
                'name_removed_at': datetime.now().isoformat(),
                'assignment_history': json.dumps(history, ensure_ascii=False),
            }
            
            return self.update_face_metadata(face_id, removal_metadata)
            
        except Exception as e:
            logger.error(f"Error removing person name from {face_id}: {e}")
            return False

    def undo_person_assignments(
        self,
        expected_events: Dict[str, str],
        *,
        actor: str = "local-user",
    ) -> Dict[str, Any]:
        """Undo only the exact reviewed assignment events supplied by the UI.

        Event timestamps prevent an old group-level undo action from reverting
        a later edit to the same face. Conflicts are skipped and reported.
        """
        result: Dict[str, Any] = {
            "undone": [],
            "skipped": [],
            "errors": [],
            "remaining": {},
        }
        for face_id, expected_at in expected_events.items():
            face = self.get_face_by_id(face_id)
            if not face:
                result["skipped"].append(face_id)
                continue
            metadata = face.get("metadata") or {}
            try:
                history = json.loads(metadata.get("assignment_history", "[]"))
            except (TypeError, ValueError):
                history = []
            if not isinstance(history, list) or not history:
                result["skipped"].append(face_id)
                continue
            latest = history[-1]
            if (
                latest.get("action") != "assigned"
                or str(latest.get("at", "")) != str(expected_at)
                or str(metadata.get("person_id", "")) != str(latest.get("to_person_id", ""))
            ):
                result["skipped"].append(face_id)
                # Preserve the originally requested event. Never promote a
                # newer assignment to the target of an older undo action.
                result["remaining"][face_id] = str(expected_at)
                continue

            from_fields = latest.get("from_fields")
            if not isinstance(from_fields, dict):
                result["skipped"].append(face_id)
                result["remaining"][face_id] = str(latest.get("at", ""))
                continue

            now = datetime.now().isoformat()
            restored_person_id = str(latest.get("from_person_id", "") or "")
            restored_name = str(latest.get("from_name", "") or "")
            history.append({
                "action": "undo",
                "actor": str(actor or "local-user")[:254],
                "at": now,
                "undo_of": str(latest.get("at", "")),
                "from_person_id": str(metadata.get("person_id", "") or ""),
                "from_name": str(metadata.get("full_name", "") or ""),
                "from_fields": {
                    key: str(metadata.get(key, "") or "")
                    for key in (
                        "first_name", "middle_names", "last_name", "full_name",
                        "birth_date", "birth_place", "notes",
                    )
                },
                "to_person_id": restored_person_id,
                "to_name": restored_name,
                "to_fields": from_fields,
                "reviewed": True,
            })
            update = {
                key: str(from_fields.get(key, "") or "")
                for key in (
                    "first_name", "middle_names", "last_name", "full_name",
                    "birth_date", "birth_place", "notes",
                )
            }
            update.update({
                "person_id": restored_person_id,
                "name_assigned_at": now if restored_person_id else "",
                "name_removed_at": "" if restored_person_id else now,
                "assignment_history": json.dumps(history, ensure_ascii=False),
            })
            try:
                if self.update_face_metadata(face_id, update):
                    result["undone"].append(face_id)
                else:
                    result["errors"].append(face_id)
                    result["remaining"][face_id] = str(latest.get("at", ""))
            except Exception as exc:  # noqa: BLE001 - keep processing other faces
                logger.error("Could not undo person assignment for %s: %s", face_id, exc)
                result["errors"].append(face_id)
                result["remaining"][face_id] = str(latest.get("at", ""))
        return result
    
    def get_faces_by_person_id(self, person_id: str) -> List[Dict[str, Any]]:
        """Return all faces assigned to a person (metadata only).

        Uses a targeted metadata lookup instead of reading every face in the
        collection. Legacy rows that store a person id in list-string form are
        found through a chunked fallback when the person exists in the
        directory. Metadata-only detections from the SQLite sidecar are
        appended through an indexed query.
        """
        try:
            target_person_id = str(person_id).strip()
            if not target_person_id:
                return []
            results = self.collection.get(
                where={"person_id": target_person_id},
                include=["metadatas"],
            )
            faces: List[Dict[str, Any]] = []
            ids = results.get("ids") or []
            for index, metadata in enumerate(results.get("metadatas") or []):
                meta = dict(metadata or {})
                if self._clean_person_id(meta.get("person_id")) != target_person_id:
                    continue
                face_id = str(meta.get("face_id") or (ids[index] if index < len(ids) else ""))
                if not face_id:
                    continue
                faces.append({"face_id": face_id, "metadata": meta, "embedding": None})
            if not faces and self._person_in_directory(target_person_id):
                known = set()
                for face_id, metadata in self._iter_metadata_chunks():
                    if self._clean_person_id(metadata.get("person_id")) != target_person_id:
                        continue
                    if face_id in known:
                        continue
                    known.add(face_id)
                    faces.append({"face_id": face_id, "metadata": metadata, "embedding": None})
            known_ids = {str(face.get("face_id")) for face in faces}
            for row in self.detected_face_store.get_faces_by_person_id(target_person_id):
                if str(row.get("face_id")) not in known_ids:
                    faces.append(row)
            return faces
        except Exception as e:
            logger.error(f"Error getting faces for person {person_id}: {e}")
            return []

    # -- chunked scanning and person helpers -----------------------------------
    @staticmethod
    def _clean_person_id(raw: Any) -> str:
        """Normalise a stored ``person_id`` (handles legacy array strings)."""
        if raw is None:
            return ""
        person_id = str(raw).strip()
        if person_id.startswith("[") and person_id.endswith("]"):
            inner = person_id[1:-1].strip()
            if inner:
                person_id = (
                    inner.split(",")[0].strip().strip("'\"")
                    if "," in inner
                    else inner.strip("'\"")
                )
        if not person_id or person_id in {"None", "null", "nan"}:
            return ""
        return person_id

    @classmethod
    def _person_entry(
        cls,
        person_id: str,
        metadata: Dict[str, Any],
        *,
        include_face_ids: bool = True,
    ) -> Dict[str, Any]:
        first_name = metadata.get("first_name", "") or ""
        middle_names = metadata.get("middle_names", "") or ""
        last_name = metadata.get("last_name", "") or ""
        parts = [
            str(part).strip()
            for part in (first_name, middle_names, last_name)
            if str(part).strip()
        ]
        full_name = " ".join(parts) if parts else str(metadata.get("full_name") or "").strip()
        entry: Dict[str, Any] = {
            "person_id": person_id,
            "first_name": first_name,
            "middle_names": middle_names,
            "last_name": last_name,
            "full_name": full_name or "Unknown person",
            "birth_date": metadata.get("birth_date", "") or "",
            "birth_place": metadata.get("birth_place", "") or "",
            "notes": metadata.get("notes", "") or "",
            "face_count": 0,
        }
        if include_face_ids:
            entry["face_ids"] = []
        return entry

    def _iter_metadata_chunks(
        self,
        chunk_size: int = 2000,
        *,
        include: Optional[List[str]] = None,
    ):
        """Yield ``(face_id, metadata)`` pairs in bounded chunks.

        Reading the whole collection in one ``collection.get`` call allocates
        every metadata row at once. Streaming fixed-size chunks keeps memory
        bounded by the chunk size instead of the library size.
        """
        try:
            total = int(self.collection.count())
        except Exception:  # noqa: BLE001 - an unreadable index yields no rows
            return
        if total <= 0:
            return
        chunk_size = max(1, int(chunk_size))
        offset = 0
        fields = ["metadatas"] if include is None else include
        while offset < total:
            want = min(chunk_size, total - offset)
            try:
                chunk = self.collection.get(
                    limit=want, offset=offset, include=fields
                )
            except Exception as exc:  # noqa: BLE001 - partial scan is reported
                logger.warning("Metadata scan stopped at offset %d: %s", offset, exc)
                return
            ids = chunk.get("ids") or []
            metadatas = chunk.get("metadatas") or []
            if not ids and not metadatas:
                return
            for index, raw_metadata in enumerate(metadatas):
                metadata = dict(raw_metadata or {})
                face_id = str(ids[index]) if index < len(ids) and ids[index] else ""
                if not face_id:
                    face_id = str(metadata.get("face_id") or "")
                if not face_id:
                    continue
                yield face_id, metadata
            if len(ids) < want:
                return
            offset += max(1, len(ids))

    def get_person_directory(self, *, include_hidden: bool = False) -> List[Dict[str, Any]]:
        """Return person summaries (no face ids), cached until a write.

        The directory is one small record per named person, so caching it
        avoids re-reading every face metadata on each page or API call. The
        cache is guarded by a lock and dropped whenever this store writes
        faces or identity data.
        """
        with self._people_cache_lock:
            try:
                count = int(self.collection.count()) + int(self.detected_face_store.count())
            except Exception:  # noqa: BLE001 - cache key unknown, rebuild below
                count = -1
            cached = self._persons_cache
            index_revision = -1
            if self._metadata_index is not None:
                try:
                    index_revision = self._metadata_index.write_revision()
                except Exception:  # noqa: BLE001 - cache key falls back below
                    index_revision = -1
            if (
                cached is not None
                and count >= 0
                and self._persons_cache_count == count
                and getattr(self, "_persons_cache_index_revision", -1) == index_revision
            ):
                persons = cached
            else:
                persons_map: Dict[str, Dict[str, Any]] = {}
                hidden_counts: Dict[str, int] = {}
                for _face_id, metadata in self._iter_metadata_chunks():
                    person_id = self._clean_person_id(metadata.get("person_id"))
                    if not person_id:
                        continue
                    entry = persons_map.get(person_id)
                    if entry is None:
                        entry = self._person_entry(person_id, metadata, include_face_ids=False)
                        persons_map[person_id] = entry
                    entry["face_count"] += 1
                    if metadata.get("hidden"):
                        hidden_counts[person_id] = hidden_counts.get(person_id, 0) + 1
                for row in self.detected_face_store.get_all_faces_metadata():
                    metadata = row.get("metadata") or {}
                    person_id = self._clean_person_id(metadata.get("person_id"))
                    if not person_id:
                        continue
                    entry = persons_map.get(person_id)
                    if entry is None:
                        entry = self._person_entry(person_id, metadata, include_face_ids=False)
                        persons_map[person_id] = entry
                    entry["face_count"] += 1
                    if metadata.get("hidden"):
                        hidden_counts[person_id] = hidden_counts.get(person_id, 0) + 1
                persons = []
                for person_id, entry in persons_map.items():
                    entry["hidden"] = bool(
                        entry["face_count"] > 0
                        and hidden_counts.get(person_id, 0) == entry["face_count"]
                    )
                    persons.append(entry)
                self._persons_cache = persons
                self._persons_cache_count = count
                self._persons_cache_index_revision = index_revision
            if include_hidden:
                return [dict(person) for person in persons]
            return [dict(person) for person in persons if not person.get("hidden")]

    def _person_in_directory(self, person_id: str) -> bool:
        """Whether a person id is listed in the (cached) person directory."""
        try:
            return any(
                person.get("person_id") == person_id
                for person in self.get_person_directory(include_hidden=True)
            )
        except Exception:  # noqa: BLE001 - no fallback when the directory fails
            return False

    def get_person_by_id(self, person_id: str) -> Optional[Dict[str, Any]]:
        """Return one named person with their face ids, or ``None``."""
        target = self._clean_person_id(person_id)
        if not target:
            return None
        entry: Optional[Dict[str, Any]] = None
        hidden_faces = 0

        def add_face(face_id: str, metadata: Dict[str, Any]) -> None:
            nonlocal entry, hidden_faces
            if entry is None:
                entry = self._person_entry(target, metadata)
            if face_id:
                entry["face_count"] += 1
                entry["face_ids"].append(face_id)
            if metadata.get("hidden"):
                hidden_faces += 1

        try:
            results = self.collection.get(
                where={"person_id": target}, include=["metadatas"]
            )
            source_rows = list(
                zip(
                    results.get("ids") or [],
                    results.get("metadatas") or [],
                )
            )
        except Exception:  # noqa: BLE001 - fall back to a chunked scan
            source_rows = [
                (face_id, metadata)
                for face_id, metadata in self._iter_metadata_chunks()
                if self._clean_person_id(metadata.get("person_id")) == target
            ]
        for index, row in enumerate(source_rows):
            metadata = dict(row[1] or {})
            if self._clean_person_id(metadata.get("person_id")) != target:
                continue
            candidate_id = str(row[0] or "") if not isinstance(row[0], str) else row[0]
            face_id = str(metadata.get("face_id") or candidate_id or "")
            add_face(face_id, metadata)
        if entry is None and self._person_in_directory(target):
            # Legacy rows can hold person ids in list-string form, which the
            # exact Chroma ``where`` filter cannot match.
            for face_id, metadata in self._iter_metadata_chunks():
                if self._clean_person_id(metadata.get("person_id")) != target:
                    continue
                add_face(face_id, metadata)
        for row in self.detected_face_store.get_faces_by_person_id(target):
            add_face(str(row.get("face_id") or ""), dict(row.get("metadata") or {}))
        if entry is None:
            return None
        entry["hidden"] = bool(entry["face_count"] > 0 and hidden_faces == entry["face_count"])
        return entry

    def get_all_persons(self) -> List[Dict[str, Any]]:
        """Get all unique named persons with their face ids (chunked scan)."""
        try:
            persons: Dict[str, Dict[str, Any]] = {}
            for face_id, metadata in self._iter_metadata_chunks():
                person_id = self._clean_person_id(metadata.get("person_id"))
                if not person_id:
                    continue
                entry = persons.get(person_id)
                if entry is None:
                    entry = self._person_entry(person_id, metadata)
                    persons[person_id] = entry
                entry["face_count"] += 1
                entry["face_ids"].append(face_id)
            for row in self.detected_face_store.get_all_faces_metadata():
                metadata = row.get("metadata") or {}
                person_id = self._clean_person_id(metadata.get("person_id"))
                if not person_id:
                    continue
                entry = persons.get(person_id)
                if entry is None:
                    entry = self._person_entry(person_id, metadata)
                    persons[person_id] = entry
                entry["face_count"] += 1
                entry["face_ids"].append(str(row.get("face_id") or ""))
            logger.debug("Found %d unique persons", len(persons))
            return list(persons.values())
        except Exception as e:
            logger.error(f"Error getting all persons: {e}")
            return []

    def _iter_face_rows(self, *, include_hidden: bool = False, person_id: Optional[str] = None):
        """Yield ``(face_id, metadata)`` rows from the vector and sidecar stores."""
        if person_id is not None:
            for row in self.get_faces_by_person_id(person_id):
                metadata = row.get("metadata") or {}
                if metadata.get("hidden") and not include_hidden:
                    continue
                yield str(row.get("face_id") or ""), metadata
            return
        for face_id, metadata in self._iter_metadata_chunks():
            if metadata.get("hidden") and not include_hidden:
                continue
            yield face_id, metadata
        for row in self.detected_face_store.get_all_faces_metadata():
            metadata = row.get("metadata") or {}
            if metadata.get("hidden") and not include_hidden:
                continue
            yield str(row.get("face_id") or ""), metadata

    @staticmethod
    def _face_sort_key(face_id: str, metadata: Dict[str, Any], sort_by: Optional[str]) -> Tuple[str, str]:
        if sort_by == "added_at":
            return (str(metadata.get("added_at") or ""), face_id)
        if sort_by == "image_path":
            return (str(metadata.get("image_path") or ""), face_id)
        if sort_by == "person_name":
            return (str(metadata.get("full_name") or metadata.get("person_name") or ""), face_id)
        return (face_id, face_id)

    def _page_from_rows(
        self,
        rows: List[Dict[str, Any]],
        *,
        limit: int,
        offset: int,
        sort_by: Optional[str],
        descending: bool,
    ) -> Dict[str, Any]:
        if sort_by is not None:
            rows = sorted(
                rows,
                key=lambda row: self._face_sort_key(
                    str(row.get("face_id") or ""), row.get("metadata") or {}, sort_by
                ),
                reverse=bool(descending),
            )
        elif descending:
            rows = list(reversed(rows))
        total = len(rows)
        page = rows[offset: offset + limit]
        return {
            "faces": page,
            "total": total,
            "offset": offset,
            "limit": limit,
            "has_more": offset + len(page) < total,
            "sort_by": sort_by,
            "descending": bool(descending),
        }

    def get_faces_sorted_page(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        sort_by: Optional[str] = None,
        descending: bool = False,
        person_id: Optional[str] = None,
        image_path: Optional[str] = None,
        unnamed: Optional[bool] = None,
        include_hidden: bool = False,
        after: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return one ordered page of faces without loading the collection.

        * Unfiltered pages without a sort key use Chroma's own offset/limit
          pagination (constant cost, independent of library size).
        * Media file and person filters use targeted metadata lookups.
        * Sorted or unnamed-only pages stream metadata in chunks and keep only
          a bounded heap of ``offset + limit`` rows, so memory stays O(page)
          instead of O(library).
        """
        limit = int(limit)
        offset = int(offset)
        if limit < 1 or offset < 0:
            raise ValueError("limit must be >= 1 and offset must be >= 0")
        if sort_by not in SORT_COLUMNS:
            raise ValueError(f"unsupported sort_by: {sort_by!r}")

        if self._metadata_index is not None:
            try:
                return self._metadata_index.page_faces(
                    limit=limit,
                    offset=offset,
                    sort_by=sort_by,
                    descending=bool(descending),
                    person_id=person_id,
                    image_path=image_path,
                    unnamed=unnamed,
                    include_hidden=bool(include_hidden),
                    after=after,
                )
            except ValueError:
                raise
            except Exception as exc:  # noqa: BLE001 - fall back to bounded scans
                logger.warning("Metadata index page failed; using scan: %s", exc)

        # Cursor fallback without the index: scan, sort, then apply the keyset.
        if after is not None and str(after).strip():
            values = decode_cursor(str(after))
            if len(values) != 2:
                raise ValueError("invalid cursor")
            boundary = (values[0], values[1])
            effective_sort = sort_by if sort_by is not None else "face_id"
            matched = []
            for face_id, metadata in self._iter_face_rows(
                include_hidden=include_hidden,
                person_id=str(person_id) if person_id is not None else None,
            ):
                if image_path is not None and str(metadata.get("image_path") or "") != str(image_path):
                    continue
                person_key = self._clean_person_id(metadata.get("person_id"))
                if unnamed is True and person_key:
                    continue
                if unnamed is False and not person_key:
                    continue
                matched.append({"face_id": face_id, "metadata": metadata})
            matched.sort(
                key=lambda row: self._face_sort_key(row["face_id"], row["metadata"], effective_sort),
                reverse=bool(descending),
            )
            total = len(matched)
            kept = []
            for row in matched:
                key = self._face_sort_key(row["face_id"], row["metadata"], effective_sort)
                if descending and not key < boundary:
                    continue
                if not descending and not key > boundary:
                    continue
                kept.append(row)
            page = kept[offset: offset + limit]
            has_more = offset + len(page) < len(kept)
            next_cursor = None
            if has_more and page:
                last = page[-1]
                last_key = self._face_sort_key(last["face_id"], last["metadata"], effective_sort)
                next_cursor = encode_cursor([last_key[0], last_key[1]])
            return {
                "faces": page,
                "total": total,
                "offset": offset,
                "limit": limit,
                "has_more": has_more,
                "sort_by": sort_by,
                "descending": bool(descending),
                "next_cursor": next_cursor,
            }

        # Fast path 1: media file filter -> indexed metadata lookup.
        if image_path is not None:
            filtered = []
            for row in self.get_faces_for_image(str(image_path)):
                metadata = row.get("metadata") or {}
                if not include_hidden and metadata.get("hidden"):
                    continue
                entry_person = self._clean_person_id(metadata.get("person_id"))
                if person_id is not None and entry_person != str(person_id):
                    continue
                if unnamed is True and entry_person:
                    continue
                if unnamed is False and not entry_person:
                    continue
                filtered.append(row)
            return self._page_from_rows(
                filtered, limit=limit, offset=offset, sort_by=sort_by, descending=descending
            )

        # Fast path 2: person filter -> targeted lookup, then sort in memory.
        if person_id is not None and unnamed is not True:
            rows = [
                {"face_id": face_id, "metadata": metadata}
                for face_id, metadata in self._iter_face_rows(
                    include_hidden=include_hidden, person_id=str(person_id)
                )
                if unnamed is None or bool(self._clean_person_id(metadata.get("person_id")))
            ]
            return self._page_from_rows(
                rows, limit=limit, offset=offset, sort_by=sort_by, descending=descending
            )

        # Fast path 3: unfiltered, unsorted page -> Chroma offset/limit.
        # Hidden-person faces are skipped by the default listing, so when a
        # hidden person exists the streaming path computes correct offset
        # pagination and totals instead of shifting rows.
        hidden_faces_excluded = 0
        if not include_hidden:
            try:
                hidden_faces_excluded = sum(
                    int(person.get("face_count") or 0)
                    for person in self.get_person_directory(include_hidden=True)
                    if person.get("hidden")
                )
            except Exception:  # noqa: BLE001 - use the safe streaming path
                hidden_faces_excluded = 1
        if (
            sort_by is None
            and not descending
            and person_id is None
            and unnamed is None
            and image_path is None
            and (include_hidden or hidden_faces_excluded == 0)
        ):
            chroma_count = int(self.collection.count())
            sidecar_count = int(self.detected_face_store.count())
            total = chroma_count + sidecar_count
            page: List[Dict[str, Any]] = []
            if offset < chroma_count and limit > 0:
                chunk = self.collection.get(
                    limit=min(limit, chroma_count - offset),
                    offset=offset,
                    include=["metadatas"],
                )
                ids = chunk.get("ids") or []
                for index, raw_metadata in enumerate(chunk.get("metadatas") or []):
                    metadata = dict(raw_metadata or {})
                    if not include_hidden and metadata.get("hidden"):
                        continue
                    face_id = (
                        str(ids[index]) if index < len(ids) and ids[index]
                        else str(metadata.get("face_id") or "")
                    )
                    if face_id:
                        page.append({"face_id": face_id, "metadata": metadata})
            remaining = limit - len(page)
            if remaining > 0 and offset + len(page) >= chroma_count:
                sidecar_rows = [
                    row for row in self.detected_face_store.get_all_faces_metadata()
                    if include_hidden or not (row.get("metadata") or {}).get("hidden")
                ]
                sidecar_offset = max(0, offset - chroma_count)
                page.extend(sidecar_rows[sidecar_offset: sidecar_offset + remaining])
            return {
                "faces": page,
                "total": total,
                "offset": offset,
                "limit": limit,
                "has_more": offset + len(page) < total,
                "sort_by": None,
                "descending": bool(descending),
            }

        # Streaming scan with a bounded top-K heap (O(page) memory).
        keep = offset + limit
        heap: List[Any] = []
        total = 0
        for face_id, metadata in self._iter_face_rows(
            include_hidden=include_hidden,
            person_id=str(person_id) if person_id is not None else None,
        ):
            if unnamed is True and self._clean_person_id(metadata.get("person_id")):
                continue
            if unnamed is False and not self._clean_person_id(metadata.get("person_id")):
                continue
            total += 1
            key = (
                self._face_sort_key(face_id, metadata, sort_by)
                if sort_by is not None
                else (f"{total:012d}", face_id)
            )
            row = {"face_id": face_id, "metadata": metadata}
            if descending:
                # Min-heap: the smallest retained key is replaced by larger keys.
                entry = (key, total, row)
                if len(heap) < keep:
                    heapq.heappush(heap, entry)
                elif key > heap[0][0]:
                    heapq.heapreplace(heap, entry)
            else:
                # Inverted wrapper turns the min-heap into a max-heap, so the
                # largest retained key is replaced by smaller keys.
                entry = (_ReverseOrder(key), total, row)
                if len(heap) < keep:
                    heapq.heappush(heap, entry)
                elif key < heap[0][0].key:
                    heapq.heapreplace(heap, entry)
        items = [(entry[1], entry[2]) for entry in heap]
        if sort_by is None:
            items.sort(key=lambda item: item[0], reverse=bool(descending))
        else:
            items.sort(
                key=lambda item: self._face_sort_key(
                    str(item[1].get("face_id") or ""), item[1].get("metadata") or {}, sort_by
                ),
                reverse=bool(descending),
            )
        page = [item[1] for item in items[offset: offset + limit]]
        return {
            "faces": page,
            "total": total,
            "offset": offset,
            "limit": limit,
            "has_more": offset + len(page) < total,
            "sort_by": sort_by,
            "descending": bool(descending),
        }

    def get_faces_for_image(self, image_path: str) -> List[Dict[str, Any]]:
        """Return indexed faces of one media file."""
        path = str(image_path or "")
        if not path:
            return []
        return self.get_faces_for_images([path]).get(path, [])

    def get_faces_for_images(self, image_paths: Iterable[str]) -> Dict[str, List[Dict[str, Any]]]:
        """Group indexed faces by media path using batched metadata lookups."""
        paths = sorted({str(p) for p in image_paths if p})
        grouped: Dict[str, List[Dict[str, Any]]] = {path: [] for path in paths}
        if not paths:
            return grouped
        seen: Dict[str, set] = {path: set() for path in paths}

        def add_rows(ids: List[Any], metadatas: List[Any]) -> None:
            for index, raw_metadata in enumerate(metadatas):
                metadata = dict(raw_metadata or {})
                path = str(metadata.get("image_path") or "")
                if path not in grouped:
                    continue
                face_id = str(
                    metadata.get("face_id") or (ids[index] if index < len(ids) else "")
                )
                if not face_id or face_id in seen[path]:
                    continue
                seen[path].add(face_id)
                grouped[path].append({"face_id": face_id, "metadata": metadata})

        for start in range(0, len(paths), 100):
            chunk = paths[start:start + 100]
            try:
                results = self.collection.get(
                    where={"image_path": {"$in": chunk}}, include=["metadatas"]
                )
                add_rows(results.get("ids") or [], results.get("metadatas") or [])
            except Exception as exc:  # noqa: BLE001 - fall back to per-path lookup
                logger.debug("Batch image lookup failed; using per-path lookups: %s", exc)
                for path in chunk:
                    try:
                        single = self.collection.get(
                            where={"image_path": path}, include=["metadatas"]
                        )
                    except Exception:
                        continue
                    add_rows(single.get("ids") or [], single.get("metadatas") or [])
        for row in self.detected_face_store.get_faces_for_images(paths):
            metadata = dict(row.get("metadata") or {})
            path = str(metadata.get("image_path") or "")
            if path not in grouped:
                continue
            face_id = str(row.get("face_id") or metadata.get("face_id") or "")
            if not face_id or face_id in seen[path]:
                continue
            seen[path].add(face_id)
            grouped[path].append({"face_id": face_id, "metadata": metadata})
        return grouped

    def get_media_for_persons(
        self,
        person_ids: Iterable[str],
        *,
        limit: int = 50,
        offset: int = 0,
        match: str = "any",
    ) -> Dict[str, Any]:
        """Return media files associated with one or more people.

        ``match="any"`` returns files showing at least one of the people;
        ``match="all"`` only files showing every requested person. One
        metadata query (``person_id $in [...]``) replaces scanning the full
        collection.
        """
        ids = sorted({
            self._clean_person_id(pid)
            for pid in person_ids
            if self._clean_person_id(pid)
        })
        limit = int(limit)
        offset = int(offset)
        if match not in {"any", "all"}:
            raise ValueError("match must be 'any' or 'all'")
        if limit < 1 or offset < 0:
            raise ValueError("limit must be >= 1 and offset must be >= 0")
        if not ids:
            raise ValueError("person_ids must contain at least one person id")
        groups: Dict[str, Dict[str, Any]] = {}

        def add_row(face_id: str, metadata: Dict[str, Any]) -> None:
            person_id = self._clean_person_id(metadata.get("person_id"))
            if person_id not in ids or metadata.get("hidden"):
                return
            path = str(metadata.get("image_path") or "")
            if not path:
                return
            group = groups.get(path)
            if group is None:
                group = {
                    "image_path": path,
                    "face_count": 0,
                    "person_ids": [],
                    "person_names": [],
                    "added_at": None,
                }
                groups[path] = group
            group["face_count"] += 1
            if person_id not in group["person_ids"]:
                group["person_ids"].append(person_id)
            name = str(metadata.get("full_name") or "").strip()
            if name and name not in group["person_names"]:
                group["person_names"].append(name)
            added = metadata.get("added_at")
            if added and (group["added_at"] is None or str(added) > str(group["added_at"])):
                group["added_at"] = str(added)

        try:
            results = self.collection.get(
                where={"person_id": {"$in": ids}}, include=["metadatas"]
            )
            chroma_rows: Optional[List[Tuple[Any, Any]]] = list(
                zip(results.get("ids") or [], results.get("metadatas") or [])
            )
        except Exception:  # noqa: BLE001 - large libraries fall back to scan
            chroma_rows = None
        if chroma_rows is not None:
            for row in chroma_rows:
                metadata = dict(row[1] or {})
                add_row(str(metadata.get("face_id") or row[0] or ""), metadata)
        else:
            for face_id, metadata in self._iter_metadata_chunks():
                add_row(face_id, metadata)
        for pid in ids:
            for row in self.detected_face_store.get_faces_by_person_id(pid):
                add_row(str(row.get("face_id") or ""), dict(row.get("metadata") or {}))
        if match == "all":
            wanted = set(ids)
            groups = {
                path: group for path, group in groups.items()
                if wanted.issubset(set(group["person_ids"]))
            }
        ordered = sorted(groups.values(), key=lambda group: str(group["image_path"]))
        total = len(ordered)
        page = ordered[offset: offset + limit]
        for group in page:
            group["person_ids"].sort()
            group["person_names"].sort()
        return {
            "media": page,
            "total": total,
            "offset": offset,
            "limit": limit,
            "has_more": offset + len(page) < total,
            "match": match,
            "person_ids": ids,
        }

    def _update_person_faces(
        self,
        person_id: str,
        changes: Dict[str, Any],
        *,
        action: str,
        actor: str,
    ) -> Dict[str, Any]:
        """Apply metadata changes to every face of one person."""
        pid = self._clean_person_id(person_id)
        if not pid:
            return {"success": False, "error": "person_id is required.", "updated_faces": 0}
        faces = self.get_faces_by_person_id(pid)
        if not faces:
            return {"success": False, "error": "Person was not found.", "updated_faces": 0}
        sidecar_ids = {
            str(row.get("face_id") or "")
            for row in self.detected_face_store.get_faces_by_person_id(pid)
        }
        now = datetime.now().isoformat()
        chroma_updates: Dict[str, Dict[str, Any]] = {}
        updated = 0
        tracked = (
            "first_name", "middle_names", "last_name", "full_name",
            "birth_date", "birth_place", "notes", "hidden",
        )
        for face in faces:
            face_id = str(face.get("face_id") or "")
            metadata = face.get("metadata") or {}
            if not face_id:
                continue
            try:
                history = json.loads(metadata.get("assignment_history", "[]"))
            except (TypeError, ValueError):
                history = []
            if not isinstance(history, list):
                history = []
            history.append({
                "action": action,
                "actor": str(actor or "local-user")[:254],
                "at": now,
                "from_fields": {key: metadata.get(key, "") for key in tracked},
                "to_fields": {key: changes.get(key, metadata.get(key, "")) for key in tracked},
            })
            face_changes = dict(changes)
            face_changes["assignment_history"] = json.dumps(history, ensure_ascii=False)
            face_changes["updated_at"] = now
            if face_id in sidecar_ids:
                if self.detected_face_store.update_face_metadata(face_id, face_changes):
                    updated += 1
            else:
                chroma_updates[face_id] = face_changes
        if chroma_updates:
            updated += int(self.update_faces_metadata_batch(chroma_updates))
        self.invalidate_stats_cache()
        return {"success": updated > 0, "updated_faces": updated, "person_id": pid}

    def update_person_metadata(
        self, person_id: str, updates: Dict[str, Any], *, actor: str = "local-user"
    ) -> Dict[str, Any]:
        """Rename a person or update their profile fields on every face."""
        pid = self._clean_person_id(person_id)
        if not pid:
            return {"success": False, "error": "person_id is required.", "updated_faces": 0}
        if not isinstance(updates, dict):
            return {"success": False, "error": "updates must be an object.", "updated_faces": 0}
        allowed = (
            "first_name", "middle_names", "last_name", "full_name",
            "birth_date", "birth_place", "notes",
        )
        clean = {
            key: str(updates[key]).strip()
            for key in allowed
            if key in updates and updates[key] is not None
        }
        if not clean:
            return {"success": False, "error": "No supported metadata fields supplied.", "updated_faces": 0}
        existing = self.get_person_by_id(pid)
        if existing is None:
            return {"success": False, "error": "Person was not found.", "updated_faces": 0}
        parts_supplied = any(key in clean for key in ("first_name", "middle_names", "last_name"))
        if "full_name" in clean and not parts_supplied:
            parts = clean["full_name"].split()
            if not parts:
                return {"success": False, "error": "full_name must not be empty.", "updated_faces": 0}
            clean["first_name"] = parts[0]
            clean["middle_names"] = " ".join(parts[1:-1]) if len(parts) > 2 else ""
            clean["last_name"] = parts[-1] if len(parts) > 1 else ""
        if parts_supplied or "full_name" in clean:
            first = clean.get("first_name", str(existing.get("first_name") or ""))
            middle = clean.get("middle_names", str(existing.get("middle_names") or ""))
            last = clean.get("last_name", str(existing.get("last_name") or ""))
            full = " ".join(
                part.strip() for part in (first, middle, last) if str(part).strip()
            ).strip()
            if not full:
                return {"success": False, "error": "The person name must not be empty.", "updated_faces": 0}
            clean["full_name"] = full
        return self._update_person_faces(pid, clean, action="updated_person", actor=actor)

    def set_person_hidden(
        self, person_id: str, hidden: bool, *, actor: str = "local-user"
    ) -> Dict[str, Any]:
        """Hide or restore a person in default listings (nothing is deleted)."""
        result = self._update_person_faces(
            person_id,
            {"hidden": bool(hidden)},
            action="person_hidden" if hidden else "person_restored",
            actor=actor,
        )
        if result.get("success"):
            result["hidden"] = bool(hidden)
        return result

    @staticmethod
    def _validate_iso_timestamp(value: str, name: str = "since") -> str:
        text = str(value or "").strip()
        if not text:
            raise ValueError(f"{name} must be an ISO 8601 timestamp")
        try:
            datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"{name} must be an ISO 8601 timestamp") from exc
        return text

    def get_faces_changed_since(
        self,
        since: str,
        *,
        limit: int = 500,
        after: Optional[str] = None,
        include_hidden: bool = True,
    ) -> Dict[str, Any]:
        """Incremental sync page of faces added or updated after a timestamp.

        Pages use a keyset cursor over ``(changed_at, face_id)`` so faces that
        share one timestamp (for example from a batch update) are never lost
        at a page boundary. Pass the returned ``cursor`` as ``after`` for the
        next page. Memory stays bounded by the page size: only the smallest
        ``limit`` matching rows are kept in a heap while metadata is streamed
        in chunks.
        """
        since_text = self._validate_iso_timestamp(since, "since")
        limit = int(limit)
        if limit < 1:
            raise ValueError("limit must be >= 1")
        if self._metadata_index is not None:
            try:
                return self._metadata_index.changed_since(
                    since_text,
                    limit=limit,
                    after=after,
                    include_hidden=include_hidden,
                )
            except ValueError:
                raise
            except Exception as exc:  # noqa: BLE001 - fall back to chunked heap scan
                logger.warning("Metadata index change feed failed; using scan: %s", exc)
        after_ts = ""
        after_id = ""
        if after is not None and str(after).strip():
            token = str(after).strip()
            if "|" not in token:
                raise ValueError("after must be a cursor returned by this endpoint")
            after_ts, after_id = token.split("|", 1)
            self._validate_iso_timestamp(after_ts, "after")
        heap: List[Any] = []
        total = 0
        for face_id, metadata in self._iter_face_rows(include_hidden=include_hidden):
            changed_at = str(metadata.get("updated_at") or metadata.get("added_at") or "")
            if after_ts:
                if (changed_at, face_id) <= (after_ts, after_id):
                    continue
            elif changed_at <= since_text:
                continue
            total += 1
            key = (changed_at, face_id)
            entry = (_ReverseOrder(key), changed_at, face_id, metadata)
            if len(heap) < limit:
                heapq.heappush(heap, entry)
            elif key < heap[0][0].key:
                heapq.heapreplace(heap, entry)
        ordered = sorted(heap, key=lambda item: (item[1], item[2]))
        faces = [
            {"face_id": face_id, "metadata": metadata, "changed_at": changed_at}
            for _rev, changed_at, face_id, metadata in ordered
        ]
        cursor = (
            f"{ordered[-1][1]}|{ordered[-1][2]}"
            if ordered
            else (str(after).strip() if after else since_text)
        )
        return {
            "faces": faces,
            "total": total,
            "limit": limit,
            "has_more": total > len(faces),
            "since": since_text,
            "after": str(after).strip() if after else None,
            "cursor": cursor,
        }

    def get_deleted_faces_since(
        self,
        since: str,
        *,
        limit: int = 500,
        after: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Incremental sync page of deleted face tombstones (keyset cursor)."""
        since_text = validate_iso_timestamp(since, "since")
        limit = int(limit)
        if limit < 1:
            raise ValueError("limit must be >= 1")
        if self._metadata_index is None:
            return {
                "deleted": [], "total": 0, "limit": limit, "has_more": False,
                "since": since_text, "after": after, "cursor": after or since_text,
            }
        return self._metadata_index.deleted_since(since_text, limit=limit, after=after)

    def metadata_integrity(self, *, deep: bool = False) -> Dict[str, Any]:
        """Check the derived SQLite metadata index against the source stores."""
        vector_count = int(self.collection.count())
        sidecar = self.detected_face_store
        sidecar_count = int(sidecar.count())
        index = self._metadata_index
        if index is None:
            return {
                "ok": False,
                "enabled": False,
                "reason": "metadata index is disabled or unavailable",
                "source_counts": {"vector": vector_count, "sidecar": sidecar_count},
            }
        vector_ids = None
        sidecar_ids = None
        expected_rows: Dict[str, Dict[str, Any]] | None = None
        if deep:
            vector_ids = []
            expected_rows = {}
            for face_id, metadata in self._iter_metadata_chunks():
                vector_ids.append(face_id)
                expected_rows[str(face_id)] = build_row(str(face_id), metadata, "vector")
            sidecar_rows = sidecar.get_all_faces_metadata()
            sidecar_ids = [
                str(row.get("face_id") or "")
                for row in sidecar_rows
            ]
            for row in sidecar_rows:
                face_id = str(row.get("face_id") or "")
                if face_id:
                    expected_rows[face_id] = build_row(
                        face_id, row.get("metadata") or {}, "sidecar"
                    )
        report = index.integrity(
            vector_count=vector_count,
            sidecar_count=sidecar_count,
            vector_ids=vector_ids,
            sidecar_ids=sidecar_ids,
            expected_rows=expected_rows,
        )
        report["enabled"] = True
        report["path"] = str(index.db_path)
        return report

    def rebuild_metadata_index(self) -> Dict[str, Any]:
        """Recreate the derived metadata index from ChromaDB and the sidecar."""
        index = self._metadata_index
        if index is None:
            raise RuntimeError("metadata index is disabled or unavailable")
        counts = index.rebuild(
            self._iter_metadata_chunks(), self.detected_face_store.get_all_faces_metadata()
        )
        self.invalidate_stats_cache()
        return {
            "success": True,
            "indexed": counts,
            "integrity": self.metadata_integrity(deep=False),
        }

    def candidate_hits_for_person(
        self,
        person_id: str,
        *,
        limit: int = 10,
        min_similarity: Optional[float] = None,
        max_prototypes: int = DEFAULT_MAX_PROTOTYPES,
    ) -> List[Dict[str, Any]]:
        """Unassigned faces similar to a person's prototype profile.

        Instead of one vector search per assigned face (O(assigned faces)
        searches), the person is reduced to at most ``max_prototypes``
        quality-weighted reference embeddings and each prototype performs one
        vector search. The best score per candidate face is kept.
        """
        pid = self._clean_person_id(person_id)
        if not pid:
            return []
        count = max(1, int(limit))
        threshold = SIMILARITY_THRESHOLD if min_similarity is None else float(min_similarity)
        try:
            rows = self.collection.get(
                where={"person_id": pid}, include=["embeddings", "metadatas"]
            )
        except Exception as exc:  # noqa: BLE001 - caller falls back to per-face search
            logger.debug("Prototype candidate lookup failed: %s", exc)
            return []
        ids = [str(value) for value in rows.get("ids") or []]
        embeddings = rows.get("embeddings")
        if embeddings is None:
            embeddings = []
        metadatas = rows.get("metadatas") or []
        assigned_ids = set(ids)
        assigned_ids.update(
            str(row.get("face_id") or "")
            for row in self.detected_face_store.get_faces_by_person_id(pid)
        )
        face_ids: List[str] = []
        vectors: List[np.ndarray] = []
        qualities: List[float] = []
        raw_qualities: List[Any] = []
        trust_weights: List[float] = []
        for index, raw_embedding in enumerate(embeddings):
            vector = normalise_embedding(raw_embedding)
            if vector.size == 0 or not np.any(vector):
                continue
            metadata = (metadatas[index] if index < len(metadatas) else None) or {}
            face_ids.append(ids[index] if index < len(ids) else str(metadata.get("face_id") or ""))
            vectors.append(vector)
            qualities.append(quality_weight(metadata.get("quality_score")))
            raw_qualities.append(
                0.0 if metadata.get("embedding_trust") == "low" else metadata.get("quality_score")
            )
            trust_weights.append(assignment_trust_weight(metadata))
        if not vectors:
            return []
        eligible = profile_selection_indices(raw_qualities)
        model = build_prototype_model(
            [face_ids[i] for i in eligible],
            [vectors[i] for i in eligible],
            [qualities[i] for i in eligible],
            trust_weights=[trust_weights[i] for i in eligible],
            max_prototypes=max(1, int(max_prototypes)),
        )
        prototypes = model.get("prototypes") or []
        best: Dict[str, Dict[str, Any]] = {}
        per_query = max(count * 3, count, 20)
        for prototype in prototypes:
            page = self.search_similar_faces_page(
                prototype,
                n_results=per_query,
                min_similarity=threshold,
                offset=0,
                max_candidates=max(per_query * 4, 200),
            )
            for row in page.get("faces") or []:
                face_id = str(row.get("face_id") or "")
                if not face_id or face_id in assigned_ids:
                    continue
                row_metadata = row.get("metadata") or {}
                if self._clean_person_id(row_metadata.get("person_id")) or row_metadata.get("hidden"):
                    continue
                current = best.get(face_id)
                if current is None or float(row.get("similarity", 0.0)) > float(
                    current.get("similarity", 0.0)
                ):
                    best[face_id] = row
        ranked = sorted(
            best.values(), key=lambda row: float(row.get("similarity", 0.0)), reverse=True
        )
        return ranked[:count]

    def _person_prototypes(
        self,
        exclude_person_id: Optional[str] = None,
        max_prototypes: int = DEFAULT_MAX_PROTOTYPES,
        pipeline_version: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Return multi-prototype models for every named person.

        Each person is represented by diverse, quality-weighted reference
        faces plus their centroid. Old rows without a stored quality score use
        weight 1.0, so existing databases work without reindexing. Passing
        ``pipeline_version`` reads that exact index version, which lets review
        grouping keep working while a legacy index still waits for its reindex.
        """
        try:
            if pipeline_version is None:
                if not self.get_embedding_pipeline_status()["compatible"]:
                    return {}
                pipeline_version = self._embedding_pipeline_version
            if not pipeline_version:
                return {}
            rows = self.collection.get(
                where={"embedding_pipeline_version": pipeline_version},
                include=['embeddings', 'metadatas'],
            )
            embeddings = rows.get('embeddings')
            if embeddings is None:
                embeddings = []
            vectors: Dict[str, List[np.ndarray]] = {}
            face_ids_by_person: Dict[str, List[str]] = {}
            qualities_by_person: Dict[str, List[float]] = {}
            raw_qualities_by_person: Dict[str, List[Any]] = {}
            trust_weights_by_person: Dict[str, List[float]] = {}
            metadata_by_person: Dict[str, Dict[str, Any]] = {}
            for face_id, embedding, metadata in zip(
                rows.get('ids') or [], embeddings, rows.get('metadatas') or []
            ):
                metadata = metadata or {}
                person_id = str(metadata.get('person_id') or '').strip()
                if not person_id or person_id == exclude_person_id:
                    continue
                vector = normalise_embedding(embedding)
                if not np.any(vector):
                    continue
                vectors.setdefault(person_id, []).append(vector)
                face_ids_by_person.setdefault(person_id, []).append(str(face_id))
                qualities_by_person.setdefault(person_id, []).append(
                    quality_weight(metadata.get('quality_score'))
                )
                raw_qualities_by_person.setdefault(person_id, []).append(
                    0.0 if metadata.get('embedding_trust') == 'low' else metadata.get('quality_score')
                )
                trust_weights_by_person.setdefault(person_id, []).append(
                    assignment_trust_weight(metadata)
                )
                metadata_by_person.setdefault(person_id, metadata)
            models: Dict[str, Dict[str, Any]] = {}
            for person_id, person_vectors in vectors.items():
                face_ids = face_ids_by_person[person_id]
                qualities = qualities_by_person[person_id]
                raw_qualities = raw_qualities_by_person[person_id]
                trust_weights = trust_weights_by_person[person_id]
                dimension_counts: Dict[int, int] = {}
                first_seen: Dict[int, int] = {}
                for index, vector in enumerate(person_vectors):
                    dimension = int(vector.shape[0])
                    dimension_counts[dimension] = dimension_counts.get(dimension, 0) + 1
                    first_seen.setdefault(dimension, index)
                if dimension_counts:
                    dominant_dimension = max(
                        dimension_counts,
                        key=lambda value: (dimension_counts[value], -first_seen[value]),
                    )
                    keep = [
                        index for index, vector in enumerate(person_vectors)
                        if int(vector.shape[0]) == dominant_dimension
                    ]
                    if len(keep) != len(person_vectors):
                        person_vectors = [person_vectors[index] for index in keep]
                        face_ids = [face_ids[index] for index in keep]
                        qualities = [qualities[index] for index in keep]
                        raw_qualities = [raw_qualities[index] for index in keep]
                        trust_weights = [trust_weights[index] for index in keep]
                eligible = profile_selection_indices(raw_qualities)
                eligible_face_ids = [face_ids[index] for index in eligible]
                eligible_vectors = [person_vectors[index] for index in eligible]
                eligible_qualities = [qualities[index] for index in eligible]
                eligible_trust = [trust_weights[index] for index in eligible]
                # Trusted/manual anchors are chosen first; unreviewed
                # incremental assignments may only add supplemental diversity
                # with bounded weight, so a mistaken auto-assignment cannot
                # immediately replace the person's real reference faces.
                model = build_prototype_model(
                    eligible_face_ids,
                    eligible_vectors,
                    eligible_qualities,
                    trust_weights=eligible_trust,
                    max_prototypes=max_prototypes,
                )
                models[person_id] = {
                    **model,
                    'face_ids': list(face_ids),
                    'metadata': metadata_by_person.get(person_id, {}),
                }
            return models
        except Exception as exc:  # noqa: BLE001 - grouping must stay optional
            logger.warning(f"Could not build person prototypes: {exc}")
            return {}

    def get_person_profile(
        self,
        person_id: str,
        max_prototypes: int = DEFAULT_MAX_PROTOTYPES,
    ) -> Dict[str, Any]:
        """Return the selected reference faces (prototypes) for one person.

        Only face IDs, quality scores and counts are returned; embeddings stay
        inside the store. Old rows without quality metadata use weight 1.0.
        """
        empty = {
            "person_id": str(person_id),
            "face_count": 0,
            "prototype_face_ids": [],
            "prototype_qualities": [],
        }
        try:
            if not self.get_embedding_pipeline_status()["compatible"]:
                return empty
            rows = self.collection.get(
                where={"person_id": str(person_id)},
                include=["embeddings", "metadatas"],
            )
            ids = rows.get("ids") or []
            embeddings = rows.get("embeddings")
            if embeddings is None:
                embeddings = []
            metadatas = rows.get("metadatas") or []
            face_ids: List[str] = []
            vectors: List[np.ndarray] = []
            qualities: List[float] = []
            raw_qualities: List[Any] = []
            trust_weights: List[float] = []
            for face_id, embedding, metadata in zip(ids, embeddings, metadatas):
                vector = normalise_embedding(embedding)
                if not np.any(vector):
                    continue
                metadata = metadata or {}
                face_ids.append(str(face_id))
                vectors.append(vector)
                qualities.append(quality_weight(metadata.get("quality_score")))
                raw_qualities.append(
                    0.0 if metadata.get("embedding_trust") == "low" else metadata.get("quality_score")
                )
                trust_weights.append(assignment_trust_weight(metadata))
            eligible = profile_selection_indices(raw_qualities)
            eligible_ids = [face_ids[index] for index in eligible]
            eligible_vectors = [vectors[index] for index in eligible]
            eligible_qualities = [qualities[index] for index in eligible]
            eligible_raw_qualities = [raw_qualities[index] for index in eligible]
            eligible_trust = [trust_weights[index] for index in eligible]
            model = build_prototype_model(
                eligible_ids,
                eligible_vectors,
                eligible_qualities,
                trust_weights=eligible_trust,
                max_prototypes=max_prototypes,
            )
            raw_quality_by_id = dict(zip(eligible_ids, eligible_raw_qualities))
            prototype_ids = list(model["prototype_face_ids"])
            return {
                "person_id": str(person_id),
                "face_count": len(face_ids),
                "prototype_face_ids": prototype_ids,
                "prototype_qualities": [
                    raw_quality_by_id.get(face_id) for face_id in prototype_ids
                ],
                "trusted_face_ids": model.get("trusted_face_ids", []),
                "provisional_face_ids": model.get("provisional_face_ids", []),
            }
        except Exception as exc:  # noqa: BLE001 - profile display must stay optional
            logger.warning(f"Could not build person profile: {exc}")
            return empty

    def get_person_merge_proposals(
        self,
        threshold: Optional[float] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Suggest named people who may be the same identity.

        Uses multi-prototype models in both directions and stays conservative:
        the lower of the two directional best-prototype scores must reach the
        grouping threshold. Pairs with learned different-person feedback are
        skipped. Proposals never merge automatically.
        """
        if threshold is None:
            threshold = active_grouping_threshold()
        try:
            models = self._person_prototypes()
            if len(models) < 2:
                return []
            rows = self.get_all_faces_metadata()
            person_for_face: Dict[str, str] = {}
            person_faces: Dict[str, List[str]] = {}
            names: Dict[str, str] = {}
            for row in rows:
                metadata = row.get("metadata") or {}
                person_id = str(metadata.get("person_id") or "").strip()
                if not person_id:
                    continue
                face_id = str(row.get("face_id") or "")
                if face_id:
                    person_for_face[face_id] = person_id
                    person_faces.setdefault(person_id, []).append(face_id)
                if person_id not in names:
                    full_name = str(metadata.get("full_name") or "").strip()
                    if not full_name:
                        full_name = " ".join(
                            part for part in (
                                str(metadata.get("first_name") or "").strip(),
                                str(metadata.get("last_name") or "").strip(),
                            ) if part
                        )
                    names[person_id] = full_name or "Unknown person"
            feedback = load_feedback(self._identity_feedback_path)
            forbidden_people: set[Tuple[str, str]] = set()
            for first, second in feedback.get("different") or []:
                first_person = person_for_face.get(str(first))
                second_person = person_for_face.get(str(second))
                if first_person and second_person and first_person != second_person:
                    pair = (first_person, second_person)
                    forbidden_people.add(pair if pair[0] < pair[1] else pair[1::-1])

            person_ids = sorted(models)
            centroids = np.stack([models[pid]["centroid"] for pid in person_ids])
            centroid_similarities = centroids @ centroids.T
            lower = max(0.0, float(threshold) - 0.10)
            candidates: List[Tuple[float, int, int]] = []
            for left in range(len(person_ids) - 1):
                for right in range(left + 1, len(person_ids)):
                    if centroid_similarities[left, right] < lower:
                        continue
                    if (person_ids[left], person_ids[right]) in forbidden_people:
                        continue
                    candidates.append(
                        (float(centroid_similarities[left, right]), left, right)
                    )
            candidates.sort(reverse=True)
            proposals: List[Dict[str, Any]] = []
            for centroid_similarity, left, right in candidates[:2000]:
                left_id, right_id = person_ids[left], person_ids[right]
                left_model, right_model = models[left_id], models[right_id]
                left_to_right = max(
                    match_person(vector, right_model["prototypes"], right_model["centroid"])["score"]
                    for vector in left_model["prototypes"]
                )
                right_to_left = max(
                    match_person(vector, left_model["prototypes"], left_model["centroid"])["score"]
                    for vector in right_model["prototypes"]
                )
                similarity = min(left_to_right, right_to_left)
                if similarity < float(threshold):
                    continue
                proposals.append({
                    "left_person_id": left_id,
                    "right_person_id": right_id,
                    "left_name": names.get(left_id, "Unknown person"),
                    "right_name": names.get(right_id, "Unknown person"),
                    "left_face_count": len(person_faces.get(left_id, [])),
                    "right_face_count": len(person_faces.get(right_id, [])),
                    "similarity": float(similarity),
                    "centroid_similarity": float(centroid_similarity),
                    "reason": "multi-prototype profiles are similar in both directions",
                })
            proposals.sort(key=lambda item: -item["similarity"])
            return proposals[: int(limit)]
        except Exception as exc:  # noqa: BLE001 - proposals are optional UI hints
            logger.warning(f"Could not build person merge proposals: {exc}")
            return []

    def merge_persons(
        self,
        source_person_id: str,
        target_person_id: str,
        *,
        actor: str = "local-user",
    ) -> Dict[str, Any]:
        """Reassign every face of one named person to another named person.

        This is an explicit user action. Assignment history records the merge
        with actor and timestamp. Faces and embeddings are not deleted.
        """
        source_person_id = str(source_person_id or "").strip()
        target_person_id = str(target_person_id or "").strip()
        if not source_person_id or not target_person_id or source_person_id == target_person_id:
            return {"success": False, "error": "Choose two different named people.", "merged_faces": 0}
        target_faces = self.get_faces_by_person_id(target_person_id)
        source_faces = self.get_faces_by_person_id(source_person_id)
        if not target_faces:
            return {"success": False, "error": "Target person was not found.", "merged_faces": 0}
        if not source_faces:
            return {"success": False, "error": "Source person has no faces.", "merged_faces": 0}
        target_metadata = target_faces[0].get("metadata") or {}
        target_fields = {
            field: str(target_metadata.get(field) or "")
            for field in _PERSON_METADATA_FIELDS
        }
        target_name = target_fields.get("full_name") or " ".join(
            part for part in (
                target_fields.get("first_name", ""),
                target_fields.get("last_name", ""),
            ) if part
        )
        merged = 0
        now = datetime.now().isoformat()
        for face in source_faces:
            face_id = str(face.get("face_id") or "")
            metadata = face.get("metadata") or {}
            if not face_id:
                continue
            try:
                history = json.loads(metadata.get("assignment_history", "[]"))
            except (TypeError, ValueError):
                history = []
            if not isinstance(history, list):
                history = []
            source_fields = {
                field: str(metadata.get(field) or "")
                for field in _PERSON_METADATA_FIELDS
            }
            history.append({
                "action": "merged_person",
                "actor": str(actor or "local-user")[:254],
                "at": now,
                "from_person_id": source_person_id,
                "from_name": metadata.get("full_name", ""),
                "from_fields": source_fields,
                "to_person_id": target_person_id,
                "to_name": target_name,
                "to_fields": target_fields,
                "reviewed": True,
            })
            update = {
                **target_fields,
                "assignment_history": json.dumps(history, ensure_ascii=False),
                "name_assigned_at": now,
            }
            if self.update_face_metadata(face_id, update):
                merged += 1
        if merged:
            self.invalidate_stats_cache()
        return {
            "success": merged > 0,
            "merged_faces": merged,
            "merged_at": now,
            "source_person_id": source_person_id,
            "target_person_id": target_person_id,
            "target_name": target_name,
            "error": None if merged else "Could not update faces.",
        }

    def undo_person_merge(
        self,
        source_person_id: str,
        target_person_id: str,
        merged_at: str,
        *,
        actor: str = "local-user",
    ) -> Dict[str, Any]:
        """Undo one confirmed person merge when it is still the latest edit.

        Only faces whose latest history event is exactly that merge are
        restored. Faces changed afterwards are skipped and reported.
        """
        source_person_id = str(source_person_id or "").strip()
        target_person_id = str(target_person_id or "").strip()
        merged_at = str(merged_at or "")
        result: Dict[str, Any] = {
            "success": False,
            "undone_faces": 0,
            "skipped_faces": 0,
            "error": None,
        }
        if not source_person_id or not target_person_id or not merged_at:
            result["error"] = "Merge reference is incomplete."
            return result
        target_faces = self.get_faces_by_person_id(target_person_id)
        if not target_faces:
            result["error"] = "Merged target person was not found."
            return result
        now = datetime.now().isoformat()
        undone = 0
        skipped = 0
        for face in target_faces:
            face_id = str(face.get("face_id") or "")
            metadata = face.get("metadata") or {}
            try:
                history = json.loads(metadata.get("assignment_history", "[]"))
            except (TypeError, ValueError):
                history = []
            if not isinstance(history, list) or not history or not face_id:
                skipped += 1
                continue
            latest = history[-1]
            from_fields = latest.get("from_fields")
            if (
                latest.get("action") != "merged_person"
                or str(latest.get("at", "")) != merged_at
                or str(latest.get("from_person_id", "")) != source_person_id
                or str(latest.get("to_person_id", "")) != target_person_id
                or str(metadata.get("person_id", "")) != target_person_id
                or not isinstance(from_fields, dict)
            ):
                skipped += 1
                continue
            current_fields = {
                field: str(metadata.get(field) or "")
                for field in _PERSON_METADATA_FIELDS
            }
            restored_fields = {
                field: str(from_fields.get(field, "") or "")
                for field in _PERSON_METADATA_FIELDS
            }
            history.append({
                "action": "undo_merge",
                "actor": str(actor or "local-user")[:254],
                "at": now,
                "undo_of": merged_at,
                "from_person_id": target_person_id,
                "from_name": metadata.get("full_name", ""),
                "from_fields": current_fields,
                "to_person_id": source_person_id,
                "to_name": restored_fields.get("full_name", ""),
                "to_fields": restored_fields,
                "reviewed": True,
            })
            update = {
                **restored_fields,
                "person_id": source_person_id,
                "name_assigned_at": now,
                "name_removed_at": "",
                "assignment_history": json.dumps(history, ensure_ascii=False),
            }
            if self.update_face_metadata(face_id, update):
                undone += 1
            else:
                skipped += 1
        if undone:
            self.invalidate_stats_cache()
        result.update({
            "success": undone > 0,
            "undone_faces": undone,
            "skipped_faces": skipped,
            "error": None if undone else "No faces matched the latest merge event.",
        })
        return result

    def get_refinement_report(
        self, threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        """Collect actionable refinement counts for the current library."""
        groups_result = self.get_face_groups(threshold=threshold, min_size=1)
        if groups_result.get("error"):
            return {"error": groups_result["error"]}
        quality = self.get_quality_summary()
        person_proposals = self.get_person_merge_proposals(threshold=threshold)
        try:
            named_people = len(self.get_all_persons())
        except Exception:  # noqa: BLE001
            named_people = 0
        return {
            "unnamed_faces": int(groups_result.get("unnamed_faces", 0)),
            "unnamed_groups": len(groups_result.get("groups") or []),
            "merge_proposals": len(groups_result.get("merge_proposals") or []),
            "split_proposals": len(groups_result.get("split_proposals") or []),
            "duplicate_people": len(person_proposals),
            "named_people": named_people,
            "unscored_quality_faces": int(quality.get("unscored_faces", 0)),
            "low_quality_faces": int(quality.get("low_quality_faces", 0)),
            "person_merge_proposals": person_proposals,
        }

    def _person_centroids(
        self, exclude_person_id: Optional[str] = None
    ) -> Dict[str, np.ndarray]:
        """Return one unit-length centroid per named person."""
        return {
            person_id: model['centroid']
            for person_id, model in self._person_prototypes(
                exclude_person_id=exclude_person_id
            ).items()
        }

    def get_identity_feedback(self) -> Dict[str, Any]:
        """Return learned same-person / different-people constraints."""
        return load_feedback(self._identity_feedback_path)

    def record_identity_feedback(
        self,
        verdict: str,
        face_ids: List[str],
        *,
        other_face_ids: Optional[List[str]] = None,
        source: str = "review_groups",
        actor: str = "local-user",
    ) -> Dict[str, Any]:
        """Persist user feedback that grouping must follow.

        ``verdict`` is ``"same"`` (all given faces are one person) or
        ``"different"`` (they are not the same person; with ``other_face_ids``
        each face of ``face_ids`` differs from each face of ``other_face_ids``).
        """
        verdict = str(verdict or "").strip().lower()
        if verdict == "same":
            return record_same(
                face_ids,
                source=source,
                actor=actor,
                path=self._identity_feedback_path,
            )
        if verdict == "different":
            if other_face_ids:
                return record_different_between(
                    face_ids,
                    other_face_ids,
                    source=source,
                    actor=actor,
                    path=self._identity_feedback_path,
                )
            return record_different(
                face_ids,
                source=source,
                actor=actor,
                path=self._identity_feedback_path,
            )
        raise ValueError("verdict must be 'same' or 'different'")

    def clear_identity_feedback(self) -> bool:
        """Forget all learned same-person / different-people feedback."""
        return clear_feedback(self._identity_feedback_path)

    @staticmethod
    def _has_manual_identity_correction(metadata: Dict[str, Any]) -> bool:
        """Return True when a face was explicitly unnamed or undone."""
        try:
            history = json.loads((metadata or {}).get("assignment_history", "[]"))
        except (TypeError, ValueError):
            return False
        if not isinstance(history, list):
            return False
        return any(
            isinstance(event, dict)
            and event.get("action") in {"removed", "undo", "undo_merge"}
            for event in history
        )

    def assign_new_faces_incrementally(
        self,
        face_ids: Optional[List[str]] = None,
        *,
        policy: Optional[IncrementalPolicy] = None,
        apply: bool = True,
        limit: Optional[int] = None,
        candidate_results: int = 80,
        secondary_resolver: Any = None,
        actor: str = "incremental",
    ) -> Dict[str, Any]:
        """Assign unnamed faces to existing named identities by vector search.

        Candidate identities come from vector-search hits on similar individual
        faces. Each candidate is scored with the existing multi-prototype model
        and the adaptive, quality-aware policy in
        :mod:`face_core.incremental_identity`. Named faces and faces with manual
        removal/undo history are never changed. ``apply=False`` returns the
        decisions without writing metadata. This method is opt-in; the default
        application setting keeps it off.
        """
        active_policy = policy or DEFAULT_INCREMENTAL_POLICY
        result: Dict[str, Any] = {
            "success": True,
            "applied": bool(apply),
            "policy": active_policy.to_dict(),
            "examined": 0,
            "planned_assignments": 0,
            "assigned": 0,
            "unassigned": 0,
            "reason_counts": {},
            "confidence_tier_counts": {},
            "assigned_tier_counts": {},
            "decisions": [],
            "error": None,
        }
        try:
            status = self.get_embedding_pipeline_status()
            if not status["compatible"]:
                result["success"] = False
                result["error"] = "The index must be rebuilt with the current face pipeline."
                return result
            models = self._person_prototypes()
            if not models:
                result["error"] = None
                return result
            face_to_person: Dict[str, str] = {}
            for person_id, model in models.items():
                for known_face_id in model.get("face_ids") or model.get("prototype_face_ids") or []:
                    face_to_person[str(known_face_id)] = str(person_id)
            feedback = load_feedback(self._identity_feedback_path)
            same_linked_faces: set[str] = set()
            for pair in feedback.get("same") or []:
                try:
                    first, second = str(pair[0]), str(pair[1])
                except (TypeError, IndexError):
                    continue
                # Only a same-link to an already named face can override the
                # manual-correction guard; a link between two unnamed faces
                # must not bypass it.
                if first in face_to_person:
                    same_linked_faces.add(second)
                if second in face_to_person:
                    same_linked_faces.add(first)

            if face_ids is not None:
                query_ids = [str(face_id) for face_id in face_ids if str(face_id)]
            else:
                unnamed = [
                    str(row.get("face_id") or "")
                    for row in self.get_all_faces_metadata()
                    if not str((row.get("metadata") or {}).get("person_id") or "").strip()
                    and str(row.get("face_id") or "")
                ]
                query_ids = unnamed
            if limit is not None:
                query_ids = query_ids[: max(0, int(limit))]
            result["examined"] = len(query_ids)

            decisions: List[Dict[str, Any]] = []
            reason_counts: Dict[str, int] = {}
            tier_counts: Dict[str, int] = {}
            assigned_tier_counts: Dict[str, int] = {}
            planned = 0
            assigned = 0
            for face_id in query_ids:
                face_row = self.get_face_by_id(face_id)
                if not face_row or face_row.get("embedding") is None:
                    continue
                metadata = face_row.get("metadata") or {}
                if str(metadata.get("person_id") or "").strip():
                    continue
                if (
                    self._has_manual_identity_correction(metadata)
                    and face_id not in same_linked_faces
                ):
                    decision = {
                        "face_id": face_id,
                        "action": "leave_unassigned",
                        "person_id": None,
                        "reason": "manual_correction",
                    }
                    decisions.append(decision)
                    reason_counts["manual_correction"] = reason_counts.get("manual_correction", 0) + 1
                    continue
                embedding = normalise_embedding(face_row["embedding"])
                if not np.any(embedding):
                    continue

                hits = self.search_similar_faces(
                    embedding,
                    n_results=max(1, int(candidate_results)),
                    min_similarity=active_policy.candidate_lower_bound(),
                )
                candidate_person_ids = {
                    str((hit.get("metadata") or {}).get("person_id") or "")
                    for hit in hits
                    if str(hit.get("id") or hit.get("face_id") or "") != face_id
                }
                candidate_person_ids.discard("")
                candidate_person_ids &= set(models)
                # Same-person feedback can link a face to a person whose
                # faces were not in the vector-search result list.
                for pair in feedback.get("same") or []:
                    try:
                        if face_id in (str(pair[0]), str(pair[1])):
                            other = str(pair[1]) if face_id == str(pair[0]) else str(pair[0])
                            linked_person = face_to_person.get(other)
                            if linked_person:
                                candidate_person_ids.add(linked_person)
                    except (TypeError, IndexError):
                        continue
                candidate_models = {
                    person_id: models[person_id]
                    for person_id in sorted(candidate_person_ids)
                }
                decision = select_identity(
                    embedding,
                    candidate_models,
                    face_id=face_id,
                    feedback=feedback,
                    face_to_person=face_to_person,
                    policy=active_policy,
                    query_quality=metadata.get("quality_score"),
                    secondary_resolver=secondary_resolver,
                )
                if decision.get("action") == "assign":
                    planned += 1
                    target_person = str(decision.get("person_id") or "")
                    target_model = models.get(target_person) or {}
                    target_metadata = target_model.get("metadata") or {}
                    person_data = {
                        field: str(target_metadata.get(field) or "")
                        for field in (
                            "first_name", "middle_names", "last_name",
                            "birth_date", "birth_place", "notes",
                        )
                    }
                    if apply and target_person:
                        assigned_person = self.assign_person_name(
                            face_id,
                            person_data,
                            person_id=target_person,
                            allow_reassignment=False,
                            assignment_source="incremental_identity",
                            suggested_similarity=decision.get("score"),
                            actor=actor,
                            reviewed=False,
                            confidence_tier=decision.get("confidence_tier"),
                        )
                        if assigned_person:
                            assigned += 1
                            decision["assigned"] = True
                            assigned_id = str(assigned_person)
                            face_to_person[face_id] = assigned_id
                            known_faces = models.setdefault(assigned_id, {}).setdefault("face_ids", [])
                            if face_id not in known_faces:
                                known_faces.append(face_id)
                        else:
                            decision = {
                                **decision,
                                "action": "leave_unassigned",
                                "reason": "assignment_failed",
                                "person_id": None,
                                "assigned": False,
                            }
                    else:
                        decision["assigned"] = False
                if decision.get("action") != "assign":
                    reason = str(decision.get("reason") or "unassigned")
                    reason_counts[reason] = reason_counts.get(reason, 0) + 1
                tier = str(decision.get("confidence_tier") or "unknown")
                tier_counts[tier] = tier_counts.get(tier, 0) + 1
                if decision.get("action") == "assign":
                    assigned_tier_counts[tier] = assigned_tier_counts.get(tier, 0) + 1
                decisions.append(decision)

            result.update({
                "planned_assignments": planned,
                "assigned": assigned,
                "unassigned": sum(reason_counts.values()),
                "reason_counts": reason_counts,
                "confidence_tier_counts": tier_counts,
                "assigned_tier_counts": assigned_tier_counts,
                "decisions": decisions,
            })
            return result
        except Exception as exc:  # noqa: BLE001 - keep API errors structured
            logger.exception("Incremental identity assignment failed")
            result["success"] = False
            result["error"] = str(exc)
            return result

    def optimize_clusters(
        self,
        *,
        policy: Optional[OptimizationPolicy] = None,
        apply_auto: bool = False,
        apply_unassigned: bool = False,
        reevaluate_unassigned: bool = True,
        incremental_policy: Optional[IncrementalPolicy] = None,
        secondary_resolver: Any = None,
        candidate_neighbors: int = 48,
        candidate_state: Optional[Dict[str, Any]] = None,
        candidate_max_lookups: Optional[int] = None,
        progress_callback: Any = None,
        cancel_event: Any = None,
        action_callback: Any = None,
        actor: str = "cluster_optimizer",
    ) -> Dict[str, Any]:
        """Run continuous cluster optimization over named-person profiles.

        Candidate duplicate pairs come from indexed vector searches on
        prototype faces (plus explicit same-person feedback pairs). Manual
        identities are protected from automatic changes unless the explicit
        policy allows it. ``apply_auto`` merges only safe auto-merge proposals;
        outliers, splits and uncertain merges are always returned for review.
        """
        active_policy = policy or DEFAULT_OPTIMIZATION_POLICY
        result: Dict[str, Any] = {
            "success": True,
            "applied_auto": bool(apply_auto),
            "applied_unassigned": bool(apply_unassigned),
            "cancelled": False,
            "error": None,
            "policy": active_policy.to_dict(),
            "report": None,
            "applied_actions": [],
            "unassigned_reevaluation": None,
        }
        try:
            status = self.get_embedding_pipeline_status()
            if not status["compatible"]:
                result["success"] = False
                result["error"] = "The index must be rebuilt with the current face pipeline."
                return result
            rows = self.collection.get(
                where={"embedding_pipeline_version": self._embedding_pipeline_version},
                include=["embeddings", "metadatas"],
            )
            ids = rows.get("ids") or []
            embeddings_rows = rows.get("embeddings")
            if embeddings_rows is None:
                embeddings_rows = []
            metadatas_rows = rows.get("metadatas") or []
            total_rows = max(1, len(ids))
            if progress_callback:
                progress_callback(0, total_rows)

            embeddings_by_id: Dict[str, np.ndarray] = {}
            metadata_by_id: Dict[str, Dict[str, Any]] = {}
            faces_by_person: Dict[str, List[str]] = {}
            for face_id, embedding, metadata in zip(ids, embeddings_rows, metadatas_rows):
                face_id = str(face_id)
                metadata = dict(metadata or {})
                vector = normalise_embedding(embedding)
                if not np.any(vector):
                    continue
                embeddings_by_id[face_id] = vector
                metadata_by_id[face_id] = metadata
                person_id = str(metadata.get("person_id") or "").strip()
                if person_id:
                    faces_by_person.setdefault(person_id, []).append(face_id)
            if progress_callback:
                progress_callback(max(1, len(ids) // 2), total_rows)

            profiles: Dict[str, Dict[str, Any]] = {}
            for person_id in sorted(faces_by_person):
                profile = build_cluster_profile(
                    person_id,
                    faces_by_person[person_id],
                    embeddings_by_id,
                    metadata_by_id,
                    max_prototypes=active_policy.max_prototypes,
                    min_profile_quality=active_policy.min_profile_quality,
                )
                if profile.get("face_ids"):
                    profiles[person_id] = profile

            def neighbor_lookup(face_id: str, embedding: np.ndarray, k: int):
                return self.search_similar_faces(
                    embedding,
                    n_results=max(1, min(int(k), 500)),
                    min_similarity=max(0.0, active_policy.proposal_threshold - 0.10),
                )

            if candidate_state is None:
                candidate_state = {}
            candidate_pairs = set(find_candidate_pairs_indexed(
                profiles,
                neighbor_lookup,
                max_neighbors=int(candidate_neighbors),
                max_lookups=candidate_max_lookups,
                state=candidate_state,
            ))
            result["candidate_state"] = dict(candidate_state)
            feedback = load_feedback(self._identity_feedback_path)
            face_to_person = {
                face_id: str(( metadata_by_id.get(face_id) or {}).get("person_id") or "").strip()
                for face_id in metadata_by_id
            }
            # Explicit same-person feedback between named people is a must-link
            # candidate even when vector search did not retrieve the partner.
            for pair in feedback.get("same") or []:
                try:
                    left_person = face_to_person.get(str(pair[0]))
                    right_person = face_to_person.get(str(pair[1]))
                except (TypeError, IndexError):
                    continue
                if left_person and right_person and left_person != right_person:
                    candidate_pairs.add(tuple(sorted((left_person, right_person))))
            if progress_callback:
                progress_callback(max(1, min(len(ids), len(ids) // 2 + 1)), total_rows)

            report = build_optimization_report(
                profiles,
                candidate_pairs=sorted(candidate_pairs),
                feedback=feedback,
                policy=active_policy,
            )
            result["report"] = report
            applied_actions: List[Dict[str, Any]] = []
            candidate_scan_complete = bool(candidate_state.get("completed", True))

            if apply_auto and candidate_scan_complete and report.get("auto_merges"):
                for proposal in report["auto_merges"]:
                    if cancel_event is not None and getattr(cancel_event, "is_set", lambda: False)():
                        result["cancelled"] = True
                        break
                    left_id = str(proposal["left_cluster_id"])
                    right_id = str(proposal["right_cluster_id"])
                    left_faces = self.get_faces_by_person_id(left_id)
                    right_faces = self.get_faces_by_person_id(right_id)
                    if not left_faces or not right_faces:
                        continue
                    if len(left_faces) >= len(right_faces):
                        source_id, target_id = right_id, left_id
                    else:
                        source_id, target_id = left_id, right_id
                    outcome = self.merge_persons(source_id, target_id, actor=actor)
                    if outcome.get("success"):
                        action = {
                            "type": "merge_persons",
                            "source_person_id": source_id,
                            "target_person_id": target_id,
                            "merged_at": outcome.get("merged_at"),
                            "merged_faces": outcome.get("merged_faces", 0),
                            "similarity": proposal.get("similarity"),
                            "reason": proposal.get("reason"),
                        }
                        applied_actions.append(action)
                        if action_callback:
                            try:
                                action_callback(action)
                            except Exception:  # noqa: BLE001
                                pass

            if reevaluate_unassigned and candidate_scan_complete:
                if cancel_event is not None and getattr(cancel_event, "is_set", lambda: False)():
                    result["cancelled"] = True
                else:
                    dry_run = self.assign_new_faces_incrementally(
                        policy=incremental_policy,
                        apply=False,
                        secondary_resolver=secondary_resolver,
                        actor=actor,
                    )
                    suggestions = [
                        decision for decision in dry_run.get("decisions") or []
                        if decision.get("action") == "assign"
                    ]
                    reevaluation = {
                        "examined": dry_run.get("examined", 0),
                        "planned_assignments": len(suggestions),
                        "reason_counts": dry_run.get("reason_counts") or {},
                        "suggestions": suggestions[: int(active_policy.max_proposals)],
                    }
                    if apply_unassigned and suggestions:
                        assigned_ids = []
                        for suggestion in suggestions:
                            if cancel_event is not None and getattr(cancel_event, "is_set", lambda: False)():
                                result["cancelled"] = True
                                break
                            face_id = str(suggestion.get("face_id") or "")
                            target_person = str(suggestion.get("person_id") or "")
                            if not face_id or not target_person:
                                continue
                            target_faces = self.get_faces_by_person_id(target_person)
                            if not target_faces:
                                continue
                            target_meta = target_faces[0].get("metadata") or {}
                            person_data = {
                                field: str(target_meta.get(field) or "")
                                for field in (
                                    "first_name", "middle_names", "last_name",
                                    "birth_date", "birth_place", "notes",
                                )
                            }
                            assigned_person = self.assign_person_name(
                                face_id,
                                person_data,
                                person_id=target_person,
                                allow_reassignment=False,
                                assignment_source="incremental_identity",
                                suggested_similarity=suggestion.get("score"),
                                actor=actor,
                                reviewed=False,
                            )
                            if assigned_person:
                                assigned_ids.append(face_id)
                                latest_face = self.get_face_by_id(face_id) or {}
                                try:
                                    history = json.loads(
                                        (latest_face.get("metadata") or {}).get(
                                            "assignment_history", "[]"
                                        )
                                    )
                                    assigned_at = history[-1].get("at") if history else None
                                except Exception:  # noqa: BLE001
                                    assigned_at = None
                                action = {
                                    "type": "assign_face",
                                    "face_id": face_id,
                                    "person_id": target_person,
                                    "assigned_at": assigned_at,
                                    "score": suggestion.get("score"),
                                }
                                applied_actions.append(action)
                                if action_callback:
                                    try:
                                        action_callback(action)
                                    except Exception:  # noqa: BLE001
                                        pass
                        reevaluation["assigned"] = len(assigned_ids)
                    result["unassigned_reevaluation"] = reevaluation

            result["applied_actions"] = applied_actions
            candidate_info = result.get("candidate_state") or {}
            result["candidate_complete"] = bool(candidate_info.get("completed", True))
            result["summary"] = {
                "profiles": len(profiles),
                "candidate_pairs": len(candidate_pairs),
                "candidate_scan_complete": bool(candidate_info.get("completed", True)),
                "candidate_lookups_done": int(candidate_info.get("lookups_done") or 0),
                "candidate_lookups_total": int(candidate_info.get("total_lookups") or 0),
                "merge_proposals": len(report.get("merge_proposals") or []),
                "auto_merges_planned": len(report.get("auto_merges") or []),
                "auto_merges_applied": sum(
                    1 for item in applied_actions if item.get("type") == "merge_persons"
                ),
                "outlier_proposals": len(report.get("outlier_proposals") or []),
                "split_proposals": len(report.get("split_proposals") or []),
                "unassigned_suggestions": (
                    (result.get("unassigned_reevaluation") or {}).get("planned_assignments", 0)
                ),
                "unassigned_applied": (
                    (result.get("unassigned_reevaluation") or {}).get("assigned", 0)
                ),
            }
            if progress_callback:
                progress_callback(total_rows, total_rows)
            return result
        except Exception as exc:  # noqa: BLE001 - keep errors structured
            logger.exception("Cluster optimization failed")
            result["success"] = False
            result["error"] = str(exc)
            return result

    def rollback_cluster_optimization(
        self,
        actions: List[Dict[str, Any]],
        *,
        actor: str = "cluster_optimizer_undo",
    ) -> Dict[str, Any]:
        """Undo applied optimizer actions in reverse order when still latest."""
        undone = 0
        skipped = 0
        errors: List[str] = []
        for action in reversed(actions or []):
            action_type = str((action or {}).get("type") or "")
            try:
                if action_type == "merge_persons":
                    outcome = self.undo_person_merge(
                        str(action.get("source_person_id") or ""),
                        str(action.get("target_person_id") or ""),
                        str(action.get("merged_at") or ""),
                        actor=actor,
                    )
                    if outcome.get("success"):
                        undone += int(outcome.get("undone_faces", 0))
                    skipped += int(outcome.get("skipped_faces", 0))
                elif action_type == "assign_face":
                    face_id = str(action.get("face_id") or "")
                    assigned_at = str(action.get("assigned_at") or "")
                    if face_id and assigned_at:
                        outcome = self.undo_person_assignments(
                            {face_id: assigned_at}, actor=actor
                        )
                        undone += len(outcome.get("undone") or [])
                        skipped += len(outcome.get("skipped") or [])
                        errors.extend(outcome.get("errors") or [])
                    else:
                        skipped += 1
                elif action_type:
                    skipped += 1
            except Exception as exc:  # noqa: BLE001 - continue other actions
                errors.append(f"{action_type}: {exc}")
                skipped += 1
        return {
            "success": undone > 0 or not actions,
            "undone": undone,
            "skipped": skipped,
            "errors": errors,
        }

    def get_face_groups(
        self,
        threshold: float | None = None,
        margin: float | None = None,
        min_size: int = 1,
        core_min_size: int = DEFAULT_CORE_MIN_SIZE,
        weak_threshold: float | None = None,
        k_neighbors: int = DEFAULT_NEIGHBOR_COUNT,
        neighbor_backend: str = "auto",
        ivf_nlist: int | None = None,
        ivf_nprobe: int | None = None,
    ) -> Dict[str, Any]:
        """Group unnamed faces into reviewed identity suggestions.

        Named faces are never changed here; they are only used to suggest a
        matching existing person for a group. The review page asks the user
        before assigning anything. A face with no similar unnamed face forms
        a group of size one, so every unassigned face can be reviewed and
        named. Pass ``min_size=2`` to return only repeated faces.

        Learned identity feedback is applied: user-confirmed same-person faces
        stay together and user-confirmed different people never share a group
        or a person suggestion.
        """
        if threshold is None:
            threshold = active_grouping_threshold()
        if margin is None:
            margin = active_grouping_margin()
        empty: Dict[str, Any] = {
            'groups': [],
            'unnamed_faces': 0,
            'grouped_faces': 0,
            'singletons': 0,
            'threshold': threshold,
            'margin': margin,
            'weak_threshold': weak_threshold,
            'k_neighbors': int(k_neighbors),
            'neighbor_backend': neighbor_backend,
            'merge_proposals': [],
            'split_proposals': [],
            'grouping_diagnostics': {},
        }
        try:
            status = self.get_embedding_pipeline_status()
            if not status["compatible"]:
                stored_version = str(status.get("stored_version") or "").strip()
                if not stored_version:
                    empty["error"] = (
                        "The index must be rebuilt with the current face pipeline."
                    )
                    return empty

            # Group every embedding pipeline version separately. This keeps
            # review grouping available for legacy rows while a reindex is
            # pending, and also handles a mixed index whose collection metadata
            # has already moved to the new version after one image was
            # processed. Vectors from different pipeline versions are never
            # compared.
            all_rows = self.collection.get(include=['embeddings', 'metadatas'])
            all_ids = all_rows.get('ids') or []
            all_metadatas = all_rows.get('metadatas') or []
            all_embeddings = all_rows.get('embeddings')
            if all_embeddings is None:
                all_embeddings = []

            rows_by_version: Dict[str, Dict[str, List[Any]]] = {}
            unversioned_unnamed = 0
            for face_id, metadata, embedding in zip(
                all_ids, all_metadatas, all_embeddings
            ):
                metadata = metadata or {}
                version = str(
                    metadata.get('embedding_pipeline_version') or ''
                ).strip()
                if not version:
                    vector = normalise_embedding(embedding)
                    if (
                        np.any(vector)
                        and not str(metadata.get('person_id') or '').strip()
                    ):
                        unversioned_unnamed += 1
                    continue
                bucket = rows_by_version.setdefault(
                    version, {'ids': [], 'metadatas': [], 'embeddings': []}
                )
                bucket['ids'].append(face_id)
                bucket['metadatas'].append(metadata)
                bucket['embeddings'].append(embedding)

            if unversioned_unnamed:
                # Never claim that unnamed faces are assigned when rows without
                # a pipeline version still need to be reindexed.
                empty["error"] = (
                    "The index must be rebuilt with the current face pipeline."
                )
                return empty

            feedback = load_feedback(self._identity_feedback_path)
            same_constraints = feedback.get('same') or []
            different_constraints = feedback.get('different') or []
            feedback_forbidden: Dict[str, set[str]] = {}
            feedback_must: Dict[str, set[str]] = {}
            if same_constraints or different_constraints:
                for first, second in different_constraints:
                    feedback_forbidden.setdefault(first, set()).add(second)
                    feedback_forbidden.setdefault(second, set()).add(first)
                for first, second in same_constraints:
                    feedback_must.setdefault(first, set()).add(second)
                    feedback_must.setdefault(second, set()).add(first)

            all_groups: List[Dict[str, Any]] = []
            all_merge_proposals: List[Dict[str, Any]] = []
            all_split_proposals: List[Dict[str, Any]] = []
            total_unnamed = 0
            merged_stages: Dict[str, Any] = {}
            merged_summary: Dict[str, Any] = {}

            def merge_counts(target: Dict[str, Any], source: Dict[str, Any]) -> None:
                for key, value in (source or {}).items():
                    if isinstance(value, dict):
                        nested = target.setdefault(key, {})
                        if isinstance(nested, dict):
                            merge_counts(nested, value)
                    elif isinstance(value, (int, float)) and not isinstance(value, bool):
                        target[key] = target.get(key, 0) + value
                    elif key not in target:
                        target[key] = value

            version_items = sorted(
                rows_by_version.items(),
                key=lambda item: (-len(item[1]['ids']), item[0]),
            )
            for grouping_version, version_rows in version_items:
                ids = version_rows['ids']
                metadatas = version_rows['metadatas']
                embeddings = version_rows['embeddings']

                unnamed_ids: List[str] = []
                unnamed_embeddings: List[np.ndarray] = []
                metadata_by_id: Dict[str, Dict[str, Any]] = {}
                embedding_by_id: Dict[str, np.ndarray] = {}
                person_vectors: Dict[str, List[np.ndarray]] = {}
                person_metadata: Dict[str, Dict[str, Any]] = {}
                named_face_person: Dict[str, str] = {}

                for face_id, metadata, embedding in zip(ids, metadatas, embeddings):
                    metadata = metadata or {}
                    vector = normalise_embedding(embedding)
                    if not np.any(vector):
                        continue
                    person_id = str(metadata.get('person_id') or '').strip()
                    if person_id:
                        person_vectors.setdefault(person_id, []).append(vector)
                        person_metadata.setdefault(person_id, metadata)
                        named_face_person[str(face_id)] = person_id
                    else:
                        key = str(face_id)
                        unnamed_ids.append(key)
                        unnamed_embeddings.append(vector)
                        metadata_by_id[key] = metadata
                        embedding_by_id[key] = vector

                person_models = self._person_prototypes(pipeline_version=grouping_version)
                grouping_result = group_embeddings_staged(
                    unnamed_ids,
                    unnamed_embeddings,
                    threshold=threshold,
                    margin=margin,
                    core_min_size=core_min_size,
                    must_link=same_constraints,
                    cannot_link=different_constraints,
                    include_proposals=False,
                    k_neighbors=max(1, int(k_neighbors)),
                    weak_threshold=weak_threshold,
                    neighbor_backend=neighbor_backend,
                    ivf_nlist=ivf_nlist,
                    ivf_nprobe=ivf_nprobe,
                )
                clusters = grouping_result["groups"]
                clusters = [
                    cluster for cluster in clusters
                    if len(cluster['face_ids']) >= min_size
                ]

                # One vectorised similarity pass against all named-person centroids
                # instead of one Python loop per group and person.
                person_suggestions: List[Optional[Dict[str, Any]]] = [None] * len(clusters)
                if person_models and clusters:
                    cluster_matrix = np.stack(
                        [cluster['centroid'] for cluster in clusters]
                    ).astype(np.float32)
                    person_ids, similarities = match_person_matrix(
                        cluster_matrix, person_models
                    )
                    person_index = {
                        person_id: index for index, person_id in enumerate(person_ids)
                    }
                    best_indices = np.argmax(similarities, axis=1)
                    for row_index, cluster in enumerate(clusters):
                        selected_index: Optional[int] = None
                        if feedback_forbidden or feedback_must:
                            blocked_ids: set[str] = set()
                            linked_ids: set[str] = set()
                            for face_id in cluster['face_ids']:
                                blocked_ids |= feedback_forbidden.get(face_id, set())
                                linked_ids |= feedback_must.get(face_id, set())
                            blocked_persons = {
                                named_face_person[face_id]
                                for face_id in blocked_ids
                                if face_id in named_face_person
                            }
                            linked_persons = sorted({
                                named_face_person[face_id]
                                for face_id in linked_ids
                                if face_id in named_face_person
                                and named_face_person[face_id] not in blocked_persons
                            })
                            if linked_persons:
                                selected_index = person_index[linked_persons[0]]
                            else:
                                for candidate in np.argsort(
                                    -similarities[row_index]
                                ).tolist():
                                    if float(similarities[row_index, candidate]) < threshold:
                                        break
                                    if person_ids[candidate] in blocked_persons:
                                        continue
                                    selected_index = candidate
                                    break
                        else:
                            selected_index = int(best_indices[row_index])
                            if float(similarities[row_index, selected_index]) < threshold:
                                selected_index = None
                        if selected_index is None:
                            continue
                        best_similarity = float(similarities[row_index, selected_index])
                        best_person_id = person_ids[selected_index]
                        metadata = person_metadata.get(best_person_id, {})
                        name = metadata.get('full_name') or ' '.join(
                            part for part in (
                                metadata.get('first_name', ''),
                                metadata.get('last_name', ''),
                            ) if part
                        )
                        person_suggestions[row_index] = {
                            'person_id': best_person_id,
                            'full_name': name or 'Unknown person',
                            'similarity': best_similarity,
                        }

                version_groups = []
                for cluster_index, cluster in enumerate(clusters):
                    suggestion = person_suggestions[cluster_index]
                    version_groups.append({
                        'face_ids': cluster['face_ids'],
                        'faces': [
                            {
                                'face_id': face_id,
                                'metadata': metadata_by_id.get(face_id, {}),
                                'quality_score': metadata_by_id.get(face_id, {}).get('quality_score'),
                                'group_similarity': float(np.dot(
                                    embedding_by_id[face_id], cluster['centroid']
                                )),
                            }
                            for face_id in cluster['face_ids']
                        ],
                        'size': len(cluster['face_ids']),
                        'mean_similarity': cluster['mean_similarity'],
                        'min_similarity': cluster['min_similarity'],
                        'suggested_person': suggestion,
                    })

                offset = len(all_groups)
                merge_proposals = propose_cluster_merges(
                    clusters, threshold, forbidden_pairs=different_constraints
                )
                for proposal in merge_proposals:
                    left_index = proposal['left_index']
                    right_index = proposal['right_index']
                    if 0 <= left_index < len(version_groups) and 0 <= right_index < len(version_groups):
                        proposal['left_index'] = offset + left_index
                        proposal['right_index'] = offset + right_index
                        proposal['left_face_ids'] = list(version_groups[left_index]['face_ids'])
                        proposal['right_face_ids'] = list(version_groups[right_index]['face_ids'])
                        proposal['left_thumbnail'] = version_groups[left_index]['faces'][0] if version_groups[left_index]['faces'] else None
                        proposal['right_thumbnail'] = version_groups[right_index]['faces'][0] if version_groups[right_index]['faces'] else None
                        all_merge_proposals.append(proposal)
                for proposal in propose_cluster_splits(version_groups, threshold):
                    if 'group_index' in proposal:
                        proposal['group_index'] = offset + int(proposal['group_index'])
                    all_split_proposals.append(proposal)

                total_unnamed += len(unnamed_ids)
                all_groups.extend(version_groups)
                merge_counts(merged_stages, grouping_result.get('stages') or {})
                merge_counts(
                    merged_summary, grouping_result.get('diagnostics') or {}
                )

            grouped_faces = sum(group['size'] for group in all_groups)
            empty.update({
                'groups': all_groups,
                'unnamed_faces': total_unnamed,
                'grouped_faces': grouped_faces,
                'singletons': total_unnamed - grouped_faces,
                'merge_proposals': all_merge_proposals,
                'split_proposals': all_split_proposals,
                'grouping_diagnostics': {
                    'stages': merged_stages,
                    'summary': merged_summary,
                },
            })
            return empty

        except Exception as exc:  # noqa: BLE001 - the page shows the error
            logger.error(f"Error grouping faces: {exc}")
            empty['error'] = str(exc)
            return empty

    def find_similar_faces(
        self, 
        query_embedding: np.ndarray, 
        n_results: int = 10,
        min_similarity: float = SIMILARITY_THRESHOLD
    ) -> List[Dict[str, Any]]:
        """
        Find similar faces (alias for search_similar_faces for compatibility)
        
        Args:
            query_embedding: Query face embedding
            n_results: Maximum number of results to return
            min_similarity: Minimum similarity threshold
            
        Returns:
            List of similar faces with metadata
        """
        return self.search_similar_faces(query_embedding, n_results, min_similarity)
    
    def auto_assign_similar_faces(
        self,
        face_id: str,
        similarity_threshold: float = FACE_AUTO_ASSIGN_THRESHOLD,
    ) -> int:
        """Deprecated safe shim: similarity never writes an identity.

        Keep the legacy call signature for integrations, but require users to
        review each proposed match in the app before assigning a person.
        """
        logger.warning(
            "Ignored automatic identity propagation for %s (threshold %.3f); "
            "review candidate faces before assigning a person",
            face_id,
            float(similarity_threshold),
        )
        return 0
    
    def search_faces_by_name(self, search_term: str) -> List[Dict[str, Any]]:
        """Search faces by person name (chunked scan, metadata only)."""
        try:
            from face_core.metadata_index import fold_name

            term = fold_name(search_term)
            if not term:
                return []
            if self._metadata_index is not None:
                try:
                    return self._metadata_index.search_faces_by_name(term)
                except Exception as exc:  # noqa: BLE001 - fall back to chunked scan
                    logger.warning("Metadata index name search failed; using scan: %s", exc)
            matching_faces: List[Dict[str, Any]] = []
            for face_id, metadata in self._iter_metadata_chunks():
                person_id = self._clean_person_id(metadata.get("person_id"))
                if not person_id:
                    continue
                first_name = fold_name(metadata.get("first_name"))
                last_name = fold_name(metadata.get("last_name"))
                full_name = fold_name(metadata.get("full_name"))
                if term in first_name or term in last_name or term in full_name:
                    matching_faces.append({
                        "face_id": face_id,
                        "metadata": metadata,
                        "embedding": None,
                    })
            known_ids = {str(face.get("face_id")) for face in matching_faces}
            for row in self.detected_face_store.search_faces_by_name(term):
                if str(row.get("face_id")) not in known_ids:
                    matching_faces.append(row)
            logger.debug("Found %d faces matching '%s'", len(matching_faces), term)
            return matching_faces
        except Exception as e:
            logger.error(f"Error searching faces by name '{search_term}': {e}")
            return []
