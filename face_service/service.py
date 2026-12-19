"""Embeddable face-search service facade.

:class:`FaceService` wraps this project's tuned pipeline
(:class:`face_recognition_engine.FaceRecognitionEngine` for detection and
Buffalo_L embeddings, :class:`vector_store.FaceVectorStore` for the local
ChromaDB index) behind a small, stable API. Applications that only need
"index these photos, find this person" should not have to re-tune detectors,
alignment, preprocessing or thresholds themselves — that is exactly what
this facade is for. The same class backs the optional HTTP API in
:mod:`face_service.http_api`, so library and service behaviour cannot drift.

Typical embedding (Python)::

    from face_service import FaceService

    faces = FaceService()                       # tuned defaults, ./data
    faces.index_directory("holiday-photos")     # once per photo folder
    hits = faces.search_by_image("portrait.jpg")  # ranked SearchHit list
    for hit in hits:
        print(hit.score, hit.image_path, hit.person_name)

Notes for integrators:

* Embeddings are biometric data and are never returned by this API.
* Search scores are cosine similarities (ranking signals), not probabilities
  and not proof of identity — always let a human/algorithm downstream decide.
* The underlying ChromaDB is an embedded local store: run one process per
  data directory (do not point the Streamlit UI and the HTTP service at the
  same data directory concurrently).
"""

from __future__ import annotations

import hashlib
import math
import os
import threading
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from .config import FaceServiceConfig
from .errors import (
    FaceNotFoundError,
    FaceServiceError,
    InvalidImageError,
    NoFaceDetectedError,
)
from .models import (
    EmbeddingCluster,
    FaceBox,
    FaceCluster,
    FaceRecord,
    HealthStatus,
    IndexResult,
    PersonRecord,
    SearchHit,
)

ImageSource = Any  # str | Path | bytes | numpy array (duck-typed on purpose)


class FaceService:
    """Index local images and search them by face. See module docstring."""

    def __init__(
        self,
        config: FaceServiceConfig | None = None,
        *,
        engine: Any | None = None,
        store: Any | None = None,
        image_loader: Callable[[Path], Any] | None = None,
    ) -> None:
        self.config = config or FaceServiceConfig()
        self._engine = engine
        self._store = store
        self._image_loader = image_loader
        self._env_applied = False
        # The HTTP service shares one FaceService across request threads;
        # lazy engine/store creation must not race (ChromaDB client cache).
        self._init_lock = threading.Lock()

    # -- construction helpers -------------------------------------------------
    @classmethod
    def from_env(cls) -> FaceService:
        """Create a service from ``FACE_DATA_DIR`` (see FaceServiceConfig)."""
        return cls(FaceServiceConfig.from_env())

    def _apply_data_dir_env(self) -> None:
        """Export an explicit data_dir as FACE_DATA_DIR before first import.

        ``config.py``/``settings_store.py`` resolve the data directory from
        the environment at import time, so this must happen before the real
        engine/store are constructed (injected test doubles skip it).
        """
        if self._env_applied:
            return
        self._env_applied = True
        if self.config.data_dir is not None:
            os.environ.setdefault("FACE_DATA_DIR", str(self.config.resolve_data_dir()))

    def _ensure_engine(self) -> Any:
        if self._engine is None:
            with self._init_lock:
                if self._engine is None:
                    self._apply_data_dir_env()
                    from face_core.face_recognition_engine import FaceRecognitionEngine

                    self._engine = FaceRecognitionEngine()
        return self._engine

    def _ensure_store(self) -> Any:
        if self._store is None:
            with self._init_lock:
                if self._store is None:
                    self._apply_data_dir_env()
                    from face_core.vector_store import get_shared_vector_store

                    data_dir = self.config.resolve_data_dir()
                    for sub in ("images", "embeddings", "scraped"):
                        (data_dir / sub).mkdir(parents=True, exist_ok=True)
                    self._store = get_shared_vector_store(
                        db_path=str(self.config.db_path)
                    )
        return self._store

    @property
    def model_name(self) -> str | None:
        """Active embedding model name (read from the engine, ``None`` if unknown)."""
        engine = self._engine
        model = getattr(engine, "primary_model", None) if engine is not None else None
        return str(model) if model else None

    # -- image loading --------------------------------------------------------
    def _load_array(self, source: ImageSource) -> Any:
        """Return an RGB numpy array for a path / bytes / array source."""
        if isinstance(source, (str, os.PathLike)):
            path = Path(source).expanduser()
            if self._image_loader is not None:
                array = self._image_loader(path)
            else:
                from face_core.utils import load_and_preprocess_image

                array = load_and_preprocess_image(path)
            if array is None:
                raise InvalidImageError(f"could not decode image file: {path}")
            return array
        if isinstance(source, (bytes, bytearray, memoryview)):
            data = bytes(source)
            if len(data) > self.config.max_image_bytes:
                raise InvalidImageError(
                    f"image exceeds {self.config.max_image_bytes} bytes limit"
                )
            try:
                import io

                import numpy as np
                from PIL import Image, ImageOps

                with Image.open(io.BytesIO(data)) as image:
                    return np.array(ImageOps.exif_transpose(image).convert("RGB"))
            except Exception as exc:
                raise InvalidImageError(f"could not decode image bytes: {exc}") from exc
        # Duck-typed array-like (numpy array in real use): hand it to the engine.
        return source

    # -- indexing -------------------------------------------------------------
    def index_image(self, image_path: str | Path) -> IndexResult:
        """Detect faces in one image file and store their embeddings.

        Re-indexing the same path replaces its previous rows (stable face
        ids). A valid image without faces removes its old rows. On a
        processing error existing rows are preserved and ``error`` is set.
        """
        path = Path(image_path).expanduser()
        if not path.is_file():
            return IndexResult(str(path), error=f"image file not found: {path}")
        engine = self._ensure_engine()
        try:
            result = engine.process_image(path)
        except Exception as exc:  # noqa: BLE001 - report per-image, keep batch going
            return IndexResult(str(path), error=str(exc))
        image_path_str = str(result.get("image_path") or path)
        if result.get("error"):
            return IndexResult(image_path_str, error=str(result["error"]))
        faces = result.get("faces") or []
        detected = int(result.get("face_count", len(faces)))
        if not faces:
            self._ensure_store().delete_faces_by_image_path(image_path_str)
            return IndexResult(image_path_str, faces_detected=detected, faces_indexed=0)
        face_ids: list[str] = []
        embeddings: list[Any] = []
        metadatas: list[dict[str, Any]] = []
        for face in faces:
            location = face.get("location")
            box = FaceBox.parse(location)
            location_str = (
                f"{box.top},{box.right},{box.bottom},{box.left}"
                if box is not None
                else str(location)
            )
            face_ids.append(str(face["face_id"]))
            embeddings.append(face["embedding"])
            metadata = {
                "image_path": image_path_str,
                "location": location_str,
                "face_id": str(face["face_id"]),
            }
            if face.get("quality_score") is not None:
                metadata["quality_score"] = float(face["quality_score"])
            if face.get("detection_confidence") is not None:
                metadata["detection_confidence"] = float(
                    face["detection_confidence"]
                )
            if face.get("quality_flags"):
                metadata["quality_flags"] = str(face["quality_flags"])
            metadatas.append(metadata)
        added = self._ensure_store().add_face_embeddings_batch(face_ids, embeddings, metadatas)
        indexed = int(added) if isinstance(added, int) else len(face_ids)
        return IndexResult(image_path_str, faces_detected=detected, faces_indexed=indexed)

    def index_images(self, image_paths: Iterable[str | Path]) -> list[IndexResult]:
        """Index several image files sequentially (one result per input)."""
        return [self.index_image(path) for path in image_paths]

    def index_directory(self, directory: str | Path, *, recursive: bool = True) -> list[IndexResult]:
        """Index every image file directly in (or below) ``directory``."""
        root = Path(directory).expanduser()
        if not root.is_dir():
            raise FaceServiceError(f"directory not found: {root}")
        from face_core.utils import IMAGE_EXTENSIONS

        iterator = root.rglob("*") if recursive else root.glob("*")
        paths = sorted(
            p for p in iterator if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        return self.index_images(paths)

    def index_image_bytes(self, data: bytes, filename: str = "upload.jpg") -> IndexResult:
        """Index an uploaded image given as bytes.

        Bytes are stored content-addressed under ``images/uploads/``
        (SHA-256 of the content), so identical uploads keep stable face ids
        and are not duplicated. The stored path is the result's image_path.
        """
        if len(data) > self.config.max_image_bytes:
            return IndexResult(
                filename,
                error=f"image exceeds {self.config.max_image_bytes} bytes limit",
            )
        suffix = Path(filename).suffix.lower() or ".jpg"
        digest = hashlib.sha256(bytes(data)).hexdigest()
        upload_dir = self.config.resolve_data_dir() / "images" / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        target = upload_dir / f"{digest}{suffix}"
        if not target.exists():
            target.write_bytes(bytes(data))
        return self.index_image(target)

    # -- detection & search -----------------------------------------------------
    def detect_faces(self, source: ImageSource) -> list[FaceBox]:
        """Return the boxes of all faces detected in an image source."""
        array = self._load_array(source)
        boxes = self._ensure_engine().detect_faces(array)
        parsed = (FaceBox.parse(box) for box in boxes)
        return [box for box in parsed if box is not None]

    def detect_faces_with_embeddings(self, source: ImageSource) -> dict[str, Any]:
        """Detect faces and return boxes plus raw embeddings.

        This method exists for machine-learning service adapters (for example
        the Immich-compatible ``/predict`` endpoint) where the calling server
        does its own matching and therefore needs the vectors. The regular
        search and listing APIs never return embeddings.
        """
        import numpy as np

        array = self._load_array(source)
        height, width = (int(array.shape[0]), int(array.shape[1])) if hasattr(array, "shape") else (0, 0)
        engine = self._ensure_engine()
        detector_with_scores = getattr(engine, "detect_faces_with_scores", None)
        if callable(detector_with_scores):
            detections = detector_with_scores(array) or []
        else:
            detections = [
                (location, None) for location in (engine.detect_faces(array) or [])
            ]
        faces = []
        for location, confidence in detections:
            box = FaceBox.parse(location)
            if box is None:
                continue
            embedding = engine.extract_face_embedding(array, box.to_tuple())
            if embedding is None:
                continue
            vector = np.asarray(embedding, dtype=np.float32).ravel()
            score = 1.0
            if confidence is not None:
                try:
                    candidate = float(confidence)
                    if math.isfinite(candidate):
                        score = max(0.0, min(1.0, candidate))
                except (TypeError, ValueError):
                    score = 1.0
            faces.append({
                "box": box,
                "embedding": [float(value) for value in vector],
                "score": score,
            })
        return {"width": width, "height": height, "faces": faces}

    def search_by_image(
        self,
        source: ImageSource,
        *,
        face_index: int = 0,
        limit: int | None = None,
        min_similarity: float | None = None,
    ) -> list[SearchHit]:
        """Find indexed faces similar to face ``face_index`` of an image."""
        array = self._load_array(source)
        engine = self._ensure_engine()
        boxes = engine.detect_faces(array)
        if not boxes:
            raise NoFaceDetectedError("no face detected in the query image")
        if not 0 <= face_index < len(boxes):
            raise ValueError(
                f"face_index {face_index} out of range: image contains {len(boxes)} face(s)"
            )
        embedding = engine.extract_face_embedding(array, tuple(boxes[face_index]))
        if embedding is None:
            raise FaceServiceError("face embedding extraction failed for the selected face")
        return self.search_by_embedding(embedding, limit=limit, min_similarity=min_similarity)

    def search_by_embedding(
        self,
        embedding: Any,
        *,
        limit: int | None = None,
        min_similarity: float | None = None,
    ) -> list[SearchHit]:
        """Search by a raw embedding vector (must belong to the bundled pipeline)."""
        threshold = self.config.similarity_threshold if min_similarity is None else float(min_similarity)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("min_similarity must be between 0.0 and 1.0")
        count = int(limit) if limit is not None else int(self.config.default_limit)
        if count < 1:
            raise ValueError("limit must be at least 1")
        rows = self._ensure_store().search_similar_faces(
            embedding, n_results=count, min_similarity=threshold
        )
        hits = [SearchHit.from_store_row(row) for row in (rows or [])]
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits

    def similar_to_face(
        self,
        face_id: str,
        *,
        limit: int | None = None,
        min_similarity: float | None = None,
        include_self: bool = False,
    ) -> list[SearchHit]:
        """Find faces similar to an already-indexed face."""
        face = self._ensure_store().get_face_by_id(face_id)
        if not face:
            raise FaceNotFoundError(f"unknown face_id: {face_id}")
        embedding = face.get("embedding")
        if embedding is None:
            raise FaceServiceError(f"stored face {face_id} has no embedding")
        hits = self.search_by_embedding(embedding, limit=limit, min_similarity=min_similarity)
        if not include_self:
            hits = [hit for hit in hits if hit.face_id != face_id]
        return hits

    # -- faces, names, maintenance ---------------------------------------------
    def get_face(self, face_id: str) -> FaceRecord | None:
        """Return one indexed face (without embedding), or ``None``."""
        row = self._ensure_store().get_face_by_id(face_id)
        return FaceRecord.from_store_row(row) if row else None

    def list_faces(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        sort_by: str | None = None,
        descending: bool = False,
    ) -> list[FaceRecord]:
        """List indexed faces (metadata only).

        ``sort_by`` is one of ``added_at``, ``image_path``, ``person_name``
        or ``face_id`` (``None`` preserves store order). Sorting happens
        before offset/limit slicing, so paged clients get stable pages.
        """
        if sort_by not in (None, "added_at", "image_path", "person_name", "face_id"):
            raise ValueError(f"unsupported sort_by: {sort_by!r}")
        if int(limit) < 1 or int(offset) < 0:
            raise ValueError("limit must be >= 1 and offset must be >= 0")
        rows = self._ensure_store().get_all_faces_metadata() or []
        records = [FaceRecord.from_store_row(row) for row in rows]
        if sort_by is not None:
            records.sort(
                key=lambda r: (getattr(r, sort_by) or ""),
                reverse=bool(descending),
            )
        return records[int(offset): int(offset) + int(limit)]

    # -- persons ---------------------------------------------------------------
    def list_persons(self) -> list[PersonRecord]:
        """All named persons, sorted by display name (case-insensitive)."""
        rows = self._ensure_store().get_all_persons() or []
        persons = [PersonRecord.from_store_row(row) for row in rows]
        persons.sort(key=lambda p: p.full_name.casefold())
        return persons

    def get_person(self, person_id: str) -> PersonRecord | None:
        """Return one person by id, or ``None`` if unknown."""
        for person in self.list_persons():
            if person.person_id == str(person_id):
                return person
        return None

    def faces_of_person(self, person_id: str) -> list[FaceRecord]:
        """All faces assigned to a person, sorted by image path then time.

        Raises:
            FaceNotFoundError: if the person id is unknown.
        """
        if self.get_person(person_id) is None:
            raise FaceNotFoundError(f"unknown person_id: {person_id}")
        rows = self._ensure_store().get_faces_by_person_id(str(person_id)) or []
        records = [FaceRecord.from_store_row(row) for row in rows]
        records.sort(key=lambda r: (r.image_path, r.added_at or ""))
        return records

    def search_by_name(self, query: str) -> list[FaceRecord]:
        """Find faces whose assigned person name contains ``query``."""
        term = str(query).strip()
        if not term:
            raise ValueError("query must not be empty")
        rows = self._ensure_store().search_faces_by_name(term) or []
        records = [FaceRecord.from_store_row(row) for row in rows]
        records.sort(key=lambda r: (r.image_path, r.added_at or ""))
        return records

    def candidates_for_person(
        self,
        person_id: str,
        *,
        limit: int | None = None,
        min_similarity: float | None = None,
    ) -> list[SearchHit]:
        """Unassigned faces that look like this person (review candidates).

        Aggregates similarity to *each* face already assigned to the person
        and keeps the best score per candidate face. Nothing is assigned —
        the caller (or a human in the UI) decides. Sorted by score desc.
        """
        assigned = self.faces_of_person(person_id)  # raises if unknown
        assigned_ids = {face.face_id for face in assigned}
        count = int(limit) if limit is not None else int(self.config.default_limit)
        best: dict[str, SearchHit] = {}
        for face in assigned:
            for hit in self.similar_to_face(
                face.face_id,
                limit=max(count * 3, count),
                min_similarity=min_similarity,
            ):
                if hit.face_id in assigned_ids:
                    continue
                current = best.get(hit.face_id)
                if current is None or hit.score > current.score:
                    best[hit.face_id] = hit
        ranked = sorted(best.values(), key=lambda h: h.score, reverse=True)
        return ranked[:count]

    # -- grouping / clustering ---------------------------------------------------
    def suggest_face_groups(
        self,
        *,
        threshold: float | None = None,
        min_size: int = 1,
        limit: int | None = None,
        core_min_size: int | None = None,
    ) -> list[FaceCluster]:
        """Group unnamed faces into reviewed same-person suggestions.

        Delegates to the store's tuned grouping (cosine threshold, margin,
        centroid person suggestions). A face without a similar unnamed face
        becomes a cluster of size one, so every unassigned face can be
        reviewed. Pass ``min_size=2`` to return only repeated faces. Clusters
        carry a stable ``cluster_id`` (hash of member face ids) and are sorted
        largest-first, then by mean similarity — the order timeline UIs
        (Immich-style) usually want. Nothing is assigned automatically.

        ``core_min_size`` controls the DBSCAN-like density refinement step
        (default 3): only clusters with at least this many faces can attract
        ambiguous small clusters. Pass 1 to disable this refinement.
        """
        group_kwargs = {"threshold": threshold, "min_size": int(min_size)}
        if core_min_size is not None:
            group_kwargs["core_min_size"] = max(1, int(core_min_size))
        result = self._ensure_store().get_face_groups(**group_kwargs) or {}
        if result.get("error"):
            raise FaceServiceError(str(result["error"]))
        clusters = [FaceCluster.from_store_group(group) for group in (result.get("groups") or [])]
        clusters.sort(
            key=lambda c: (c.size, c.mean_similarity or 0.0), reverse=True
        )
        if limit is not None:
            clusters = clusters[: int(limit)]
        return clusters

    # Immich-style naming alias.
    cluster_unnamed_faces = suggest_face_groups

    def search_by_images(
        self,
        sources: Iterable[ImageSource],
        *,
        face_index: int = 0,
        limit: int | None = None,
        min_similarity: float | None = None,
        strict: bool = False,
    ) -> list[SearchHit]:
        """Search with several reference images; merge hits keeping max score.

        Useful for recognising a person "from other photos": pass a few
        portraits of the same person and get one ranked hit list. Sources
        without a detectable face are skipped unless ``strict=True``.
        """
        best: dict[str, SearchHit] = {}
        first_error: Exception | None = None
        seen_any = False
        for source in sources:
            seen_any = True
            try:
                hits = self.search_by_image(
                    source,
                    face_index=face_index,
                    limit=limit,
                    min_similarity=min_similarity,
                )
            except (NoFaceDetectedError, InvalidImageError) as exc:
                if strict:
                    raise
                first_error = first_error or exc
                continue
            for hit in hits:
                current = best.get(hit.face_id)
                if current is None or hit.score > current.score:
                    best[hit.face_id] = hit
        if not seen_any:
            raise ValueError("at least one reference image is required")
        if first_error is not None and not best:
            raise first_error
        ranked = sorted(best.values(), key=lambda h: h.score, reverse=True)
        return ranked[: int(limit)] if limit is not None else ranked

    @staticmethod
    def cluster_embeddings(
        embeddings: Sequence[Sequence[float]], *, threshold: float = 0.35
    ) -> list[EmbeddingCluster]:
        """Stateless greedy centroid clustering of embedding vectors.

        Vectors are normalised, then assigned in input order to the first
        cluster whose centroid has cosine similarity >= ``threshold``
        (default: the tuned Buffalo_L grouping threshold). Returns clusters
        sorted by size descending (then first index). Deterministic for a
        fixed input order. This lets callers cluster faces they obtained
        elsewhere (e.g. from their own pipeline) without an index.
        """
        vectors: list[list[float]] = []
        for vector in embeddings:
            values = [float(v) for v in vector]
            if not values or not all(math.isfinite(v) for v in values):
                raise ValueError("every embedding must be a non-empty finite vector")
            vectors.append(values)
        if not vectors:
            return []
        dim = len(vectors[0])
        if any(len(v) != dim for v in vectors):
            raise ValueError("all embeddings must have the same dimension")
        if not -1.0 <= float(threshold) <= 1.0:
            raise ValueError("threshold must be between -1.0 and 1.0")

        def normalised(values: Sequence[float]) -> list[float]:
            norm = math.sqrt(sum(v * v for v in values))
            return [v / norm for v in values] if norm > 0 else list(values)

        # cluster state: [indices, running sum vector]
        clusters: list[tuple[list[int], list[float]]] = []
        for index, vector in enumerate(vectors):
            unit = normalised(vector)
            placed = False
            for indices, total in clusters:
                centroid = normalised(total)
                similarity = sum(a * b for a, b in zip(unit, centroid))
                if similarity >= float(threshold):
                    indices.append(index)
                    for i, value in enumerate(unit):
                        total[i] += value
                    placed = True
                    break
            if not placed:
                clusters.append(([index], list(unit)))
        result = [EmbeddingCluster.from_indices(indices) for indices, _ in clusters]
        result.sort(key=lambda c: (-c.size, c.indices[0]))
        return result

    def assign_name(self, face_id: str, full_name: str, *, actor: str = "local-user") -> str:
        """Assign a display name to one face; returns the person id.

        A single token is stored as first name with an empty last name —
        the store validates the combination and this method raises
        :class:`FaceServiceError` if it refuses the assignment.
        """
        if self.get_face(face_id) is None:
            raise FaceNotFoundError(f"unknown face_id: {face_id}")
        parts = str(full_name).strip().split()
        if not parts:
            raise ValueError("full_name must not be empty")
        person_data = {
            "first_name": parts[0],
            "middle_names": " ".join(parts[1:-1]) if len(parts) > 2 else "",
            "last_name": parts[-1] if len(parts) > 1 else "",
        }
        person_id = self._ensure_store().assign_person_name(
            face_id, person_data, actor=actor
        )
        if not person_id:
            raise FaceServiceError(
                "name could not be assigned (the face may already be assigned; "
                "review it in the Face Search app first)"
            )
        return str(person_id)

    def remove_name(self, face_id: str, *, actor: str = "local-user") -> bool:
        """Remove the person name from a face."""
        return bool(self._ensure_store().remove_person_name(face_id, actor=actor))

    def delete_face(self, face_id: str) -> bool:
        """Delete one indexed face (the source image file is not touched)."""
        return bool(self._ensure_store().delete_face(face_id))

    def stats(self) -> dict[str, Any]:
        """Raw collection statistics from the store (faces/images/named/...)."""
        return dict(self._ensure_store().get_collection_stats() or {})

    def health(self) -> HealthStatus:
        """Cheap compatibility/health report for readiness endpoints."""
        store = self._ensure_store()
        stats = self.stats()
        pipeline: dict[str, Any] = {}
        status_fn = getattr(store, "get_embedding_pipeline_status", None)
        if callable(status_fn):
            try:
                pipeline = status_fn() or {}
            except Exception:  # noqa: BLE001 - health must not blow up on a broken index
                pipeline = {}
        ok = "error" not in stats and bool(pipeline.get("compatible", True))
        try:
            model = self.model_name or str(
                getattr(self._ensure_engine(), "primary_model", "") or ""
            ) or None
        except Exception:  # noqa: BLE001 - health reports, it must not raise
            model = None
        return HealthStatus(
            ok=ok,
            faces=int(stats.get("total_faces", 0) or 0),
            images=int(stats.get("unique_images", 0) or 0),
            model=model,
            pipeline_version=str(pipeline.get("stored_version") or pipeline.get("version") or "") or None,
            reindex_required=bool(pipeline.get("reindex_required", False)),
        )
