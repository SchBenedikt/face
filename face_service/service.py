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
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import FaceServiceConfig
from .errors import (
    FaceDeletionError as ServiceDeletionError,
    FaceNotFoundError,
    FaceServiceError,
    InvalidImageError,
    NoFaceDetectedError,
    PathNotAllowedError,
    UploadTooLargeError,
)
from face_core.detection_policy import (
    DetectionPolicy,
    detection_profile_summaries,
    get_detection_policy,
)
from face_core.detection_rescan_job import detection_rescan_jobs
from face_core.incremental_identity import IncrementalPolicy
from face_core.metadata_index import decode_cursor, encode_cursor, validate_iso_timestamp
from face_core.model_registry import MODEL_REGISTRY
from face_core.recognition_policy import normalise_profile
from face_core.thumbnail_cache import ThumbnailCache
from face_core.scrfd_detector import get_scrfd_detector
from .models import (
    EmbeddingCluster,
    FaceBox,
    FaceCluster,
    FaceRecord,
    HealthStatus,
    IndexResult,
    PersonRecord,
    SearchHit,
    SearchPage,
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
        self._detection_policy: DetectionPolicy | None = None
        # The HTTP service shares one FaceService across request threads;
        # lazy engine/store creation must not race (ChromaDB client cache).
        self._init_lock = threading.Lock()
        self._thumb_cache: ThumbnailCache | None = None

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

    # -- detection capabilities / configuration --------------------------------
    def configure_detection(
        self,
        *,
        profile: str | None = None,
        detector_backend: str | None = None,
        **overrides: Any,
    ) -> dict[str, Any]:
        """Set a per-service detection policy (does not rewrite settings.json)."""
        if profile is not None:
            base = get_detection_policy(normalise_profile(profile))
        elif self._detection_policy is not None:
            base = self._detection_policy
        else:
            from face_core.settings_store import active_detection_policy

            base = active_detection_policy()
        alias_map = {
            "confidence": "min_confidence",
            "min_confidence": "min_confidence",
            "min_face_size": "min_face_size",
            "detector_input_size": "detector_input_size",
            "tile_size": "tile_size",
            "tile_overlap": "tile_overlap",
            "tiling": "tiling",
            "min_tiled_image": "min_tiled_image",
            "scales": "scales",
            "upscale": "upscale",
            "max_passes": "max_passes",
            "time_budget_ms": "time_budget_ms",
            "secondary_mode": "secondary_mode",
            "secondary_backend": "secondary_backend",
            "enhance": "enhance",
            "fallback_detectors": "fallback_detectors",
        }
        changes = {}
        for key, value in overrides.items():
            if value is None:
                continue
            if key not in alias_map:
                raise ValueError(f"unsupported detection option: {key}")
            changes[alias_map[key]] = value
        policy = base.with_overrides(**changes)
        if profile is not None:
            policy = DetectionPolicy.from_dict({**policy.to_dict(), "profile": normalise_profile(profile)})
        engine = self._ensure_engine()
        setter = getattr(engine, "set_detection_policy", None)
        if callable(setter):
            setter(policy)
        else:
            setattr(engine, "detection_policy", policy)
        if detector_backend:
            backend_setter = getattr(engine, "set_detector_backend", None)
            if callable(backend_setter):
                backend_setter(str(detector_backend))
            else:
                engine.detection_backends = [str(detector_backend).lower()]
        self._detection_policy = policy
        return policy.to_dict()

    def detection_capabilities(self) -> dict[str, Any]:
        """Describe supported detectors, policies, models and vector spaces."""
        engine = self._engine
        current_policy = self._detection_policy
        if current_policy is None:
            if engine is not None and getattr(engine, "detection_policy", None) is not None:
                current_policy = engine.detection_policy
            else:
                from face_core.settings_store import active_detection_policy

                current_policy = active_detection_policy()
        try:
            scrfd_status = get_scrfd_detector().status()
        except Exception as exc:  # noqa: BLE001
            scrfd_status = {"available": False, "backend": "scrfd", "error": str(exc)}
        models = {}
        for model_id, spec in MODEL_REGISTRY.items():
            models[model_id] = {
                "model_id": model_id,
                "display_name": spec.display_name,
                "embedding_dimension": spec.embedding_dimension,
                "input_size": list(spec.input_size),
                "similarity_threshold": spec.similarity_threshold,
                "grouping_threshold": spec.grouping_threshold,
                "ui_selectable": spec.ui_selectable,
                "alignment": spec.alignment,
                "license": spec.license,
                "source": spec.source,
                "notes": spec.notes,
            }
        return {
            "profiles": detection_profile_summaries(),
            "current_policy": current_policy.to_dict(),
            "detectors": {
                "deepface_backends": [
                    "retinaface", "mtcnn", "opencv", "yunet",
                    "centerface", "ssd",
                ],
                "scrfd": scrfd_status,
                "fallback": ["face_recognition_dlib", "opencv_haar"],
            },
            "models": models,
            "embedding_spaces": {
                model_id: int(spec.embedding_dimension)
                for model_id, spec in MODEL_REGISTRY.items()
            },
            "states": {
                "detection": ["detected"],
                "alignment": ["aligned", "unknown", "unavailable"],
                "embedding_status": ["embedded", "low_quality", "unavailable"],
                "recognition_state": [
                    "unassigned", "low_quality_embedding",
                    "recognition_unavailable", "manually_confirmed",
                ],
            },
            "notes": [
                "Similarity scores are ranking signals, not identity probabilities.",
                "Invalid embeddings are never stored in the vector index.",
                "SCRFD weights are not bundled; configure FACE_SCRFD_MODEL_PATH.",
                "Only models listed above are supported and tested.",
            ],
        }

    def detect_faces_detailed(
        self,
        source: ImageSource,
        *,
        include_embeddings: bool = False,
    ) -> dict[str, Any]:
        """Return boxes, landmarks, quality/state diagnostics and optional vectors."""
        import numpy as np

        array = self._load_array(source)
        height, width = (
            int(array.shape[0]), int(array.shape[1])
            if hasattr(array, "shape") else (0, 0)
        )
        engine = self._ensure_engine()
        diagnostics: dict[str, Any] = {}
        detailed = getattr(engine, "detect_faces_detailed", None)
        if callable(detailed):
            try:
                found, diagnostics = detailed(array, policy=self._detection_policy)
            except TypeError:
                found, diagnostics = detailed(array)
            detections = [
                {
                    "location": item.location,
                    "confidence": item.confidence,
                    "landmarks": item.landmarks,
                    "backend": item.backend,
                }
                for item in found
            ]
        else:
            scorer = getattr(engine, "detect_faces_with_scores", None)
            if callable(scorer):
                raw = scorer(array) or []
            else:
                raw = [(loc, None) for loc in (engine.detect_faces(array) or [])]
            detections = [
                {"location": loc, "confidence": conf, "landmarks": None, "backend": None}
                for loc, conf in raw
            ]
        from face_core.face_quality import assess_face_quality

        faces = []
        for detection in detections:
            box = FaceBox.parse(detection.get("location"))
            if box is None:
                continue
            location = box.to_tuple()
            crop = None
            try:
                crop = engine.get_face_crop(array, location)
            except Exception:  # noqa: BLE001
                crop = None
            quality = assess_face_quality(
                crop,
                detection_confidence=detection.get("confidence"),
                face_box_size=(box.right - box.left, box.bottom - box.top),
            )
            embedding = None
            embedding_status = "not_computed"
            embedding_trust = "unknown"
            recognition_state = "unassigned"
            if include_embeddings:
                try:
                    embedding = engine.extract_face_embedding(array, location)
                except Exception:  # noqa: BLE001
                    embedding = None
                if embedding is not None:
                    vector = np.asarray(embedding, dtype=np.float32).ravel()
                    if vector.size == 0 or not np.all(np.isfinite(vector)):
                        embedding = None
                if embedding is None:
                    embedding_status = "unavailable"
                    embedding_trust = "none"
                    recognition_state = "recognition_unavailable"
                elif float(quality.get("quality_score", 0.0)) < 0.30:
                    embedding_status = "low_quality"
                    embedding_trust = "low"
                    recognition_state = "low_quality_embedding"
                else:
                    embedding_status = "embedded"
                    embedding_trust = "normal"
            face_payload: dict[str, Any] = {
                "box": box.to_dict(),
                "location": list(location),
                "landmarks": detection.get("landmarks"),
                "detection_confidence": detection.get("confidence"),
                "detector_backend": detection.get("backend"),
                "detection_state": "detected",
                "alignment_state": "aligned" if crop is not None else "unavailable",
                "embedding_status": embedding_status,
                "embedding_trust": embedding_trust,
                "recognition_state": recognition_state,
                "detected_but_unrecognized": bool(include_embeddings and embedding is None),
                "quality_score": float(quality.get("quality_score", 0.0)),
                "quality_flags": ",".join(quality.get("flags") or []),
                "quality": quality,
                "manual_confirmed": False,
            }
            if include_embeddings and embedding is not None:
                face_payload["embedding"] = [float(value) for value in np.asarray(embedding).ravel()]
            faces.append(face_payload)
        return {
            "width": width,
            "height": height,
            "faces": faces,
            "diagnostics": diagnostics,
        }

    # -- missed-face rescan / selective reprocessing -----------------------------
    def start_detection_rescan(
        self,
        *,
        paths: list[str | Path] | None = None,
        preview: bool = True,
        apply: bool = False,
        limit: int | None = None,
        resume: bool = False,
    ) -> dict[str, Any]:
        """Start (or reuse) the background missed-face recovery job."""
        checked_paths = (
            [str(self._check_path_allowed(path)) for path in paths]
            if paths
            else None
        )
        job = detection_rescan_jobs.start(
            self._ensure_store(),
            self._ensure_engine(),
            paths=checked_paths,
            preview=preview,
            apply=apply,
            limit=limit,
            resume=resume,
        )
        if job is None:
            raise FaceServiceError("a detection rescan job is already running")
        return job.status()

    def detection_rescan_status(self) -> dict[str, Any]:
        return detection_rescan_jobs.status(self._ensure_store())

    def cancel_detection_rescan(self) -> bool:
        return detection_rescan_jobs.cancel(self._ensure_store())

    def wait_detection_rescan(self, timeout: float | None = None) -> dict[str, Any]:
        job = detection_rescan_jobs.get(self._ensure_store())
        if job is not None:
            return job.wait(timeout)
        return self.detection_rescan_status()

    def reprocess_images(
        self,
        paths: list[str | Path],
        *,
        preview: bool = True,
        apply: bool = False,
    ) -> dict[str, Any]:
        return self.start_detection_rescan(
            paths=list(paths), preview=preview, apply=apply
        )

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

    # -- path authorization -----------------------------------------------------
    def _check_path_allowed(self, path: str | Path) -> Path:
        """Resolve ``path`` and reject it when outside configured roots.

        With no configured roots (the default for local use) every path is
        accepted. When ``FACE_SERVICE_ALLOWED_ROOTS`` is set, only files and
        directories below those roots may be indexed or rescanned.
        """
        resolved = Path(path).expanduser().resolve()
        roots = tuple(self.config.allowed_roots or ())
        if not roots:
            return resolved
        for root in roots:
            try:
                resolved.relative_to(Path(root).expanduser().resolve())
                return resolved
            except ValueError:
                continue
        raise PathNotAllowedError(
            f"path is outside the configured allowed roots: {resolved}",
            details={"roots": [str(Path(root).expanduser().resolve()) for root in roots]},
        )

    # -- indexing -------------------------------------------------------------
    def index_image(self, image_path: str | Path) -> IndexResult:
        """Detect faces in one image file and store their embeddings.

        Re-indexing the same path replaces its previous rows (stable face
        ids). A valid image without faces removes its old rows. On a
        processing error existing rows are preserved and ``error`` is set.
        """
        path = self._check_path_allowed(image_path)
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
        store = self._ensure_store()
        diagnostics = result.get("detection_diagnostics")
        if not faces:
            store.delete_faces_by_image_path(image_path_str)
            return IndexResult(
                image_path_str, faces_detected=detected, faces_indexed=0,
                detection_diagnostics=diagnostics,
            )
        # Preserve manual labels attached to metadata-only detections before
        # new embedded rows replace them.
        preserved_sidecar: dict[str, dict[str, Any]] = {}
        sidecar_store = getattr(store, "detected_face_store", None)
        if sidecar_store is not None:
            try:
                for row in sidecar_store.get_faces_for_image(image_path_str):
                    preserved_sidecar[str(row.get("face_id") or "")] = dict(row.get("metadata") or {})
            except Exception:  # noqa: BLE001 - optional preservation
                preserved_sidecar = {}
        face_ids: list[str] = []
        embeddings: list[Any] = []
        metadatas: list[dict[str, Any]] = []
        unembedded: list[dict[str, Any]] = []
        for face in faces:
            location = face.get("location")
            box = FaceBox.parse(location)
            location_str = (
                f"{box.top},{box.right},{box.bottom},{box.left}"
                if box is not None
                else str(location)
            )
            face_id = str(face["face_id"])
            if face.get("embedding") is None:
                face_copy = dict(face)
                face_copy["face_id"] = face_id
                face_copy["location"] = location_str
                unembedded.append(face_copy)
                continue
            metadata = {
                "image_path": image_path_str,
                "location": location_str,
                "face_id": face_id,
            }
            for field in (
                "detection_confidence", "quality_score", "quality_flags",
                "detection_backend", "detection_state", "alignment_state",
                "embedding_status", "embedding_trust", "recognition_state",
                "detected_but_unrecognized", "manual_confirmed", "landmarks",
                "processing_errors",
            ):
                if face.get(field) is not None:
                    metadata[field] = face[field]
            previous = preserved_sidecar.get(face_id)
            if previous:
                for field in (
                    "person_id", "first_name", "middle_names", "last_name",
                    "full_name", "birth_date", "birth_place", "notes",
                    "name_assigned_at", "assignment_history",
                ):
                    if previous.get(field) and not metadata.get(field):
                        metadata[field] = previous[field]
            face_ids.append(face_id)
            embeddings.append(face["embedding"])
            metadatas.append(metadata)
        indexed = 0
        if face_ids:
            added = store.add_face_embeddings_batch(face_ids, embeddings, metadatas)
            indexed = int(added) if isinstance(added, int) else len(face_ids)
        # Replace metadata-only detections with the current result.
        if sidecar_store is not None:
            sidecar_store.delete_faces_by_image_path(image_path_str)
            if unembedded:
                store.store_detected_faces(image_path_str, unembedded)
        return IndexResult(
            image_path_str,
            faces_detected=detected,
            faces_indexed=indexed,
            faces_unembedded=len(unembedded),
            detection_diagnostics=diagnostics,
        )

    def index_images(self, image_paths: Iterable[str | Path]) -> list[IndexResult]:
        """Index several image files sequentially (one result per input)."""
        return [self.index_image(path) for path in image_paths]

    def index_directory(self, directory: str | Path, *, recursive: bool = True) -> list[IndexResult]:
        """Index every image file directly in (or below) ``directory``."""
        root = self._check_path_allowed(directory)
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
            raise UploadTooLargeError(
                f"image exceeds {self.config.max_image_bytes} bytes limit",
                details={"max_image_bytes": int(self.config.max_image_bytes)},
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

    def detect_faces_with_embeddings(
        self,
        source: ImageSource,
        *,
        include_embeddings: bool = True,
        min_score: float | None = None,
    ) -> dict[str, Any]:
        """Detect faces and optionally return boxes plus raw embeddings.

        This method exists for machine-learning service adapters (for example
        the Immich-compatible ``/predict`` endpoint) where the calling server
        does its own matching and therefore needs the vectors. The regular
        search and listing APIs never return embeddings. Detection-only calls
        skip embedding extraction; ``min_score`` filters by the detector
        confidence score (clamped to 0..1; missing confidence counts as 1.0).
        The built-in engine reports 0.0 for its opt-in uncalibrated fallback
        detectors, so they are filtered when a minimum score is set.
        """
        import numpy as np

        score_floor = None
        if min_score is not None:
            score_floor = float(min_score)
            if not math.isfinite(score_floor):
                raise ValueError("min_score must be a finite number")
            score_floor = max(0.0, min(1.0, score_floor))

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
            score = 1.0
            if confidence is not None:
                try:
                    candidate = float(confidence)
                    if math.isfinite(candidate):
                        score = max(0.0, min(1.0, candidate))
                except (TypeError, ValueError):
                    score = 1.0
            if score_floor is not None and score < score_floor:
                continue
            face_payload: dict[str, Any] = {"box": box, "score": score}
            if include_embeddings:
                embedding = engine.extract_face_embedding(array, box.to_tuple())
                if embedding is None:
                    continue
                vector = np.asarray(embedding, dtype=np.float32).ravel()
                if vector.size == 0 or not np.all(np.isfinite(vector)):
                    continue
                face_payload["embedding"] = [float(value) for value in vector]
            faces.append(face_payload)
        return {"width": width, "height": height, "faces": faces}

    def search_by_image(
        self,
        source: ImageSource,
        *,
        face_index: int = 0,
        limit: int | None = None,
        min_similarity: float | None = None,
        offset: int = 0,
    ) -> list[SearchHit]:
        """Find indexed faces similar to face ``face_index`` of an image."""
        return list(
            self.search_by_image_page(
                source,
                face_index=face_index,
                limit=limit,
                min_similarity=min_similarity,
                offset=offset,
            ).hits
        )

    def search_by_image_page(
        self,
        source: ImageSource,
        *,
        face_index: int = 0,
        limit: int | None = None,
        min_similarity: float | None = None,
        offset: int = 0,
        max_candidates: int = 500,
    ) -> SearchPage:
        """Search by image face and return hits plus completeness metadata."""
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
        return self.search_by_embedding_page(
            embedding,
            limit=limit,
            min_similarity=min_similarity,
            offset=offset,
            max_candidates=max_candidates,
        )

    def search_by_embedding(
        self,
        embedding: Any,
        *,
        limit: int | None = None,
        min_similarity: float | None = None,
        offset: int = 0,
    ) -> list[SearchHit]:
        """Search by a raw embedding vector (must belong to the bundled pipeline)."""
        return list(
            self.search_by_embedding_page(
                embedding, limit=limit, min_similarity=min_similarity, offset=offset
            ).hits
        )

    def search_by_embedding_page(
        self,
        embedding: Any,
        *,
        limit: int | None = None,
        min_similarity: float | None = None,
        offset: int = 0,
        max_candidates: int = 500,
    ) -> SearchPage:
        """Search by embedding with offset/limit and completeness metadata."""
        threshold = self.config.similarity_threshold if min_similarity is None else float(min_similarity)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("min_similarity must be between 0.0 and 1.0")
        count = int(limit) if limit is not None else int(self.config.default_limit)
        if count < 1:
            raise ValueError("limit must be at least 1")
        offset = int(offset)
        if offset < 0:
            raise ValueError("offset must be >= 0")
        store = self._ensure_store()
        page_fn = getattr(store, "search_similar_faces_page", None)
        if callable(page_fn):
            page = page_fn(
                embedding,
                n_results=count,
                min_similarity=threshold,
                offset=offset,
                max_candidates=max(1, int(max_candidates)),
            ) or {}
            hits = [SearchHit.from_store_row(row) for row in (page.get("faces") or [])]
            hits.sort(key=lambda hit: hit.score, reverse=True)
            return SearchPage(
                hits=tuple(hits),
                offset=offset,
                limit=count,
                has_more=bool(page.get("has_more", False)),
                complete=bool(page.get("complete", False)),
                candidate_cap_reached=bool(page.get("candidate_cap_reached", False)),
                scanned_candidates=int(page.get("scanned_candidates") or 0),
                collection_size=int(page.get("collection_size") or 0),
                error=page.get("error"),
            )
        # Backward compatibility for custom stores without page support.
        rows = store.search_similar_faces(
            embedding, n_results=offset + count + 1, min_similarity=threshold
        ) or []
        hits = [SearchHit.from_store_row(row) for row in rows]
        hits.sort(key=lambda hit: hit.score, reverse=True)
        page_hits = hits[offset: offset + count]
        return SearchPage(
            hits=tuple(page_hits),
            offset=offset,
            limit=count,
            has_more=len(hits) > offset + count,
            complete=False,
            scanned_candidates=len(hits),
            collection_size=0,
        )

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
        person_id: str | None = None,
        image_path: str | None = None,
        unnamed: bool | None = None,
        include_hidden: bool = False,
    ) -> list[FaceRecord]:
        """List indexed faces (metadata only).

        ``sort_by`` is one of ``added_at``, ``image_path``, ``person_name``
        or ``face_id`` (``None`` preserves store order). Sorting happens
        before offset/limit slicing, so paged clients get stable pages. The
        optional filters narrow by person, media file or named/unnamed state.
        """
        return list(
            self.list_faces_page(
                limit=limit,
                offset=offset,
                sort_by=sort_by,
                descending=descending,
                person_id=person_id,
                image_path=image_path,
                unnamed=unnamed,
                include_hidden=include_hidden,
            )["faces"]
        )

    def list_faces_page(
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
        """One page of faces plus ``total``, ``has_more`` and ``next_cursor``."""
        if sort_by not in (None, "added_at", "image_path", "person_name", "face_id"):
            raise ValueError(f"unsupported sort_by: {sort_by!r}")
        limit = int(limit)
        offset = int(offset)
        if limit < 1 or offset < 0:
            raise ValueError("limit must be >= 1 and offset must be >= 0")
        store = self._ensure_store()
        page_fn = getattr(store, "get_faces_sorted_page", None)
        if callable(page_fn):
            kwargs = {
                "limit": limit,
                "offset": offset,
                "sort_by": sort_by,
                "descending": bool(descending),
                "person_id": person_id,
                "image_path": image_path,
                "unnamed": unnamed,
                "include_hidden": bool(include_hidden),
            }
            if after is not None and str(after).strip():
                kwargs["after"] = str(after).strip()
            try:
                result = page_fn(**kwargs) or {}
            except TypeError:
                if "after" in kwargs:
                    raise ValueError("cursor pagination is not supported by this store")
                raise
            records = [FaceRecord.from_store_row(row) for row in (result.get("faces") or [])]
            return {
                "faces": records,
                "total": int(result.get("total") or len(records)),
                "offset": offset,
                "limit": limit,
                "has_more": bool(result.get("has_more", False)),
                "sort_by": sort_by,
                "descending": bool(descending),
                "next_cursor": result.get("next_cursor"),
            }
        # Fallback for custom stores that only implement get_all_faces_metadata.
        rows = store.get_all_faces_metadata() or []
        records = [FaceRecord.from_store_row(row) for row in rows]
        if person_id is not None:
            records = [r for r in records if r.person_id == str(person_id)]
        if image_path is not None:
            records = [r for r in records if r.image_path == str(image_path)]
        if unnamed is True:
            records = [r for r in records if not r.person_id]
        elif unnamed is False:
            records = [r for r in records if r.person_id]
        effective_sort = sort_by or "face_id"
        if sort_by is not None:
            records.sort(
                key=lambda r: (getattr(r, sort_by) or "", r.face_id),
                reverse=bool(descending),
            )
        elif after is not None and str(after).strip():
            records.sort(key=lambda r: r.face_id, reverse=bool(descending))
        total = len(records)
        next_cursor = None
        if after is not None and str(after).strip():
            values = decode_cursor(str(after).strip())
            if len(values) != 2:
                raise ValueError("after must be a cursor returned by this endpoint")
            boundary = (str(values[0]), str(values[1]))
            kept = []
            for record in records:
                key = (getattr(record, effective_sort) or "", record.face_id)
                if descending and not key < boundary:
                    continue
                if not descending and not key > boundary:
                    continue
                kept.append(record)
            page = kept[offset: offset + limit]
            has_more = offset + len(page) < len(kept)
            if has_more and page:
                last = page[-1]
                next_cursor = encode_cursor([
                    (getattr(last, effective_sort) or ""), last.face_id
                ])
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
        page = records[offset: offset + limit]
        return {
            "faces": page,
            "total": total,
            "offset": offset,
            "limit": limit,
            "has_more": offset + len(page) < total,
            "sort_by": sort_by,
            "descending": bool(descending),
            "next_cursor": next_cursor,
        }

    # -- persons ---------------------------------------------------------------
    def _person_rows(self, *, include_hidden: bool = False) -> list[dict[str, Any]]:
        store = self._ensure_store()
        directory_fn = getattr(store, "get_person_directory", None)
        if callable(directory_fn):
            try:
                rows = directory_fn(include_hidden=include_hidden) or []
            except TypeError:
                rows = directory_fn() or []
                if not include_hidden:
                    rows = [row for row in rows if not row.get("hidden")]
            return rows
        rows = store.get_all_persons() or []
        if include_hidden:
            return rows
        return [row for row in rows if not row.get("hidden")]

    def list_persons_page(
        self,
        *,
        query: str | None = None,
        limit: int | None = None,
        offset: int = 0,
        sort: str = "name",
        include_hidden: bool = False,
        after: str | None = None,
    ) -> dict[str, Any]:
        """One page of named people with ``total``, ``has_more`` and ``next_cursor``."""
        if sort not in {"name", "face_count"}:
            raise ValueError("sort must be 'name' or 'face_count'")
        if limit is not None and int(limit) < 1:
            raise ValueError("limit must be at least 1")
        offset = int(offset)
        if offset < 0:
            raise ValueError("offset must be >= 0")
        after_key: tuple[str, ...] | None = None
        if after is not None and str(after).strip():
            values = decode_cursor(str(after).strip())
            if len(values) != (3 if sort == "face_count" else 2):
                raise ValueError("after must be a cursor returned by this endpoint")
            after_key = tuple(str(value) for value in values)
        rows = self._person_rows(include_hidden=include_hidden)
        if query is not None and str(query).strip():
            term = str(query).strip().casefold()
            rows = [
                row for row in rows
                if term in str(row.get("full_name") or "").casefold()
                or term in str(row.get("first_name") or "").casefold()
                or term in str(row.get("last_name") or "").casefold()
            ]
        persons = [PersonRecord.from_store_row(row) for row in rows]
        if sort == "face_count":
            persons.sort(key=lambda p: (-p.face_count, p.full_name.casefold(), p.person_id))
        else:
            persons.sort(key=lambda p: (p.full_name.casefold(), p.person_id))
        total = len(persons)

        def _person_key(person: PersonRecord) -> list[str]:
            if sort == "face_count":
                return [
                    f"{(1_000_000_000 - int(person.face_count)):012d}",
                    person.full_name.casefold(),
                    person.person_id,
                ]
            return [person.full_name.casefold(), person.person_id]

        if after_key is not None:
            persons = [person for person in persons if tuple(_person_key(person)) > after_key]
        remaining = len(persons)
        if limit is not None:
            page = persons[offset: offset + int(limit)]
        else:
            page = persons[offset:]
        has_more = offset + len(page) < remaining
        next_cursor = encode_cursor(_person_key(page[-1])) if (has_more and page) else None
        return {
            "persons": page,
            "total": total,
            "offset": offset,
            "limit": int(limit) if limit is not None else None,
            "has_more": has_more,
            "next_cursor": next_cursor,
        }

    def list_persons(
        self,
        *,
        query: str | None = None,
        limit: int | None = None,
        offset: int = 0,
        sort: str = "name",
        include_hidden: bool = False,
    ) -> list[PersonRecord]:
        """All named persons, sorted by display name (case-insensitive)."""
        return list(
            self.list_persons_page(
                query=query,
                limit=limit,
                offset=offset,
                sort=sort,
                include_hidden=include_hidden,
            )["persons"]
        )

    def get_person(self, person_id: str) -> PersonRecord | None:
        """Return one person by id, or ``None`` if unknown."""
        store = self._ensure_store()
        getter = getattr(store, "get_person_by_id", None)
        if callable(getter):
            try:
                row = getter(str(person_id))
            except Exception:  # noqa: BLE001 - fall back to the directory scan
                row = None
            if row is not None:
                return PersonRecord.from_store_row(row)
            # The built-in store answers targeted lookups completely; custom
            # stores without a real index fall back to the list scan below.
            if getattr(store, "collection", None) is not None:
                return None
        for person in self.list_persons(include_hidden=True):
            if person.person_id == str(person_id):
                return person
        return None

    def faces_of_person(self, person_id: str) -> list[FaceRecord]:
        """All faces assigned to a person, sorted by image path then time.

        Raises:
            FaceNotFoundError: if the person id is unknown.
        """
        rows = self._ensure_store().get_faces_by_person_id(str(person_id)) or []
        records = [FaceRecord.from_store_row(row) for row in rows]
        if not records and self.get_person(person_id) is None:
            raise FaceNotFoundError(f"unknown person_id: {person_id}")
        records.sort(key=lambda r: (r.image_path, r.added_at or ""))
        return records

    def person_with_faces(self, person_id: str) -> tuple[PersonRecord, list[FaceRecord]]:
        """Return one person and their faces with a single faces lookup."""
        person = self.get_person(person_id)
        if person is None:
            raise FaceNotFoundError(f"unknown person_id: {person_id}")
        rows = self._ensure_store().get_faces_by_person_id(str(person_id)) or []
        records = [FaceRecord.from_store_row(row) for row in rows]
        records.sort(key=lambda r: (r.image_path, r.added_at or ""))
        return person, records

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

        Uses the person's multi-prototype profile and the best score per
        candidate face (sorted by score desc). Nothing is assigned — the
        caller (or a human in the UI) decides.
        """
        if self.get_person(person_id) is None:
            raise FaceNotFoundError(f"unknown person_id: {person_id}")
        count = int(limit) if limit is not None else int(self.config.default_limit)
        store = self._ensure_store()
        candidate_fn = getattr(store, "candidate_hits_for_person", None)
        if callable(candidate_fn):
            rows = candidate_fn(
                str(person_id), limit=count, min_similarity=min_similarity
            ) or []
            hits = [SearchHit.from_store_row(row) for row in rows]
            hits.sort(key=lambda hit: hit.score, reverse=True)
            return hits[:count]
        # Backward-compatible per-face aggregation for custom stores.
        assigned = self.faces_of_person(person_id)
        assigned_ids = {face.face_id for face in assigned}
        best: dict[str, SearchHit] = {}
        for face in assigned:
            for hit in self.similar_to_face(
                face.face_id,
                limit=max(count * 3, count),
                min_similarity=min_similarity,
            ):
                if hit.face_id in assigned_ids or hit.person_id:
                    continue
                current = best.get(hit.face_id)
                if current is None or hit.score > current.score:
                    best[hit.face_id] = hit
        ranked = sorted(best.values(), key=lambda h: h.score, reverse=True)
        return ranked[:count]

    # -- person management: rename, merge, split, hide, stats, media ----------
    def update_person(
        self,
        person_id: str,
        updates: dict[str, Any] | None = None,
        *,
        actor: str = "local-user",
        **fields: Any,
    ) -> PersonRecord:
        """Rename a person or update profile fields (birth date, notes, ...)."""
        if self.get_person(person_id) is None:
            raise FaceNotFoundError(f"unknown person_id: {person_id}")
        payload = dict(updates or {})
        payload.update({key: value for key, value in fields.items() if value is not None})
        allowed_fields = (
            "full_name", "first_name", "middle_names", "last_name",
            "birth_date", "birth_place", "notes",
        )
        for key, value in payload.items():
            if key in allowed_fields and value is not None and not isinstance(value, (str, int, float)):
                raise ValueError(f"{key} must be a string")
        if not any(
            key in payload and payload[key] is not None
            and str(payload[key]).strip() for key in allowed_fields
        ):
            raise ValueError("No supported metadata fields supplied.")
        parts_supplied = any(
            str(payload.get(key) or "").strip()
            for key in ("first_name", "middle_names", "last_name")
        )
        if (
            "full_name" in payload
            and payload["full_name"] is not None
            and not str(payload["full_name"]).strip()
            and not parts_supplied
        ):
            raise ValueError("full_name must not be empty")
        store = self._ensure_store()
        updater = getattr(store, "update_person_metadata", None)
        if callable(updater):
            result = updater(str(person_id), payload, actor=actor) or {}
            if not result.get("success"):
                raise FaceServiceError(str(result.get("error") or "person update failed"))
        else:
            allowed = {
                "first_name", "middle_names", "last_name", "full_name",
                "birth_date", "birth_place", "notes",
            }
            clean = {
                key: str(value).strip()
                for key, value in payload.items()
                if key in allowed and value is not None
            }
            if not clean:
                raise ValueError("No supported metadata fields supplied.")
            parts_supplied = any(
                key in clean for key in ("first_name", "middle_names", "last_name")
            )
            if "full_name" in clean and not parts_supplied:
                parts = clean["full_name"].split()
                if not parts:
                    raise ValueError("full_name must not be empty")
                clean.update({
                    "first_name": parts[0],
                    "middle_names": " ".join(parts[1:-1]) if len(parts) > 2 else "",
                    "last_name": parts[-1] if len(parts) > 1 else "",
                })
            updated = 0
            for face in self.faces_of_person(person_id):
                if store.update_face_metadata(face.face_id, clean):
                    updated += 1
            if not updated:
                raise FaceServiceError("person update failed")
        person = self.get_person(person_id)
        if person is None:
            raise FaceNotFoundError(f"unknown person_id: {person_id}")
        return person

    def merge_persons(
        self,
        source_person_id: str,
        target_person_id: str,
        *,
        actor: str = "local-user",
    ) -> dict[str, Any]:
        """Merge one named person into another (every face takes the target)."""
        if str(source_person_id).strip() == str(target_person_id).strip():
            raise ValueError("source_person_id and target_person_id must be different")
        if self.get_person(source_person_id) is None:
            raise FaceNotFoundError(f"unknown person_id: {source_person_id}")
        if self.get_person(target_person_id) is None:
            raise FaceNotFoundError(f"unknown person_id: {target_person_id}")
        merger = getattr(self._ensure_store(), "merge_persons", None)
        if not callable(merger):
            raise FaceServiceError("person merge is not supported by this store")
        result = merger(str(source_person_id), str(target_person_id), actor=actor) or {}
        if not result.get("success"):
            raise FaceServiceError(str(result.get("error") or "person merge failed"))
        return result

    def undo_person_merge(
        self,
        source_person_id: str,
        target_person_id: str,
        merged_at: str,
        *,
        actor: str = "local-user",
    ) -> dict[str, Any]:
        """Undo a merge when it is still the latest edit on its faces."""
        undo = getattr(self._ensure_store(), "undo_person_merge", None)
        if not callable(undo):
            raise FaceServiceError("person merge undo is not supported by this store")
        result = undo(
            str(source_person_id), str(target_person_id), str(merged_at), actor=actor
        ) or {}
        if not result.get("success"):
            raise FaceServiceError(str(result.get("error") or "undo merge failed"))
        return result

    def split_person_faces(
        self,
        person_id: str,
        face_ids: Sequence[str],
        *,
        actor: str = "local-user",
    ) -> dict[str, Any]:
        """Separate incorrectly assigned faces from a person (unassign them)."""
        if self.get_person(person_id) is None:
            raise FaceNotFoundError(f"unknown person_id: {person_id}")
        cleaned = [str(face_id).strip() for face_id in face_ids if str(face_id).strip()]
        if not cleaned:
            raise ValueError("face_ids must contain at least one face id")
        assigned_ids = {face.face_id for face in self.faces_of_person(person_id)}
        store = self._ensure_store()
        removed: list[str] = []
        skipped: list[str] = []
        for face_id in cleaned:
            if face_id not in assigned_ids:
                skipped.append(face_id)
                continue
            if store.remove_person_name(face_id, actor=actor):
                removed.append(face_id)
            else:
                skipped.append(face_id)
        return {
            "success": bool(removed),
            "person_id": str(person_id),
            "removed_face_ids": removed,
            "skipped_face_ids": skipped,
        }

    def _set_person_hidden(self, person_id: str, hidden: bool, actor: str) -> PersonRecord:
        if self.get_person(person_id) is None:
            raise FaceNotFoundError(f"unknown person_id: {person_id}")
        setter = getattr(self._ensure_store(), "set_person_hidden", None)
        if not callable(setter):
            raise FaceServiceError("hiding people is not supported by this store")
        result = setter(str(person_id), bool(hidden), actor=actor) or {}
        if not result.get("success"):
            raise FaceServiceError(
                str(result.get("error") or "could not update person visibility")
            )
        person = self.get_person(person_id)
        if person is None:
            raise FaceNotFoundError(f"unknown person_id: {person_id}")
        return person

    def hide_person(self, person_id: str, *, actor: str = "local-user") -> PersonRecord:
        """Hide a person in default listings; nothing is deleted."""
        return self._set_person_hidden(person_id, True, actor)

    def restore_person(self, person_id: str, *, actor: str = "local-user") -> PersonRecord:
        """Undo :meth:`hide_person`."""
        return self._set_person_hidden(person_id, False, actor)

    def person_stats(self, person_id: str) -> dict[str, Any]:
        """Counters and dates for one person (no embeddings or pixels)."""
        person, faces = self.person_with_faces(person_id)
        images = {face.image_path for face in faces if face.image_path}
        added = sorted(face.added_at for face in faces if face.added_at)
        qualities = [
            float(face.quality_score) for face in faces if face.quality_score is not None
        ]
        states: dict[str, int] = {}
        for face in faces:
            state = face.recognition_state or "unknown"
            states[state] = states.get(state, 0) + 1
        return {
            "person_id": person.person_id,
            "full_name": person.full_name,
            "hidden": person.hidden,
            "face_count": len(faces),
            "image_count": len(images),
            "first_seen": added[0] if added else None,
            "last_seen": added[-1] if added else None,
            "average_quality": round(sum(qualities) / len(qualities), 4) if qualities else None,
            "recognition_states": states,
        }

    @staticmethod
    def _people_summary(faces: list[FaceRecord]) -> list[dict[str, Any]]:
        people: dict[str, dict[str, Any]] = {}
        for face in faces:
            if not face.person_id:
                continue
            entry = people.setdefault(
                face.person_id,
                {
                    "person_id": face.person_id,
                    "full_name": face.person_name or "Unknown person",
                    "face_count": 0,
                },
            )
            entry["face_count"] += 1
        return sorted(
            people.values(), key=lambda item: (item["full_name"].casefold(), item["person_id"])
        )

    def thumbnail_cache(self) -> ThumbnailCache:
        cache = self._thumb_cache
        if cache is None:
            with self._init_lock:
                if self._thumb_cache is None:
                    self._thumb_cache = ThumbnailCache(
                        self.config.resolve_data_dir() / "thumbnails"
                    )
                cache = self._thumb_cache
        return cache

    def face_thumbnail(self, face_id: str, *, size: int = 160) -> bytes | None:
        """JPEG thumbnail of one indexed face crop (``None`` if unavailable)."""
        size = int(size)
        if not 16 <= size <= 1024:
            raise ValueError("size must be between 16 and 1024")
        face = self.get_face(face_id)
        if face is None:
            raise FaceNotFoundError(f"unknown face_id: {face_id}")
        if not face.image_path:
            return None
        from face_core.utils import encode_face_thumbnail

        box = face.box.to_tuple() if face.box else None
        image_path = face.image_path
        cache_box = box
        data, _key, _from_cache = self.thumbnail_cache().get_or_create(
            image_path,
            cache_box,
            size,
            lambda: encode_face_thumbnail(image_path, cache_box, size=(size, size)),
            kind="face",
        )
        return data

    def person_thumbnail(self, person_id: str, *, size: int = 160) -> bytes | None:
        """JPEG thumbnail of the person's best reference face."""
        size = int(size)
        if not 16 <= size <= 1024:
            raise ValueError("size must be between 16 and 1024")
        person, faces = self.person_with_faces(person_id)
        ordered: list[FaceRecord] = []
        profile_fn = getattr(self._ensure_store(), "get_person_profile", None)
        by_id = {face.face_id: face for face in faces}
        if callable(profile_fn):
            try:
                profile = profile_fn(str(person_id)) or {}
            except Exception:  # noqa: BLE001 - thumbnails must stay optional
                profile = {}
            for face_id in profile.get("prototype_face_ids") or []:
                face = by_id.get(str(face_id))
                if face is not None and face not in ordered:
                    ordered.append(face)
        for face in sorted(faces, key=lambda f: (-(f.quality_score or 0.0), f.face_id)):
            if face not in ordered:
                ordered.append(face)
        from face_core.utils import encode_face_thumbnail

        cache = self.thumbnail_cache()
        for face in ordered:
            if not face.image_path:
                continue
            box = face.box.to_tuple() if face.box else None
            image_path = face.image_path
            try:
                data, _key, _from_cache = cache.get_or_create(
                    image_path,
                    box,
                    size,
                    lambda path=image_path, crop=box: encode_face_thumbnail(
                        path, crop, size=(size, size)
                    ),
                    kind="person",
                )
            except Exception:  # noqa: BLE001 - an unreadable image must not fail the request
                data = None
            if data:
                return data
        return None

    def media_faces(self, image_path: str) -> dict[str, Any]:
        """Return all detected faces and people of one media file."""
        path = str(image_path or "").strip()
        if not path:
            raise ValueError("image_path must not be empty")
        store = self._ensure_store()
        getter = getattr(store, "get_faces_for_image", None)
        if callable(getter):
            rows = getter(path) or []
        else:
            rows = [
                row for row in (store.get_all_faces_metadata() or [])
                if str((row.get("metadata") or {}).get("image_path") or "") == path
            ]
        faces = [FaceRecord.from_store_row(row) for row in rows]
        faces.sort(
            key=lambda r: (
                r.box.top if r.box else 0,
                r.box.left if r.box else 0,
                r.face_id,
            )
        )
        return {
            "image_path": path,
            "indexed": bool(faces),
            "face_count": len(faces),
            "embedded_faces": sum(
                1 for face in faces if (face.embedding_status or "") != "unavailable"
            ),
            "unembedded_faces": sum(
                1 for face in faces if (face.embedding_status or "") == "unavailable"
            ),
            "status": "indexed" if faces else "not_indexed",
            "people": self._people_summary(faces),
            "faces": [face.to_dict() for face in faces],
        }

    def media_batch(
        self,
        paths: Sequence[str],
        *,
        include_faces: bool = False,
    ) -> dict[str, Any]:
        """Recognition status and people for many media files in one request."""
        cleaned = [str(path).strip() for path in paths if str(path).strip()]
        if not cleaned:
            raise ValueError("paths must contain at least one path")
        if len(cleaned) > 500:
            raise ValueError("at most 500 paths per batch request")
        store = self._ensure_store()
        grouped_getter = getattr(store, "get_faces_for_images", None)
        if callable(grouped_getter):
            grouped = grouped_getter(cleaned) or {}
        else:
            grouped = {path: [] for path in cleaned}
            for row in store.get_all_faces_metadata() or []:
                metadata = row.get("metadata") or {}
                path = str(metadata.get("image_path") or "")
                if path in grouped:
                    grouped[path].append(row)
        results: list[dict[str, Any]] = []
        for path in cleaned:
            faces = [FaceRecord.from_store_row(row) for row in (grouped.get(path) or [])]
            faces.sort(
                key=lambda r: (
                    r.box.top if r.box else 0,
                    r.box.left if r.box else 0,
                    r.face_id,
                )
            )
            unembedded = sum(
                1 for face in faces if (face.embedding_status or "") == "unavailable"
            )
            status = (
                "not_indexed"
                if not faces
                else ("unembedded_only" if unembedded == len(faces) else "indexed")
            )
            item: dict[str, Any] = {
                "image_path": path,
                "indexed": bool(faces),
                "status": status,
                "face_count": len(faces),
                "embedded_faces": len(faces) - unembedded,
                "unembedded_faces": unembedded,
                "people": self._people_summary(faces),
            }
            if include_faces:
                item["faces"] = [face.to_dict() for face in faces]
            results.append(item)
        return {"results": results, "count": len(results)}

    def media_for_persons(
        self,
        person_ids: Sequence[str],
        *,
        match: str = "any",
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Media files showing one or more people (``match`` any/all)."""
        cleaned = [str(pid).strip() for pid in person_ids if str(pid).strip()]
        if not cleaned:
            raise ValueError("person_ids must contain at least one person id")
        if match not in {"any", "all"}:
            raise ValueError("match must be 'any' or 'all'")
        limit = int(limit)
        offset = int(offset)
        if limit < 1 or offset < 0:
            raise ValueError("limit must be >= 1 and offset must be >= 0")
        store = self._ensure_store()
        getter = getattr(store, "get_media_for_persons", None)
        if callable(getter):
            return getter(cleaned, limit=limit, offset=offset, match=match) or {
                "media": [], "total": 0, "offset": offset, "limit": limit,
                "has_more": False, "match": match, "person_ids": cleaned,
            }
        # Fallback for custom stores: group all face metadata in memory.
        wanted = set(cleaned)
        groups: dict[str, dict[str, Any]] = {}
        for row in store.get_all_faces_metadata() or []:
            metadata = row.get("metadata") or {}
            person_id = str(metadata.get("person_id") or "").strip()
            if person_id not in wanted or metadata.get("hidden"):
                continue
            path = str(metadata.get("image_path") or "")
            if not path:
                continue
            group = groups.setdefault(
                path,
                {"image_path": path, "face_count": 0, "person_ids": [],
                 "person_names": [], "added_at": None},
            )
            group["face_count"] += 1
            if person_id not in group["person_ids"]:
                group["person_ids"].append(person_id)
            name = str(metadata.get("full_name") or "").strip()
            if name and name not in group["person_names"]:
                group["person_names"].append(name)
        if match == "all":
            groups = {p: g for p, g in groups.items() if wanted.issubset(set(g["person_ids"]))}
        ordered = sorted(groups.values(), key=lambda g: g["image_path"])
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
            "person_ids": sorted(wanted),
        }

    def faces_changed_since(
        self, since: str, *, limit: int = 500, after: str | None = None
    ) -> dict[str, Any]:
        """Faces added or updated after an ISO timestamp (incremental sync).

        Pages use the opaque ``cursor`` value from the previous response as
        ``after`` so batch-updated faces with the same timestamp are not lost
        between pages.
        """
        since_text = str(since or "").strip()
        if not since_text:
            raise ValueError("since must be an ISO timestamp")
        try:
            datetime.fromisoformat(since_text.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("since must be an ISO 8601 timestamp") from exc
        limit = int(limit)
        if limit < 1:
            raise ValueError("limit must be >= 1")
        after_text = str(after or "").strip()
        if after_text:
            token_ts = after_text.split("|", 1)[0]
            if "|" not in after_text:
                raise ValueError("after must be a cursor returned by this endpoint")
            try:
                datetime.fromisoformat(token_ts.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError("after must be a cursor returned by this endpoint") from exc
        store = self._ensure_store()
        getter = getattr(store, "get_faces_changed_since", None)
        if callable(getter):
            result = getter(
                since_text, limit=limit, after=after_text or None
            ) or {}
            rows = result.get("faces") or []
            records: list[dict[str, Any]] = []
            for row in rows:
                record = FaceRecord.from_store_row(row).to_dict()
                record["changed_at"] = row.get("changed_at")
                records.append(record)
            return {
                "faces": records,
                "total": int(result.get("total") or len(records)),
                "limit": limit,
                "has_more": bool(result.get("has_more", False)),
                "since": since_text,
                "after": after_text or None,
                "cursor": result.get("cursor") or (after_text or since_text),
            }
        # Fallback for custom stores: filter and sort in memory.
        matched: list[tuple[str, str, FaceRecord]] = []
        for row in store.get_all_faces_metadata() or []:
            metadata = row.get("metadata") or {}
            record = FaceRecord.from_store_row(row)
            changed_at = str(metadata.get("updated_at") or metadata.get("added_at") or "")
            if after_text:
                after_ts, after_id = after_text.split("|", 1)
                if (changed_at, record.face_id) <= (after_ts, after_id):
                    continue
            elif changed_at <= since_text:
                continue
            matched.append((changed_at, record.face_id, record))
        matched.sort(key=lambda item: (item[0], item[1]))
        total = len(matched)
        page = matched[:limit]
        records = []
        for changed_at, _face_id, record in page:
            payload = record.to_dict()
            payload["changed_at"] = changed_at
            records.append(payload)
        cursor = (
            f"{page[-1][0]}|{page[-1][1]}"
            if page
            else (after_text or since_text)
        )
        return {
            "faces": records,
            "total": total,
            "limit": limit,
            "has_more": total > len(records),
            "since": since_text,
            "after": after_text or None,
            "cursor": cursor,
        }

    def reprocess_face(self, face_id: str, *, apply: bool = True) -> dict[str, Any]:
        """Request recognition/reprocessing of the media file behind a face."""
        face = self.get_face(face_id)
        if face is None:
            raise FaceNotFoundError(f"unknown face_id: {face_id}")
        if not face.image_path:
            raise FaceServiceError("face has no source image path")
        return self.start_detection_rescan(
            paths=[face.image_path], preview=not bool(apply), apply=bool(apply)
        )

    def state_token(self) -> str:
        """Opaque token that changes on every store mutation (used for ETags)."""
        store = self._store
        if store is None:
            return "uninitialized"
        revision_fn = getattr(store, "get_revision", None)
        revision = revision_fn() if callable(revision_fn) else 0
        return f"r{revision}"

    def deleted_faces_since(
        self, since: str, *, limit: int = 500, after: str | None = None
    ) -> dict[str, Any]:
        """Incremental sync page of deletion tombstones (keyset cursor)."""
        since_text = validate_iso_timestamp(since, "since")
        limit = int(limit)
        if limit < 1:
            raise ValueError("limit must be >= 1")
        store = self._ensure_store()
        availability = getattr(store, "metadata_index_available", None)
        if callable(availability) and not availability():
            raise FaceServiceError(
                "deletion tombstones require the derived metadata index",
                code="metadata_index_unavailable",
                status_code=409,
            )
        getter = getattr(store, "get_deleted_faces_since", None)
        if callable(getter):
            return getter(since_text, limit=limit, after=after)
        return {
            "deleted": [],
            "total": 0,
            "limit": limit,
            "has_more": False,
            "since": since_text,
            "after": after,
            "cursor": after or since_text,
        }

    def metadata_integrity(self, *, deep: bool = False) -> dict[str, Any]:
        """Check the derived SQLite metadata index against vector + sidecar."""
        store = self._ensure_store()
        getter = getattr(store, "metadata_integrity", None)
        if callable(getter):
            return getter(deep=deep)
        return {
            "ok": False,
            "enabled": False,
            "reason": "metadata index is not supported by this store",
        }

    def rebuild_metadata_index(self) -> dict[str, Any]:
        """Rebuild the derived SQLite metadata index from source stores."""
        store = self._ensure_store()
        getter = getattr(store, "rebuild_metadata_index", None)
        if not callable(getter):
            raise FaceServiceError("metadata index is not supported by this store")
        try:
            return getter()
        except RuntimeError as exc:
            raise FaceServiceError(str(exc)) from exc

    def thumbnail_cache_stats(self) -> dict[str, Any]:
        """Disk usage and hit statistics of the persistent thumbnail cache."""
        return self.thumbnail_cache().stats()

    # -- processing status / errors / capabilities -----------------------------
    def processing_status(self) -> dict[str, Any]:
        """Readiness plus background job progress for administration tools."""
        health = self.health().to_dict()
        rescan = self.detection_rescan_status()
        pipeline: dict[str, Any] = {}
        try:
            status_fn = getattr(self._ensure_store(), "get_embedding_pipeline_status", None)
            if callable(status_fn):
                pipeline = status_fn() or {}
        except Exception:  # noqa: BLE001 - diagnostics must not raise
            pipeline = {}
        stats = self.stats()
        return {
            "health": health,
            "pipeline": {
                "stored_version": pipeline.get("stored_version") or pipeline.get("version"),
                "current_version": pipeline.get("current_version"),
                "compatible": bool(pipeline.get("compatible", True)),
                "complete": bool(pipeline.get("complete", True)),
                "reindex_required": bool(pipeline.get("reindex_required", False)),
            },
            "counts": {
                "total_faces": int(stats.get("total_faces", 0) or 0),
                "embedded_faces": int(stats.get("embedded_faces", 0) or 0),
                "unembedded_faces": int(stats.get("unembedded_faces", 0) or 0),
                "unique_images": int(stats.get("unique_images", 0) or 0),
            },
            "detection_rescan": rescan,
            "thumbnail_cache": self.thumbnail_cache_stats(),
        }

    def processing_errors(self, *, limit: int = 50) -> dict[str, Any]:
        """List recorded per-face processing errors (no embeddings or pixels)."""
        bounded = max(1, min(int(limit), 1000))
        store = self._ensure_store()
        errors: list[dict[str, Any]] = []
        seen: set[str] = set()
        sidecar = getattr(store, "detected_face_store", None)
        if sidecar is not None and hasattr(sidecar, "get_faces_with_errors"):
            for row in sidecar.get_faces_with_errors(bounded):
                metadata = row.get("metadata") or {}
                face_id = str(row.get("face_id") or "")
                seen.add(face_id)
                errors.append({
                    "face_id": face_id,
                    "image_path": metadata.get("image_path"),
                    "processing_errors": metadata.get("processing_errors"),
                    "detection_state": metadata.get("detection_state"),
                    "embedding_status": metadata.get("embedding_status"),
                })
        iterator = getattr(store, "_iter_metadata_chunks", None)
        if callable(iterator) and len(errors) < bounded:
            for face_id, metadata in iterator():
                if len(errors) >= bounded:
                    break
                if face_id in seen:
                    continue
                raw = metadata.get("processing_errors")
                if raw:
                    errors.append({
                        "face_id": face_id,
                        "image_path": metadata.get("image_path"),
                        "processing_errors": raw,
                        "detection_state": metadata.get("detection_state"),
                        "embedding_status": metadata.get("embedding_status"),
                    })
        return {"errors": errors[:bounded], "count": len(errors[:bounded])}

    def capabilities(self) -> dict[str, Any]:
        """Detection/recognition capabilities plus service feature flags."""
        payload = self.detection_capabilities()
        try:
            from . import __version__ as service_version
        except Exception:  # noqa: BLE001 - version is informational only
            service_version = None
        store = self._store
        if store is None:
            try:
                store = self._ensure_store()
            except Exception:  # noqa: BLE001 - capabilities stay informative
                store = None
        availability = getattr(store, "metadata_index_available", None)
        index_available = bool(availability()) if callable(availability) else False
        features = [
            "person_management",
            "face_management",
            "media_integration",
            "incremental_sync",
            "thumbnails",
            "conditional_requests",
            "cursor_pagination",
            "thumbnail_cache",
        ]
        if index_available:
            features.extend(["deletion_tombstones", "metadata_index"])
        payload["service"] = {
            "version": service_version,
            "api_versions": ["v1"],
            "features": features,
        }
        return payload

    # -- grouping / clustering ---------------------------------------------------
    def suggest_face_groups(
        self,
        *,
        threshold: float | None = None,
        min_size: int = 1,
        limit: int | None = None,
        core_min_size: int | None = None,
        margin: float | None = None,
        weak_threshold: float | None = None,
        k_neighbors: int | None = None,
        neighbor_backend: str | None = None,
        ivf_nlist: int | None = None,
        ivf_nprobe: int | None = None,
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
        if margin is not None:
            group_kwargs["margin"] = float(margin)
        if weak_threshold is not None:
            group_kwargs["weak_threshold"] = float(weak_threshold)
        if k_neighbors is not None:
            if int(k_neighbors) < 1:
                raise ValueError("k_neighbors must be >= 1")
            group_kwargs["k_neighbors"] = int(k_neighbors)
        if neighbor_backend is not None:
            from face_core.face_grouping import VALID_NEIGHBOR_BACKENDS

            backend = str(neighbor_backend)
            if backend not in VALID_NEIGHBOR_BACKENDS:
                raise ValueError(
                    f"neighbor_backend must be one of {VALID_NEIGHBOR_BACKENDS}"
                )
            group_kwargs["neighbor_backend"] = backend
        if ivf_nlist is not None:
            if int(ivf_nlist) < 1:
                raise ValueError("ivf_nlist must be >= 1")
            group_kwargs["ivf_nlist"] = int(ivf_nlist)
        if ivf_nprobe is not None:
            if int(ivf_nprobe) < 1:
                raise ValueError("ivf_nprobe must be >= 1")
            group_kwargs["ivf_nprobe"] = int(ivf_nprobe)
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

    def assign_unassigned_faces(
        self,
        *,
        face_ids: Sequence[str] | None = None,
        apply: bool = False,
        limit: int | None = None,
        policy: IncrementalPolicy | None = None,
        actor: str = "incremental",
        candidate_results: int = 80,
    ) -> dict[str, Any]:
        """Plan or apply conservative incremental identity assignments.

        Dry run by default (``apply=False``). The store's vector-search
        candidates, multi-prototype scoring, adaptive quality/support
        thresholds, ambiguity margins, user constraints and trust tiers are
        reused unchanged. Decisions include ``confidence_tier`` ranking
        diagnostics (``high``, ``provisional``, ``ambiguous``, ``unknown``,
        ``unrecognized`` or ``blocked``) that are not probabilities.
        """
        if limit is not None and int(limit) < 0:
            raise ValueError("limit must be >= 0")
        if int(candidate_results) < 1:
            raise ValueError("candidate_results must be >= 1")
        store = self._ensure_store()
        result = store.assign_new_faces_incrementally(
            list(face_ids) if face_ids is not None else None,
            policy=policy,
            apply=bool(apply),
            limit=int(limit) if limit is not None else None,
            candidate_results=int(candidate_results),
            actor=actor,
        )
        if not isinstance(result, dict):
            raise FaceServiceError("incremental assignment returned no result")
        if not result.get("success"):
            raise FaceServiceError(str(result.get("error") or "incremental assignment failed"))
        return result

    def search_by_images(
        self,
        sources: Iterable[ImageSource],
        *,
        face_index: int = 0,
        limit: int | None = None,
        min_similarity: float | None = None,
        strict: bool = False,
        offset: int = 0,
    ) -> list[SearchHit]:
        """Search with several reference images; merge hits keeping max score."""
        return list(
            self.search_by_images_page(
                sources,
                face_index=face_index,
                limit=limit,
                min_similarity=min_similarity,
                strict=strict,
                offset=offset,
            ).hits
        )

    def search_by_images_page(
        self,
        sources: Iterable[ImageSource],
        *,
        face_index: int = 0,
        limit: int | None = None,
        min_similarity: float | None = None,
        strict: bool = False,
        offset: int = 0,
    ) -> SearchPage:
        """Multi-image search with offset/limit and completeness metadata."""
        count = int(limit) if limit is not None else int(self.config.default_limit)
        if count < 1:
            raise ValueError("limit must be at least 1")
        offset = int(offset)
        if offset < 0:
            raise ValueError("offset must be >= 0")
        best: dict[str, SearchHit] = {}
        first_error: Exception | None = None
        seen_any = False
        all_complete = True
        cap_reached = False
        scanned = 0
        collection_size = 0
        any_more = False
        for source in sources:
            seen_any = True
            try:
                page = self.search_by_image_page(
                    source,
                    face_index=face_index,
                    limit=offset + count,
                    min_similarity=min_similarity,
                    offset=0,
                )
            except (NoFaceDetectedError, InvalidImageError) as exc:
                if strict:
                    raise
                first_error = first_error or exc
                continue
            all_complete = all_complete and page.complete
            cap_reached = cap_reached or page.candidate_cap_reached
            scanned += page.scanned_candidates
            collection_size = max(collection_size, page.collection_size)
            any_more = any_more or page.has_more
            for hit in page.hits:
                current = best.get(hit.face_id)
                if current is None or hit.score > current.score:
                    best[hit.face_id] = hit
        if not seen_any:
            raise ValueError("at least one reference image is required")
        if first_error is not None and not best:
            raise first_error
        ranked = sorted(best.values(), key=lambda h: h.score, reverse=True)
        page_hits = ranked[offset: offset + count]
        return SearchPage(
            hits=tuple(page_hits),
            offset=offset,
            limit=count,
            has_more=len(ranked) > offset + count or any_more,
            complete=all_complete,
            candidate_cap_reached=cap_reached,
            scanned_candidates=scanned,
            collection_size=collection_size,
        )

    @staticmethod
    def cluster_embeddings(
        embeddings: Sequence[Sequence[float]],
        *,
        threshold: float = 0.35,
        engine: str = "hybrid",
        margin: float = 0.05,
        core_min_size: int = 3,
        min_size: int = 1,
    ) -> list[EmbeddingCluster]:
        """Stateless embedding clustering with two selectable strategies.

        ``engine="hybrid"`` (default) uses the same deterministic two-tier
        mutual-kNN graph and bounded core refinement as the indexed pipeline.
        ``engine="greedy"`` keeps the legacy input-order centroid algorithm for
        clients that depend on it. Input order does not change hybrid results;
        clusters containing at least ``min_size`` faces are returned (default 1
        preserves singleton clusters), sorted by size descending then first
        input index. Named/user constraints are not available here; use the
        indexed API for those.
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
        if engine not in {"hybrid", "greedy"}:
            raise ValueError("engine must be 'hybrid' or 'greedy'")
        if int(min_size) < 1:
            raise ValueError("min_size must be >= 1")
        if int(core_min_size) < 1:
            raise ValueError("core_min_size must be >= 1")
        if not math.isfinite(float(margin)) or not 0.0 <= float(margin) <= 0.5:
            raise ValueError("margin must be between 0.0 and 0.5")

        if engine == "hybrid":
            from face_core.face_grouping import group_embeddings_staged

            face_ids = [str(index) for index in range(len(vectors))]
            grouped = group_embeddings_staged(
                face_ids,
                vectors,
                threshold=float(threshold),
                margin=float(margin),
                core_min_size=int(core_min_size),
                include_proposals=False,
            )["groups"]
            result = [
                EmbeddingCluster.from_indices(
                    sorted(int(face_id) for face_id in group["face_ids"])
                )
                for group in grouped
                if len(group["face_ids"]) >= int(min_size)
            ]
            result.sort(key=lambda c: (-c.size, c.indices[0] if c.indices else 0))
            return result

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
        result = [
            EmbeddingCluster.from_indices(indices)
            for indices, _ in clusters
            if len(indices) >= int(min_size)
        ]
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

    def identity_feedback(self) -> dict[str, Any]:
        """Return learned same-person / different-people constraints."""
        return dict(self._ensure_store().get_identity_feedback() or {})

    def record_identity_feedback(
        self,
        verdict: str,
        face_ids: Sequence[str],
        *,
        other_face_ids: Sequence[str] | None = None,
        actor: str = "local-user",
        source: str = "service_api",
    ) -> dict[str, Any]:
        """Learn identity feedback without retraining the embedding model.

        ``same`` makes the given faces a must-link group; ``different`` makes
        them a cannot-link group (or, with ``other_face_ids``, every face of
        ``face_ids`` different from every face of ``other_face_ids``).
        """
        if not isinstance(verdict, str) or verdict.strip().lower() not in {"same", "different"}:
            raise ValueError("verdict must be 'same' or 'different'")

        def clean(values: Any, name: str) -> list[str]:
            if values is None:
                return []
            if isinstance(values, str) or not isinstance(values, Sequence):
                raise ValueError(f"{name} must be a list of face IDs")
            cleaned: list[str] = []
            for value in values:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{name} must contain non-empty strings")
                cleaned.append(value.strip())
            return sorted(set(cleaned))

        first = clean(face_ids, "face_ids")
        second = clean(other_face_ids, "other_face_ids")
        verdict = verdict.strip().lower()
        if verdict == "same":
            if second:
                first = sorted(set(first) | set(second))
            if len(first) < 2:
                raise ValueError("same feedback requires at least two distinct face_ids")
        elif len(first) < 2 and not (first and second):
            raise ValueError(
                "different feedback requires two distinct face_ids or face_ids and other_face_ids"
            )
        store = self._ensure_store()
        all_ids = sorted(set(first) | set(second))
        unknown = [face_id for face_id in all_ids if store.get_face_by_id(face_id) is None]
        if unknown:
            raise FaceNotFoundError(f"unknown face_id: {unknown[0]}")
        return dict(
            store.record_identity_feedback(
                verdict,
                first,
                other_face_ids=second or None,
                source=source,
                actor=actor,
            )
            or {}
        )

    def clear_identity_feedback(self) -> bool:
        """Forget all learned identity feedback."""
        return bool(self._ensure_store().clear_identity_feedback())

    def delete_face(self, face_id: str) -> bool:
        """Delete one indexed face (the source image file is not touched).

        Raises :class:`FaceServiceError` if storage deletion is incomplete.
        """
        from face_core.vector_store import FaceDeletionError

        try:
            return bool(self._ensure_store().delete_face(face_id))
        except FaceDeletionError as exc:
            raise ServiceDeletionError(str(exc)) from exc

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
