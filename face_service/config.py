"""Configuration for :class:`face_service.FaceService`.

The defaults are the already-tuned pipeline of this project (Buffalo_L
embeddings, RetinaFace-first detection, cosine threshold 0.40), so most
integrations need no tuning at all. Everything here is optional.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

#: Default cosine-similarity threshold that belongs to the bundled Buffalo_L
#: pipeline (see ``config.SIMILARITY_THRESHOLD`` / docs/EVALUATION.md).
DEFAULT_SIMILARITY_THRESHOLD = 0.40

#: Uploads via the optional HTTP API / ``index_image_bytes`` are capped.
DEFAULT_MAX_IMAGE_BYTES = 25 * 1024 * 1024


@dataclass(frozen=True)
class FaceServiceConfig:
    """Settings for one :class:`~face_service.FaceService` instance.

    Attributes:
        data_dir: Directory holding the ChromaDB index (``face_vectors.db``),
            ``settings.json`` and managed image folders. ``None`` resolves
            ``$FACE_DATA_DIR`` or ``./data`` relative to the working directory,
            exactly like the Streamlit app. When given explicitly, it is
            exported as ``FACE_DATA_DIR`` before the engine/store are created
            so settings and pipeline versioning stay consistent.
        similarity_threshold: Minimum cosine similarity for search hits.
        default_limit: Default maximum number of search hits.
        max_image_bytes: Reject decoded uploads larger than this (bytes).
    """

    data_dir: Path | None = None
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD
    default_limit: int = 10
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES
    max_concurrent_requests: int = 4
    max_batch_upload_bytes: int = 100 * 1024 * 1024
    max_json_bytes: int = 16 * 1024 * 1024
    allowed_roots: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.similarity_threshold) <= 1.0:
            raise ValueError("similarity_threshold must be between 0.0 and 1.0")
        if int(self.default_limit) < 1:
            raise ValueError("default_limit must be at least 1")
        if int(self.max_image_bytes) < 1:
            raise ValueError("max_image_bytes must be at least 1")
        if not 1 <= int(self.max_concurrent_requests) <= 64:
            raise ValueError("max_concurrent_requests must be between 1 and 64")
        if int(self.max_batch_upload_bytes) < 1 or int(self.max_json_bytes) < 1:
            raise ValueError("aggregate request byte limits must be positive")
        object.__setattr__(
            self,
            "allowed_roots",
            tuple(Path(root).expanduser() for root in (self.allowed_roots or ())),
        )

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> FaceServiceConfig:
        """Build a config from the ``FACE_*`` environment variables.

        Supported: ``FACE_DATA_DIR``, ``FACE_SERVICE_MAX_IMAGE_BYTES``,
        ``FACE_SERVICE_MAX_CONCURRENT`` and ``FACE_SERVICE_ALLOWED_ROOTS``
        (``os.pathsep``-separated directories).
        """
        values = os.environ if environ is None else environ
        raw = (values.get("FACE_DATA_DIR") or "").strip()
        kwargs: dict[str, object] = {
            "data_dir": Path(raw).expanduser() if raw else None,
        }
        raw_bytes = (values.get("FACE_SERVICE_MAX_IMAGE_BYTES") or "").strip()
        if raw_bytes:
            kwargs["max_image_bytes"] = int(raw_bytes)
        raw_concurrency = (values.get("FACE_SERVICE_MAX_CONCURRENT") or "").strip()
        if raw_concurrency:
            kwargs["max_concurrent_requests"] = int(raw_concurrency)
        for key, field in (
            ("FACE_SERVICE_MAX_BATCH_BYTES", "max_batch_upload_bytes"),
            ("FACE_SERVICE_MAX_JSON_BYTES", "max_json_bytes"),
        ):
            raw_limit = (values.get(key) or "").strip()
            if raw_limit:
                kwargs[field] = int(raw_limit)
        raw_roots = (values.get("FACE_SERVICE_ALLOWED_ROOTS") or "").strip()
        if raw_roots:
            kwargs["allowed_roots"] = tuple(
                Path(part.strip()).expanduser()
                for part in raw_roots.split(os.pathsep)
                if part.strip()
            )
        return cls(**kwargs)  # type: ignore[arg-type]

    def resolve_data_dir(self) -> Path:
        """Return the effective data directory (absolute)."""
        if self.data_dir is not None:
            return Path(self.data_dir).expanduser().resolve()
        raw = (os.environ.get("FACE_DATA_DIR") or "").strip()
        if raw:
            return Path(raw).expanduser().resolve()
        return (Path.cwd() / "data").resolve()

    @property
    def db_path(self) -> Path:
        """ChromaDB location inside the data directory (matches the app)."""
        return self.resolve_data_dir() / "face_vectors.db"
