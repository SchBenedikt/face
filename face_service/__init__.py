"""Embeddable local face-search library + optional HTTP service.

Other applications can reuse this project's tuned face pipeline instead of
training/tuning a model of their own::

    from face_service import FaceService

    faces = FaceService()
    faces.index_directory("my-photos")
    hits = faces.search_by_image("query.jpg", limit=5)

For applications in other languages, run the HTTP service
(``face-search-service``) and call its REST endpoints — see
``face_service/http_api.py`` and ``docs/SERVICE.md``.

Embeddings are biometric data and are never returned by this API.
"""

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
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .service import FaceService


def __getattr__(name):
    # Keep package metadata/CLI import free of core configuration side effects.
    # The CLI resolves --data-dir before loading any module that captures paths.
    if name == "FaceService":
        from .service import FaceService

        globals()["FaceService"] = FaceService
        return FaceService
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__version__ = "0.2.0"

__all__ = [
    "EmbeddingCluster",
    "FaceBox",
    "FaceCluster",
    "FaceNotFoundError",
    "FaceRecord",
    "FaceService",
    "FaceServiceConfig",
    "FaceServiceError",
    "HealthStatus",
    "IndexResult",
    "InvalidImageError",
    "NoFaceDetectedError",
    "PersonRecord",
    "SearchHit",
    "__version__",
]
