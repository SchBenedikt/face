"""Exceptions raised by the embeddable face service library.

All exceptions inherit from :class:`FaceServiceError`, so integrating
applications can catch a single base class. Messages are meant for
developers (and are safe to log); they never contain image or embedding data.

Every error carries a stable machine-readable ``code`` and an HTTP
``status_code`` so the HTTP API and SDK expose the same failure reasons.
"""

from __future__ import annotations

from typing import Any


class FaceServiceError(RuntimeError):
    """Base exception for all face-service failures."""

    code = "face_service_error"
    status_code = 400

    def __init__(
        self,
        message: str = "",
        *,
        code: str | None = None,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        if code is not None:
            self.code = str(code)
        if status_code is not None:
            self.status_code = int(status_code)
        self.details = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": str(self)}
        if self.details:
            payload["details"] = dict(self.details)
        return payload


class InvalidImageError(FaceServiceError):
    """The supplied image source could not be decoded as an image."""

    code = "invalid_image"
    status_code = 400


class NoFaceDetectedError(FaceServiceError):
    """No face was detected in an image that was expected to contain one."""

    code = "no_face_detected"
    status_code = 422


class FaceNotFoundError(FaceServiceError):
    """No indexed face exists for the requested face id."""

    code = "face_not_found"
    status_code = 404


class FaceDeletionError(FaceServiceError):
    """Biometric data could not be deleted completely; retry is safe."""

    code = "deletion_incomplete"
    status_code = 503


class UploadTooLargeError(FaceServiceError):
    """An uploaded payload exceeds the configured byte limit."""

    code = "upload_too_large"
    status_code = 413


class PathNotAllowedError(FaceServiceError):
    """A local filesystem path is outside the configured allowed roots."""

    code = "path_not_allowed"
    status_code = 403


class ServiceBusyError(FaceServiceError):
    """Too many requests are running at the same time."""

    code = "service_busy"
    status_code = 503
