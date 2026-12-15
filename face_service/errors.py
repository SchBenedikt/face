"""Exceptions raised by the embeddable face service library.

All exceptions inherit from :class:`FaceServiceError`, so integrating
applications can catch a single base class. Messages are meant for
developers (and are safe to log); they never contain image or embedding data.
"""

from __future__ import annotations


class FaceServiceError(RuntimeError):
    """Base exception for all face-service failures."""


class InvalidImageError(FaceServiceError):
    """The supplied image source could not be decoded as an image."""


class NoFaceDetectedError(FaceServiceError):
    """No face was detected in an image that was expected to contain one."""


class FaceNotFoundError(FaceServiceError):
    """No indexed face exists for the requested face id."""
