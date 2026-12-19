"""Per-face image quality assessment.

Quality is a *reliability* signal for identity handling, never an identity
confidence. It combines face size, sharpness, exposure, contrast and the
detector's own confidence (when available). Poor-quality faces are not
discarded automatically; they are down-weighted for reference/prototype
selection and can be prioritised for manual review.

No generative restoration or super-resolution is used: the original pixels
stay untouched.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

try:  # OpenCV is a runtime dependency; keep the module importable without it
    import cv2
except Exception:  # noqa: BLE001 - optional in minimal environments
    cv2 = None

QUALITY_WEIGHTS = {
    "sharpness": 0.35,
    "size": 0.25,
    "exposure": 0.15,
    "contrast": 0.10,
    "detection": 0.15,
}
# Sharpness is mapped logarithmically: a Laplacian variance of 1000 counts as
# fully sharp, 0 as fully blurry. These are heuristic reliability bands.
SHARPNESS_REFERENCE = 500.0
BLUR_WARNING_THRESHOLD = 0.30
SIZE_FULL_SCORE_PX = 112.0
SIZE_MIN_SCORE_PX = 24.0


def _to_gray(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        return array.astype(np.float32)
    if array.ndim == 3 and array.shape[2] >= 3:
        if cv2 is not None:
            return cv2.cvtColor(array, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return (
            0.299 * array[..., 0] + 0.587 * array[..., 1] + 0.114 * array[..., 2]
        ).astype(np.float32)
    return array.astype(np.float32)


def _laplacian_variance(gray: np.ndarray) -> float:
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    if cv2 is not None:
        return float(cv2.Laplacian(gray, cv2.CV_32F).var())
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    height, width = gray.shape
    response = np.zeros_like(gray, dtype=np.float32)
    for row in range(1, height - 1):
        for column in range(1, width - 1):
            window = gray[row - 1:row + 2, column - 1:column + 2]
            response[row, column] = float(np.sum(window * kernel))
    return float(np.var(response[1:-1, 1:-1]))


def assess_face_quality(
    face_image: np.ndarray,
    *,
    detection_confidence: Optional[float] = None,
    face_box_size: Optional[tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Return a JSON-serializable quality profile for one face crop.

    ``quality_score`` lies in [0, 1] and combines the component scores.
    It is a reliability heuristic, not a probability that the face is
    recognised correctly.
    """
    if face_image is None:
        return {
            "quality_score": 0.0,
            "sharpness": 0.0,
            "size_score": 0.0,
            "exposure": 0.0,
            "contrast": 0.0,
            "detection_confidence": None,
            "flags": ["missing_crop"],
        }
    image = np.asarray(face_image)
    if image.size == 0:
        return {
            "quality_score": 0.0,
            "sharpness": 0.0,
            "size_score": 0.0,
            "exposure": 0.0,
            "contrast": 0.0,
            "detection_confidence": None,
            "flags": ["empty_crop"],
        }
    height, width = image.shape[:2]
    box_width, box_height = face_box_size or (width, height)
    minimum_side = float(min(box_width, box_height))
    size_score = float(
        np.clip(
            (minimum_side - SIZE_MIN_SCORE_PX)
            / (SIZE_FULL_SCORE_PX - SIZE_MIN_SCORE_PX),
            0.0,
            1.0,
        )
    )

    gray = _to_gray(image)
    laplacian_variance = _laplacian_variance(gray)
    # Square-root mapping keeps moderate-blur differences visible while
    # capping sharp images at 1.0.
    sharpness = float(
        np.sqrt(np.clip(max(laplacian_variance, 0.0) / SHARPNESS_REFERENCE, 0.0, 1.0))
    )
    brightness = float(np.mean(gray) / 255.0)
    exposure = float(np.clip(1.0 - abs(brightness - 0.5) * 2.0, 0.0, 1.0))
    contrast = float(np.clip(np.std(gray) / 64.0, 0.0, 1.0))

    confidence_value: Optional[float] = None
    if detection_confidence is not None:
        try:
            candidate = float(detection_confidence)
            if np.isfinite(candidate):
                confidence_value = float(np.clip(candidate, 0.0, 1.0))
        except (TypeError, ValueError):
            confidence_value = None

    components = {
        "sharpness": sharpness,
        "size": size_score,
        "exposure": exposure,
        "contrast": contrast,
    }
    weights = {
        "sharpness": QUALITY_WEIGHTS["sharpness"],
        "size": QUALITY_WEIGHTS["size"],
        "exposure": QUALITY_WEIGHTS["exposure"],
        "contrast": QUALITY_WEIGHTS["contrast"],
    }
    if confidence_value is not None:
        components["detection"] = confidence_value
        weights["detection"] = QUALITY_WEIGHTS["detection"]
    total_weight = sum(weights.values())
    quality_score = float(
        np.clip(
            sum(components[name] * weight for name, weight in weights.items())
            / total_weight,
            0.0,
            1.0,
        )
    )

    flags = []
    if sharpness < BLUR_WARNING_THRESHOLD:
        flags.append("blurry")
    if minimum_side < SIZE_MIN_SCORE_PX + 16:
        flags.append("small")
    if brightness < 0.15:
        flags.append("dark")
    elif brightness > 0.85:
        flags.append("bright")
    if contrast < 0.15:
        flags.append("low_contrast")

    return {
        "quality_score": quality_score,
        "sharpness": sharpness,
        "size_score": size_score,
        "exposure": exposure,
        "contrast": contrast,
        "brightness": brightness,
        "laplacian_variance": laplacian_variance,
        "detection_confidence": confidence_value,
        "flags": flags,
    }


def quality_weight(quality_score: Any, minimum: float = 0.1) -> float:
    """Turn a stored quality score into a safe positive selection weight."""
    try:
        value = float(quality_score)
    except (TypeError, ValueError):
        return 1.0
    if not np.isfinite(value):
        return 1.0
    return float(max(minimum, min(1.0, value)))
