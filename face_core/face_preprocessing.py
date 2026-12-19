"""Conservative preprocessing helpers for difficult (small/dark/blurry) faces.

These helpers only use geometric resizing, padding, CLAHE contrast and a mild
unsharp mask. They never generate or reconstruct facial details. Enhancement
is opt-in (``detection_enhance`` / ``profile``) so existing embeddings remain
compatible until an evaluation on real data has been done.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover - minimal environments
    cv2 = None


def adaptive_pad_box(
    location: Tuple[int, int, int, int],
    image_shape: Tuple[int, int],
    *,
    padding_ratio: float = 0.12,
) -> Tuple[int, int, int, int]:
    """Expand tight face boxes slightly and clip to the image bounds.

    ``location`` and the result use ``(top, right, bottom, left)``.
    """
    height, width = image_shape[:2]
    top, right, bottom, left = (int(value) for value in location)
    box_width = max(1, right - left)
    box_height = max(1, bottom - top)
    pad_x = max(1, int(round(box_width * padding_ratio)))
    pad_y = max(1, int(round(box_height * padding_ratio)))
    return (
        max(0, top - pad_y),
        min(width, right + pad_x),
        min(height, bottom + pad_y),
        max(0, left - pad_x),
    )


def enhance_face_crop(
    face_image: Optional[np.ndarray],
    *,
    mode: str = "off",
    quality_flags: Optional[Sequence[str]] = None,
    target_min_side: int = 112,
) -> Tuple[Optional[np.ndarray], str]:
    """Return ``(image, applied_description)`` using non-generative operations.

    ``mode`` is ``off``, ``auto`` or ``always``. In ``auto`` mode only small,
    blurry, dark, bright or low-contrast crops are changed. The input array is
    never modified in place.
    """
    if face_image is None or getattr(face_image, "size", 0) == 0:
        return face_image, ""
    mode = str(mode or "off").lower()
    if mode == "off" or cv2 is None:
        return face_image, ""
    image = np.asarray(face_image)
    flags = {str(flag) for flag in (quality_flags or [])}
    height, width = image.shape[:2]
    applied = []

    needs_small = min(height, width) < target_min_side
    needs_blur = "blurry" in flags
    needs_light = bool(flags & {"dark", "bright", "low_contrast"})
    if mode == "auto" and not (needs_small or needs_blur or needs_light):
        return face_image, ""

    working = image
    if needs_small:
        scale = float(target_min_side) / float(max(1, min(height, width)))
        target_w = max(1, int(round(width * max(1.0, scale))))
        target_h = max(1, int(round(height * max(1.0, scale))))
        working = cv2.resize(working, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
        applied.append("cubic_resize")

    if working.ndim == 3 and working.shape[2] >= 3 and needs_light:
        lab = cv2.cvtColor(working, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        working = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        applied.append("clahe")

    if needs_blur:
        blurred = cv2.GaussianBlur(working, (0, 0), 1.0)
        working = cv2.addWeighted(working, 1.35, blurred, -0.35, 0)
        applied.append("mild_unsharp")

    if not applied:
        return face_image, ""
    return np.ascontiguousarray(working), "+".join(applied)
