"""Face detection and embedding extraction for local similarity search."""
# Set up environment before importing other modules to prevent threading issues
from face_core.setup_env import setup_environment
setup_environment()

import warnings
# Suppress the pkg_resources deprecation warning
warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API.*")

import cv2
import hashlib
import time
import numpy as np
from dataclasses import dataclass, field
try:  # optional: needs dlib, which is not part of the default runtime
    import face_recognition
except Exception as _face_recognition_error:  # ImportError, OSError (missing dlib)
    face_recognition = None
    _FACE_RECOGNITION_IMPORT_ERROR = _face_recognition_error
else:
    _FACE_RECOGNITION_IMPORT_ERROR = None
from deepface import DeepFace
_DEEPFACE_CLASS = DeepFace
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Any
import logging
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from threading import RLock
import pickle
from weakref import ref as weakref_ref

from face_core.utils import load_and_preprocess_image
import face_core.config as config
from face_core.config import (
    FACE_RECOGNITION_MODEL, FACE_RECOGNITION_TOLERANCE, 
    MIN_FACE_SIZE,
    IMAGES_DIR, EMBEDDINGS_DIR, BATCH_SIZE, MAX_WORKERS
)
from face_core.settings_store import (
    active_detection_policy,
    active_detector_backends,
    active_embedding_model,
    active_tiled_detection,
    load_settings,
)
from face_core.face_quality import assess_face_quality
from face_core.model_registry import normalization_for
from face_core.detection_policy import (
    DetectionPolicy,
    get_detection_policy,
    parse_scales,
)
from face_core.face_preprocessing import enhance_face_crop
from face_core.scrfd_detector import (
    align_crop_with_landmarks,
    get_scrfd_detector,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Compatibility constants for older callers. Runtime detection reads the
# validated DetectionPolicy (profile/custom settings) instead of these values.
TILED_DETECTION_MIN_IMAGE = 1024
TILED_DETECTION_TILE_SIZE = 768
TILED_DETECTION_MIN_TILE = 256
TILED_DETECTION_OVERLAP_RATIO = 0.25
TILED_DETECTION_IOU_THRESHOLD = 0.5
LOW_QUALITY_EMBEDDING_THRESHOLD = 0.30


@dataclass
class FaceDetection:
    """One accepted face detection with source/provenance information."""

    location: Tuple[int, int, int, int]
    confidence: Optional[float] = None
    crop: Optional[np.ndarray] = None
    landmarks: Optional[List[Tuple[float, float]]] = None
    backend: str = "deepface"
    source_pass: str = "original"
    scale: float = 1.0


def _tile_ranges(length: int, tile_size: int, overlap: int) -> List[Tuple[int, int]]:
    """Return overlapping ``(start, end)`` ranges that cover ``length``."""
    if length <= tile_size:
        return [(0, int(length))]
    step = max(1, int(tile_size) - int(overlap))
    starts = list(range(0, length - tile_size + 1, step))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return [(start, start + tile_size) for start in starts]


def _box_iou(first: Tuple[int, int, int, int], second: Tuple[int, int, int, int]) -> float:
    """Intersection over union for ``(top, right, bottom, left)`` boxes."""
    top = max(first[0], second[0])
    right = min(first[1], second[1])
    bottom = min(first[2], second[2])
    left = max(first[3], second[3])
    width = max(0, right - left)
    height = max(0, bottom - top)
    intersection = width * height
    if intersection <= 0:
        return 0.0
    first_area = max(0, first[1] - first[3]) * max(0, first[2] - first[0])
    second_area = max(0, second[1] - second[3]) * max(0, second[2] - second[0])
    union = first_area + second_area - intersection
    return float(intersection / union) if union > 0 else 0.0


def _verify_face_geometry(
    location: Tuple[int, int, int, int],
    landmarks: Optional[List[Tuple[float, float]]],
    image_size: Optional[Tuple[int, int]] = None,
) -> Tuple[bool, str]:
    """Return whether a face box and its five-point landmarks are plausible.

    Works on pixel coordinates in the original image.  Detections without a
    five-point landmark list are accepted so test doubles and alternative
    backends stay compatible; the normal SCRFD and RetinaFace paths always
    provide landmarks and get the extra precision check.
    """
    try:
        top, right, bottom, left = (float(value) for value in location)
    except (TypeError, ValueError):
        return False, "invalid_box"
    width = right - left
    height = bottom - top
    if width <= 0.0 or height <= 0.0:
        return False, "invalid_box"
    aspect = width / height
    if aspect < 0.35 or aspect > 2.5:
        return False, "implausible_aspect"
    if not landmarks or len(landmarks) < 5:
        return True, ""
    try:
        points = [(float(point[0]), float(point[1])) for point in landmarks[:5]]
    except (TypeError, ValueError, IndexError):
        return True, ""
    if not all(np.isfinite(x) and np.isfinite(y) for x, y in points):
        return False, "non_finite_landmarks"
    # A face cut off by the image border can have extrapolated landmarks
    # outside the frame; keep it (the detector saw a visible part) instead of
    # rejecting real edge faces.  The landmark position check is for complete
    # in-image faces.
    if image_size is not None:
        image_width, image_height = image_size
        if any(
            x < 0.0 or x > image_width or y < 0.0 or y > image_height
            for x, y in points
        ):
            return True, ""
    margin_x = width * 0.25
    margin_y = height * 0.25
    if any(
        x < left - margin_x
        or x > right + margin_x
        or y < top - margin_y
        or y > bottom + margin_y
        for x, y in points
    ):
        return False, "landmarks_outside_box"
    left_eye, right_eye, nose, mouth_left, mouth_right = points
    eye_distance = float(
        np.hypot(right_eye[0] - left_eye[0], right_eye[1] - left_eye[1])
    )
    if eye_distance < width * 0.12 or eye_distance > width * 1.05:
        return False, "implausible_eye_distance"
    if abs(right_eye[1] - left_eye[1]) > height * 0.40:
        return False, "implausible_eye_tilt"
    eye_mid_y = (left_eye[1] + right_eye[1]) / 2.0
    mouth_mid_y = (mouth_left[1] + mouth_right[1]) / 2.0
    if eye_mid_y < top - height * 0.08 or eye_mid_y > top + height * 0.72:
        return False, "implausible_eye_position"
    if mouth_mid_y < eye_mid_y + height * 0.12:
        return False, "mouth_above_eyes"
    if mouth_mid_y > bottom + height * 0.12:
        return False, "mouth_below_box"
    nose_y = nose[1]
    if nose_y < eye_mid_y - height * 0.18 or nose_y > mouth_mid_y + height * 0.18:
        return False, "implausible_nose_position"
    return True, ""


def _merge_face_detections(
    primary: List[Tuple[Tuple[int, int, int, int], Optional[np.ndarray], Optional[float]]],
    extra: List[Tuple[Tuple[int, int, int, int], Optional[np.ndarray], Optional[float]]],
) -> List[Tuple[Tuple[int, int, int, int], Optional[np.ndarray], Optional[float]]]:
    """Combine detections and drop overlapping duplicates from tiles."""
    merged = list(primary)
    for location, crop, confidence in extra:
        duplicate_index = None
        for index, (existing_location, _, _) in enumerate(merged):
            if _boxes_are_same_face(location, existing_location):
                duplicate_index = index
                break
        if duplicate_index is None:
            merged.append((location, crop, confidence))
            continue
        existing_confidence = merged[duplicate_index][2]
        if (confidence or 0.0) > (existing_confidence or 0.0):
            merged[duplicate_index] = (location, crop, confidence)
    return sorted(merged, key=lambda item: (item[0][0], item[0][3]))


def unique_append(values: List[Any], value: Any) -> bool:
    if value not in values:
        values.append(value)
        return True
    return False


def _boxes_are_same_face(
    first: Tuple[int, int, int, int], second: Tuple[int, int, int, int]
) -> bool:
    """Deduplicate overlapping same-face tiles without merging neighbours."""
    iou = _box_iou(first, second)
    if iou >= TILED_DETECTION_IOU_THRESHOLD:
        return True
    top = max(first[0], second[0])
    right = min(first[1], second[1])
    bottom = min(first[2], second[2])
    left = max(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    if intersection <= 0:
        return False
    first_area = max(1, (first[1] - first[3]) * (first[2] - first[0]))
    second_area = max(1, (second[1] - second[3]) * (second[2] - second[0]))
    smaller = min(first_area, second_area)
    size_ratio = max(first_area, second_area) / float(smaller)
    # Tile boundaries can shift one box by several pixels, which lowers IoU
    # below 0.5 even though both boxes cover the same face. Merge such
    # close-sized overlaps while keeping adjacent people separate.
    if iou >= 0.30 and size_ratio <= 1.6:
        return True
    return intersection / float(smaller) >= 0.85 and size_ratio <= 1.5


def _merge_face_detection_candidates(
    primary: List[FaceDetection], extra: List[FaceDetection]
) -> Tuple[List[FaceDetection], int]:
    """Merge detailed detections and return ``(merged, deduplicated_count)``."""
    merged = list(primary)
    deduplicated = 0
    for candidate in extra:
        duplicate_index = None
        for index, existing in enumerate(merged):
            if _boxes_are_same_face(candidate.location, existing.location):
                duplicate_index = index
                break
        if duplicate_index is None:
            merged.append(candidate)
            continue
        deduplicated += 1
        existing = merged[duplicate_index]
        if (candidate.confidence or 0.0) > (existing.confidence or 0.0):
            merged[duplicate_index] = candidate
    merged.sort(key=lambda item: (item.location[0], item.location[3]))
    return merged, deduplicated


def build_face_id(image_path: Path | str, face_index: int) -> str:
    """Return a stable id that is unique per file path and face position.

    The old scheme used only the file stem, so ``a/foto.jpg`` and
    ``b/foto.jpg`` produced the same ids. Besides mixing unrelated faces up,
    that made a second run collide with the rows written by the first one.
    """
    resolved = str(Path(image_path).expanduser().resolve())
    digest = hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:16]
    return f"face_{digest}_{face_index}"


class FaceRecognitionEngine:
    """Detect faces and extract embeddings from the configured model."""
    
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        saved_settings = load_settings()
        self.primary_model = active_embedding_model()
        # Keep legacy public attributes for older integrations. Embedding
        # extraction uses only ``primary_model``; no ensemble is produced.
        self.models = list(getattr(config, "FACE_EMBEDDING_MODELS", [self.primary_model]))
        self.ensemble_enabled = False
        self.detection_model = FACE_RECOGNITION_MODEL
        try:
            saved_model = str(saved_settings.get("detection_model", FACE_RECOGNITION_MODEL)).lower()
            if saved_model in ("hog", "cnn"):
                self.detection_model = saved_model
        except Exception as exc:  # noqa: BLE001 - a broken settings file must not block startup
            logger.warning(f"Could not load detection model setting: {exc}")
        try:
            self.detection_backends = active_detector_backends()
        except Exception as exc:  # noqa: BLE001 - broken settings must not block startup
            logger.warning(f"Could not load detector backend setting: {exc}")
            self.detection_backends = getattr(
                config, 'FACE_DETECTION_BACKENDS', ["scrfd", "retinaface"]
            )
        try:
            self.tiled_detection = active_tiled_detection()
        except Exception as exc:  # noqa: BLE001 - broken settings must not block startup
            logger.warning(f"Could not load tiled detection setting: {exc}")
            self.tiled_detection = "auto"
        try:
            self._detection_policy = active_detection_policy()
        except Exception as exc:  # noqa: BLE001 - policy fallback must not block startup
            logger.warning(f"Could not load detection policy setting: {exc}")
            self._detection_policy = get_detection_policy("balanced")
        self._detection_policy = self._detection_policy.with_overrides(
            tiling=self.tiled_detection
        )
        self.scrfd_model_path = getattr(config, "SCRFD_MODEL_PATH", None) or None
        self._retinaface_model = None
        self.last_detection_diagnostics: Dict[str, Any] = {}
        self.model_cache = {}  # Cache for model loading
        self._aligned_face_crops = OrderedDict()
        self._aligned_face_crops_lock = RLock()

    @property
    def detection_policy(self) -> DetectionPolicy:
        return self._detection_policy

    def set_detection_policy(self, policy: DetectionPolicy | Dict[str, Any] | str) -> DetectionPolicy:
        """Replace the in-memory detection policy for subsequent runs."""
        if isinstance(policy, str):
            policy = get_detection_policy(policy)
        elif isinstance(policy, dict):
            policy = DetectionPolicy.from_dict(policy)
        if not isinstance(policy, DetectionPolicy):
            raise ValueError("policy must be a DetectionPolicy, mapping or profile name")
        self._detection_policy = policy.validate()
        self.tiled_detection = self._detection_policy.tiling
        return self._detection_policy

    def set_detection_model(self, model: str) -> None:
        """Apply a saved detector choice to this engine instance."""
        model = str(model).strip().lower()
        if model not in ("hog", "cnn"):
            raise ValueError("detection model must be 'hog' or 'cnn'")
        self.detection_model = model

    def set_detector_backend(self, backend: str) -> None:
        """Apply a saved detector backend (or ``auto``)."""
        backend = str(backend).strip().lower()
        if backend not in (
            "auto", "retinaface", "mtcnn", "opencv", "yunet",
            "centerface", "ssd", "scrfd",
        ):
            raise ValueError("unsupported detector backend")
        if backend == "auto":
            self.detection_backends = list(
                getattr(config, 'FACE_DETECTION_BACKENDS', ["retinaface", "mtcnn", "opencv"])
            )
        else:
            self.detection_backends = [backend]

    def set_tiled_detection(self, mode: str) -> None:
        """Apply the saved tiled small-face detection mode."""
        mode = str(mode).strip().lower()
        if mode not in ("auto", "off", "always"):
            raise ValueError("tiled detection must be 'auto', 'off' or 'always'")
        self.tiled_detection = mode
        self._detection_policy = self._detection_policy.with_overrides(tiling=mode)

    def _active_policy(self, policy: Optional[DetectionPolicy] = None) -> DetectionPolicy:
        if policy is not None:
            return policy.validate()
        self._detection_policy = self._detection_policy.with_overrides(
            tiling=getattr(self, "tiled_detection", self._detection_policy.tiling)
        )
        return self._detection_policy

    def _should_run_tiled_detection(
        self,
        image: np.ndarray,
        has_detections: bool,
        policy: Optional[DetectionPolicy] = None,
    ) -> bool:
        active = self._active_policy(policy)
        mode = active.tiling
        if mode == "off":
            return False
        height, width = image.shape[:2]
        max_dim = max(height, width)
        if max_dim <= active.tile_size:
            return False
        if mode == "always":
            return True
        # ``auto`` also runs when a large foreground face was found, so it
        # cannot suppress smaller faces in the background/crowd.
        return max_dim >= active.min_tiled_image

    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Return accepted face boxes ``(top, right, bottom, left)``."""
        detections, _diagnostics = self.detect_faces_detailed(image)
        return [detection.location for detection in detections]

    def detect_faces_detailed(
        self,
        image: np.ndarray,
        policy: Optional[DetectionPolicy] = None,
    ) -> Tuple[List[FaceDetection], Dict[str, Any]]:
        """Run adaptive multi-pass detection and return detections + diagnostics.

        Diagnostics count raw candidates, confidence/size/bounds rejections,
        deduplication, passes and elapsed time. Detected faces are returned
        even when later embedding extraction is impossible.
        """
        active = self._active_policy(policy)
        started = time.monotonic()
        budget_seconds = float(active.time_budget_ms) / 1000.0
        diagnostics: Dict[str, Any] = {
            "profile": active.profile,
            "policy": active.to_dict(),
            "passes": [],
            "candidates_raw": 0,
            "accepted": 0,
            "rejected_confidence": 0,
            "rejected_size": 0,
            "rejected_bounds": 0,
            "rejected_unverified": 0,
            "rejected_geometry": 0,
            "deduplicated": 0,
            "detectors_used": [],
            "tiles": 0,
            "budget_exhausted": False,
            "elapsed_ms": 0.0,
        }
        if not isinstance(image, np.ndarray) or image.size == 0 or image.ndim < 2:
            self.last_detection_diagnostics = diagnostics
            return [], diagnostics
        height, width = image.shape[:2]
        candidates: List[FaceDetection] = []
        pass_state = {"count": 0}
        try:
            def budget_left() -> bool:
                if time.monotonic() - started >= budget_seconds:
                    diagnostics["budget_exhausted"] = True
                    return False
                return True

            def begin_pass(name: str, **extra: Any) -> Optional[Dict[str, Any]]:
                if pass_state["count"] >= int(active.max_passes):
                    diagnostics["budget_exhausted"] = True
                    return None
                if not budget_left():
                    return None
                pass_state["count"] += 1
                record = {"name": name, **extra}
                diagnostics["passes"].append(record)
                return record

            def run_view(
                view_rgb: np.ndarray,
                *,
                offset: Tuple[int, int],
                scale: float,
                pass_name: str,
                pass_record: Optional[Dict[str, Any]],
                backends: Optional[List[str]] = None,
            ) -> List[FaceDetection]:
                detector_view = view_rgb
                effective_scale = scale
                if active.detector_input_size > 0 and cv2 is not None:
                    view_height, view_width = view_rgb.shape[:2]
                    max_side = max(view_height, view_width)
                    if max_side > 0 and max_side != active.detector_input_size:
                        factor = float(active.detector_input_size) / float(max_side)
                        target_w = max(1, int(round(view_width * factor)))
                        target_h = max(1, int(round(view_height * factor)))
                        interpolation = cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC
                        detector_view = cv2.resize(view_rgb, (target_w, target_h), interpolation=interpolation)
                        effective_scale = scale * factor
                found = self._run_detection_on_view(
                    detector_view,
                    offset=offset,
                    scale=effective_scale,
                    pass_name=pass_name,
                    policy=active,
                    diagnostics=diagnostics,
                    image_shape=(height, width),
                    backends=backends,
                )
                if pass_record is not None:
                    pass_record["detections"] = len(found)
                return found

            # 1) Original and optional multi-scale passes.
            scales = list(active.scales) or [1.0]
            if 1.0 in scales:
                scales = [1.0] + [scale for scale in scales if scale != 1.0]
            for scale in scales:
                if not budget_left():
                    break
                view = image
                if abs(scale - 1.0) > 1e-6:
                    if cv2 is not None:
                        new_w = max(1, int(round(width * scale)))
                        new_h = max(1, int(round(height * scale)))
                        interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
                        view = cv2.resize(image, (new_w, new_h), interpolation=interpolation)
                    else:  # pragma: no cover
                        continue
                record = begin_pass("original" if abs(scale - 1.0) < 1e-6 else "scale", scale=scale)
                if record is None:
                    break
                candidates.extend(
                    run_view(view, offset=(0, 0), scale=float(scale), pass_name=record["name"], pass_record=record)
                )

            # 2) Overlapping tiled pass. Finding a large face does not disable
            # this pass, which is the main fix for tiny background faces.
            if self._should_run_tiled_detection(image, bool(candidates), active) and budget_left():
                tile_size = min(
                    int(active.tile_size),
                    max(TILED_DETECTION_MIN_TILE, max(height, width) // 2),
                )
                if width > tile_size or height > tile_size:
                    overlap = max(32, int(tile_size * float(active.tile_overlap)))
                    x_ranges = _tile_ranges(width, tile_size, overlap)
                    y_ranges = _tile_ranges(height, tile_size, overlap)
                    record = begin_pass(
                        "tiled",
                        tile_size=tile_size,
                        overlap=overlap,
                        tiles_planned=len(x_ranges) * len(y_ranges),
                    )
                    if record is not None:
                        tiles_run = 0
                        for top, bottom in y_ranges:
                            for left, right in x_ranges:
                                if not budget_left():
                                    break
                                tile = image[top:bottom, left:right]
                                if tile.size == 0:
                                    continue
                                tiles_run += 1
                                candidates.extend(
                                    run_view(
                                        tile,
                                        offset=(int(top), int(left)),
                                        scale=1.0,
                                        pass_name="tiled",
                                        pass_record=None,
                                    )
                                )
                            if diagnostics["budget_exhausted"]:
                                break
                        diagnostics["tiles"] += tiles_run
                        record["tiles_run"] = tiles_run
                        record["detections"] = sum(
                            1
                            for item in candidates
                            if item.source_pass == "tiled"
                        )

            # 3) Selective upscale for small images. This also runs for small
            # group photos that already have a large face, when at least one
            # accepted face is still small relative to the image.
            smallest_face = min(
                (
                    min(item.location[1] - item.location[3], item.location[2] - item.location[0])
                    for item in candidates
                ),
                default=0,
            )
            needs_upscale = (
                not candidates
                or smallest_face <= max(12, int(0.15 * min(height, width)))
            )
            if (
                needs_upscale
                and budget_left()
                and active.upscale != "off"
                and active.upscale_factor > 0
                and max(height, width) < active.min_tiled_image
            ):
                factor = active.upscale_factor
                record = begin_pass("upscaled", scale=factor)
                if record is not None and cv2 is not None:
                    new_w = max(1, int(round(width * factor)))
                    new_h = max(1, int(round(height * factor)))
                    upscaled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                    candidates.extend(
                        run_view(
                            upscaled,
                            offset=(0, 0),
                            scale=factor,
                            pass_name="upscaled",
                            pass_record=record,
                        )
                    )
                    # Tile the upscaled view too, so tiny faces get the
                    # detector's full resolution.
                    if (
                        active.tiling != "off"
                        and budget_left()
                        and max(new_h, new_w) > int(active.tile_size)
                    ):
                        tile_size = min(
                            int(active.tile_size),
                            max(TILED_DETECTION_MIN_TILE, max(new_h, new_w) // 2),
                        )
                        overlap = max(32, int(tile_size * float(active.tile_overlap)))
                        up_x_ranges = _tile_ranges(new_w, tile_size, overlap)
                        up_y_ranges = _tile_ranges(new_h, tile_size, overlap)
                        up_tiles_run = 0
                        for top, bottom in up_y_ranges:
                            for left, right in up_x_ranges:
                                if not budget_left():
                                    break
                                tile = upscaled[top:bottom, left:right]
                                if tile.size == 0:
                                    continue
                                up_tiles_run += 1
                                candidates.extend(
                                    run_view(
                                        tile,
                                        offset=(
                                            int(round(top / factor)),
                                            int(round(left / factor)),
                                        ),
                                        scale=factor,
                                        pass_name="upscaled_tiles",
                                        pass_record=None,
                                    )
                                )
                            if diagnostics["budget_exhausted"]:
                                break
                        diagnostics["tiles"] += up_tiles_run
                        record["upscaled_tiles_run"] = up_tiles_run

            # 4) Optional selective second detector (for example SCRFD when
            # RetinaFace found nothing, or always for an explicit ensemble).
            if active.secondary_mode != "off" and budget_left():
                should_try_secondary = active.secondary_mode == "always" or not candidates
                secondary_name = active.secondary_backend
                secondary_available = True
                if secondary_name == "scrfd":
                    status = get_scrfd_detector(self.scrfd_model_path).status()
                    diagnostics["scrfd_status"] = status
                    secondary_available = bool(status.get("available"))
                    if not secondary_available:
                        # Never substitute MTCNN/OpenCV silently: they produced
                        # false faces on non-face images when SCRFD was missing.
                        diagnostics["secondary_unavailable"] = True
                if (
                    should_try_secondary
                    and secondary_available
                    and secondary_name not in diagnostics["detectors_used"]
                ):
                    if secondary_name == "scrfd" or secondary_name in (
                        "retinaface", "mtcnn", "yunet", "opencv"
                    ):
                        record = begin_pass("secondary", backend=secondary_name)
                        if record is not None:
                            candidates.extend(
                                run_view(
                                    image,
                                    offset=(0, 0),
                                    scale=1.0,
                                    pass_name="secondary",
                                    pass_record=record,
                                    backends=[secondary_name],
                                )
                            )

            merged, deduplicated = _merge_face_detection_candidates([], candidates)
            diagnostics["deduplicated"] = deduplicated
            diagnostics["accepted"] = len(merged)

            # Optional dlib/Haar fallbacks are opt-in only: they expose no
            # calibrated confidence and produced false faces on maps, charts,
            # logos and documents when the primary detector found nothing.
            if not merged and active.fallback_detectors:
                fallback_detections = self._detect_with_fallback_detectors(
                    image, active, diagnostics
                )
                if fallback_detections:
                    merged, extra_dedup = _merge_face_detection_candidates([], fallback_detections)
                    diagnostics["deduplicated"] += extra_dedup
                    diagnostics["accepted"] = len(merged)

            # Reject detections whose five-point landmarks are geometrically
            # impossible for a face.  Real detectors occasionally place a box
            # on a logo, reflection or texture and emit eye/mouth points in the
            # wrong place; a box without landmarks stays compatible with test
            # doubles and older custom detectors.  This is a precision guard:
            # a rejected false box is better than a wrong person in a group.
            if merged:
                verified: List[FaceDetection] = []
                reasons = diagnostics.setdefault("rejected_geometry_reasons", {})
                for detection in merged:
                    valid, reason = _verify_face_geometry(
                        detection.location, detection.landmarks, (width, height)
                    )
                    if not valid:
                        diagnostics["rejected_geometry"] += 1
                        reasons[reason] = int(reasons.get(reason, 0)) + 1
                        continue
                    verified.append(detection)
                merged = verified
                diagnostics["accepted"] = len(merged)

            crops: Dict[Tuple[int, int, int, int], np.ndarray] = {}
            confidences: Dict[Tuple[int, int, int, int], Optional[float]] = {}
            landmarks: Dict[Tuple[int, int, int, int], Optional[List[Tuple[float, float]]]] = {}
            sources: Dict[Tuple[int, int, int, int], str] = {}
            for detection in merged:
                confidences[detection.location] = detection.confidence
                landmarks[detection.location] = detection.landmarks
                sources[detection.location] = detection.backend
                if detection.crop is not None:
                    crops[detection.location] = detection.crop
            if merged:
                self._remember_aligned_face_crops(
                    image, crops, confidences, landmarks, sources
                )
            diagnostics["elapsed_ms"] = round((time.monotonic() - started) * 1000.0, 2)
            self.last_detection_diagnostics = diagnostics
            return merged, diagnostics
        except Exception as exc:  # noqa: BLE001 - detection must not crash indexing
            logger.error("Error in face detection: %s", exc)
            diagnostics["error"] = str(exc)
            diagnostics["elapsed_ms"] = round((time.monotonic() - started) * 1000.0, 2)
            self.last_detection_diagnostics = diagnostics
            return [], diagnostics

    def _detect_with_fallback_detectors(
        self,
        image: np.ndarray,
        policy: DetectionPolicy,
        diagnostics: Dict[str, Any],
    ) -> List[FaceDetection]:
        height, width = image.shape[:2]
        try:
            if face_recognition is None:
                raise RuntimeError(
                    "face_recognition is unavailable "
                    f"({_FACE_RECOGNITION_IMPORT_ERROR})"
                )
            face_locations = face_recognition.face_locations(
                image,
                number_of_times_to_upsample=1,
                model=self.detection_model,
            )
            valid_locations = self._filter_valid_faces(
                face_locations, image.shape[:2], min_face_size=policy.min_face_size
            )
            diagnostics["candidates_raw"] += len(face_locations or [])
            diagnostics["rejected_size"] += len(face_locations or []) - len(valid_locations)
            if valid_locations:
                diagnostics["detectors_used"].append("face_recognition")
                return [
                    FaceDetection(
                        location=box,
                        confidence=0.0,
                        backend="face_recognition",
                        source_pass="fallback",
                    )
                    for box in valid_locations
                ]
        except Exception as exc:  # noqa: BLE001
            logger.debug("face_recognition detection failed: %s", exc)
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=6,
                minSize=(policy.min_face_size, policy.min_face_size),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )
            boxes = [(int(y), int(x + w), int(y + h), int(x)) for (x, y, w, h) in faces]
            valid_locations = self._filter_valid_faces(
                boxes, image.shape[:2], min_face_size=policy.min_face_size
            )
            diagnostics["candidates_raw"] += len(boxes)
            diagnostics["rejected_size"] += len(boxes) - len(valid_locations)
            if valid_locations:
                diagnostics["detectors_used"].append("opencv_haar")
                return [
                    FaceDetection(
                        location=box,
                        confidence=0.0,
                        backend="opencv_haar",
                        source_pass="fallback",
                    )
                    for box in valid_locations
                ]
        except Exception as exc:  # noqa: BLE001
            logger.debug("OpenCV detection failed: %s", exc)
        return []

    def _run_detection_on_view(
        self,
        view_rgb: np.ndarray,
        *,
        offset: Tuple[int, int],
        scale: float,
        pass_name: str,
        policy: DetectionPolicy,
        diagnostics: Dict[str, Any],
        image_shape: Tuple[int, int],
        backends: Optional[List[str]] = None,
    ) -> List[FaceDetection]:
        """Run configured detector(s) on one original/tile/scaled view."""
        selected = list(backends or self.detection_backends)
        # When a single secondary backend was requested, keep it even if it is
        # not in the normal configured order.
        unique = list(dict.fromkeys(backend for backend in selected if backend))
        found: List[FaceDetection] = []
        primary_is_scrfd = bool(unique and unique[0] == "scrfd")
        deepface_backends = [backend for backend in unique if backend != "scrfd"]

        if primary_is_scrfd:
            scrfd_found = self._run_scrfd_on_view(
                view_rgb, offset, scale, pass_name, policy, diagnostics, image_shape
            )
            found.extend(scrfd_found)
            if not found and deepface_backends:
                found.extend(
                    self._run_deepface_on_view(
                        view_rgb, deepface_backends, offset, scale, pass_name,
                        policy, diagnostics, image_shape,
                    )
                )
        else:
            found.extend(
                self._run_deepface_on_view(
                    view_rgb, deepface_backends, offset, scale, pass_name,
                    policy, diagnostics, image_shape,
                )
            )
        return found

    def _run_scrfd_on_view(
        self,
        view_rgb: np.ndarray,
        offset: Tuple[int, int],
        scale: float,
        pass_name: str,
        policy: DetectionPolicy,
        diagnostics: Dict[str, Any],
        image_shape: Tuple[int, int],
    ) -> List[FaceDetection]:
        detector = get_scrfd_detector(self.scrfd_model_path)
        status = detector.status()
        diagnostics["scrfd_status"] = status
        if not status.get("available"):
            return []
        try:
            bgr = (
                cv2.cvtColor(view_rgb, cv2.COLOR_RGB2BGR)
                if view_rgb.ndim == 3 and view_rgb.shape[2] == 3
                else view_rgb
            )
            # Small aligned crops (for example 112 px CASIA/CFP thumbnails)
            # are upscaled too much by a fixed 640 px SCRFD input; the 10G
            # detector finds them reliably at 320 px. Large photos and tiles
            # keep the configured input size.
            scrfd_input_size: int | None = None
            configured_size = int(getattr(policy, "detector_input_size", 0) or 0)
            view_max_dim = max(view_rgb.shape[:2])
            if configured_size > 0:
                scrfd_input_size = configured_size
            elif view_max_dim <= 512 and int(detector.input_size) > 320:
                scrfd_input_size = 320
            diagnostics.setdefault("scrfd_input_sizes", [])
            if scrfd_input_size and scrfd_input_size not in diagnostics["scrfd_input_sizes"]:
                diagnostics["scrfd_input_sizes"].append(scrfd_input_size)
            raw_detections = detector.detect(
                bgr,
                min_confidence=float(policy.min_confidence),
                input_size=scrfd_input_size,
            )
        except Exception as exc:  # noqa: BLE001 - optional backend
            logger.debug("SCRFD detection failed: %s", exc)
            diagnostics["scrfd_error"] = str(exc)
            return []
        diagnostics["candidates_raw"] += len(raw_detections)
        accepted: List[FaceDetection] = []
        height, width = image_shape
        off_y, off_x = offset
        for detection in raw_detections:
            local_top, local_right, local_bottom, local_left = detection.location
            top = off_y + int(round(local_top / scale))
            right = off_x + int(round(local_right / scale))
            bottom = off_y + int(round(local_bottom / scale))
            left = off_x + int(round(local_left / scale))
            clipped, reason = self._clip_and_validate_box(
                (top, right, bottom, left), (height, width), policy.min_face_size
            )
            if clipped is None:
                diagnostics[reason] += 1
                continue
            mapped_landmarks = None
            if detection.landmarks:
                mapped_landmarks = [
                    (off_x + float(px) / scale, off_y + float(py) / scale)
                    for px, py in detection.landmarks
                ]
            crop = None
            if detection.landmarks:
                local_crop = align_crop_with_landmarks(view_rgb, detection.landmarks, 112)
                if local_crop is not None:
                    crop = local_crop
            accepted.append(
                FaceDetection(
                    location=clipped,
                    confidence=float(detection.confidence),
                    crop=crop,
                    landmarks=mapped_landmarks,
                    backend="scrfd",
                    source_pass=pass_name,
                    scale=scale,
                )
            )
        if accepted:
            unique_append(diagnostics["detectors_used"], "scrfd")
        return accepted

    def _run_deepface_on_view(
        self,
        view_rgb: np.ndarray,
        backends: List[str],
        offset: Tuple[int, int],
        scale: float,
        pass_name: str,
        policy: DetectionPolicy,
        diagnostics: Dict[str, Any],
        image_shape: Tuple[int, int],
    ) -> List[FaceDetection]:
        extract_faces = getattr(DeepFace, "extract_faces", None)
        if not callable(extract_faces) or not backends:
            return []
        try:
            detector_image = (
                cv2.cvtColor(view_rgb, cv2.COLOR_RGB2BGR)
                if view_rgb.ndim == 3 and view_rgb.shape[2] == 3
                else view_rgb
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not prepare DeepFace detector input: %s", exc)
            return []
        treat_all = policy.secondary_mode == "always"
        collected: List[FaceDetection] = []
        attempted = diagnostics.setdefault("attempted_backends", [])
        for backend in backends:
            if backend not in attempted:
                attempted.append(backend)
            detections = None
            # DeepFace hard-codes the RetinaFace threshold at 0.9. Call the
            # local RetinaFace model directly so the policy's lower confidence
            # threshold can find small or blurry faces as well.
            if backend == "retinaface" and DeepFace is _DEEPFACE_CLASS:
                detections = self._run_direct_retinaface(
                    detector_image, policy.min_confidence, view_rgb=view_rgb
                )
            if detections is None:
                try:
                    detections = extract_faces(
                        img_path=detector_image,
                        detector_backend=backend,
                        enforce_detection=False,
                        align=True,
                        color_face="rgb",
                        normalize_face=False,
                    )
                except Exception as exc:  # noqa: BLE001 - try the next available backend
                    logger.debug("DeepFace/%s face detection failed: %s", backend, exc)
                    continue
            diagnostics["candidates_raw"] += len(detections or [])
            accepted: List[FaceDetection] = []
            height, width = image_shape
            off_y, off_x = offset
            for detection in detections or []:
                area = detection.get("facial_area") or {}
                try:
                    confidence = float(detection.get("confidence") or 0.0)
                except (TypeError, ValueError):
                    confidence = 0.0
                # DeepFace returns the entire image as a fallback box when a
                # backend finds no face and detection is not enforced. A
                # missing/zero confidence is not a real detection.
                if not np.isfinite(confidence) or confidence < policy.min_confidence:
                    diagnostics["rejected_confidence"] += 1
                    continue
                # DeepFace's OpenCV Haar backend derives its confidence from
                # raw cascade weights, so false positives on maps, charts and
                # logos score higher than real faces. Require both eye
                # landmarks that the OpenCV client finds inside the box.
                if backend == "opencv" and not (
                    area.get("left_eye") and area.get("right_eye")
                ):
                    diagnostics["rejected_unverified"] = (
                        diagnostics.get("rejected_unverified", 0) + 1
                    )
                    continue
                x, y = int(area.get("x", 0)), int(area.get("y", 0))
                box_width, box_height = int(area.get("w", 0)), int(area.get("h", 0))
                if box_width <= 0 or box_height <= 0:
                    diagnostics["rejected_bounds"] += 1
                    continue
                local_top, local_right, local_bottom, local_left = (
                    y, x + box_width, y + box_height, x
                )
                top = off_y + int(round(local_top / scale))
                right = off_x + int(round(local_right / scale))
                bottom = off_y + int(round(local_bottom / scale))
                left = off_x + int(round(local_left / scale))
                clipped, reason = self._clip_and_validate_box(
                    (top, right, bottom, left), (height, width), policy.min_face_size
                )
                if clipped is None:
                    diagnostics[reason] += 1
                    continue
                face_crop = detection.get("face")
                if not isinstance(face_crop, np.ndarray) or face_crop.size == 0:
                    face_crop = None
                else:
                    face_crop = np.ascontiguousarray(face_crop)
                landmarks = self._map_deepface_landmarks(
                    detection.get("landmarks"), off_x, off_y, scale
                )
                accepted.append(
                    FaceDetection(
                        location=clipped,
                        confidence=confidence,
                        crop=face_crop,
                        landmarks=landmarks,
                        backend=backend,
                        source_pass=pass_name,
                        scale=scale,
                    )
                )
            if accepted:
                unique_append(diagnostics["detectors_used"], backend)
                logger.debug("DeepFace/%s detected %d face(s)", backend, len(accepted))
                collected.extend(accepted)
                if not treat_all:
                    return collected
        return collected

    def _run_direct_retinaface(
        self,
        detector_image: np.ndarray,
        threshold: float,
        view_rgb: Optional[np.ndarray] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """Run RetinaFace with a configurable threshold (DeepFace uses 0.9)."""
        try:
            from retinaface import RetinaFace as retinaface_api
        except Exception:  # noqa: BLE001 - fall back to DeepFace wrapper
            return None
        try:
            if self._retinaface_model is None:
                self._retinaface_model = retinaface_api.build_model()
            raw = retinaface_api.detect_faces(
                detector_image,
                model=self._retinaface_model,
                threshold=float(threshold),
                allow_upscaling=True,
            )
        except Exception as exc:  # noqa: BLE001 - fall back to DeepFace wrapper
            logger.debug("Direct RetinaFace detection failed: %s", exc)
            return None
        results: List[Dict[str, Any]] = []
        for item in (raw or {}).values():
            try:
                area = item.get("facial_area") or []
                x1, y1, x2, y2 = (int(value) for value in area[:4])
                score = float(item.get("score") or 0.0)
            except (TypeError, ValueError):
                continue
            if x2 <= x1 or y2 <= y1:
                continue
            landmarks_raw = item.get("landmarks") or {}
            landmarks: Dict[str, Tuple[float, float]] = {}
            points: List[Tuple[float, float]] = []
            for key, value in landmarks_raw.items():
                try:
                    px, py = float(value[0]), float(value[1])
                except (TypeError, ValueError, IndexError):
                    continue
                landmarks[key] = (px, py)
                points.append((px, py))
            face_crop = None
            if view_rgb is not None and len(points) >= 5:
                face_crop = align_crop_with_landmarks(view_rgb, points, 112)
            results.append(
                {
                    "facial_area": {"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1},
                    "confidence": score,
                    "landmarks": landmarks or None,
                    "face": face_crop,
                }
            )
        return results

    def _map_deepface_landmarks(
        self,
        raw: Any,
        off_x: int,
        off_y: int,
        scale: float,
    ) -> Optional[List[Tuple[float, float]]]:
        if not raw:
            return None
        points: List[Tuple[float, float]] = []
        try:
            if isinstance(raw, dict):
                values = raw.values()
            else:
                values = raw
            for point in values:
                if isinstance(point, dict):
                    px = float(point.get("x", 0))
                    py = float(point.get("y", 0))
                else:
                    px, py = float(point[0]), float(point[1])
                points.append((off_x + px / scale, off_y + py / scale))
        except (TypeError, ValueError, IndexError):
            return None
        return points or None

    def _clip_and_validate_box(
        self,
        location: Tuple[int, int, int, int],
        image_shape: Tuple[int, int],
        min_face_size: int,
    ) -> Tuple[Optional[Tuple[int, int, int, int]], str]:
        height, width = image_shape
        top, right, bottom, left = location
        if right <= left or bottom <= top:
            return None, "rejected_bounds"
        if right <= 0 or bottom <= 0 or left >= width or top >= height:
            return None, "rejected_bounds"
        clipped = (
            max(0, min(height, top)),
            max(0, min(width, right)),
            max(0, min(height, bottom)),
            max(0, min(width, left)),
        )
        face_width = clipped[1] - clipped[3]
        face_height = clipped[2] - clipped[0]
        if face_width <= 0 or face_height <= 0:
            return None, "rejected_bounds"
        if face_width < min_face_size or face_height < min_face_size:
            return None, "rejected_size"
        return clipped, ""

    # Compatibility wrappers for integrations that called the old private
    # helpers directly.
    def _deepface_detections_for_image(
        self, detector_image: np.ndarray, backends: List[str]
    ) -> List[Tuple[Tuple[int, int, int, int], Optional[np.ndarray], Optional[float]]]:
        rgb = cv2.cvtColor(detector_image, cv2.COLOR_BGR2RGB) if detector_image.ndim == 3 else detector_image
        diagnostics: Dict[str, Any] = {
            "candidates_raw": 0, "rejected_confidence": 0,
            "rejected_size": 0, "rejected_bounds": 0, "detectors_used": [],
        }
        found = self._run_deepface_on_view(
            rgb, list(backends), (0, 0), 1.0, "original",
            self._active_policy(), diagnostics, rgb.shape[:2],
        )
        return [(item.location, item.crop, item.confidence) for item in found]

    def _detect_faces_with_deepface(
        self, image: np.ndarray
    ) -> List[Tuple[Tuple[int, int, int, int], Optional[np.ndarray], Optional[float]]]:
        detector_image = (
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            if image.ndim == 3 and image.shape[2] == 3 else image
        )
        return self._deepface_detections_for_image(
            detector_image,
            [b for b in dict.fromkeys(self.detection_backends) if b != "scrfd"],
        )

    def _detect_faces_with_deepface_tiled(
        self, image: np.ndarray
    ) -> List[Tuple[Tuple[int, int, int, int], Optional[np.ndarray], Optional[float]]]:
        detections, _ = self.detect_faces_detailed(image)
        return [
            (item.location, item.crop, item.confidence)
            for item in detections if item.source_pass == "tiled"
        ]

    def _remember_aligned_face_crops(
        self,
        image: np.ndarray,
        crops: Dict[Tuple[int, int, int, int], np.ndarray],
        confidences: Optional[Dict[Tuple[int, int, int, int], Optional[float]]] = None,
        landmarks: Optional[Dict[Tuple[int, int, int, int], Any]] = None,
        sources: Optional[Dict[Tuple[int, int, int, int], str]] = None,
    ) -> None:
        """Cache aligned crops/scores/landmarks without retaining source images."""
        image_key = id(image)
        with self._aligned_face_crops_lock:
            self._aligned_face_crops[image_key] = (
                weakref_ref(image),
                dict(crops),
                dict(confidences or {}),
                dict(landmarks or {}),
                dict(sources or {}),
            )
            self._aligned_face_crops.move_to_end(image_key)
            while len(self._aligned_face_crops) > 8:
                self._aligned_face_crops.popitem(last=False)

    def _get_aligned_face_crop(
        self, image: np.ndarray, location: Tuple[int, int, int, int]
    ) -> Optional[np.ndarray]:
        """Return the reusable aligned crop associated with one image and box."""
        image_key = id(image)
        with self._aligned_face_crops_lock:
            cached = self._aligned_face_crops.get(image_key)
            if cached is None or cached[0]() is not image:
                if cached is not None and cached[0]() is None:
                    self._aligned_face_crops.pop(image_key, None)
                return None
            self._aligned_face_crops.move_to_end(image_key)
            return cached[1].get(tuple(location))

    def get_detection_confidence(
        self, image: np.ndarray, location: Tuple[int, int, int, int]
    ) -> Optional[float]:
        """Return the primary detector's confidence for a cached face box."""
        image_key = id(image)
        with self._aligned_face_crops_lock:
            cached = self._aligned_face_crops.get(image_key)
            if cached is None or cached[0]() is not image:
                return None
            return cached[2].get(tuple(location))

    def get_face_landmarks(
        self, image: np.ndarray, location: Tuple[int, int, int, int]
    ) -> Optional[List[Tuple[float, float]]]:
        """Return cached landmarks in original image coordinates, if available."""
        image_key = id(image)
        with self._aligned_face_crops_lock:
            cached = self._aligned_face_crops.get(image_key)
            if cached is None or cached[0]() is not image:
                return None
            landmarks = cached[3] if len(cached) > 3 else {}
            return landmarks.get(tuple(location))

    def get_detection_backend(
        self, image: np.ndarray, location: Tuple[int, int, int, int]
    ) -> Optional[str]:
        """Return which detector produced a cached face box."""
        image_key = id(image)
        with self._aligned_face_crops_lock:
            cached = self._aligned_face_crops.get(image_key)
            if cached is None or cached[0]() is not image:
                return None
            sources = cached[4] if len(cached) > 4 else {}
            return sources.get(tuple(location))

    def detect_faces_with_scores(
        self, image: np.ndarray
    ) -> List[Tuple[Tuple[int, int, int, int], Optional[float]]]:
        """Return detected boxes with detector confidence where available.

        Fallback detectors (dlib/Haar) do not expose a calibrated confidence;
        their entries report ``0.0`` so a minimum score filters them out.
        """
        return [
            (location, self.get_detection_confidence(image, location))
            for location in self.detect_faces(image)
        ]
    
    def _filter_valid_faces(
        self,
        face_locations: List[Tuple[int, int, int, int]],
        image_shape: Tuple[int, int],
        allow_full_frame: bool = False,
        min_face_size: Optional[int] = None,
    ) -> List[Tuple[int, int, int, int]]:
        """Filter face detections based on configured size and position limits."""
        try:
            valid_faces = []
            height, width = image_shape
            if min_face_size is None:
                min_face_size = self._active_policy().min_face_size
            min_side = int(min_face_size)
            
            for top, right, bottom, left in face_locations:
                # Ensure coordinates are within image bounds
                # Face boxes use an exclusive bottom/right edge, so the image
                # dimensions themselves are valid upper bounds.
                top = max(0, min(height, top))
                bottom = max(0, min(height, bottom))
                left = max(0, min(width, left))
                right = max(0, min(width, right))
                
                # Calculate face dimensions
                face_width = right - left
                face_height = bottom - top
                
                # Apply size constraints
                if face_width >= min_side and face_height >= min_side:
                    # Keep close-up portraits; the generic dlib/Haar path
                    # rejects boxes spanning almost the whole image, while
                    # confidence-filtered DeepFace boxes may legitimately do so.
                    if allow_full_frame or (
                        face_width < width * 0.98 and face_height < height * 0.98
                    ):
                        valid_faces.append((top, right, bottom, left))
                    else:
                        logger.debug(f"Filtered out oversized face: {face_width}x{face_height}")
                else:
                    logger.debug(f"Filtered out undersized face: {face_width}x{face_height}")
                    
            return valid_faces
            
        except Exception as e:
            logger.error(f"Error filtering faces: {e}")
            return face_locations

    def get_face_crop(
        self, image: np.ndarray, face_location: Tuple[int, int, int, int]
    ) -> Optional[np.ndarray]:
        """Return the same aligned or padded crop used to build the embedding."""
        try:
            crop = self._get_aligned_face_crop(image, face_location)
            if crop is not None:
                return crop

            landmarks = self.get_face_landmarks(image, face_location)
            if landmarks:
                aligned = align_crop_with_landmarks(image, landmarks, 112)
                if aligned is not None:
                    return aligned

            top, right, bottom, left = face_location
            height, width = image.shape[:2]
            padding = 10
            face_top = max(0, top - padding)
            face_bottom = min(height, bottom + padding)
            face_left = max(0, left - padding)
            face_right = min(width, right + padding)
            crop = image[face_top:face_bottom, face_left:face_right]
            return crop if crop.size else None
        except Exception as exc:  # noqa: BLE001 - invalid boxes should not crash UI
            logger.debug("Could not extract crop for face %s: %s", face_location, exc)
            return None
    
    def extract_embedding_from_crop(
        self,
        face_image: np.ndarray,
        face_box_size: Optional[Tuple[int, int]] = None,
    ) -> Optional[np.ndarray]:
        """Extract one embedding from a ready RGB face crop.

        The crop is expected to use the active pipeline's alignment (usually
        the 112 px ArcFace template). The Live camera uses this after aligning
        YuNet landmarks with the same template, so live embeddings stay
        comparable with the stored index.
        """
        try:
            if not isinstance(face_image, np.ndarray):
                return None
            if face_image.size == 0 or face_image.ndim < 2:
                return None

            # Difficult-face enhancement is opt-in and non-generative; by
            # default the detector crop stays untouched for compatibility.
            policy = self._active_policy()
            if policy.enhance != "off":
                if face_box_size is None:
                    face_box_size = (face_image.shape[1], face_image.shape[0])
                quality = assess_face_quality(
                    face_image,
                    face_box_size=face_box_size,
                )
                face_image, applied = enhance_face_crop(
                    face_image,
                    mode=policy.enhance,
                    quality_flags=quality.get("flags"),
                )
                if applied:
                    logger.debug("Applied non-generative crop enhancement: %s", applied)
            if face_image is None:
                logger.debug("Enhancement produced no crop")
                return None

            # Very small crops are retained so they can still be attempted;
            # the vector store marks low-quality embeddings as low trust.
            if face_image.shape[0] < 4 or face_image.shape[1] < 4:
                logger.debug(f"Face too small to embed: {face_image.shape}")
                return None

            # Keep the detector crop at its original resolution. DeepFace
            # resizes to the model's actual input size; forcing every crop to
            # 224x224 and applying CLAHE/blur here discards detail and changes
            # the model's expected pixel distribution.
            try:
                embedding = self._extract_single_model_embedding(face_image, self.primary_model)
                if embedding is not None:
                    logger.debug(f"Fast embedding extraction with {self.primary_model}")
                    return self._finalize_embedding(embedding, [self.primary_model])
            except Exception as model_e:
                logger.debug(f"Primary model {self.primary_model} failed: {model_e}")

            # Never mix embeddings from different recognition models. The
            # face_recognition fallback produces 128-dimensional dlib vectors,
            # while the configured DeepFace model normally contains 512 values.
            # Mixing them makes Chroma writes/searches fail or compares
            # incompatible feature spaces. Report extraction failure instead.
            logger.warning(
                "Embedding extraction failed for the configured model %s; "
                "skipping this face rather than creating an incompatible vector",
                self.primary_model,
            )
            return None

        except Exception as e:
            logger.error(f"Error extracting face embedding: {e}")
            return None

    def extract_face_embedding(self, image: np.ndarray, face_location: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        """
        Extract face embedding using optimized single model approach for speed

        Args:
            image: Input image
            face_location: Face bounding box (top, right, bottom, left)

        Returns:
            Face embedding vector or None if extraction fails
        """
        try:
            # Use the same crop for UI preview and embedding. DeepFace results
            # provide an eye-aligned RGB crop; dlib/Haar use a padded source box.
            face_image = self.get_face_crop(image, face_location)
            if face_image is None:
                logger.debug("No crop available for face at %s", face_location)
                return None
            top, right, bottom, left = face_location
            return self.extract_embedding_from_crop(
                face_image, face_box_size=(right - left, bottom - top)
            )
        except Exception as e:
            logger.error(f"Error extracting face embedding: {e}")
            return None
    
    def _preprocess_face_advanced(self, face_image: np.ndarray) -> np.ndarray:
        """
        Advanced face preprocessing with alignment and enhancement
        
        Args:
            face_image: Raw face image
            
        Returns:
            Preprocessed and aligned face image
        """
        try:
            # Step 1: Basic preprocessing
            face_processed = self._preprocess_face(face_image)
            
            # Step 2: Face alignment (if landmarks can be detected)
            try:
                # Try to detect and align face landmarks
                face_aligned = self._align_face(face_processed)
                if face_aligned is not None:
                    face_processed = face_aligned
            except Exception as align_e:
                logger.debug(f"Face alignment failed, using basic preprocessing: {align_e}")
            
            # Step 3: Advanced enhancement
            face_enhanced = self._enhance_face_quality(face_processed)
            
            return face_enhanced
            
        except Exception as e:
            logger.warning(f"Advanced face preprocessing failed: {e}, using basic")
            return self._preprocess_face(face_image)
    
    def _align_face(self, face_image: np.ndarray) -> Optional[np.ndarray]:
        """
        Align face using detected landmarks for better embeddings
        """
        try:
            # This is a simplified alignment - in a full implementation,
            # you would use dlib or similar for proper landmark detection
            # For now, we'll just ensure the face is properly centered and rotated
            
            # Use basic alignment based on face region
            height, width = face_image.shape[:2]
            center_x, center_y = width // 2, height // 2
            
            # Apply slight rotation correction if needed
            angle = 0  # Could be computed from eye positions
            M = cv2.getRotationMatrix2D((center_x, center_y), angle, 1.0)
            aligned = cv2.warpAffine(face_image, M, (width, height))
            
            return aligned
            
        except Exception as e:
            logger.debug(f"Face alignment error: {e}")
            return None
    
    def _enhance_face_quality(self, face_image: np.ndarray) -> np.ndarray:
        """
        Apply quality enhancement techniques
        """
        try:
            # Sharpening filter
            kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            sharpened = cv2.filter2D(face_image, -1, kernel)
            
            # Blend original and sharpened (subtle enhancement)
            enhanced = cv2.addWeighted(face_image, 0.7, sharpened, 0.3, 0)
            
            return enhanced
            
        except Exception as e:
            logger.debug(f"Face enhancement failed: {e}")
            return face_image
    
    def _extract_single_model_embedding(self, face_image: np.ndarray, model_name: str) -> Optional[np.ndarray]:
        """
        Extract embedding using a single DeepFace model
        """
        try:
            # DeepFace's ndarray API accepts BGR arrays. Our image loader and
            # detector pipeline use RGB, so convert explicitly at this
            # boundary instead of silently swapping red and blue channels.
            model_image = (
                cv2.cvtColor(face_image, cv2.COLOR_RGB2BGR)
                if face_image.ndim == 3 and face_image.shape[2] == 3
                else face_image
            )
            embedding = DeepFace.represent(
                model_image,
                model_name=model_name, 
                enforce_detection=False,
                detector_backend='skip',
                # Each model receives the normalization defined in the model
                # registry; model-specific scaling must never be mixed.
                normalization=normalization_for(model_name, 'base'),
            )
            
            if isinstance(embedding, list) and len(embedding) > 0:
                embedding_vector = np.array(embedding[0]['embedding'], dtype=np.float32)
            else:
                embedding_vector = np.array(embedding['embedding'], dtype=np.float32)
            
            return self._advanced_normalize_embedding(embedding_vector)
            
        except Exception as e:
            logger.debug(f"Single model extraction failed for {model_name}: {e}")
            return None
    
    def _combine_embeddings(self, embeddings: List[np.ndarray], models: List[str]) -> np.ndarray:
        """
        Combine multiple embeddings using weighted average
        """
        try:
            # Weights based on model accuracy (can be tuned)
            model_weights = {
                "Facenet512": 0.4,
                "ArcFace": 0.3, 
                "VGG-Face": 0.2,
                "Facenet": 0.1
            }
            
            # Normalize weights to sum to 1
            weights = [model_weights.get(model, 0.1) for model in models]
            weights = np.array(weights) / sum(weights)
            
            # Weighted average
            combined = np.zeros_like(embeddings[0])
            for i, embedding in enumerate(embeddings):
                combined += weights[i] * embedding
            
            return combined.astype(np.float32)
            
        except Exception as e:
            logger.warning(f"Embedding combination failed: {e}, using first embedding")
            return embeddings[0]
    
    def _finalize_embedding(self, embedding: np.ndarray, models_used: List[str]) -> np.ndarray:
        """
        Finalize embedding with quality assurance
        """
        try:
            # Final normalization
            final_embedding = self._advanced_normalize_embedding(embedding)
            
            # Add metadata (for debugging)
            logger.debug(f"Finalized embedding using models: {models_used}")
            
            return final_embedding
            
        except Exception as e:
            logger.error(f"Embedding finalization failed: {e}")
            return embedding
    
    def _extract_fallback_embedding(self, face_image: np.ndarray) -> Optional[np.ndarray]:
        """
        Fallback embedding extraction using face_recognition library
        """
        if face_recognition is None:
            return None

        try:
            logger.debug("Using fallback face_recognition method with preprocessing")
            
            face_encodings = face_recognition.face_encodings(
                face_image,
                model="large"  # Use larger, more accurate model
            )
            
            if len(face_encodings) > 0:
                embedding_vector = face_encodings[0].astype(np.float32)
                embedding_vector = self._advanced_normalize_embedding(embedding_vector)
                
                if self._validate_embedding_quality(embedding_vector):
                    logger.debug(f"Fallback embedding extracted successfully")
                    return embedding_vector
                else:
                    logger.warning("Fallback embedding also low quality")
                    
        except Exception as fallback_e:
            logger.error(f"Fallback embedding extraction failed: {fallback_e}")
        
        return None
    
    def _preprocess_face(self, face_image: np.ndarray) -> np.ndarray:
        """
        Advanced face preprocessing for better embedding quality
        
        Args:
            face_image: Raw face image
            
        Returns:
            Preprocessed face image
        """
        try:
            # Resize to optimal size for face recognition (224x224 for most models)
            target_size = (224, 224)
            face_resized = cv2.resize(face_image, target_size, interpolation=cv2.INTER_LANCZOS4)
            
            # Apply histogram equalization for better lighting
            if len(face_resized.shape) == 3:
                # Convert to LAB color space for better equalization
                lab = cv2.cvtColor(face_resized, cv2.COLOR_RGB2LAB)
                lab[:,:,0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(lab[:,:,0])
                face_processed = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            else:
                # Grayscale image
                face_processed = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(face_resized)
            
            # Apply gentle gaussian blur to reduce noise
            face_processed = cv2.GaussianBlur(face_processed, (3, 3), 0.5)
            
            return face_processed
            
        except Exception as e:
            logger.warning(f"Face preprocessing failed: {e}, using original")
            return face_image
    def _advanced_normalize_embedding(self, embedding: np.ndarray) -> np.ndarray:
        """
        Advanced embedding normalization for consistent similarity calculations
        
        Args:
            embedding: Raw embedding vector
            
        Returns:
            Normalized embedding vector with improved stability
        """
        vector = np.asarray(embedding, dtype=np.float32).ravel()
        if vector.size == 0 or not np.all(np.isfinite(vector)):
            raise ValueError("Embedding must contain finite values")

        # Do not clip individual coordinates: the embedding model learned the
        # full feature distribution, and clipping outliers changes identity
        # geometry. Unit-normalize only, which is also the metric expected by
        # the vector store's cosine scoring.
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-10:
            logger.warning("Embedding has very small norm")
            return np.zeros_like(vector, dtype=np.float32)
        return (vector / norm).astype(np.float32)
    
    def _validate_embedding_quality(self, embedding: np.ndarray) -> bool:
        """
        Validate if an embedding is of sufficient quality for face recognition
        
        Args:
            embedding: Face embedding to validate
            
        Returns:
            True if embedding quality is sufficient, False otherwise
        """
        try:
            if embedding is None or len(embedding) == 0:
                return False
            
            # Check for NaN or infinite values
            if np.any(np.isnan(embedding)) or np.any(np.isinf(embedding)):
                logger.warning("Embedding contains NaN or infinite values")
                return False
            
            # Check if embedding is not all zeros
            if np.allclose(embedding, 0, atol=1e-10):
                logger.warning("Embedding is all zeros")
                return False
            
            # Check embedding magnitude (should be normalized to ~1.0)
            norm = np.linalg.norm(embedding)
            if norm < 0.1 or norm > 10.0:
                logger.warning(f"Embedding has unusual norm: {norm}")
                return False
            
            # Check for sufficient variance (not all values too similar)
            variance = np.var(embedding)
            if variance < 1e-6:
                logger.warning(f"Embedding has very low variance: {variance}")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error validating embedding quality: {e}")
            return False
    
    def _normalize_embedding(self, embedding: np.ndarray) -> np.ndarray:
        """
        Basic embedding normalization (kept for backward compatibility)
        
        Args:
            embedding: Raw embedding vector
            
        Returns:
            Normalized embedding vector
        """
        # Use the advanced normalization method
        return self._advanced_normalize_embedding(embedding)
    
    def process_image(self, image_path: Path) -> Dict[str, Any]:
        """
        Process an image to extract all face embeddings with timeout protection
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary containing image info and face data
        """
        try:
            logger.debug(f"Starting to process image: {image_path.name}")
            
            # Load image with timeout protection
            image = load_and_preprocess_image(image_path)
            if image is None:
                logger.warning(f"Failed to load image: {image_path}")
                return {
                    "error": "Failed to load image",
                    "image_path": str(image_path),
                    "source_unreadable": True,
                }
            
            logger.debug(f"Image loaded successfully: {image.shape}")
            
            # Detect faces with timeout protection
            try:
                face_locations = self.detect_faces(image)
                logger.debug(f"Face detection complete: found {len(face_locations)} faces")
            except Exception as e:
                logger.error(f"Face detection failed for {image_path}: {e}")
                return {"error": f"Face detection failed: {e}", "image_path": str(image_path)}
            
            if not face_locations:
                diagnostics = dict(getattr(self, "last_detection_diagnostics", {}) or {})
                diagnostics.update({
                    "faces_detected": 0,
                    "faces_embedded": 0,
                    "faces_low_quality": 0,
                    "faces_unrecognized": 0,
                })
                return {
                    "image_path": str(image_path),
                    "faces": [],
                    "face_count": 0,
                    "image_shape": image.shape,
                    "detection_diagnostics": diagnostics,
                }

            # Process each detected face independently. A failure in one
            # stage (embedding, alignment, landmarks or quality) must never
            # discard the detection. Invalid vectors never enter the index.
            faces_data = []
            low_quality_embeddings = 0
            for i, face_location in enumerate(face_locations):
                top, right, bottom, left = face_location
                processing_errors: Dict[str, str] = {}

                embedding = None
                try:
                    logger.debug(f"Extracting embedding for face {i+1}/{len(face_locations)}")
                    candidate_embedding = self.extract_face_embedding(
                        image, face_location
                    )
                    if candidate_embedding is not None:
                        vector = np.asarray(
                            candidate_embedding, dtype=np.float32
                        ).ravel()
                        if (
                            vector.size == 0
                            or not np.all(np.isfinite(vector))
                            or float(np.linalg.norm(vector)) <= 1e-8
                        ):
                            processing_errors["embedding"] = "invalid_embedding"
                        else:
                            embedding = candidate_embedding
                except Exception as exc:  # noqa: BLE001 - keep the detection
                    processing_errors["embedding"] = type(exc).__name__
                    logger.error(
                        f"Error extracting embedding for face {i+1} in {image_path}: {exc}"
                    )

                detection_confidence = None
                try:
                    detection_confidence = self.get_detection_confidence(
                        image, face_location
                    )
                except Exception as exc:  # noqa: BLE001 - optional metadata
                    processing_errors["detection_confidence"] = type(exc).__name__

                face_crop = None
                try:
                    face_crop = self.get_face_crop(image, face_location)
                except Exception as exc:  # noqa: BLE001 - alignment is optional
                    processing_errors["alignment"] = type(exc).__name__
                    logger.warning(
                        f"Alignment failed for face {i+1} in {image_path}: {exc}"
                    )

                quality: Dict[str, Any] = {}
                try:
                    quality = assess_face_quality(
                        face_crop,
                        detection_confidence=detection_confidence,
                        face_box_size=(right - left, bottom - top),
                    )
                    float(quality.get("quality_score", 0.0))
                except Exception as exc:  # noqa: BLE001 - quality is optional
                    processing_errors["quality"] = type(exc).__name__
                    quality = {
                        "quality_score": 0.0,
                        "flags": ["quality_unavailable"],
                    }
                quality_score = float(quality.get("quality_score", 0.0))
                flags = quality.get("flags") or []
                if isinstance(flags, str):
                    flags = [flags]

                landmarks = None
                try:
                    landmarks = self.get_face_landmarks(image, face_location)
                except Exception as exc:  # noqa: BLE001 - landmarks optional
                    processing_errors["landmarks"] = type(exc).__name__

                detection_backend = None
                try:
                    detection_backend = self.get_detection_backend(image, face_location)
                except Exception as exc:  # noqa: BLE001 - optional metadata
                    processing_errors["detection_backend"] = type(exc).__name__

                if embedding is not None:
                    is_low_quality = quality_score < LOW_QUALITY_EMBEDDING_THRESHOLD
                    embedding_status = "low_quality" if is_low_quality else "embedded"
                    recognition_state = (
                        "low_quality_embedding" if is_low_quality else "unassigned"
                    )
                    embedding_trust = "low" if is_low_quality else "normal"
                    if is_low_quality:
                        low_quality_embeddings += 1
                else:
                    embedding_status = "unavailable"
                    recognition_state = "recognition_unavailable"
                    embedding_trust = "none"
                    logger.info(
                        "Detection %s in %s has no reliable embedding; keeping it as unrecognized",
                        i + 1, image_path,
                    )

                faces_data.append({
                    "face_id": build_face_id(image_path, i),
                    "location": face_location,
                    "landmarks": landmarks,
                    "embedding": embedding,
                    "embedding_size": len(embedding) if embedding is not None else 0,
                    "detection_confidence": detection_confidence,
                    "detection_backend": detection_backend,
                    "detection_state": "detected",
                    "alignment_state": (
                        "aligned" if face_crop is not None
                        else "failed" if "alignment" in processing_errors
                        else "unavailable"
                    ),
                    "embedding_status": embedding_status,
                    "embedding_trust": embedding_trust,
                    "recognition_state": recognition_state,
                    "detected_but_unrecognized": embedding is None,
                    "processing_errors": processing_errors,
                    "quality": quality,
                    "quality_score": quality_score,
                    "quality_flags": ",".join(str(flag) for flag in flags),
                    "manual_confirmed": False,
                })
                if embedding is not None:
                    logger.debug(f"Successfully extracted embedding for face {i+1}")

            embedded_count = sum(
                1 for face in faces_data if face.get("embedding") is not None
            )
            embedding_failures = len(face_locations) - embedded_count
            diagnostics = dict(getattr(self, "last_detection_diagnostics", {}) or {})
            diagnostics.update({
                "faces_detected": len(face_locations),
                "faces_embedded": embedded_count,
                "faces_low_quality": low_quality_embeddings,
                "faces_unrecognized": len(face_locations) - embedded_count,
                "embedding_failures": embedding_failures,
            })
            result = {
                "image_path": str(image_path),
                "faces": faces_data,
                "face_count": len(face_locations),
                "faces_detected": len(face_locations),
                "faces_embedded": embedded_count,
                "faces_unembedded": len(face_locations) - embedded_count,
                "embedding_failures": embedding_failures,
                "partial_embeddings": embedded_count < len(face_locations),
                "image_shape": image.shape,
                "detection_diagnostics": diagnostics,
            }

            logger.debug(
                "Image processing complete: %d faces detected, %d embedded, %d unrecognized",
                len(face_locations), embedded_count, len(face_locations) - embedded_count,
            )
            return result
            
        except Exception as e:
            logger.error(f"Critical error processing image {image_path}: {e}")
            return {
                "error": str(e),
                "image_path": str(image_path),
                "preserve_existing": True,
            }
    
    def process_images_batch(self, image_paths: List[Path], max_workers: int = 1) -> List[Dict[str, Any]]:
        """
        Process multiple images in batch with optimized speed and timeout handling
        
        Args:
            image_paths: List of image file paths
            max_workers: Maximum concurrent workers (optimized for speed)
            
        Returns:
            List of processing results
        """
        results = []
        total_images = len(image_paths)
        
        logger.info(f"Starting batch processing of {total_images} images with {max_workers} workers")
        
        # Process sequentially to avoid mutex lock issues with face recognition libraries
        if max_workers == 1:
            for i, path in enumerate(image_paths):
                try:
                    logger.debug(f"Processing image {i+1}/{total_images}: {path.name}")
                    result = self.process_image(path)
                    results.append(result)
                    
                    # More frequent progress updates
                    if (i + 1) % 5 == 0 or (i + 1) == total_images:
                        logger.info(f"Processed {i+1}/{total_images} images")
                        
                except Exception as e:
                    logger.error(f"Error processing image {path}: {e}")
                    results.append({"error": str(e), "image_path": str(path)})
        else:
            # Use ThreadPoolExecutor with limited workers for better performance
            with ThreadPoolExecutor(max_workers=min(max_workers, 2)) as executor:
                # Submit all tasks
                futures = [executor.submit(self.process_image, path) for path in image_paths]
                
                # Collect results with much shorter timeout for speed
                for i, future in enumerate(futures):
                    try:
                        logger.debug(f"Waiting for result {i+1}/{total_images}: {image_paths[i].name}")
                        result = future.result(timeout=30)  # Reduced timeout to 30 seconds for speed
                        results.append(result)
                        
                        # More frequent progress updates
                        if (i + 1) % 5 == 0 or (i + 1) == total_images:
                            logger.info(f"Processed {i+1}/{total_images} images")
                            
                    except TimeoutError:
                        logger.error(f"Timeout processing image {image_paths[i]}")
                        results.append({"error": "Processing timeout (30s)", "image_path": str(image_paths[i])})
                    except Exception as e:
                        logger.error(f"Error processing image {image_paths[i]}: {e}")
                        results.append({"error": str(e), "image_path": str(image_paths[i])})
        
        logger.info(f"Batch processing complete: {len(results)} results for {total_images} images")
        return results
    
    def save_embeddings(self, results: List[Dict[str, Any]], output_file: Path) -> bool:
        """
        Save face embeddings to disk
        
        Args:
            results: Processing results from process_images_batch
            output_file: Output file path
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Filter valid results
            valid_results = [r for r in results if "error" not in r and r["face_count"] > 0]
            
            # Create embeddings data structure
            embeddings_data = {
                "metadata": {
                    "model_name": self.primary_model,
                    "total_images": len(results),
                    "valid_images": len(valid_results),
                    "total_faces": sum(r["face_count"] for r in valid_results)
                },
                "embeddings": []
            }
            
            # Add face data
            for result in valid_results:
                for face_data in result["faces"]:
                    embeddings_data["embeddings"].append({
                        "face_id": face_data["face_id"],
                        "image_path": result["image_path"],
                        "location": face_data["location"],
                        "embedding": face_data["embedding"],
                        "embedding_size": face_data["embedding_size"]
                    })
            
            # Save to pickle file
            output_file.parent.mkdir(parents=True, exist_ok=True)
            with open(output_file, 'wb') as f:
                pickle.dump(embeddings_data, f, protocol=pickle.HIGHEST_PROTOCOL)
            
            logger.info(f"Saved {len(embeddings_data['embeddings'])} face embeddings to {output_file}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving embeddings: {e}")
            return False
    
    def load_embeddings(self, embeddings_file: Path) -> Optional[Dict[str, Any]]:
        """
        Load face embeddings from disk
        
        Args:
            embeddings_file: Path to embeddings file
            
        Returns:
            Embeddings data or None if failed
        """
        try:
            if not embeddings_file.exists():
                return None
                
            with open(embeddings_file, 'rb') as f:
                embeddings_data = pickle.load(f)
                
            logger.info(f"Loaded {len(embeddings_data.get('embeddings', []))} face embeddings")
            return embeddings_data
            
        except Exception as e:
            logger.error(f"Error loading embeddings: {e}")
            return None
    
    def compare_faces(self, embedding1: np.ndarray, embedding2: np.ndarray) -> Tuple[float, Dict[str, float]]:
        """
        Calculate comprehensive similarity metrics between two face embeddings
        
        Args:
            embedding1: First face embedding (should be normalized)
            embedding2: Second face embedding (should be normalized)
            
        Returns:
            Tuple of (primary_similarity, detailed_metrics)
            primary_similarity: Main similarity score (0-1, where 1 is most similar)  
            detailed_metrics: Dictionary with various similarity metrics
        """
        try:
            # Ensure both embeddings are properly normalized
            embedding1_norm = self._advanced_normalize_embedding(embedding1)
            embedding2_norm = self._advanced_normalize_embedding(embedding2)
            
            # Calculate multiple similarity metrics
            metrics = {}
            
            # 1. Cosine similarity (most reliable for face embeddings)
            cosine_similarity = np.dot(embedding1_norm, embedding2_norm)
            cosine_similarity = np.clip(cosine_similarity, -1.0, 1.0)
            metrics['cosine_similarity'] = float(cosine_similarity)
            
            # 2. Euclidean distance (converted to similarity)
            euclidean_distance = np.linalg.norm(embedding1_norm - embedding2_norm)
            # Convert distance to similarity (lower distance = higher similarity)
            euclidean_similarity = max(0.0, 1.0 - (euclidean_distance / 2.0))
            metrics['euclidean_similarity'] = float(euclidean_similarity)
            metrics['euclidean_distance'] = float(euclidean_distance)
            
            # 3. Manhattan distance
            manhattan_distance = np.sum(np.abs(embedding1_norm - embedding2_norm))
            manhattan_similarity = max(0.0, 1.0 - (manhattan_distance / len(embedding1_norm)))
            metrics['manhattan_similarity'] = float(manhattan_similarity)
            
            # 4. Pearson correlation coefficient
            try:
                correlation = np.corrcoef(embedding1_norm, embedding2_norm)[0, 1]
                if not np.isnan(correlation):
                    # Convert correlation to similarity (adjust range from [-1,1] to [0,1])
                    correlation_similarity = (correlation + 1.0) / 2.0
                    metrics['correlation_similarity'] = float(correlation_similarity)
                else:
                    metrics['correlation_similarity'] = 0.0
            except:
                metrics['correlation_similarity'] = 0.0
            
            # Calculate weighted primary similarity score
            # Cosine similarity is most reliable for face embeddings, so weight it heavily
            primary_similarity = (
                cosine_similarity * 0.7 +          # Primary metric (70%)
                euclidean_similarity * 0.2 +       # Secondary metric (20%)
                metrics['correlation_similarity'] * 0.1  # Tertiary metric (10%)
            )
            
            # Ensure primary similarity is in valid range [0, 1]
            primary_similarity = max(0.0, min(1.0, primary_similarity))
            
            # Convert to 0-1 range where values closer to 1 indicate higher similarity
            if cosine_similarity < 0:
                # If cosine similarity is negative, the faces are quite different
                primary_similarity = primary_similarity * 0.5  # Reduce confidence
            
            metrics['primary_similarity'] = float(primary_similarity)
            
            logger.debug(f"Face similarity - Primary: {primary_similarity:.4f}, Cosine: {cosine_similarity:.4f}, Euclidean: {euclidean_similarity:.4f}")
            
            return float(primary_similarity), metrics
            
        except Exception as e:
            logger.error(f"Error comparing faces: {e}")
            return 0.0, {'error': str(e)}
