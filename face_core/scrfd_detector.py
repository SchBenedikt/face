"""Optional SCRFD face detector backed by ONNX Runtime.

Model weights are **not** bundled and are not downloaded automatically. Set
``FACE_SCRFD_MODEL_PATH`` to a locally obtained SCRFD ONNX file (for example an
InsightFace ``det_10g.onnx``, ``scrfd_10g_bnkps.onnx`` or
``scrfd_2.5g_bnkps.onnx`` export). When the variable is unset, an existing
local model is auto-discovered from the package data directory,
``$INSIGHTFACE_HOME/models/buffalo_l``, ``~/.insightface/models/buffalo_l`` and
``~/.cache/recognize_backend/insightface/models/buffalo_l``. Check the upstream
InsightFace/model license before using or redistributing weights. When no model
is found or ONNX Runtime is unavailable this backend reports itself
unavailable and the normal RetinaFace path stays active.

The post-processing follows the standard SCRFD output layout: for strides
8, 16 and 32 one score, one box-distance and one 5-point landmark tensor per
stride, decoded on an anchor grid and merged with class-agnostic NMS.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:  # Runtime is installed through DeepFace, but keep imports optional.
    import cv2
except Exception:  # pragma: no cover - minimal environments
    cv2 = None

SCRFD_MODEL_FILENAMES = (
    "det_10g.onnx",
    "scrfd_10g_bnkps.onnx",
    "scrfd_2.5g_bnkps.onnx",
    "scrfd_10g_gnkps.onnx",
)


def discover_scrfd_model_path() -> Optional[Path]:
    """Return an existing local SCRFD ONNX model, if one is available.

    Discovery is intentionally limited to explicit configuration and common
    local InsightFace cache locations; no network access or download is done.
    """
    configured = (os.environ.get("FACE_SCRFD_MODEL_PATH") or "").strip()
    if configured:
        path = Path(configured).expanduser()
        if path.is_file():
            return path
    roots: List[Path] = []
    data_dir = (os.environ.get("FACE_DATA_DIR") or "").strip()
    if data_dir:
        roots.extend([
            Path(data_dir).expanduser() / "models" / "buffalo_l",
            Path(data_dir).expanduser() / "models",
        ])
    insight_home = (os.environ.get("INSIGHTFACE_HOME") or "").strip()
    if insight_home:
        roots.append(Path(insight_home).expanduser() / "models" / "buffalo_l")
    roots.extend([
        Path.home() / ".insightface" / "models" / "buffalo_l",
        Path.home() / ".cache" / "recognize_backend" / "insightface" / "models" / "buffalo_l",
    ])
    try:
        from face_core import config as face_config  # noqa: PLC0415

        roots.append(Path(face_config.DATA_DIR) / "models" / "buffalo_l")
        roots.append(Path(face_config.DATA_DIR) / "models")
    except Exception:  # pragma: no cover - optional package context
        pass
    seen: set[Path] = set()
    for root in roots:
        if root in seen:
            continue
        seen.add(root)
        for filename in SCRFD_MODEL_FILENAMES:
            candidate = root / filename
            if candidate.is_file():
                return candidate
    return None


ARC_FACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass
class SCRFDDetection:
    """One decoded detection in original image coordinates."""

    location: Tuple[int, int, int, int]
    confidence: float
    landmarks: Optional[List[Tuple[float, float]]] = None
    backend: str = "scrfd"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "location": self.location,
            "confidence": float(self.confidence),
            "landmarks": self.landmarks,
            "backend": self.backend,
        }


def _letterbox(
    image: np.ndarray, input_size: int
) -> Tuple[np.ndarray, float, float, float]:
    """Resize a BGR image into a square model input and keep mapping values."""
    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("empty image")
    scale = float(input_size) / float(max(height, width))
    new_height = max(1, int(round(height * scale)))
    new_width = max(1, int(round(width * scale)))
    if cv2 is not None:
        resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    else:  # pragma: no cover
        resized = image
    canvas = np.full((input_size, input_size, 3), 0, dtype=np.uint8)
    pad_y = (input_size - new_height) // 2
    pad_x = (input_size - new_width) // 2
    canvas[pad_y:pad_y + new_height, pad_x:pad_x + new_width] = resized
    return canvas, scale, float(pad_x), float(pad_y)


def _decode_scrfd_outputs(
    outputs: Sequence[np.ndarray],
    input_size: int,
    strides: Sequence[int] = (8, 16, 32),
    num_anchors: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode SCRFD tensors to ``(boxes_xyxy, scores, landmarks)``.

    Boxes and landmarks are in model-input coordinates. Grouping is inferred
    from tensor shapes so output-name differences between exports are
    harmless.
    """
    if len(outputs) < len(strides) * 3:
        raise ValueError("SCRFD model must expose 9 outputs (score, bbox, kps per stride)")
    tensors = [np.asarray(output) for output in outputs]
    # Exports use two common layouts: grouped by tensor kind
    # ([scores8, scores16, scores32, bboxes8, ..., kps8, ...], used by the
    # InsightFace buffalo_l det_10g export) and interleaved by stride
    # ([score8, bbox8, kps8, score16, ...]). Classify every tensor by its
    # last dimension and match tensors by row count so both layouts work.
    score_tensors = [a.reshape(-1) for a in tensors if a.ndim >= 2 and int(a.shape[-1]) == 1]
    bbox_tensors = [a.reshape(-1, 4) for a in tensors if a.ndim >= 2 and int(a.shape[-1]) == 4]
    kps_tensors = [a.reshape(-1, 10) for a in tensors if a.ndim >= 2 and int(a.shape[-1]) == 10]
    if (
        len(score_tensors) < len(strides)
        or len(bbox_tensors) < len(strides)
        or len(kps_tensors) < len(strides)
    ):
        raise ValueError("could not classify SCRFD output tensors by shape")
    # Feature maps with larger strides have fewer anchors: sort by row count
    # descending to restore stride order (8, 16, 32).
    score_tensors.sort(key=lambda a: -a.size)
    bbox_by_rows: Dict[int, List[np.ndarray]] = {}
    for array in bbox_tensors:
        bbox_by_rows.setdefault(int(array.shape[0]), []).append(array)
    kps_by_rows: Dict[int, List[np.ndarray]] = {}
    for array in kps_tensors:
        kps_by_rows.setdefault(int(array.shape[0]), []).append(array)
    grouped: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for score in score_tensors[: len(strides)]:
        rows = int(score.size)
        if not bbox_by_rows.get(rows) or not kps_by_rows.get(rows):
            raise ValueError("SCRFD score/bbox/keypoint tensors have mismatched shapes")
        bbox = bbox_by_rows[rows].pop(0)
        kps = kps_by_rows[rows].pop(0)
        grouped.append((score, bbox, kps))

    all_boxes: List[np.ndarray] = []
    all_scores: List[np.ndarray] = []
    all_landmarks: List[np.ndarray] = []
    for stride, (scores, bboxes, keypoints) in zip(strides, grouped):
        if scores.size == 0:
            continue
        feature = input_size // stride
        if feature <= 0:
            continue
        expected_grid = feature * feature
        anchors = max(1, int(round(scores.size / max(1, expected_grid))))
        if anchors > 16:
            anchors = num_anchors
        if anchors * expected_grid != scores.size:
            # Some exports are not padded to a perfect stride grid; infer grid.
            side = int(round(np.sqrt(scores.size / max(1, num_anchors))))
            feature = max(1, side)
            anchors = max(1, scores.size // (feature * feature))
            if anchors * feature * feature != scores.size:
                continue
        grid_x, grid_y = np.meshgrid(
            np.arange(feature, dtype=np.float32),
            np.arange(feature, dtype=np.float32),
        )
        centers = np.stack(
            [grid_x.reshape(-1), grid_y.reshape(-1)], axis=-1
        ).astype(np.float32) * float(stride)
        centers = np.repeat(centers, anchors, axis=0)
        # Repeat anchors in the same layout as common SCRFD exports.
        if centers.shape[0] != bboxes.shape[0]:
            centers = np.tile(centers, (int(np.ceil(bboxes.shape[0] / max(1, centers.shape[0]))), 1))[:bboxes.shape[0]]
        distances = bboxes.astype(np.float32) * float(stride)
        x1 = centers[:, 0] - distances[:, 0]
        y1 = centers[:, 1] - distances[:, 1]
        x2 = centers[:, 0] + distances[:, 2]
        y2 = centers[:, 1] + distances[:, 3]
        all_boxes.append(np.stack([x1, y1, x2, y2], axis=1))
        all_scores.append(scores.astype(np.float32))
        keypoints = keypoints.astype(np.float32).reshape(-1, 5, 2) * float(stride)
        keypoints = keypoints + centers[:, None, :]
        all_landmarks.append(keypoints)
    if not all_boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0, 5, 2), dtype=np.float32)
    return (
        np.concatenate(all_boxes, axis=0),
        np.concatenate(all_scores, axis=0),
        np.concatenate(all_landmarks, axis=0),
    )


def nms_indices(
    boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.4
) -> List[int]:
    """Class-agnostic NMS that keeps nearby distinct faces when boxes differ."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[current], x1[rest])
        yy1 = np.maximum(y1[current], y1[rest])
        xx2 = np.minimum(x2[current], x2[rest])
        yy2 = np.minimum(y2[current], y2[rest])
        intersection = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[current] + areas[rest] - intersection
        iou = np.where(union > 0, intersection / np.maximum(union, 1e-9), 0.0)
        # Also drop near-identical contained boxes, but not adjacent faces that
        # merely overlap at their edges.
        containment = np.where(
            areas[rest] > 0, intersection / np.maximum(areas[rest], 1e-9), 0.0
        )
        suppress = (iou >= iou_threshold) | (
            (containment >= 0.85) & (areas[rest] <= areas[current] * 1.1)
        )
        order = rest[~suppress]
    return keep


def align_crop_with_landmarks(
    image: np.ndarray,
    landmarks: Sequence[Sequence[float]],
    output_size: int = 112,
) -> Optional[np.ndarray]:
    """Align an RGB crop to the ArcFace 5-point template using similarity."""
    if cv2 is None or image is None or image.size == 0 or len(landmarks) < 5:
        return None
    source = np.asarray(landmarks[:5], dtype=np.float32)
    if source.shape != (5, 2) or not np.all(np.isfinite(source)):
        return None
    target = ARC_FACE_TEMPLATE
    if output_size != 112:
        target = target * (float(output_size) / 112.0)
    matrix, _inliers = cv2.estimateAffinePartial2D(source, target, method=cv2.LMEDS)
    if matrix is None:
        return None
    crop = cv2.warpAffine(image, matrix, (int(output_size), int(output_size)), borderValue=0.0)
    return np.ascontiguousarray(crop)


class SCRFDDetector:
    """Lazy ONNX Runtime adapter for a local SCRFD model file."""

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        *,
        input_size: Optional[int] = None,
        providers: Optional[Iterable[str]] = None,
        session: Any = None,
    ) -> None:
        configured = model_path or os.environ.get("FACE_SCRFD_MODEL_PATH", "") or None
        resolved = Path(configured).expanduser() if configured else discover_scrfd_model_path()
        self.model_path = resolved
        env_size = os.environ.get("FACE_SCRFD_INPUT_SIZE", "").strip()
        self.input_size = int(input_size or env_size or 640)
        self.providers = list(providers) if providers is not None else None
        self._session = session
        self._input_name: Optional[str] = None
        self._fixed_input_size: Optional[int] = None
        self._error: Optional[str] = None

    def available(self) -> bool:
        if self._session is not None:
            return True
        if self.model_path is None or not self.model_path.is_file():
            return False
        try:
            import onnxruntime  # noqa: F401
            return True
        except Exception:
            return False

    def status(self) -> Dict[str, Any]:
        if self._session is not None:
            return {"available": True, "backend": "scrfd", "input_size": self.input_size}
        if self.model_path is None:
            reason = "FACE_SCRFD_MODEL_PATH is not configured"
        elif not self.model_path.is_file():
            reason = f"SCRFD model file not found: {self.model_path}"
        else:
            try:
                import onnxruntime  # noqa: F401
                reason = ""
            except Exception as exc:  # noqa: BLE001
                reason = f"onnxruntime unavailable: {exc}"
        return {
            "available": not reason,
            "backend": "scrfd",
            "input_size": self.input_size,
            "error": reason or self._error,
        }

    def _inspect_inputs(self) -> None:
        """Read input name and static spatial size from the active session."""
        inputs = self._session.get_inputs() if self._session is not None else []
        self._input_name = inputs[0].name if inputs else None
        shape = inputs[0].shape if inputs else None
        if isinstance(shape, (list, tuple)) and len(shape) >= 4:
            height, width = shape[-2], shape[-1]
            if isinstance(height, int) and isinstance(width, int) and height > 0 and width > 0:
                self._fixed_input_size = int(height) if height == width else None
                if self._fixed_input_size is not None:
                    self.input_size = self._fixed_input_size

    def _ensure_session(self) -> bool:
        if self._session is not None:
            if self._input_name is None:
                try:
                    self._inspect_inputs()
                except Exception as exc:  # noqa: BLE001
                    self._error = str(exc)
            return True
        if not self.available():
            return False
        try:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
            providers = self.providers or [
                provider
                for provider in ("CUDAExecutionProvider", "CPUExecutionProvider")
                if provider in ort.get_available_providers()
            ] or ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(
                str(self.model_path), sess_options=options, providers=providers
            )
            self._inspect_inputs()
            return True
        except Exception as exc:  # noqa: BLE001
            self._error = str(exc)
            self._session = None
            return False

    def detect(
        self,
        image_bgr: np.ndarray,
        *,
        min_confidence: float = 0.45,
        nms_iou: float = 0.4,
        input_size: Optional[int] = None,
    ) -> List[SCRFDDetection]:
        """Run SCRFD and return detections in original image coordinates.

        ``input_size`` overrides the detector input resolution for dynamic-axis
        models (for example 320 for small aligned crops). Static-shape models
        keep their fixed input size.
        """
        if not self._ensure_session():
            return []
        if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
            return []
        if image_bgr.ndim == 2:
            image_bgr = np.repeat(image_bgr[:, :, None], 3, axis=2)
        height, width = image_bgr.shape[:2]
        effective_size = self._fixed_input_size or self.input_size
        if self._fixed_input_size is None and input_size is not None:
            requested = int(input_size)
            effective_size = max(32, int(round(requested / 32.0)) * 32)
        # Match the reference InsightFace preprocessing exactly: aspect-preserving
        # resize into the top-left of a square canvas (bottom/right zero padding),
        # then BGR->RGB and (pixel - 127.5) / 128. This keeps scores and boxes
        # identical to the InsightFace SCRFD decoder.
        if cv2 is not None:
            image_ratio = float(height) / float(width)
            if image_ratio > 1.0:
                new_height = effective_size
                new_width = max(1, int(new_height / image_ratio))
            else:
                new_width = effective_size
                new_height = max(1, int(new_width * image_ratio))
            resized = cv2.resize(image_bgr, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        else:  # pragma: no cover - cv2 is installed with DeepFace
            new_width, new_height = width, height
            resized = image_bgr
        det_scale = float(new_height) / float(height)
        model_image = np.zeros((effective_size, effective_size, 3), dtype=np.uint8)
        model_image[:new_height, :new_width] = resized
        rgb = (
            model_image[:, :, ::-1]
            if model_image.ndim == 3 and model_image.shape[2] == 3
            else model_image
        )
        blob = (rgb.astype(np.float32) - 127.5) / 128.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        try:
            outputs = self._session.run(None, {self._input_name: blob})
        except Exception as exc:  # noqa: BLE001
            self._error = str(exc)
            return []
        try:
            boxes, scores, keypoints = _decode_scrfd_outputs(outputs, effective_size)
        except ValueError as exc:
            self._error = str(exc)
            return []
        mask = scores >= float(min_confidence)
        boxes, scores, keypoints = boxes[mask], scores[mask], keypoints[mask]
        if len(boxes) == 0:
            return []
        keep = nms_indices(boxes, scores, nms_iou)
        detections: List[SCRFDDetection] = []
        for index in keep:
            x1, y1, x2, y2 = boxes[index]
            x1 = max(0.0, min(float(width - 1), float(x1) / det_scale))
            y1 = max(0.0, min(float(height - 1), float(y1) / det_scale))
            x2 = max(0.0, min(float(width), float(x2) / det_scale))
            y2 = max(0.0, min(float(height), float(y2) / det_scale))
            if x2 <= x1 or y2 <= y1:
                continue
            points = []
            for point in keypoints[index]:
                px = max(0.0, min(float(width), float(point[0]) / det_scale))
                py = max(0.0, min(float(height), float(point[1]) / det_scale))
                points.append((px, py))
            detections.append(
                SCRFDDetection(
                    location=(int(round(y1)), int(round(x2)), int(round(y2)), int(round(x1))),
                    confidence=float(scores[index]),
                    landmarks=points,
                )
            )
        return detections


_shared_detector: Optional[SCRFDDetector] = None
_shared_path: Optional[str] = None


def get_scrfd_detector(model_path: Optional[str | Path] = None) -> SCRFDDetector:
    """Reuse one ONNX session per configured model path."""
    global _shared_detector, _shared_path
    effective_path = str(
        Path(model_path or os.environ.get("FACE_SCRFD_MODEL_PATH", "")).expanduser()
    ) if (model_path or os.environ.get("FACE_SCRFD_MODEL_PATH")) else ""
    if _shared_detector is None or _shared_path != effective_path:
        _shared_detector = SCRFDDetector(model_path or None)
        _shared_path = effective_path
    return _shared_detector
