"""Fast live-frame face pipeline for the Live camera page.

Live webcam frames need low latency. The regular photo pipeline uses
RetinaFace with adaptive multi-pass detection, which is tuned for accuracy on
large still images and takes about a second per frame on CPU. This module wraps
the existing :class:`FaceRecognitionEngine` with a small live path:

* Detection uses OpenCV YuNet on the small webcam frame (a few milliseconds).
* Faces are aligned to the ArcFace 5-point template and embedded with the
  active engine model and crop preparation, so live embeddings stay
  comparable with the stored index.
* If YuNet or its local model file is unavailable, the wrapper falls back to
  the regular engine detector.

Nothing here writes to the index or to disk.
"""
from __future__ import annotations

import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from face_core.scrfd_detector import align_crop_with_landmarks

logger = logging.getLogger(__name__)

YUNET_MODEL_FILENAME = "face_detection_yunet_2023mar.onnx"
LIVE_ALIGNED_SIZE = 112
DEFAULT_YUNET_CONFIDENCE = 0.60
DEFAULT_YUNET_NMS = 0.30
DEFAULT_YUNET_TOP_K = 5000
MIN_LIVE_FACE_SIDE = 8


def discover_yunet_model_path() -> Optional[Path]:
    """Return an existing local YuNet ONNX model, if one is available.

    DeepFace stores the YuNet weight file in ``<deepface home>/.deepface/weights``
    (``DEEPFACE_HOME`` defaults to the user home). No network access or
    download is done here; set ``FACE_YUNET_MODEL_PATH`` to override.
    """
    configured = (os.environ.get("FACE_YUNET_MODEL_PATH") or "").strip()
    if configured:
        path = Path(configured).expanduser()
        if path.is_file():
            return path
    roots: List[Path] = []
    data_dir = (os.environ.get("FACE_DATA_DIR") or "").strip()
    if data_dir:
        roots.append(Path(data_dir).expanduser() / "models")
    try:
        from face_core import config as face_config  # noqa: PLC0415

        roots.append(Path(face_config.DATA_DIR) / "models")
    except Exception:  # pragma: no cover - optional package context
        pass
    deepface_home = Path(os.environ.get("DEEPFACE_HOME") or "~").expanduser()
    roots.append(deepface_home / ".deepface" / "weights")
    seen: set[Path] = set()
    for root in roots:
        candidate = root / YUNET_MODEL_FILENAME
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.is_file():
            return candidate
    return None


class FastLiveEngine:
    """Low-latency live wrapper around a ``FaceRecognitionEngine``.

    ``detect_faces`` and ``extract_face_embedding`` keep the same signatures
    as the wrapped engine, so ``analyze_live_frame`` in the Live camera page
    works unchanged. Wrapped engines without ``extract_embedding_from_crop``
    (for example lightweight test doubles or older engines) are delegated to
    directly.
    """

    def __init__(
        self,
        engine: Any,
        *,
        prefer_yunet: bool = True,
        yunet_model_path: Optional[str | Path] = None,
        min_confidence: float = DEFAULT_YUNET_CONFIDENCE,
        nms_threshold: float = DEFAULT_YUNET_NMS,
        top_k: int = DEFAULT_YUNET_TOP_K,
    ) -> None:
        self.engine = engine
        self.prefer_yunet = bool(prefer_yunet)
        self.yunet_model_path = (
            Path(yunet_model_path).expanduser() if yunet_model_path else None
        )
        self.min_confidence = float(min_confidence)
        self.nms_threshold = float(nms_threshold)
        self.top_k = int(top_k)
        self._detector: Any = None
        self._detector_failed = False
        self._detector_lock = threading.Lock()
        self._crops_lock = threading.Lock()
        self._crops_by_frame: "OrderedDict[int, Dict[Tuple[int, int, int, int], np.ndarray]]" = OrderedDict()
        self._warmup_lock = threading.Lock()
        self._warmed_up = False
        self._warmup_embedding: Optional[np.ndarray] = None

    @property
    def detector_backend(self) -> str:
        return "yunet" if self._detector is not None else "engine"

    def _uses_yunet(self) -> bool:
        return self.prefer_yunet and callable(
            getattr(self.engine, "extract_embedding_from_crop", None)
        )

    def _create_detector(self, model_path: Path) -> Any:
        """Build a YuNet detector for one model path (overridable in tests)."""
        return cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            (320, 320),
            float(self.min_confidence),
            float(self.nms_threshold),
            int(self.top_k),
        )

    def _ensure_detector(self) -> Any:
        if not self._uses_yunet() or self._detector_failed:
            return None
        if self._detector is not None:
            return self._detector
        with self._detector_lock:
            if self._detector is not None or self._detector_failed:
                return self._detector
            model_path = self.yunet_model_path or discover_yunet_model_path()
            if model_path is None or not Path(model_path).is_file():
                logger.info("Live camera: no local YuNet model found, using the regular detector")
                self._detector_failed = True
                return None
            try:
                self._detector = self._create_detector(Path(model_path))
            except Exception as exc:  # noqa: BLE001 - fall back to the engine
                logger.warning("Live camera: could not start the fast YuNet detector: %s", exc)
                self._detector_failed = True
                self._detector = None
            return self._detector

    def _remember_crops(
        self,
        image: np.ndarray,
        crops: Dict[Tuple[int, int, int, int], np.ndarray],
    ) -> None:
        key = id(image)
        with self._crops_lock:
            self._crops_by_frame[key] = crops
            self._crops_by_frame.move_to_end(key)
            while len(self._crops_by_frame) > 4:
                self._crops_by_frame.popitem(last=False)

    def _cached_crop(
        self, image: np.ndarray, location: Tuple[int, int, int, int]
    ) -> Optional[np.ndarray]:
        key = id(image)
        with self._crops_lock:
            crops = self._crops_by_frame.get(key)
            if crops is None:
                return None
            self._crops_by_frame.move_to_end(key)
            return crops.get(tuple(location))

    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        if not self._warmed_up:
            self.warmup()
        detector = self._ensure_detector()
        if detector is None:
            return list(self.engine.detect_faces(image) or [])
        try:
            if not isinstance(image, np.ndarray) or image.size == 0 or image.ndim < 2:
                return []
            height, width = int(image.shape[0]), int(image.shape[1])
            bgr = (
                cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                if image.ndim == 3 and image.shape[2] == 3
                else image
            )
            detector.setInputSize((width, height))
            _retval, faces = detector.detect(bgr)
        except Exception as exc:  # noqa: BLE001 - keep the live page usable
            logger.warning(
                "Live camera: fast YuNet detection failed, using the regular detector: %s",
                exc,
            )
            return list(self.engine.detect_faces(image) or [])

        crops: Dict[Tuple[int, int, int, int], np.ndarray] = {}
        locations: List[Tuple[int, int, int, int]] = []
        if faces is None:
            faces = []
        try:
            rows = np.asarray(faces)
        except Exception:  # noqa: BLE001 - treat malformed detector output as no face
            rows = []
        for row in rows:
            try:
                x, y, box_width, box_height = (float(value) for value in row[:4])
                score = float(row[-1])
            except (TypeError, ValueError, IndexError):
                continue
            if not np.isfinite(score) or score < self.min_confidence:
                continue
            left = max(0, min(width, int(round(x))))
            top = max(0, min(height, int(round(y))))
            right = max(0, min(width, int(round(x + box_width))))
            bottom = max(0, min(height, int(round(y + box_height))))
            if (
                right - left < MIN_LIVE_FACE_SIDE
                or bottom - top < MIN_LIVE_FACE_SIDE
            ):
                continue
            location = (top, right, bottom, left)
            if location in crops or location in locations:
                continue
            landmarks: List[Tuple[float, float]] = []
            try:
                for index in range(5):
                    px = float(row[4 + index * 2])
                    py = float(row[5 + index * 2])
                    if np.isfinite(px) and np.isfinite(py):
                        landmarks.append((px, py))
            except (TypeError, ValueError, IndexError):
                landmarks = []
            if len(landmarks) == 5:
                crop = align_crop_with_landmarks(
                    image, landmarks, LIVE_ALIGNED_SIZE
                )
                if crop is not None:
                    crops[location] = crop
            locations.append(location)
        self._remember_crops(image, crops)
        return locations

    def extract_face_embedding(
        self, image: np.ndarray, face_location: Tuple[int, int, int, int]
    ) -> Optional[np.ndarray]:
        crop = self._cached_crop(image, face_location)
        extract_from_crop = getattr(self.engine, "extract_embedding_from_crop", None)
        if crop is not None and callable(extract_from_crop):
            top, right, bottom, left = face_location
            return extract_from_crop(
                crop, face_box_size=(right - left, bottom - top)
            )
        return self.engine.extract_face_embedding(image, face_location)

    def warmup(self) -> bool:
        """Load the detector and embedding model once so the first frame is fast."""
        with self._warmup_lock:
            if self._warmed_up:
                return True
            try:
                self._ensure_detector()
                extract_from_crop = getattr(
                    self.engine, "extract_embedding_from_crop", None
                )
                if callable(extract_from_crop):
                    probe = np.full(
                        (LIVE_ALIGNED_SIZE, LIVE_ALIGNED_SIZE, 3),
                        127,
                        dtype=np.uint8,
                    )
                    embedding = extract_from_crop(
                        probe,
                        face_box_size=(LIVE_ALIGNED_SIZE, LIVE_ALIGNED_SIZE),
                    )
                    if embedding is not None:
                        self._warmup_embedding = np.asarray(
                            embedding, dtype=np.float32
                        )
                self._warmed_up = True
                return True
            except Exception as exc:  # noqa: BLE001 - warmup is best effort
                logger.warning("Live camera warmup failed: %s", exc)
                return False

    def warmup_search(self, store: Any) -> None:
        """Run one throwaway similarity query so the vector index loads early."""
        probe = self._warmup_embedding
        if probe is None or store is None:
            return
        try:
            status = store.get_embedding_pipeline_status()
            if not status.get("compatible"):
                return
            store.search_similar_faces(probe, n_results=1, min_similarity=1.01)
        except Exception as exc:  # noqa: BLE001 - warmup is best effort
            logger.debug("Live camera search warmup failed: %s", exc)
