"""Configurable high-recall face detection policies.

Recognition profiles (Fast, Balanced, Maximum Accuracy, Custom) also choose
detector settings. ``Custom`` reads the persisted ``detection_*`` values from
the settings file. Defaults stay conservative: low confidence values and very
small faces are opt-in until their false-positive rates have been measured on
real collections.

Detection policy fields are plain data so they can be passed through the
Python SDK, REST API, CLI and background jobs without relying on Streamlit.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, Iterable, Tuple

from face_core.recognition_policy import normalise_profile

MIN_CONFIDENCE_RANGE = (0.05, 0.95)
MIN_FACE_SIZE_RANGE = (4, 256)
MAX_PASSES_RANGE = (1, 16)
TIME_BUDGET_MS_RANGE = (500, 120000)
TILE_SIZE_RANGE = (256, 2048)
TILE_OVERLAP_RANGE = (0.0, 0.5)
MIN_TILED_IMAGE_RANGE = (0, 8192)
SCALE_RANGE = (0.5, 2.5)
MAX_SCALES = 4

VALID_TILING = ("off", "auto", "always")
VALID_UPSCALE = ("off", "auto", "1.5", "2.0")
VALID_SECONDARY = ("off", "on_miss", "always")
VALID_ENHANCEMENT = ("off", "auto", "always")
VALID_SECONDARY_BACKENDS = ("scrfd", "retinaface", "mtcnn", "yunet")


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "on", "yes"):
        return True
    if text in ("0", "false", "off", "no", ""):
        return False
    return default


def parse_scales(value: Any) -> Tuple[float, ...]:
    """Parse a comma-separated scale list (for example ``"1.0,1.5"``)."""
    if isinstance(value, (list, tuple)):
        raw_items: Iterable[Any] = value
    else:
        raw_items = str(value or "1.0").replace(";", ",").split(",")
    scales = []
    for item in raw_items:
        text = str(item).strip().lower().rstrip("x")
        if not text:
            continue
        try:
            number = float(text)
        except ValueError as exc:
            raise ValueError(f"invalid detection scale: {item!r}") from exc
        low, high = SCALE_RANGE
        if not low <= number <= high:
            raise ValueError(f"detection scales must be between {low:g} and {high:g}")
        if number not in scales:
            scales.append(number)
    if not scales:
        raise ValueError("at least one detection scale is required")
    if len(scales) > MAX_SCALES:
        raise ValueError(f"at most {MAX_SCALES} detection scales are supported")
    return tuple(scales)


def format_scales(scales: Iterable[float]) -> str:
    return ",".join(f"{float(scale):g}" for scale in scales)


@dataclass(frozen=True)
class DetectionPolicy:
    """Validated detector configuration for one detection run."""

    profile: str = "balanced"
    min_confidence: float = 0.55
    min_face_size: int = 20
    detector_input_size: int = 0
    tile_size: int = 768
    tile_overlap: float = 0.25
    tiling: str = "auto"
    min_tiled_image: int = 768
    scales: Tuple[float, ...] = (1.0,)
    upscale: str = "auto"
    max_passes: int = 4
    time_budget_ms: int = 20000
    secondary_mode: str = "on_miss"
    secondary_backend: str = "scrfd"
    enhance: str = "off"
    fallback_detectors: bool = False

    def validate(self) -> "DetectionPolicy":
        def check_range(name: str, value: float, limits: Tuple[float, float]) -> None:
            low, high = limits
            if not low <= float(value) <= high:
                raise ValueError(f"{name} must be between {low:g} and {high:g}")

        check_range("min_confidence", self.min_confidence, MIN_CONFIDENCE_RANGE)
        check_range("min_face_size", self.min_face_size, MIN_FACE_SIZE_RANGE)
        check_range("time_budget_ms", self.time_budget_ms, TIME_BUDGET_MS_RANGE)
        check_range("max_passes", self.max_passes, MAX_PASSES_RANGE)
        check_range("tile_size", self.tile_size, TILE_SIZE_RANGE)
        check_range("tile_overlap", self.tile_overlap, TILE_OVERLAP_RANGE)
        check_range("min_tiled_image", self.min_tiled_image, MIN_TILED_IMAGE_RANGE)
        check_range("detector_input_size", self.detector_input_size, (0, 2048))
        if self.tiling not in VALID_TILING:
            raise ValueError(f"tiling must be one of {', '.join(VALID_TILING)}")
        if self.upscale not in VALID_UPSCALE:
            raise ValueError(f"upscale must be one of {', '.join(VALID_UPSCALE)}")
        if self.secondary_mode not in VALID_SECONDARY:
            raise ValueError(f"secondary_mode must be one of {', '.join(VALID_SECONDARY)}")
        if self.secondary_backend not in VALID_SECONDARY_BACKENDS:
            raise ValueError("unsupported secondary detector backend")
        if self.enhance not in VALID_ENHANCEMENT:
            raise ValueError(f"enhance must be one of {', '.join(VALID_ENHANCEMENT)}")
        if not isinstance(self.fallback_detectors, bool):
            raise ValueError("fallback_detectors must be a boolean")
        parse_scales(self.scales)
        return self

    @property
    def upscale_factor(self) -> float:
        if self.upscale == "auto":
            # Small images/group thumbnails need a real upscale pass so tiny
            # faces become large enough for the detector.
            return 2.0
        if self.upscale == "1.5":
            return 1.5
        if self.upscale == "2.0":
            return 2.0
        return 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile": self.profile,
            "min_confidence": float(self.min_confidence),
            "min_face_size": int(self.min_face_size),
            "detector_input_size": int(self.detector_input_size),
            "tile_size": int(self.tile_size),
            "tile_overlap": float(self.tile_overlap),
            "tiling": self.tiling,
            "min_tiled_image": int(self.min_tiled_image),
            "scales": list(self.scales),
            "upscale": self.upscale,
            "max_passes": int(self.max_passes),
            "time_budget_ms": int(self.time_budget_ms),
            "secondary_mode": self.secondary_mode,
            "secondary_backend": self.secondary_backend,
            "enhance": self.enhance,
            "fallback_detectors": bool(self.fallback_detectors),
        }

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "DetectionPolicy":
        profile = normalise_profile(values.get("profile"))
        defaults = PROFILE_DETECTION_POLICIES.get(profile, CUSTOM_DETECTION_POLICY)
        return replace(
            defaults,
            profile=profile,
            min_confidence=float(values.get("min_confidence", defaults.min_confidence)),
            min_face_size=int(values.get("min_face_size", defaults.min_face_size)),
            detector_input_size=int(values.get("detector_input_size", defaults.detector_input_size)),
            tile_size=int(values.get("tile_size", defaults.tile_size)),
            tile_overlap=float(values.get("tile_overlap", defaults.tile_overlap)),
            tiling=str(values.get("tiling", defaults.tiling)).lower(),
            min_tiled_image=int(values.get("min_tiled_image", defaults.min_tiled_image)),
            scales=parse_scales(values.get("scales", defaults.scales)),
            upscale=str(values.get("upscale", defaults.upscale)).lower(),
            max_passes=int(values.get("max_passes", defaults.max_passes)),
            time_budget_ms=int(values.get("time_budget_ms", defaults.time_budget_ms)),
            secondary_mode=str(values.get("secondary_mode", defaults.secondary_mode)).lower(),
            secondary_backend=str(values.get("secondary_backend", defaults.secondary_backend)).lower(),
            enhance=str(values.get("enhance", defaults.enhance)).lower(),
            fallback_detectors=_as_bool(
                values.get("fallback_detectors", defaults.fallback_detectors),
                defaults.fallback_detectors,
            ),
        ).validate()

    def with_overrides(self, **changes: Any) -> "DetectionPolicy":
        """Return a validated copy with selected fields changed."""
        clean = {key: value for key, value in changes.items() if value is not None}
        if "scales" in clean:
            clean["scales"] = parse_scales(clean["scales"])
        return replace(self, **clean).validate()


FAST_DETECTION_POLICY = DetectionPolicy(
    profile="fast",
    min_confidence=0.65,
    min_face_size=30,
    detector_input_size=0,
    tile_size=768,
    tile_overlap=0.25,
    tiling="auto",
    min_tiled_image=1024,
    scales=(1.0,),
    upscale="off",
    max_passes=2,
    time_budget_ms=8000,
    secondary_mode="on_miss",
    secondary_backend="scrfd",
    enhance="off",
)

BALANCED_DETECTION_POLICY = DetectionPolicy(
    profile="balanced",
    min_confidence=0.55,
    min_face_size=20,
    detector_input_size=0,
    tile_size=768,
    tile_overlap=0.25,
    tiling="auto",
    min_tiled_image=768,
    scales=(1.0,),
    upscale="auto",
    max_passes=3,
    time_budget_ms=15000,
    secondary_mode="on_miss",
    secondary_backend="scrfd",
    enhance="off",
)

MAXIMUM_ACCURACY_DETECTION_POLICY = DetectionPolicy(
    profile="maximum_accuracy",
    min_confidence=0.55,
    min_face_size=12,
    detector_input_size=0,
    tile_size=768,
    tile_overlap=0.25,
    tiling="auto",
    min_tiled_image=640,
    scales=(1.0,),
    upscale="auto",
    max_passes=5,
    time_budget_ms=30000,
    secondary_mode="on_miss",
    secondary_backend="scrfd",
    enhance="off",
)

CUSTOM_DETECTION_POLICY = DetectionPolicy(
    profile="custom",
    min_confidence=0.50,
    min_face_size=20,
    detector_input_size=0,
    tile_size=768,
    tile_overlap=0.25,
    tiling="auto",
    min_tiled_image=768,
    scales=(1.0,),
    upscale="auto",
    max_passes=4,
    time_budget_ms=20000,
    secondary_mode="on_miss",
    secondary_backend="scrfd",
    enhance="off",
)

PROFILE_DETECTION_POLICIES: Dict[str, DetectionPolicy] = {
    "fast": FAST_DETECTION_POLICY,
    "balanced": BALANCED_DETECTION_POLICY,
    "maximum_accuracy": MAXIMUM_ACCURACY_DETECTION_POLICY,
    "custom": CUSTOM_DETECTION_POLICY,
}

DEFAULT_DETECTION_POLICY = MAXIMUM_ACCURACY_DETECTION_POLICY


def get_detection_policy(profile: Any = None) -> DetectionPolicy:
    """Return the built-in detection policy for a recognition profile."""
    key = normalise_profile(profile)
    return PROFILE_DETECTION_POLICIES.get(key, DEFAULT_DETECTION_POLICY)


def detection_policy_from_settings(settings: Dict[str, Any]) -> DetectionPolicy:
    """Build the active policy from persisted settings.

    Existing ``tiled_detection`` remains a global override so older settings
    and UI controls keep working. ``Custom`` uses all saved ``detection_*``
    values; the named profiles use their built-in detector settings.
    """
    profile = normalise_profile(settings.get("recognition_profile"))
    base = get_detection_policy(profile)
    if profile == "custom":
        try:
            scales = parse_scales(settings.get("detection_scales", "1.0"))
        except ValueError:
            scales = base.scales
        base = replace(
            CUSTOM_DETECTION_POLICY,
            min_confidence=float(settings.get("detection_min_confidence", base.min_confidence)),
            min_face_size=int(settings.get("detection_min_face_size", base.min_face_size)),
            detector_input_size=int(settings.get("detection_input_size", base.detector_input_size)),
            tile_size=int(settings.get("detection_tile_size", base.tile_size)),
            tile_overlap=float(settings.get("detection_tile_overlap", base.tile_overlap)),
            min_tiled_image=int(settings.get("detection_min_tiled_image", base.min_tiled_image)),
            scales=scales,
            upscale=str(settings.get("detection_upscale", base.upscale)).lower(),
            max_passes=int(settings.get("detection_max_passes", base.max_passes)),
            time_budget_ms=int(settings.get("detection_time_budget_ms", base.time_budget_ms)),
            secondary_mode=str(settings.get("detection_secondary_mode", base.secondary_mode)).lower(),
            enhance=str(settings.get("detection_enhance", base.enhance)).lower(),
            fallback_detectors=_as_bool(
                settings.get("detection_fallback_detectors", base.fallback_detectors),
                base.fallback_detectors,
            ),
        )
    tiled = str(settings.get("tiled_detection", base.tiling)).lower()
    if tiled in VALID_TILING:
        base = replace(base, tiling=tiled)
    try:
        return base.validate()
    except ValueError:
        return get_detection_policy(profile)


def detection_profile_summaries() -> Dict[str, Dict[str, Any]]:
    return {
        name: policy.to_dict()
        for name, policy in PROFILE_DETECTION_POLICIES.items()
    }
