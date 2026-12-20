"""Editable, persistent application settings.

Defaults come from ``config.py``; overrides are stored as JSON inside the data
directory (``FACE_DATA_DIR`` aware) so they survive a server restart.
"""
from __future__ import annotations

import json
import os
import tempfile
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
from typing import Any, Dict, Tuple

import face_core.config as config
from face_core.model_registry import (
    default_similarity_threshold,
    embedding_dimension_for,
    grouping_threshold_for,
    model_choices,
)
from face_core.recognition_policy import (
    DEFAULT_PROFILE,
    get_policy,
    profile_choices,
)
from face_core.detection_policy import (
    detection_policy_from_settings,
    format_scales,
    parse_scales,
)
SETTINGS_FILENAME = "settings.json"

# name: (default, type, minimum, maximum)
SCHEMA: Dict[str, Tuple[Any, type, float, float]] = {
    "embedding_model": (str(config.FACE_EMBEDDING_MODEL).lower(), str, 0, 0),
    "similarity_threshold": (float(config.SIMILARITY_THRESHOLD), float, 0.0, 1.0),
    "max_results": (50, int, 1, 200),
    "batch_size": (int(config.BATCH_SIZE), int, 1, 256),
    "detection_model": (
        str(getattr(config, "FACE_RECOGNITION_MODEL", "cnn")), str, 0, 0
    ),
    "detector_backend": ("auto", str, 0, 0),
    "tiled_detection": ("auto", str, 0, 0),
    "incremental_assignment": ("off", str, 0, 0),
    "cluster_optimization": ("off", str, 0, 0),
    "cluster_optimization_interval_hours": (24, int, 1, 168),
    "recognition_profile": (DEFAULT_PROFILE, str, 0, 0),
    "detection_min_confidence": (0.50, float, 0.05, 0.95),
    "detection_min_face_size": (20, int, 4, 256),
    "detection_input_size": (0, int, 0, 2048),
    "detection_tile_size": (768, int, 256, 2048),
    "detection_tile_overlap": (0.25, float, 0.0, 0.5),
    "detection_min_tiled_image": (768, int, 0, 8192),
    "detection_scales": ("1.0", str, 0, 0),
    "detection_upscale": ("auto", str, 0, 0),
    "detection_max_passes": (4, int, 1, 16),
    "detection_time_budget_ms": (20000, int, 500, 120000),
    "detection_secondary_mode": ("on_miss", str, 0, 0),
    "detection_enhance": ("off", str, 0, 0),
    "detection_fallback_detectors": ("off", str, 0, 0),
}

CHOICES: Dict[str, Tuple[str, ...]] = {
    "embedding_model": model_choices(),
    "detection_model": ("hog", "cnn"),
    "recognition_profile": profile_choices(),
    "detector_backend": (
        "auto",
        "retinaface",
        "mtcnn",
        "opencv",
        "yunet",
        "centerface",
        "ssd",
        "scrfd",
    ),
    "tiled_detection": ("auto", "off", "always"),
    "incremental_assignment": ("off", "auto"),
    "cluster_optimization": ("off", "review", "auto"),
    "detection_upscale": ("off", "auto", "1.5", "2.0"),
    "detection_secondary_mode": ("off", "on_miss", "always"),
    "detection_enhance": ("off", "auto", "always"),
    "detection_fallback_detectors": ("off", "on"),
}

# Backwards-compatible per-model threshold views derived from the registry.
_MODEL_DEFAULT_THRESHOLDS = {
    model_id: default_similarity_threshold(model_id)
    for model_id in ("buffalo_l", "arcface", "facenet512", "sface")
}

_MODEL_GROUPING_THRESHOLDS = {
    model_id: grouping_threshold_for(model_id)
    for model_id in ("buffalo_l", "arcface", "sface")
}


def settings_path() -> Path:
    """Location of the persisted settings file (inside the data directory)."""
    return Path(config.DATA_DIR) / SETTINGS_FILENAME


def defaults() -> Dict[str, Any]:
    return {name: spec[0] for name, spec in SCHEMA.items()}


def _coerce(name: str, raw: Any) -> Any:
    default, kind, minimum, maximum = SCHEMA[name]
    if isinstance(raw, bool):
        raise ValueError("Boolean values are not allowed")
    if kind is str:
        value = str(raw).strip().lower().replace(" ", "_").replace("-", "_")
        if name == "recognition_profile" and value == "maximum":
            value = "maximum_accuracy"
        allowed = CHOICES.get(name)
        if allowed and value not in allowed:
            raise ValueError(f"must be one of {', '.join(allowed)}")
        if name == "detection_scales":
            def _format(scale: float) -> str:
                return f"{scale:.1f}" if float(scale).is_integer() else f"{scale:g}"
            value = ",".join(_format(scale) for scale in parse_scales(value))
        return value
    if kind is float:
        value = float(str(raw).strip().replace(",", "."))
    else:
        if isinstance(raw, float) and not raw.is_integer():
            raise ValueError("must be a whole number")
        value = int(str(raw).strip())
    if not minimum <= value <= maximum:
        raise ValueError(f"must be between {minimum:g} and {maximum:g}")
    return value


def validate_settings(values: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Return ``(clean_values, errors)``; unknown keys are ignored."""
    clean: Dict[str, Any] = {}
    errors: Dict[str, str] = {}

    if not isinstance(values, dict):
        return clean, {"_": "Settings must be an object"}

    for name in SCHEMA:
        if name not in values:
            continue
        try:
            clean[name] = _coerce(name, values[name])
        except (TypeError, ValueError) as exc:
            errors[name] = str(exc)

    return clean, errors


def load_settings() -> Dict[str, Any]:
    """Return the effective settings (defaults merged with the saved file).

    A corrupt or invalid file never breaks the app: valid entries win, invalid
    ones fall back to their defaults.
    """
    values = defaults()
    path = settings_path()
    try:
        if not path.exists():
            return values
        data = json.loads(path.read_text(encoding="utf-8"))
        clean, _errors = validate_settings(data if isinstance(data, dict) else {})
        if isinstance(data, dict):
            previous_model = str(data.get("similarity_model") or "Facenet512").lower()
            current_model = str(
                clean.get("embedding_model", config.FACE_EMBEDDING_MODEL)
            ).lower()
            previous_default = _MODEL_DEFAULT_THRESHOLDS.get(previous_model)
            saved_threshold = clean.get("similarity_threshold")
            if (
                previous_model != current_model
                and previous_default is not None
                and saved_threshold == previous_default
            ):
                # Migrate an unchanged old default when the app changes encoder.
                # User-selected thresholds remain intact unless they equal the
                # previous model's shipped default.
                clean["similarity_threshold"] = float(config.SIMILARITY_THRESHOLD)
        values.update(clean)
    except Exception:  # noqa: BLE001 - unreadable settings must not crash the app
        pass
    return values


def active_detector_backends() -> list[str]:
    """Return the ordered DeepFace detector backends for current settings."""
    selected = str(load_settings().get("detector_backend", "auto")).lower()
    if selected in CHOICES["detector_backend"] and selected != "auto":
        return [selected]
    return list(getattr(config, "FACE_DETECTION_BACKENDS", ["retinaface", "mtcnn", "opencv"]))


def active_tiled_detection() -> str:
    """Return the tiled small-face detection mode (``auto``, ``off`` or ``always``)."""
    selected = str(load_settings().get("tiled_detection", "auto")).lower()
    return selected if selected in CHOICES["tiled_detection"] else "auto"


def active_detection_policy():
    """Return the validated detection policy for the active profile/settings."""
    return detection_policy_from_settings(load_settings())


def active_embedding_pipeline_version(
    model_name: str | None = None,
    detection_model: str | None = None,
    detector_backend: str | None = None,
    tiled_detection: str | None = None,
) -> str:
    """Return the pipeline id for the detector this installation will use.

    The embedding model is part of the index identity. DeepFace alignment is
    the primary detector path. If its detectors cannot find a face, optional
    dlib HOG/CNN or Haar fallbacks may be used; their availability and setting
    therefore remain part of the index version.
    """
    model = (model_name or active_embedding_model()).lower()
    base_version = str(config.EMBEDDING_PIPELINE_VERSION)
    if model != str(config.FACE_EMBEDDING_MODEL).lower():
        base_version = f"{base_version}-{model}"
    selected_detector = str(
        detector_backend
        if detector_backend is not None
        else load_settings().get("detector_backend", "auto")
    ).lower()
    if selected_detector in CHOICES["detector_backend"] and selected_detector != "auto":
        base_version = f"{base_version}-det-{selected_detector}"
    selected_tiling = str(
        tiled_detection
        if tiled_detection is not None
        else load_settings().get("tiled_detection", "auto")
    ).lower()
    if selected_tiling not in CHOICES["tiled_detection"]:
        selected_tiling = "auto"
    if selected_tiling != "off":
        base_version = f"{base_version}-tile-{selected_tiling}"
    try:
        deepface_version = package_version("deepface")
    except PackageNotFoundError:
        deepface_version = "unavailable"
    # The index identity records the installed encoder implementation and the
    # vector contract, in addition to the model and image preprocessing ID.
    # Bump the schema suffix when Chroma metadata or vector storage semantics
    # change. This keeps same-shaped embeddings from silently crossing schemas.
    dimension = embedding_dimension_for(model, int(config.EMBEDDING_DIMENSION))
    base_version = f"{base_version}-deepface-{deepface_version}-dim{dimension}-l2norm-v1-index-schema-v1"
    try:
        import face_recognition  # noqa: F401 - availability selects the path
    except Exception:  # noqa: BLE001 - optional dlib stack may be unavailable
        return base_version

    model = str(
        detection_model
        if detection_model is not None
        else load_settings().get("detection_model", "cnn")
    ).lower()
    if model not in CHOICES["detection_model"]:
        model = "cnn"
    return f"{base_version}-dlib-{model}"


def active_embedding_model() -> str:
    """Return the selected DeepFace embedding model in its display spelling."""
    selected = str(load_settings().get(
        "embedding_model", config.FACE_EMBEDDING_MODEL
    )).lower()
    return {
        "buffalo_l": "Buffalo_L",
        "arcface": "ArcFace",
        "facenet512": "Facenet512",
        "sface": "SFace",
    }.get(selected, str(config.FACE_EMBEDDING_MODEL))


def active_embedding_pipeline_metadata(
    model_name: str | None = None,
    detection_model: str | None = None,
    detector_backend: str | None = None,
    tiled_detection: str | None = None,
) -> Dict[str, Any]:
    """Return scalar fields that describe the active vector/index contract."""
    model = str(model_name or active_embedding_model())
    detector = str(
        detection_model
        if detection_model is not None
        else load_settings().get("detection_model", "cnn")
    ).lower()
    if detector not in CHOICES["detection_model"]:
        detector = "cnn"
    try:
        installed_deepface_version = package_version("deepface")
    except PackageNotFoundError:
        installed_deepface_version = "unavailable"
    try:
        import face_recognition  # noqa: F401 - availability selects a fallback
        dlib_detector = detector
    except Exception:  # noqa: BLE001 - optional dependency
        dlib_detector = "unavailable"
    detector = str(
        detector_backend
        if detector_backend is not None
        else load_settings().get("detector_backend", "auto")
    ).lower()
    if detector not in CHOICES["detector_backend"]:
        detector = "auto"
    tiling = str(
        tiled_detection
        if tiled_detection is not None
        else load_settings().get("tiled_detection", "auto")
    ).lower()
    if tiling not in CHOICES["tiled_detection"]:
        tiling = "auto"
    return {
        "embedding_model_family": "DeepFace",
        "embedding_model": model,
        "embedding_model_version": installed_deepface_version,
        "embedding_dimension": embedding_dimension_for(
            model, int(config.EMBEDDING_DIMENSION)
        ),
        "embedding_preprocessing_version": str(config.EMBEDDING_PIPELINE_VERSION),
        "embedding_normalization": "l2",
        "face_detector_backend": detector,
        "face_detector_pipeline": "DeepFace:RetinaFace",
        "face_detector_fallback": f"opt-in:face_recognition:{dlib_detector};OpenCV:Haar",
        "face_detector_tiling": tiling,
        "face_detector_profile": str(
            load_settings().get("recognition_profile", DEFAULT_PROFILE)
        ),
        "index_schema_version": "face-index-v1",
    }


def active_grouping_threshold() -> float:
    """Return an evidence-based starting threshold for the selected model."""
    override = os.environ.get("FACE_GROUPING_THRESHOLD")
    if override is not None:
        try:
            value = float(override)
            if 0.0 <= value <= 1.0:
                return value
        except ValueError:
            pass
    model = active_embedding_model().lower()
    base_threshold = grouping_threshold_for(
        model, float(config.FACE_GROUPING_THRESHOLD)
    )
    policy = get_policy(load_settings().get("recognition_profile", DEFAULT_PROFILE))
    return policy.grouping_threshold(base_threshold)


def active_grouping_margin() -> float:
    """Return the ambiguity margin for the selected recognition profile."""
    policy = get_policy(load_settings().get("recognition_profile", DEFAULT_PROFILE))
    return float(policy.grouping_margin)


def active_recognition_policy():
    """Return the active :class:`RecognitionPolicy` from saved settings."""
    return get_policy(load_settings().get("recognition_profile", DEFAULT_PROFILE))


def save_settings(values: Dict[str, Any]) -> Tuple[bool, Dict[str, str]]:
    """Validate and persist ``values``; nothing is written when they are invalid."""
    clean, errors = validate_settings(values)
    if errors:
        return False, errors

    merged = load_settings()
    merged.update(clean)
    # Keep the model associated with its last selected score threshold without
    # exposing this internal migration marker as an editable UI setting.
    merged["similarity_model"] = str(
        clean.get("embedding_model", active_embedding_model())
    )

    path = settings_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle_fd, temporary = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        try:
            with os.fdopen(handle_fd, "w", encoding="utf-8") as handle:
                json.dump(merged, handle, indent=2, ensure_ascii=False)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    except OSError as exc:
        return False, {"_": f"Could not save settings: {exc}"}

    return True, {}
