"""Central registry of supported face recognition models.

Every supported model is described by its embedding contract, preprocessing
requirements and calibrated starting thresholds. Embeddings from different
models must never be compared directly; the registry is the single place
that defines which settings belong to which model.

The registry only lists models that are implemented and runnable through the
installed DeepFace backend. Models without a validated configuration stay
out of the user-facing selector (see ``ui_selectable``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple


@dataclass(frozen=True)
class ModelSpec:
    """Immutable description of one face embedding model."""

    model_id: str
    deepface_name: str
    display_name: str
    version: str
    embedding_dimension: int
    input_size: Tuple[int, int]
    normalization: str
    alignment: str
    similarity_threshold: float
    grouping_threshold: float
    license: str
    source: str
    execution_providers: Tuple[str, ...] = ("CPUExecutionProvider", "CUDAExecutionProvider")
    ui_selectable: bool = True
    notes: str = ""


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "buffalo_l": ModelSpec(
        model_id="buffalo_l",
        deepface_name="Buffalo_L",
        display_name="Buffalo_L",
        version="insightface-webface-r50-onnx",
        embedding_dimension=512,
        input_size=(112, 112),
        normalization="base",
        alignment="retinaface-5point-aligned",
        similarity_threshold=0.40,
        # Mutual-kNN grouping calibration: base 0.43, 0.45 with the
        # maximum_accuracy profile (+0.02) used by production.
        grouping_threshold=0.43,
        license="Model weights: see InsightFace upstream terms; DeepFace wrapper: MIT",
        source="https://github.com/deepinsight/insightface",
        notes=(
            "Default model. Strong on frontal portraits; profile recognition is "
            "limited at the default threshold."
        ),
    ),
    "arcface": ModelSpec(
        model_id="arcface",
        deepface_name="ArcFace",
        display_name="ArcFace",
        version="arcface-onnx",
        embedding_dimension=512,
        input_size=(112, 112),
        normalization="base",
        alignment="retinaface-5point-aligned",
        similarity_threshold=0.40,
        grouping_threshold=0.55,
        license="Model weights: see ArcFace/InsightFace upstream terms; DeepFace wrapper: MIT",
        source="https://github.com/serengil/deepface",
        notes=(
            "Higher profile recall in the CFP diagnostic, but also more false "
            "accepts; uses a stricter grouping threshold."
        ),
    ),
    "facenet512": ModelSpec(
        model_id="facenet512",
        deepface_name="Facenet512",
        display_name="Facenet512",
        version="facenet512",
        embedding_dimension=512,
        input_size=(160, 160),
        normalization="base",
        alignment="retinaface-5point-aligned",
        similarity_threshold=0.60,
        grouping_threshold=0.60,
        license="Model weights: see FaceNet/DeepFace upstream terms; DeepFace wrapper: MIT",
        source="https://github.com/serengil/deepface",
        ui_selectable=False,
        notes=(
            "Evaluated for search (LFW diagnostics), but the grouping threshold "
            "is not calibrated yet; available through the engine/API only."
        ),
    ),
    "sface": ModelSpec(
        model_id="sface",
        deepface_name="SFace",
        display_name="SFace",
        version="sface-onnx-2021dec",
        embedding_dimension=128,
        input_size=(112, 112),
        normalization="base",
        alignment="retinaface-5point-aligned",
        similarity_threshold=0.60,
        grouping_threshold=0.60,
        license="Model weights: see SFace/OpenCV upstream terms; DeepFace wrapper: MIT",
        source="https://github.com/serengil/deepface",
        ui_selectable=False,
        notes=(
            "128-dimensional ONNX model. Measured only on the synthetic demo set "
            "(retrieval Top-1 100%, EER 6.3%, grouping F1 1.0 at 0.60); no external "
            "validation yet, so it is available through the engine/API only."
        ),
    ),
}

_ALIASES: Dict[str, str] = {}
for _model_id, _spec in MODEL_REGISTRY.items():
    _ALIASES[_model_id] = _model_id
    _ALIASES[_model_id.replace("_", "")] = _model_id
    _ALIASES[_spec.deepface_name.lower()] = _model_id
    _ALIASES[_spec.deepface_name.lower().replace("_", "")] = _model_id


def normalise_model_id(name: Any) -> str | None:
    """Return the canonical registry id for a model name/alias, else ``None``."""
    key = str(name or "").strip().lower()
    if not key:
        return None
    return _ALIASES.get(key) or _ALIASES.get(key.replace("-", "").replace(" ", ""))


def is_supported_model(name: Any) -> bool:
    return normalise_model_id(name) is not None


def get_model_spec(name: Any) -> ModelSpec:
    """Return the :class:`ModelSpec` for a model name or alias."""
    model_id = normalise_model_id(name)
    if model_id is None:
        raise ValueError(f"Unsupported face recognition model: {name!r}")
    return MODEL_REGISTRY[model_id]


def supported_model_names() -> Tuple[str, ...]:
    return tuple(MODEL_REGISTRY)


def selectable_model_names() -> Tuple[str, ...]:
    return tuple(
        model_id for model_id, spec in MODEL_REGISTRY.items() if spec.ui_selectable
    )


def model_choices() -> Tuple[str, ...]:
    """Model ids accepted by the persisted settings."""
    return selectable_model_names()


def default_similarity_threshold(name: Any, fallback: float = 0.40) -> float:
    model_id = normalise_model_id(name)
    if model_id is None:
        return float(fallback)
    return float(MODEL_REGISTRY[model_id].similarity_threshold)


def grouping_threshold_for(name: Any, fallback: float = 0.35) -> float:
    model_id = normalise_model_id(name)
    if model_id is None:
        return float(fallback)
    return float(MODEL_REGISTRY[model_id].grouping_threshold)


def normalization_for(name: Any, fallback: str = "base") -> str:
    model_id = normalise_model_id(name)
    if model_id is None:
        return fallback
    return MODEL_REGISTRY[model_id].normalization


def embedding_dimension_for(name: Any, fallback: int = 512) -> int:
    model_id = normalise_model_id(name)
    if model_id is None:
        return int(fallback)
    return int(MODEL_REGISTRY[model_id].embedding_dimension)
