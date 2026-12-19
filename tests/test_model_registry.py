"""Tests for the central model registry and its integration."""
from __future__ import annotations

from face_core import model_registry
from face_core.settings_store import active_grouping_threshold


def test_registry_contains_required_metadata():
    spec = model_registry.get_model_spec("Buffalo_L")
    assert spec.model_id == "buffalo_l"
    assert spec.embedding_dimension == 512
    assert spec.input_size == (112, 112)
    assert spec.normalization == "base"
    assert 0.0 <= spec.similarity_threshold <= 1.0
    assert 0.0 <= spec.grouping_threshold <= 1.0
    assert spec.license and spec.source
    assert tuple(spec.execution_providers)


def test_registry_aliases_and_unknown_models():
    assert model_registry.normalise_model_id("buffalo_l") == "buffalo_l"
    assert model_registry.normalise_model_id("ArcFace") == "arcface"
    assert model_registry.normalise_model_id("Facenet512") == "facenet512"
    assert model_registry.is_supported_model("arc-face")
    assert not model_registry.is_supported_model("antelopev2")
    assert model_registry.get_model_spec("buffalo_l").deepface_name == "Buffalo_L"
    try:
        model_registry.get_model_spec("unknown-model")
    except ValueError as exc:
        assert "Unsupported" in str(exc)
    else:  # pragma: no cover - must raise
        raise AssertionError("unknown model must raise")


def test_registry_thresholds_drive_settings(monkeypatch):
    import face_core.settings_store as settings_store

    monkeypatch.setattr(settings_store.config, "DATA_DIR", settings_store.config.DATA_DIR)
    assert settings_store.active_grouping_threshold() == (
        settings_store.active_recognition_policy().grouping_threshold(
            model_registry.grouping_threshold_for("buffalo_l")
        )
    )
    assert model_registry.default_similarity_threshold("facenet512") == 0.60
    assert model_registry.embedding_dimension_for("arcface") == 512
    assert model_registry.normalization_for("buffalo_l") == "base"
    assert model_registry.normalization_for("missing", "base") == "base"
    assert "facenet512" not in model_registry.selectable_model_names()
    assert "buffalo_l" in model_registry.selectable_model_names()


def test_sface_is_registered_with_128_dimensions_and_pipeline_identity():
    import face_core.settings_store as settings_store

    spec = model_registry.get_model_spec("SFace")
    assert spec.model_id == "sface"
    assert spec.embedding_dimension == 128
    assert model_registry.embedding_dimension_for("sface") == 128
    assert model_registry.is_supported_model("SFace")
    assert "sface" not in model_registry.selectable_model_names()
    version = settings_store.active_embedding_pipeline_version(model_name="sface")
    assert "dim128" in version
    metadata = settings_store.active_embedding_pipeline_metadata(model_name="SFace")
    assert metadata["embedding_dimension"] == 128
    buffalo_version = settings_store.active_embedding_pipeline_version(model_name="buffalo_l")
    assert "dim512" in buffalo_version
