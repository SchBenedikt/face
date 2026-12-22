"""Settings must be validated, persisted and reloadable."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import face_core.settings_store as settings_store
@pytest.fixture
def isolated_settings(monkeypatch, tmp_path):
    """Point the settings file at a temporary data directory."""
    monkeypatch.setattr(settings_store.config, "DATA_DIR", tmp_path)
    return tmp_path / settings_store.SETTINGS_FILENAME


def test_defaults_are_used_without_a_file(isolated_settings):
    values = settings_store.load_settings()

    assert values["max_results"] == 50
    assert 0.0 <= values["similarity_threshold"] <= 1.0
    assert values["batch_size"] >= 1


def test_saved_values_survive_a_reload(isolated_settings):
    saved, errors = settings_store.save_settings(
        {"similarity_threshold": 0.85, "max_results": 7, "batch_size": 16}
    )

    assert saved and errors == {}
    stored = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert stored["similarity_threshold"] == 0.85

    # load_settings keeps no state: this is exactly what a restart reads.
    assert settings_store.load_settings() == {
        "embedding_model": "buffalo_l",
        "similarity_threshold": 0.85,
        "max_results": 7,
        "batch_size": 16,
        "detection_model": "cnn",
        "detector_backend": "auto",
        "tiled_detection": "auto",
        "incremental_assignment": "off",
        "cluster_optimization": "off",
        "cluster_optimization_interval_hours": 24,
        "recognition_profile": "maximum_accuracy",
        "detection_min_confidence": 0.5,
        "detection_min_face_size": 20,
        "detection_input_size": 0,
        "detection_tile_size": 768,
        "detection_tile_overlap": 0.25,
        "detection_min_tiled_image": 768,
        "detection_scales": "1.0",
        "detection_upscale": "auto",
        "detection_max_passes": 4,
        "detection_time_budget_ms": 20000,
        "detection_secondary_mode": "on_miss",
        "detection_enhance": "off",
        "detection_fallback_detectors": "off",
    }


def test_incremental_assignment_is_off_by_default_and_validated(isolated_settings):
    assert settings_store.load_settings()["incremental_assignment"] == "off"
    saved, errors = settings_store.save_settings({"incremental_assignment": "auto"})
    assert saved, errors
    assert settings_store.load_settings()["incremental_assignment"] == "auto"
    saved, errors = settings_store.save_settings({"incremental_assignment": "always"})
    assert not saved
    assert "incremental_assignment" in errors


def test_cluster_optimization_is_off_by_default_and_validated(isolated_settings):
    assert settings_store.load_settings()["cluster_optimization"] == "off"
    for value in ("review", "auto"):
        saved, errors = settings_store.save_settings({"cluster_optimization": value})
        assert saved, errors
        assert settings_store.load_settings()["cluster_optimization"] == value
    saved, errors = settings_store.save_settings({"cluster_optimization": "always"})
    assert not saved
    assert "cluster_optimization" in errors


def test_invalid_values_are_rejected_without_touching_the_file(isolated_settings):
    assert settings_store.save_settings({"similarity_threshold": 0.5})[0]

    saved, errors = settings_store.save_settings(
        {"similarity_threshold": 1.5, "max_results": 0, "batch_size": 999}
    )

    assert not saved
    assert set(errors) == {"similarity_threshold", "max_results", "batch_size"}
    assert json.loads(isolated_settings.read_text(encoding="utf-8"))["similarity_threshold"] == 0.5


def test_detector_backend_is_validated_persisted_and_changes_pipeline_identity(
    isolated_settings,
):
    saved, errors = settings_store.save_settings({"detector_backend": "yunet"})
    assert saved, errors
    assert settings_store.load_settings()["detector_backend"] == "yunet"
    yunet_version = settings_store.active_embedding_pipeline_version()
    assert "-det-yunet-" in yunet_version
    assert settings_store.active_detector_backends() == ["yunet"]
    metadata = settings_store.active_embedding_pipeline_metadata()
    assert metadata["face_detector_backend"] == "yunet"
    assert metadata["face_detector_tiling"] == "auto"

    saved, errors = settings_store.save_settings({"detector_backend": "scrfd"})
    assert saved, errors
    assert settings_store.load_settings()["detector_backend"] == "scrfd"
    assert "-det-scrfd-" in settings_store.active_embedding_pipeline_version()
    assert settings_store.active_detector_backends() == ["scrfd"]
    assert not settings_store.save_settings({"detector_backend": "unknown"})[0]

    saved, errors = settings_store.save_settings({"detector_backend": "auto"})
    assert saved, errors
    assert "-det-" not in settings_store.active_embedding_pipeline_version()
    assert "-tile-auto-" in settings_store.active_embedding_pipeline_version()
    assert settings_store.active_detector_backends()[0] == "scrfd"
    assert settings_store.active_detector_backends() == ["scrfd", "retinaface"]


def test_tiled_detection_is_validated_and_changes_pipeline_identity(isolated_settings):
    saved, errors = settings_store.save_settings({"tiled_detection": "always"})
    assert saved, errors
    assert settings_store.active_tiled_detection() == "always"
    assert "-tile-always-" in settings_store.active_embedding_pipeline_version()
    metadata = settings_store.active_embedding_pipeline_metadata()
    assert metadata["face_detector_tiling"] == "always"

    saved, errors = settings_store.save_settings({"tiled_detection": "off"})
    assert saved, errors
    assert "-tile-" not in settings_store.active_embedding_pipeline_version()

    saved, errors = settings_store.save_settings({"tiled_detection": "invalid"})
    assert not saved
    assert "tiled_detection" in errors


def test_recognition_profiles_change_grouping_policy(isolated_settings):
    assert settings_store.load_settings()["recognition_profile"] == "maximum_accuracy"
    default_threshold = settings_store.active_grouping_threshold()
    assert settings_store.active_grouping_margin() == 0.05

    saved, errors = settings_store.save_settings({"recognition_profile": "balanced"})
    assert saved, errors
    assert settings_store.load_settings()["recognition_profile"] == "balanced"
    assert settings_store.active_grouping_threshold() == pytest.approx(default_threshold - 0.02)
    assert settings_store.active_grouping_margin() == 0.04

    saved, errors = settings_store.save_settings({"recognition_profile": "Maximum Accuracy"})
    assert saved, errors
    assert settings_store.load_settings()["recognition_profile"] == "maximum_accuracy"

    saved, errors = settings_store.save_settings({"recognition_profile": "fast"})
    assert saved, errors
    assert settings_store.active_grouping_margin() == 0.03

    saved, errors = settings_store.save_settings({"recognition_profile": "invalid"})
    assert not saved
    assert "recognition_profile" in errors
