"""Tests for configurable high-recall detection policies and profiles."""
from __future__ import annotations

import pytest

from face_core import settings_store
from face_core.detection_policy import (
    DetectionPolicy,
    get_detection_policy,
    parse_scales,
)


def test_builtin_profiles_extend_recognition_profiles_with_detector_settings():
    fast = get_detection_policy("fast")
    balanced = get_detection_policy("balanced")
    maximum = get_detection_policy("maximum_accuracy")
    custom = get_detection_policy("custom")
    assert fast.min_confidence >= balanced.min_confidence >= maximum.min_confidence
    assert fast.min_face_size >= balanced.min_face_size >= maximum.min_face_size
    assert fast.upscale == "off"
    assert custom.profile == "custom"
    # Shipped defaults prioritise precision over finding every marginal face:
    # false identities are worse than a missed face.
    assert maximum.min_confidence >= 0.65
    assert maximum.min_face_size >= 20
    assert balanced.min_confidence >= 0.65
    assert fast.min_confidence >= 0.65
    assert maximum.fallback_detectors is False


def test_policy_validation_ranges_and_scales():
    assert parse_scales("1.0, 1.5,2.0") == (1.0, 1.5, 2.0)
    with pytest.raises(ValueError):
        parse_scales("0.1")
    with pytest.raises(ValueError):
        parse_scales("abc")
    with pytest.raises(ValueError):
        DetectionPolicy.from_dict({"min_confidence": 0.99})
    with pytest.raises(ValueError):
        DetectionPolicy.from_dict({"min_face_size": 2})
    with pytest.raises(ValueError):
        DetectionPolicy.from_dict({"tiling": "sometimes"})
    policy = DetectionPolicy.from_dict(
        {
            "profile": "custom",
            "min_confidence": 0.25,
            "min_face_size": 8,
            "tiling": "always",
            "scales": "1.0,1.5",
            "upscale": "2.0",
            "secondary_mode": "always",
            "enhance": "auto",
        }
    )
    assert policy.min_confidence == pytest.approx(0.25)
    assert policy.scales == (1.0, 1.5)
    assert policy.with_overrides(tile_size=1024).tile_size == 1024


def test_custom_profile_reads_saved_detection_settings_but_named_profiles_keep_defaults(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(settings_store.config, "DATA_DIR", tmp_path)
    saved, errors = settings_store.save_settings(
        {
            "recognition_profile": "custom",
            "detection_min_confidence": 0.30,
            "detection_min_face_size": 10,
            "detection_max_passes": 6,
            "detection_scales": "1.0,1.5",
            "detection_upscale": "1.5",
            "detection_tile_overlap": 0.35,
            "detection_secondary_mode": "always",
            "detection_enhance": "auto",
            "detection_fallback_detectors": "on",
            "tiled_detection": "always",
        }
    )
    assert saved, errors
    policy = settings_store.active_detection_policy()
    assert policy.profile == "custom"
    assert policy.fallback_detectors is True
    assert policy.min_confidence == pytest.approx(0.30)
    assert policy.min_face_size == 10
    assert policy.max_passes == 6
    assert policy.scales == (1.0, 1.5)
    assert policy.upscale == "1.5"
    assert policy.tile_overlap == pytest.approx(0.35)
    assert policy.secondary_mode == "always"
    assert policy.enhance == "auto"
    assert policy.tiling == "always"

    saved, errors = settings_store.save_settings({"recognition_profile": "balanced"})
    assert saved, errors
    balanced = settings_store.active_detection_policy()
    assert balanced.profile == "balanced"
    assert balanced.min_confidence == pytest.approx(get_detection_policy("balanced").min_confidence)
    # Existing tiled_detection remains a global user override.
    assert balanced.tiling == "always"

    saved, errors = settings_store.save_settings({"detection_scales": "nope"})
    assert not saved and "detection_scales" in errors
    saved, errors = settings_store.save_settings({"detection_min_confidence": 0.01})
    assert not saved and "detection_min_confidence" in errors
