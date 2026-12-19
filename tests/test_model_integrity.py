"""Tests for the local model-weight checksum manifest."""
from __future__ import annotations

from face_core.model_integrity import (
    record_weights_manifest,
    verify_weights_manifest,
)


def test_local_weight_manifest_records_and_detects_changes(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "model.onnx").write_bytes(b"first-model-bytes")
    (weights / "notes.txt").write_text("not a weight file", encoding="utf-8")
    manifest = tmp_path / "weights_manifest.json"

    missing = verify_weights_manifest(weights_dir=weights, source=manifest)
    assert missing["status"] == "no_manifest"

    recorded = record_weights_manifest(weights_dir=weights, destination=manifest)
    assert recorded["status"] == "recorded"
    assert recorded["file_count"] == 1

    verified = verify_weights_manifest(weights_dir=weights, source=manifest)
    assert verified["status"] == "ok"
    assert verified["changed"] == []
    assert verified["missing"] == []
    assert verified["new"] == []

    (weights / "model.onnx").write_bytes(b"changed-model-bytes")
    (weights / "extra.onnx").write_bytes(b"extra-model")
    changed = verify_weights_manifest(weights_dir=weights, source=manifest)
    assert changed["status"] == "changed"
    assert changed["changed"] == ["model.onnx"]
    assert changed["new"] == ["extra.onnx"]
    assert changed["missing"] == []
