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


def test_deepface_home_and_invalid_manifest(monkeypatch, tmp_path):
    from face_core.model_integrity import weights_directory

    monkeypatch.delenv("FACE_MODEL_WEIGHTS_DIR", raising=False)
    monkeypatch.setenv("DEEPFACE_HOME", str(tmp_path))
    assert weights_directory() == tmp_path / ".deepface" / "weights"
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"version":1,"files":{"model.onnx":"not-a-record"}}')
    result = verify_weights_manifest(weights_dir=tmp_path, source=manifest)
    assert result["status"] == "unreadable_manifest"
