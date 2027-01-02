"""Exercise the real archive reader with non-seekable and file-backed inputs."""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

from face_core import portable_export
from face_core.duplicate_backup import restore_duplicate_backup


class NonSeekable:
    def __init__(self, data: bytes):
        self._source = io.BytesIO(data)
        self.bytes_read = 0
        self.requests = []

    def read(self, size: int) -> bytes:
        self.requests.append(size)
        # Short reads are valid even when more bytes are available.
        block = self._source.read(min(size, 37))
        self.bytes_read += len(block)
        return block


class EmptyStore:
    _embedding_pipeline_version = "test-pipeline"

    def __init__(self):
        self.completed = False
        self._pipeline_status_cache = None

    def invalidate_stats_cache(self):
        pass

    def mark_embedding_pipeline_complete(self):
        self.completed = True


def _archive() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("manifest.json", json.dumps({
            "schema_version": 1,
            "embedding_pipeline_version": EmptyStore._embedding_pipeline_version,
            "face_count": 0,
            "includes_embeddings": True,
            "files": {},
        }))
    return buffer.getvalue()


def test_nonseekable_archive_at_exact_limit_is_accepted(monkeypatch, tmp_path):
    payload = _archive()
    monkeypatch.setattr(portable_export, "MAX_ARCHIVE_BYTES", len(payload))
    source = NonSeekable(payload)
    store = EmptyStore()
    result = portable_export.restore_face_export(source, store, tmp_path / "images")
    assert result == {"success": True, "restored_faces": 0, "restored_images": 0}
    assert store.completed
    assert source.bytes_read == len(payload)


def test_nonseekable_archive_stops_at_first_overflow_byte(monkeypatch, tmp_path):
    payload = _archive()
    # Trailing bytes are accepted by Python's ZIP reader, so the wire limit
    # must be checked before interpreting even an otherwise valid archive.
    source = NonSeekable(payload + b"x" * 1024)
    monkeypatch.setattr(portable_export, "MAX_ARCHIVE_BYTES", len(payload))
    store = EmptyStore()
    result = portable_export.restore_face_export(source, store, tmp_path / "images")
    assert not result["success"]
    assert "128 MiB limit" in result["error"]
    assert source.bytes_read == len(payload) + 1
    assert not store.completed
    assert not (tmp_path / "images").exists()


def test_recovery_file_is_streamed_and_retained_when_oversized(monkeypatch, tmp_path):
    payload = _archive() + b"x"
    monkeypatch.setattr(portable_export, "MAX_ARCHIVE_BYTES", len(payload) - 1)
    path = tmp_path / "recovery.zip"
    path.write_bytes(payload)
    original_read_bytes = Path.read_bytes

    def reject_eager_read(candidate):
        if candidate == path:
            raise AssertionError("recovery read the entire file into memory")
        return original_read_bytes(candidate)

    monkeypatch.setattr(Path, "read_bytes", reject_eager_read)
    store = EmptyStore()
    result = restore_duplicate_backup(path, store, tmp_path / "images")
    assert not result["success"]
    assert "128 MiB limit" in result["error"]
    assert path.is_file() and path.stat().st_size == len(payload)
    assert not store.completed
