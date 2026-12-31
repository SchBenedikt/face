"""Persistent, size-bounded JPEG thumbnail cache.

Thumbnail generation decodes the full source image. Face grids often request
the same crop many times (page reruns, API clients, several sizes), so this
cache stores generated JPEG bytes under ``data/thumbnails`` keyed by source
path, source file size and modification time, crop box and requested size.
Changed source files produce a new key automatically from their metadata
(invalidation by mtime_ns and size; a replacement that keeps both values is
assumed unchanged). Concurrent requests for one key are deduplicated with
per-key locks, and cache entries are bounded by a least-recently-used prune.

The cache is local and private to the data directory. Callers must keep HTTP
responses private when serving cached thumbnails.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import weakref
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

DEFAULT_MAX_BYTES = 128 * 1024 * 1024
_CACHES: weakref.WeakSet[ThumbnailCache] = weakref.WeakSet()


def clear_all_caches() -> None:
    """Clear every live thumbnail cache instance (privacy deletion)."""
    for cache in list(_CACHES):
        try:
            cache.clear()
        except OSError:
            continue


def _source_fingerprint(image_path: str) -> dict[str, object]:
    try:
        stat = os.stat(image_path)
        return {"mtime_ns": int(stat.st_mtime_ns), "size": int(stat.st_size)}
    except OSError:
        return {"mtime_ns": 0, "size": 0}


class ThumbnailCache:
    """Disk cache for face/thumbnail JPEG bytes with a total-size limit."""

    def __init__(self, directory: Path | str, *, max_bytes: int | None = None) -> None:
        self.directory = Path(directory).expanduser().resolve()
        if max_bytes is None:
            raw = os.environ.get("FACE_THUMBNAIL_CACHE_MB", "").strip()
            try:
                max_bytes = int(raw) * 1024 * 1024 if raw else DEFAULT_MAX_BYTES
            except ValueError:
                max_bytes = DEFAULT_MAX_BYTES
        self.max_bytes = max(0, int(max_bytes))
        self._lock = threading.Lock()
        self._prune_lock = threading.Lock()
        self._key_locks: dict[str, list[object]] = {}
        self.hits = 0
        self.misses = 0
        _CACHES.add(self)

    def key_for(
        self,
        image_path: str,
        box: Sequence[int] | None,
        size: int | tuple[int, int],
        *,
        kind: str = "face",
    ) -> str:
        if isinstance(size, int):
            size_tuple = [int(size), int(size)]
        else:
            size_tuple = [int(size[0]), int(size[1])]
        payload = {
            "kind": kind,
            "path": str(image_path),
            "source": _source_fingerprint(str(image_path)),
            "box": [int(part) for part in box] if box is not None else None,
            "size": size_tuple,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha1(raw).hexdigest()

    def path_for(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.jpg"

    @contextmanager
    def _locked_key(self, key: str) -> Iterator[None]:
        """Serialize one key without keeping a lock object forever."""
        with self._lock:
            entry = self._key_locks.get(key)
            if entry is None:
                entry = [threading.Lock(), 0]
                self._key_locks[key] = entry
            entry[1] = int(entry[1]) + 1
            lock = entry[0]
        assert isinstance(lock, type(threading.Lock()))
        lock.acquire()
        try:
            yield
        finally:
            lock.release()
            with self._lock:
                current = self._key_locks.get(key)
                if current is entry:
                    current[1] = int(current[1]) - 1
                    if int(current[1]) <= 0:
                        self._key_locks.pop(key, None)

    def get(self, key: str) -> bytes | None:
        path = self.path_for(key)
        try:
            data = path.read_bytes()
        except OSError:
            return None
        if not data:
            return None
        try:
            if time.time() - path.stat().st_mtime > 3600:
                os.utime(path, None)
        except OSError:
            pass
        with self._lock:
            self.hits += 1
        return data

    def put(self, key: str, data: bytes) -> bool:
        if not data or self.max_bytes <= 0:
            return False
        path = self.path_for(key)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.name}.{threading.get_ident()}.tmp")
            tmp.write_bytes(data)
            os.replace(tmp, path)
        except OSError:
            return False
        self._maybe_prune()
        return True

    def get_or_create(
        self,
        image_path: str,
        box: Sequence[int] | None,
        size: int | tuple[int, int],
        generator: Callable[[], bytes | None],
        *,
        kind: str = "face",
    ) -> tuple[bytes | None, str, bool]:
        """Return ``(bytes, cache_key, from_cache)`` for one thumbnail request."""
        key = self.key_for(image_path, box, size, kind=kind)
        cached = self.get(key)
        if cached is not None:
            return cached, key, True
        with self._locked_key(key):
            cached = self.get(key)
            if cached is not None:
                return cached, key, True
            with self._lock:
                self.misses += 1
            data = generator()
            if data:
                self.put(key, data)
            return data, key, False

    def _maybe_prune(self) -> None:
        if self.max_bytes <= 0:
            return
        with self._prune_lock:
            self._prune_unlocked()

    def _prune_unlocked(self) -> None:
        try:
            files = [
                (entry.stat().st_mtime_ns, entry.stat().st_size, entry)
                for entry in self.directory.rglob("*.jpg")
                if entry.is_file()
            ]
        except OSError:
            return
        total = sum(size for _mtime, size, _path in files)
        if total <= self.max_bytes:
            return
        files.sort(key=lambda item: item[0])  # oldest used first
        for _mtime, size, path in files:
            if total <= self.max_bytes:
                break
            try:
                path.unlink(missing_ok=True)
                total -= size
            except OSError:
                continue

    def clear(self) -> None:
        if not self.directory.exists():
            return
        for child in list(self.directory.iterdir()):
            try:
                if child.is_symlink() or child.is_file():
                    child.unlink(missing_ok=True)
                elif child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
            except OSError:
                continue
        with self._lock:
            self.hits = 0
            self.misses = 0

    def stats(self) -> dict[str, object]:
        files = list(self.directory.rglob("*.jpg")) if self.directory.exists() else []
        total = 0
        for entry in files:
            try:
                total += entry.stat().st_size
            except OSError:
                continue
        return {
            "directory": str(self.directory),
            "files": len(files),
            "bytes": total,
            "max_bytes": self.max_bytes,
            "hits": self.hits,
            "misses": self.misses,
        }
