"""Local checksum manifest for downloaded face-model weight files.

The manifest records SHA-256 hashes of the weight files that exist on this
machine at the time the user records them. A later check detects changed,
missing or newly added files. This is a local integrity baseline (TOFU); it
does not replace upstream signatures and does not verify that a weight file
is the official release.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import face_core.config as config

MANIFEST_FILENAME = "model_weights_sha256.json"
MANIFEST_VERSION = 1
WEIGHT_SUFFIXES = {
    ".h5",
    ".onnx",
    ".pt",
    ".pth",
    ".pb",
    ".tflite",
    ".bin",
    ".safetensors",
    ".dat",
}


def weights_directory() -> Path:
    """Return the directory DeepFace uses for downloaded model weights."""
    override = os.environ.get("FACE_MODEL_WEIGHTS_DIR")
    if override:
        return Path(override).expanduser()
    deepface_home = os.environ.get("DEEPFACE_HOME")
    base = Path(deepface_home).expanduser() if deepface_home else Path.home()
    return base / ".deepface" / "weights"


def manifest_path() -> Path:
    """Return the persisted checksum manifest path in the app data directory."""
    return Path(config.DATA_DIR) / MANIFEST_FILENAME


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_weights_manifest(weights_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Hash all supported weight files currently present in ``weights_dir``."""
    directory = Path(weights_dir) if weights_dir is not None else weights_directory()
    files: Dict[str, Dict[str, Any]] = {}
    if directory.is_dir():
        for path in sorted(directory.rglob("*")):
            if path.is_symlink() or not path.is_file() or path.suffix.lower() not in WEIGHT_SUFFIXES:
                continue
            try:
                relative = str(path.relative_to(directory))
                files[relative] = {
                    "sha256": _sha256(path),
                    "size": int(path.stat().st_size),
                }
            except OSError:
                continue
    return {
        "version": MANIFEST_VERSION,
        "directory": str(directory),
        "files": files,
    }


def record_weights_manifest(
    *,
    weights_dir: Optional[Path] = None,
    destination: Optional[Path] = None,
) -> Dict[str, Any]:
    """Save the current weight-file hashes as the local baseline."""
    manifest = compute_weights_manifest(weights_dir)
    target = Path(destination) if destination is not None else manifest_path()
    payload = {
        "version": MANIFEST_VERSION,
        "created_at": datetime.now().isoformat(),
        "directory": manifest["directory"],
        "files": manifest["files"],
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(target)
    return {
        "status": "recorded",
        "manifest_path": str(target),
        "directory": manifest["directory"],
        "file_count": len(manifest["files"]),
        "created_at": payload["created_at"],
    }


def verify_weights_manifest(
    *,
    weights_dir: Optional[Path] = None,
    source: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compare current weight-file hashes with the recorded local baseline."""
    target = Path(source) if source is not None else manifest_path()
    if not target.is_file():
        return {
            "status": "no_manifest",
            "manifest_path": str(target),
            "directory": str(weights_dir or weights_directory()),
            "changed": [],
            "missing": [],
            "new": [],
            "recorded_files": 0,
            "current_files": 0,
        }
    try:
        saved = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {
            "status": "unreadable_manifest",
            "manifest_path": str(target),
            "directory": str(weights_dir or weights_directory()),
            "changed": [],
            "missing": [],
            "new": [],
            "recorded_files": 0,
            "current_files": 0,
        }
    recorded = saved.get("files") if isinstance(saved, dict) else {}
    if (
        not isinstance(saved, dict)
        or saved.get("version") != MANIFEST_VERSION
        or not isinstance(recorded, dict)
        or any(not isinstance(name, str) or not isinstance(entry, dict)
               or not isinstance(entry.get("sha256"), str) or len(entry["sha256"]) != 64
               or not isinstance(entry.get("size"), int) or entry["size"] < 0
               for name, entry in recorded.items())
    ):
        return {
            "status": "unreadable_manifest",
            "manifest_path": str(target),
            "directory": str(weights_dir or weights_directory()),
            "changed": [], "missing": [], "new": [],
            "recorded_files": 0, "current_files": 0,
        }
    current = compute_weights_manifest(weights_dir)
    current_files = current["files"]
    changed = sorted(
        name for name, entry in current_files.items()
        if name in recorded and recorded[name].get("sha256") != entry.get("sha256")
    )
    missing = sorted(name for name in recorded if name not in current_files)
    new = sorted(name for name in current_files if name not in recorded)
    status = "ok" if not (changed or missing or new) else "changed"
    return {
        "status": status,
        "manifest_path": str(target),
        "directory": current["directory"],
        "created_at": saved.get("created_at") if isinstance(saved, dict) else None,
        "changed": changed,
        "missing": missing,
        "new": new,
        "recorded_files": len(recorded),
        "current_files": len(current_files),
    }
