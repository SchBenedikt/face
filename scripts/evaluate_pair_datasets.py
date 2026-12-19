#!/usr/bin/env python3
"""Evaluate face verification on local pair-protocol datasets.

Supported layouts (all paths are resolved below ``--root``):

* ``agedb``: protocol lines ``image_left image_right label`` (1 = same person,
  0 = different people), as used by AgeDB-30 protocol files.
* ``calfw`` / ``cplfw``: LFW-style protocol lines
  ``name index1 index2`` (same person) or
  ``name1 index1 name2 index2`` (different people). Image candidates such as
  ``root/name/name_0001.jpg``, ``root/images/name/...`` and
  ``root/aligned/name/...`` are checked.
* ``ijb``: a templates CSV ``template_id,image_path[,subject_id]`` and a pairs
  CSV ``template1,template2,label``. A template is scored by the unit mean of
  its available face embeddings.
* ``manifest``: CSV/JSON list ``left,right,label`` with image paths (or
  whitespace/comma separated CSV rows). Useful for WIDER-style custom lists
  and any other labelled pairs.

The script never downloads datasets. Provide local dataset paths yourself and
check the dataset license before use. Results describe the supplied sample
only; they are not an official benchmark reproduction.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from face_core.evaluation_metrics import verification_metrics
from face_core.settings_store import active_embedding_model

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


# --- protocol parsing -------------------------------------------------------
def _label_value(raw: Any) -> int:
    value = str(raw).strip().lower()
    if value in {"1", "1.0", "true", "same", "yes"}:
        return 1
    if value in {"0", "0.0", "false", "different", "diff", "no"}:
        return 0
    raise ValueError(f"Invalid pair label: {raw!r}")


def _resolve_path(root: Path, token: str) -> Optional[Path]:
    token = str(token).strip().strip('"').strip("'")
    if not token:
        return None
    candidate = Path(token).expanduser()
    if candidate.is_absolute() and candidate.is_file():
        return candidate
    for base in (root, root / "images", root / "Images", root / "aligned"):
        path = base / token
        if path.is_file():
            return path
    # Last resort: a unique basename match below root.
    matches = [path for path in root.rglob(Path(token).name) if path.is_file()]
    return matches[0] if len(matches) == 1 else None


def _lfw_like_path(root: Path, name: str, index: str) -> Optional[Path]:
    try:
        number = int(index)
    except (TypeError, ValueError):
        return _resolve_path(root, index)
    stem = f"{name}_{number:04d}"
    bases = (
        root / name,
        root / "images" / name,
        root / "Images" / name,
        root / "aligned" / name,
        root / "Aligned" / name,
    )
    for base in bases:
        for suffix in IMAGE_SUFFIXES:
            path = base / f"{stem}{suffix}"
            if path.is_file():
                return path
    for path in root.rglob(f"{stem}.*"):
        if path.is_file():
            return path
    return None


def parse_lfw_style_pairs(
    root: Path, pairs_file: Path
) -> tuple[list[tuple[list[Path], list[Path], int]], int]:
    """Parse LFW/CALFW/CPLFW-style pair lines into resolved path groups."""
    pairs: list[tuple[list[Path], list[Path], int]] = []
    unresolved = 0
    for raw in pairs_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) == 3:
            name, first, second = parts
            label = 1
            left = _lfw_like_path(root, name, first)
            right = _lfw_like_path(root, name, second)
        elif len(parts) == 4:
            first_name, first, second_name, second = parts
            label = 0
            left = _lfw_like_path(root, first_name, first)
            right = _lfw_like_path(root, second_name, second)
        else:
            unresolved += 1
            continue
        if left is None or right is None:
            unresolved += 1
            continue
        pairs.append(([left], [right], label))
    return pairs, unresolved


def parse_agedb_pairs(
    root: Path, pairs_file: Path
) -> tuple[list[tuple[list[Path], list[Path], int]], int]:
    pairs: list[tuple[list[Path], list[Path], int]] = []
    unresolved = 0
    for raw in pairs_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.replace(",", " ").split()
        if len(parts) < 3:
            unresolved += 1
            continue
        try:
            label = _label_value(parts[-1])
        except ValueError:
            unresolved += 1
            continue
        left = _resolve_path(root, parts[0])
        right = _resolve_path(root, parts[1])
        if left is None or right is None:
            unresolved += 1
            continue
        pairs.append(([left], [right], label))
    return pairs, unresolved


def parse_manifest_pairs(
    root: Path, manifest_file: Path
) -> tuple[list[tuple[list[Path], list[Path], int]], int]:
    pairs: list[tuple[list[Path], list[Path], int]] = []
    unresolved = 0
    if manifest_file.suffix.lower() == ".json":
        raw = json.loads(manifest_file.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw = raw.get("pairs") or []
        rows = []
        for item in raw if isinstance(raw, list) else []:
            if isinstance(item, dict):
                rows.append((item.get("left"), item.get("right"), item.get("label")))
    else:
        rows = []
        for line in manifest_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.replace(",", " ").split()
            if len(parts) >= 3:
                rows.append((parts[0], parts[1], parts[2]))
    for left_token, right_token, raw_label in rows:
        try:
            label = _label_value(raw_label)
        except (TypeError, ValueError):
            unresolved += 1
            continue
        left = _resolve_path(root, str(left_token or ""))
        right = _resolve_path(root, str(right_token or ""))
        if left is None or right is None:
            unresolved += 1
            continue
        pairs.append(([left], [right], label))
    return pairs, unresolved


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        return []
    delimiter = "," if "," in lines[0] else None
    reader = csv.DictReader(lines, delimiter=delimiter) if delimiter else csv.DictReader(lines, delimiter=" ")
    return [dict(row) for row in reader]


def parse_ijb_pairs(
    root: Path, pairs_file: Path, templates_file: Path
) -> tuple[list[tuple[list[Path], list[Path], int]], int]:
    """Parse IJB template CSV files into template-level pairs."""
    template_paths: dict[str, list[Path]] = {}
    for row in _read_csv_rows(templates_file):
        cleaned = {str(key).strip(): str(value or "").strip() for key, value in row.items()}
        template_id = (
            cleaned.get("template_id")
            or cleaned.get("template")
            or next(iter(cleaned.values()), "")
        )
        image_token = (
            cleaned.get("image_path")
            or cleaned.get("path")
            or cleaned.get("image")
            or ""
        )
        if not template_id or not image_token:
            continue
        resolved = _resolve_path(root, image_token)
        if resolved is None:
            continue
        template_paths.setdefault(template_id, []).append(resolved)

    pairs: list[tuple[list[Path], list[Path], int]] = []
    unresolved = 0
    for row in _read_csv_rows(pairs_file):
        cleaned = {str(key).strip(): str(value or "").strip() for key, value in row.items()}
        left_id = cleaned.get("template1") or cleaned.get("left") or ""
        right_id = cleaned.get("template2") or cleaned.get("right") or ""
        try:
            label = _label_value(cleaned.get("label", ""))
        except ValueError:
            unresolved += 1
            continue
        left = template_paths.get(left_id)
        right = template_paths.get(right_id)
        if not left or not right:
            unresolved += 1
            continue
        pairs.append((left, right, label))
    return pairs, unresolved


def load_pairs(
    dataset: str,
    root: Path,
    pairs_file: Path,
    templates_file: Optional[Path] = None,
) -> tuple[list[tuple[list[Path], list[Path], int]], int]:
    dataset = dataset.lower()
    if dataset in {"calfw", "cplfw", "lfw-style"}:
        return parse_lfw_style_pairs(root, pairs_file)
    if dataset == "agedb":
        return parse_agedb_pairs(root, pairs_file)
    if dataset == "manifest":
        return parse_manifest_pairs(root, pairs_file)
    if dataset == "ijb":
        if templates_file is None:
            raise ValueError("IJB evaluation requires --templates-file")
        return parse_ijb_pairs(root, pairs_file, templates_file)
    raise ValueError(f"Unsupported dataset format: {dataset}")


# --- embedding and scoring --------------------------------------------------
def _unit(vector: Any) -> Optional[np.ndarray]:
    array = np.asarray(vector, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(array))
    if not np.isfinite(norm) or norm <= 1e-10:
        return None
    return array / norm


def _template_vector(paths: Iterable[Path], vectors: dict[Path, Optional[np.ndarray]]) -> Optional[np.ndarray]:
    available = [vectors[path] for path in paths if vectors.get(path) is not None]
    if not available:
        return None
    mean = np.mean(np.stack(available), axis=0)
    return _unit(mean)


def score_pairs(
    pairs: list[tuple[list[Path], list[Path], int]],
    vectors: dict[Path, Optional[np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, int]:
    labels: list[int] = []
    scores: list[float] = []
    skipped = 0
    for left_paths, right_paths, label in pairs:
        left = _template_vector(left_paths, vectors)
        right = _template_vector(right_paths, vectors)
        if left is None or right is None:
            skipped += 1
            continue
        labels.append(int(label))
        scores.append(float(np.clip(np.dot(left, right), -1.0, 1.0)))
    return np.asarray(labels, dtype=np.int8), np.asarray(scores, dtype=np.float32), skipped


def embed_images(
    paths: Iterable[Path],
    engine: Any,
    *,
    progress: bool = True,
) -> tuple[dict[Path, Optional[np.ndarray]], dict[str, int]]:
    """Embed each unique image path using the engine's configured model."""
    from face_core.utils import load_and_preprocess_image

    unique = list(dict.fromkeys(paths))
    vectors: dict[Path, Optional[np.ndarray]] = {}
    counts = {"embedded": 0, "no_face": 0, "embedding_errors": 0, "decode_errors": 0}
    started = time.monotonic()
    for index, path in enumerate(unique, start=1):
        image = load_and_preprocess_image(path)
        if image is None:
            vectors[path] = None
            counts["decode_errors"] += 1
            continue
        locations = engine.detect_faces(image)
        if not locations:
            vectors[path] = None
            counts["no_face"] += 1
            continue
        location = max(
            locations,
            key=lambda box: max(0, box[1] - box[3]) * max(0, box[2] - box[0]),
        )
        embedding = engine.extract_face_embedding(image, location)
        vector = _unit(embedding) if embedding is not None else None
        if vector is None:
            counts["embedding_errors"] += 1
        else:
            counts["embedded"] += 1
        vectors[path] = vector
        if progress and index % 50 == 0:
            elapsed = time.monotonic() - started
            print(
                f"Embedded {index}/{len(unique)} images "
                f"({index / max(elapsed, 1e-6):.1f} img/s)",
                flush=True,
            )
    return vectors, counts


def evaluate_dataset(
    dataset: str,
    root: Path,
    pairs_file: Path,
    *,
    templates_file: Optional[Path] = None,
    engine: Any = None,
    model_name: Optional[str] = None,
    threshold: float = 0.40,
    thresholds: tuple[float, ...] = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60),
    max_pairs_per_class: Optional[int] = None,
    seed: int = 42,
) -> dict[str, Any]:
    pairs, unresolved = load_pairs(dataset, root, pairs_file, templates_file)
    if max_pairs_per_class and max_pairs_per_class > 0:
        rng = np.random.default_rng(seed)
        selected = []
        for label in (0, 1):
            class_indexes = [i for i, pair in enumerate(pairs) if pair[2] == label]
            if len(class_indexes) > max_pairs_per_class:
                class_indexes = rng.choice(
                    class_indexes, size=max_pairs_per_class, replace=False
                ).tolist()
            selected.extend(class_indexes)
        selected.sort()
        pairs = [pairs[index] for index in selected]
    unique_paths = [path for left, right, _ in pairs for path in (*left, *right)]
    if engine is None:
        from face_core.face_recognition_engine import FaceRecognitionEngine

        engine = FaceRecognitionEngine()
        if model_name:
            engine.primary_model = model_name
    started = time.monotonic()
    vectors, counts = embed_images(unique_paths, engine)
    labels, scores, skipped = score_pairs(pairs, vectors)
    metrics = verification_metrics(labels, scores, threshold, thresholds)
    positives = labels == 1
    negatives = labels == 0
    metrics.update({
        "dataset": dataset,
        "root": str(root),
        "pairs_file": str(pairs_file),
        "pairs_loaded": len(pairs),
        "unresolved_pairs": unresolved,
        "skipped_pairs_no_embedding": skipped,
        "same_pairs_scored": int(np.sum(positives)),
        "different_pairs_scored": int(np.sum(negatives)),
        "unique_images": len(vectors),
        "embedding_counts": counts,
        "threshold": threshold,
        "model": getattr(engine, "primary_model", None) or active_embedding_model(),
        "elapsed_seconds": round(time.monotonic() - started, 2),
    })
    return metrics


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["agedb", "calfw", "cplfw", "ijb", "manifest", "lfw-style"],
    )
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--pairs-file", required=True, type=Path)
    parser.add_argument("--templates-file", type=Path, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--threshold", type=float, default=0.40)
    parser.add_argument(
        "--thresholds",
        default="0.35,0.40,0.45,0.50,0.55,0.60",
        help="comma-separated thresholds for the sweep",
    )
    parser.add_argument("--max-pairs-per-class", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)
    thresholds = tuple(float(value) for value in args.thresholds.split(",") if value.strip())
    result = evaluate_dataset(
        args.dataset,
        args.root,
        args.pairs_file,
        templates_file=args.templates_file,
        model_name=args.model,
        threshold=args.threshold,
        thresholds=thresholds,
        max_pairs_per_class=args.max_pairs_per_class,
        seed=args.seed,
    )
    if args.json_out:
        args.json_out.write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
