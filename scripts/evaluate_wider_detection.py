#!/usr/bin/env python3
"""Evaluate face-detection recall on a local WIDER FACE annotation file.

The WIDER FACE annotation text format is:

    relative/path/image.jpg
    number_of_faces
    x y width height blur expression illumination invalid occlusion pose

Boxes are compared at an IoU threshold (default 0.5) with greedy matching.
Subset breakdown uses box size buckets defined in this script (not the official
WIDER easy/medium/hard image subsets): small min-side < 20 px, medium 20-50 px,
large >= 50 px. Provide local WIDER files only; this script never downloads data.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from face_core.utils import load_and_preprocess_image

Box = Tuple[float, float, float, float]


def parse_wider_annotations(path: Path) -> Dict[str, List[Box]]:
    """Return ``relative_path -> [(x1, y1, x2, y2), ...]`` from WIDER text."""
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    annotations: Dict[str, List[Box]] = {}
    index = 0
    while index < len(lines):
        image_name = lines[index]
        index += 1
        if not image_name:
            continue
        if index >= len(lines):
            break
        try:
            count = int(lines[index].strip())
        except ValueError as exc:
            raise ValueError(f"Expected box count after {image_name!r}") from exc
        index += 1
        boxes: List[Box] = []
        for _ in range(count):
            if index >= len(lines):
                break
            parts = lines[index].split()
            index += 1
            if len(parts) < 4:
                continue
            try:
                x, y, width, height = map(float, parts[:4])
            except ValueError:
                continue
            if width > 0 and height > 0:
                boxes.append((x, y, x + width, y + height))
        annotations[image_name] = boxes
    return annotations


def iou(first: Box, second: Box) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    if intersection <= 0:
        return 0.0
    area_a = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_b = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _resolve_image(root: Path, relative: str) -> Optional[Path]:
    for base in (root, root / "images", root / "WIDER_val" / "images", root / "WIDER_train" / "images"):
        candidate = base / relative
        if candidate.is_file():
            return candidate
    return None


def _size_bucket(box: Box) -> str:
    side = min(box[2] - box[0], box[3] - box[1])
    if side < 20:
        return "small"
    if side < 50:
        return "medium"
    return "large"


def _match_image(
    detections: Iterable[Box], ground_truth: List[Box], iou_threshold: float
) -> Tuple[int, int]:
    """Greedy IoU matching; returns ``(true_positives, false_positives)``."""
    detections = list(detections)
    matched_gt: set[int] = set()
    true_positives = 0
    for detection in detections:
        best_index = -1
        best_iou = 0.0
        for gt_index, gt_box in enumerate(ground_truth):
            if gt_index in matched_gt:
                continue
            score = iou(detection, gt_box)
            if score > best_iou:
                best_iou, best_index = score, gt_index
        if best_index >= 0 and best_iou >= iou_threshold:
            matched_gt.add(best_index)
            true_positives += 1
    return true_positives, len(detections) - true_positives


def evaluate_wider_detection(
    root: Path,
    annotation_file: Path,
    *,
    engine: Any = None,
    iou_threshold: float = 0.5,
    max_images: Optional[int] = None,
    progress: bool = True,
) -> Dict[str, Any]:
    annotations = parse_wider_annotations(annotation_file)
    names = list(annotations)
    if max_images and max_images > 0:
        names = names[: int(max_images)]
    if engine is None:
        from face_core.face_recognition_engine import FaceRecognitionEngine

        engine = FaceRecognitionEngine()

    true_positives = false_positives = false_negatives = 0
    images_processed = skipped_missing = total_gt = 0
    bucket_gt = {"small": 0, "medium": 0, "large": 0}
    bucket_tp = {"small": 0, "medium": 0, "large": 0}
    started = time.monotonic()
    for index, name in enumerate(names, start=1):
        image_path = _resolve_image(root, name)
        if image_path is None:
            skipped_missing += 1
            continue
        image = load_and_preprocess_image(image_path)
        if image is None:
            skipped_missing += 1
            continue
        locations = engine.detect_faces(image)
        boxes = [
            (float(left), float(top), float(right), float(bottom))
            for top, right, bottom, left in locations
        ]
        ground_truth = annotations[name]
        tp, fp = _match_image(boxes, ground_truth, iou_threshold)
        true_positives += tp
        false_positives += fp
        false_negatives += len(ground_truth) - tp
        total_gt += len(ground_truth)
        matched_gt: set[int] = set()
        for detection in boxes:
            best_index, best_iou = -1, 0.0
            for gt_index, gt_box in enumerate(ground_truth):
                if gt_index in matched_gt:
                    continue
                score = iou(detection, gt_box)
                if score > best_iou:
                    best_iou, best_index = score, gt_index
            if best_index >= 0 and best_iou >= iou_threshold:
                matched_gt.add(best_index)
        for gt_index, gt_box in enumerate(ground_truth):
            bucket = _size_bucket(gt_box)
            bucket_gt[bucket] += 1
            if gt_index in matched_gt:
                bucket_tp[bucket] += 1
        images_processed += 1
        if progress and index % 50 == 0:
            print(f"WIDER detection: {index}/{len(names)} images", flush=True)

    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) else None
    recall = true_positives / total_gt if total_gt else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall > 0
        else None
    )
    return {
        "dataset": "WIDER FACE annotation file",
        "annotation_file": str(annotation_file),
        "iou_threshold": iou_threshold,
        "images_requested": len(names),
        "images_processed": images_processed,
        "skipped_missing_or_unreadable": skipped_missing,
        "ground_truth_faces": total_gt,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "size_buckets": {
            name: {
                "ground_truth": bucket_gt[name],
                "true_positives": bucket_tp[name],
                "recall": (
                    bucket_tp[name] / bucket_gt[name] if bucket_gt[name] else None
                ),
            }
            for name in ("small", "medium", "large")
        },
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)
    result = evaluate_wider_detection(
        args.root,
        args.annotations,
        iou_threshold=args.iou_threshold,
        max_images=args.max_images,
    )
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.json_out:
        args.json_out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
