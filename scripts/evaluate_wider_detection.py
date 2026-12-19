#!/usr/bin/env python3
"""Evaluate face-detection recall on a local WIDER FACE annotation file.

The WIDER FACE annotation text format is:

    relative/path/image.jpg
    number_of_faces
    x y width height blur expression illumination invalid occlusion pose

Boxes are compared at an IoU threshold (default 0.5) with greedy matching.
The script reports overall precision/recall/F1, the legacy small/medium/large
buckets and the requested size buckets (<10, 10-20, 20-32, 32-64, >=64 px),
plus blur, occlusion, pose and crowded-image breakdowns. It reports precision
and recall only (no average precision is fabricated; confidence-based AP needs
a detector that exposes calibrated scores). Provide local WIDER files only;
this script never downloads data and no WIDER benchmark values are claimed
without running it on a local dataset.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys as _sys
import time
from pathlib import Path as _Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from PIL import Image
from face_core.detection_policy import DetectionPolicy, get_detection_policy
from face_core.recognition_policy import normalise_profile
from face_core.utils import load_and_preprocess_image

Box = Tuple[float, float, float, float]
DETAILED_BUCKETS = ("lt10", "10_20", "20_32", "32_64", "ge64")


def parse_wider_annotations_detailed(path: Path) -> Dict[str, Dict[str, Any]]:
    """Return boxes and WIDER attributes for each image."""
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    entries: Dict[str, Dict[str, Any]] = {}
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
        records: List[Dict[str, Any]] = []
        for _ in range(count):
            if index >= len(lines):
                break
            parts = lines[index].split()
            index += 1
            if len(parts) < 4:
                continue
            try:
                x, y, width, height = map(float, parts[:4])
                attributes = [int(float(value)) for value in parts[4:10]]
            except ValueError:
                continue
            if width > 0 and height > 0:
                attributes += [0] * (6 - len(attributes))
                records.append(
                    {
                        "box": (x, y, x + width, y + height),
                        "blur": attributes[0],
                        "expression": attributes[1],
                        "illumination": attributes[2],
                        "invalid": attributes[3],
                        "occlusion": attributes[4],
                        "pose": attributes[5],
                    }
                )
        entries[image_name] = {"records": records}
    return entries


def parse_wider_annotations(path: Path) -> Dict[str, List[Box]]:
    """Return ``relative_path -> [(x1, y1, x2, y2), ...]`` from WIDER text."""
    detailed = parse_wider_annotations_detailed(path)
    return {
        name: [record["box"] for record in entry["records"]]
        for name, entry in detailed.items()
    }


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


def _detailed_size_bucket(box: Box) -> str:
    side = min(box[2] - box[0], box[3] - box[1])
    if side < 10:
        return "lt10"
    if side < 20:
        return "10_20"
    if side < 32:
        return "20_32"
    if side < 64:
        return "32_64"
    return "ge64"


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


def _matched_ground_truth(
    boxes: List[Box], ground_truth: List[Box], iou_threshold: float
) -> set[int]:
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
    return matched_gt


def _category_stats() -> Dict[str, int]:
    return {"ground_truth": 0, "true_positives": 0, "recall": None}  # type: ignore[dict-item]


def _summarize(categories: Dict[str, Dict[str, int]]) -> Dict[str, Dict[str, Any]]:
    result = {}
    for name, values in categories.items():
        gt = int(values.get("ground_truth", 0))
        tp = int(values.get("true_positives", 0))
        result[name] = {
            "ground_truth": gt,
            "true_positives": tp,
            "recall": (tp / gt) if gt else None,
        }
    return result


def evaluate_wider_detection(
    root: Path,
    annotation_file: Path,
    *,
    engine: Any = None,
    iou_threshold: float = 0.5,
    max_images: Optional[int] = None,
    progress: bool = True,
    profile: Optional[str] = None,
    min_confidence: Optional[float] = None,
    min_face_size: Optional[int] = None,
    tiling: Optional[str] = None,
) -> Dict[str, Any]:
    entries = parse_wider_annotations_detailed(annotation_file)
    names = list(entries)
    if max_images and max_images > 0:
        names = names[: int(max_images)]
    if engine is None:
        from face_core.face_recognition_engine import FaceRecognitionEngine

        engine = FaceRecognitionEngine()
    policy_changes: Dict[str, Any] = {}
    if min_confidence is not None:
        policy_changes["min_confidence"] = min_confidence
    if min_face_size is not None:
        policy_changes["min_face_size"] = min_face_size
    if tiling is not None:
        policy_changes["tiling"] = tiling
    if profile is not None or policy_changes:
        setter = getattr(engine, "set_detection_policy", None)
        if callable(setter):
            if profile is not None:
                policy = get_detection_policy(normalise_profile(profile))
                if policy_changes:
                    policy = policy.with_overrides(**policy_changes)
            else:
                current = getattr(engine, "detection_policy", get_detection_policy("balanced"))
                policy = current.with_overrides(**policy_changes)
            setter(policy)

    true_positives = false_positives = false_negatives = 0
    images_processed = skipped_missing = total_gt = 0
    bucket_gt = {"small": 0, "medium": 0, "large": 0}
    bucket_tp = {"small": 0, "medium": 0, "large": 0}
    detailed_gt = {name: 0 for name in DETAILED_BUCKETS}
    detailed_tp = {name: 0 for name in DETAILED_BUCKETS}
    categories: Dict[str, Dict[str, int]] = {
        "blur_0_clear": {"ground_truth": 0, "true_positives": 0},
        "blur_1_mild": {"ground_truth": 0, "true_positives": 0},
        "blur_2_heavy": {"ground_truth": 0, "true_positives": 0},
        "occlusion_0": {"ground_truth": 0, "true_positives": 0},
        "occlusion_1_partial": {"ground_truth": 0, "true_positives": 0},
        "occlusion_2_heavy": {"ground_truth": 0, "true_positives": 0},
        "pose_0_frontal": {"ground_truth": 0, "true_positives": 0},
        "pose_1_profile": {"ground_truth": 0, "true_positives": 0},
        "crowded_gt_gt5": {"ground_truth": 0, "true_positives": 0},
        "uncrowded_gt_le5": {"ground_truth": 0, "true_positives": 0},
    }
    blur_keys = {0: "blur_0_clear", 1: "blur_1_mild", 2: "blur_2_heavy"}
    occlusion_keys = {0: "occlusion_0", 1: "occlusion_1_partial", 2: "occlusion_2_heavy"}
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
        records = entries[name]["records"]
        ground_truth = [record["box"] for record in records]
        tp, fp = _match_image(boxes, ground_truth, iou_threshold)
        true_positives += tp
        false_positives += fp
        false_negatives += len(ground_truth) - tp
        total_gt += len(ground_truth)
        matched_gt = _matched_ground_truth(boxes, ground_truth, iou_threshold)
        crowded_key = "crowded_gt_gt5" if len(ground_truth) > 5 else "uncrowded_gt_le5"
        for gt_index, record in enumerate(records):
            gt_box = record["box"]
            bucket = _size_bucket(gt_box)
            detailed_bucket = _detailed_size_bucket(gt_box)
            bucket_gt[bucket] += 1
            detailed_gt[detailed_bucket] += 1
            categories[crowded_key]["ground_truth"] += 1
            attr_counters = {
                blur_keys.get(int(record.get("blur", 0)), "blur_0_clear"),
                occlusion_keys.get(int(record.get("occlusion", 0)), "occlusion_0"),
                "pose_1_profile" if int(record.get("pose", 0)) else "pose_0_frontal",
            }
            matched = gt_index in matched_gt
            if matched:
                bucket_tp[bucket] += 1
                detailed_tp[detailed_bucket] += 1
                categories[crowded_key]["true_positives"] += 1
            for key in attr_counters:
                categories[key]["ground_truth"] += 1
                if matched:
                    categories[key]["true_positives"] += 1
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
        "average_precision": None,
        "average_precision_note": "Not computed: requires confidence-scored detections across thresholds.",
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
        "size_buckets_detailed": {
            name: {
                "ground_truth": detailed_gt[name],
                "true_positives": detailed_tp[name],
                "recall": (
                    detailed_tp[name] / detailed_gt[name] if detailed_gt[name] else None
                ),
            }
            for name in DETAILED_BUCKETS
        },
        "attribute_buckets": _summarize(categories),
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--profile", default=None, help="Detection profile override")
    parser.add_argument("--min-confidence", type=float, default=None)
    parser.add_argument("--min-face-size", type=int, default=None)
    parser.add_argument("--tiling", choices=["off", "auto", "always"], default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)
    result = evaluate_wider_detection(
        args.root,
        args.annotations,
        iou_threshold=args.iou_threshold,
        max_images=args.max_images,
        profile=args.profile,
        min_confidence=args.min_confidence,
        min_face_size=args.min_face_size,
        tiling=args.tiling,
    )
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.json_out:
        args.json_out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
