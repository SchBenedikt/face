#!/usr/bin/env python3
"""Re-evaluate grouping on cached Nextcloud 2026 benchmark detections.

The Nextcloud 2026 grouping benchmark evaluates all detections from the
1,383-image original and 1,726-image extension manifests in one combined
library, then reports original, extension, per-dataset and combined metrics.
This script re-runs only the clustering/evaluation step on an existing
detections cache (no images or model inference needed) and compares:

* the 1.7.0 baseline snapshot (``snapshot_combined.csv``),
* the current production grouping defaults (bounded core attachment),
* optionally the opt-in singleton-pair recovery setting.

It imports the reference evaluator scripts from a local benchmark checkout
without modifying them. Local example:

    .venv/bin/python scripts/evaluate_nextcloud_grouping_cache.py \
        --detections-cache /tmp/improvements_detections_cache.pkl \
        --benchmark-dir ../work/recognize_backend/.worktrees/pr25/docs/benchmarks/nextcloud_face_benchmark_2026 \
        --extension-manifest ../datasets/nextcloud_face_benchmark_2026_ext/manifest.json \
        --out docs/benchmarks/nextcloud_grouping_180.json

Results are aggregate metrics only; no embeddings are written.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GROUPING_CONFIG = {
    "threshold": 0.45,
    "weak_threshold": 0.36,
    "margin": 0.05,
    "core_min_size": 3,
    "min_cluster_size": 2,
    "min_detection_size": 0.03,
    "k_neighbors": 20,
}


def _load_reference(benchmark_dir: Path):
    script_dir = benchmark_dir / "scripts"
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    import detection_filter_benchmark as dfb  # type: ignore

    import evaluate_grouping as evaluator  # type: ignore

    return dfb, evaluator


def _subset_report(dfb, evaluator, rows, manifest):
    if rows and "bbox" in rows[0]:
        eval_rows = rows
    else:
        eval_rows = dfb.evaluator_rows(rows)
    gt = {item["file"]: item for item in manifest["files"]}
    report, _ = evaluator.evaluate(eval_rows, manifest, gt)
    keep = (
        "benchmark",
        "labelled_detections",
        "assigned_detections",
        "ungrouped_detections",
        "clusters_created",
        "identities_detected",
        "identities_fully_intact",
        "identities_fully_intact_rate",
        "identities_one_group_with_noise",
        "identities_one_assigned_group_noise_allowed",
        "identities_split",
        "identities_all_noise",
        "pairwise_precision",
        "pairwise_recall",
        "pairwise_f1",
        "clustered_pairwise_precision",
        "clustered_pairwise_recall",
        "clustered_pairwise_f1",
        "mixed_clusters",
        "mixed_cluster_faces",
    )
    return {key: report.get(key) for key in keep}


def _build_manifests(benchmark_dir: Path, extension_manifest_path: Path):
    original_manifest = json.loads(
        (benchmark_dir / "data" / "manifest.json").read_text()
    )
    extension_manifest = json.loads(extension_manifest_path.read_text())
    combined_manifest = {
        "benchmark": "nextcloud-local-face-grouping-2026-combined-original-ext",
        "files": list(original_manifest["files"]) + list(extension_manifest["files"]),
        "selection": {
            "identity_count": len(
                {
                    item.get("subject")
                    for item in list(original_manifest["files"])
                    + list(extension_manifest["files"])
                }
            ),
            "image_count": len(original_manifest["files"])
            + len(extension_manifest["files"]),
        },
    }
    return original_manifest, extension_manifest, combined_manifest


def _evaluate_all(
    dfb,
    evaluator,
    rows,
    original_manifest,
    extension_manifest,
    combined_manifest,
):
    original_files = {item["file"] for item in original_manifest["files"]}
    extension_files = {item["file"] for item in extension_manifest["files"]}
    original_rows = [row for row in rows if row["file"] in original_files]
    extension_rows = [row for row in rows if row["file"] in extension_files]
    result = {
        "original": _subset_report(dfb, evaluator, original_rows, original_manifest),
        "extension": _subset_report(dfb, evaluator, extension_rows, extension_manifest),
        "combined": _subset_report(dfb, evaluator, rows, combined_manifest),
        "extension_by_dataset": {},
    }
    for dataset_name in sorted(
        {item.get("dataset") for item in extension_manifest["files"] if item.get("dataset")}
    ):
        subset_files = {
            item["file"]
            for item in extension_manifest["files"]
            if item.get("dataset") == dataset_name
        }
        subset_manifest = dict(extension_manifest)
        subset_manifest["files"] = [
            item for item in extension_manifest["files"] if item["file"] in subset_files
        ]
        subset_manifest["selection"] = {
            "identity_count": len(
                {item.get("subject") for item in subset_manifest["files"]}
            ),
            "image_count": len(subset_manifest["files"]),
        }
        subset_manifest["benchmark"] = (
            f"{extension_manifest['benchmark']}-{dataset_name}"
        )
        subset_rows = [row for row in extension_rows if row["file"] in subset_files]
        if subset_rows:
            result["extension_by_dataset"][dataset_name] = _subset_report(
                dfb, evaluator, subset_rows, subset_manifest
            )
    return result


def _group_records(records, *, pair_recovery_margin=None):
    import numpy as np

    from face_core.face_grouping import group_embeddings_staged

    face_ids = []
    embeddings = []
    for record in sorted(records, key=lambda item: item["file"]):
        for index, item in enumerate(record.get("accepted") or []):
            x, y, width, height = (float(value) for value in item["box"])
            if (
                width < GROUPING_CONFIG["min_detection_size"]
                or height < GROUPING_CONFIG["min_detection_size"]
            ):
                continue
            face_ids.append(f"{record['file']}::{index}")
            embeddings.append(np.asarray(item["vector"], dtype=np.float32))
    started = time.perf_counter()
    result = group_embeddings_staged(
        face_ids,
        embeddings,
        threshold=GROUPING_CONFIG["threshold"],
        margin=GROUPING_CONFIG["margin"],
        core_min_size=GROUPING_CONFIG["core_min_size"],
        include_proposals=False,
        k_neighbors=GROUPING_CONFIG["k_neighbors"],
        weak_threshold=GROUPING_CONFIG["weak_threshold"],
        refine=True,
        pair_recovery_margin=pair_recovery_margin,
    )
    elapsed = time.perf_counter() - started
    return result, elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections-cache", required=True, type=Path)
    parser.add_argument("--benchmark-dir", required=True, type=Path)
    parser.add_argument("--extension-manifest", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    dfb, evaluator = _load_reference(args.benchmark_dir)
    original_manifest, extension_manifest, combined_manifest = _build_manifests(
        args.benchmark_dir, args.extension_manifest
    )
    cache = pickle.loads(args.detections_cache.read_bytes())
    if isinstance(cache, dict) and "original_results" in cache:
        records = list(cache["original_results"]) + list(cache["extension_results"])
    elif isinstance(cache, dict) and "records" in cache:
        records = list(cache["records"])
    else:
        records = list(cache)
    records.sort(key=lambda item: item["file"])

    baseline_snapshot = (
        args.benchmark_dir / "data" / "improvements" / "snapshot_combined.csv"
    )
    baseline_rows = evaluator.load_snapshot(baseline_snapshot)
    baseline = _evaluate_all(
        dfb, evaluator, baseline_rows,
        original_manifest, extension_manifest, combined_manifest,
    )

    default_result, default_seconds = _group_records(records)
    default_rows = dfb.build_snapshot_rows(
        records,
        default_result["groups"],
        min_cluster_size=GROUPING_CONFIG["min_cluster_size"],
    )
    improved = _evaluate_all(
        dfb, evaluator, default_rows,
        original_manifest, extension_manifest, combined_manifest,
    )
    improved["grouping_seconds"] = round(default_seconds, 4)
    improved["stages"] = {
        key: {
            field: value
            for field, value in stage.items()
            if field in {
                "clusters_before",
                "clusters_after",
                "recovered_singleton_pairs",
                "attach_tolerance",
                "pair_recovery_enabled",
                "skipped",
            }
        }
        for key, stage in default_result.get("stages", {}).items()
        if key in {"B_neighbor_graph", "D_cluster_refinement"}
    }

    pair_result, pair_seconds = _group_records(records, pair_recovery_margin=0.04)
    pair_rows = dfb.build_snapshot_rows(
        records,
        pair_result["groups"],
        min_cluster_size=GROUPING_CONFIG["min_cluster_size"],
    )
    pair_recovery = _evaluate_all(
        dfb, evaluator, pair_rows,
        original_manifest, extension_manifest, combined_manifest,
    )
    pair_recovery["grouping_seconds"] = round(pair_seconds, 4)
    pair_recovery["pair_recovery_margin"] = 0.04

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "benchmark": "nextcloud-local-face-grouping-2026 + extension",
        "protocol": {
            "combined_library_grouping": True,
            "min_cluster_size": GROUPING_CONFIG["min_cluster_size"],
            "min_detection_size": GROUPING_CONFIG["min_detection_size"],
            "pairwise_noise_as_singletons": True,
            "grouping_config": GROUPING_CONFIG,
            "cache": str(args.detections_cache),
            "baseline_snapshot": str(baseline_snapshot),
            "note": (
                "Grouping-only re-evaluation on cached 1.7.0 detections. "
                "Raw benchmark labels include known CASIA-WebFace label conflicts "
                "documented in the technical report; no labels were changed."
            ),
        },
        "baseline_1_7_0": baseline,
        "improved_1_8_0_default": improved,
        "optional_pair_recovery_margin_0_04": pair_recovery,
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    for name in ("original", "extension", "combined"):
        b = baseline[name]
        n = improved[name]
        print(
            name,
            f"baseline intact={b['identities_fully_intact']} "
            f"P={b['pairwise_precision']} R={b['pairwise_recall']} F1={b['pairwise_f1']} "
            f"split={b['identities_split']} all_noise={b['identities_all_noise']} "
            f"mixed={b['mixed_clusters']}",
            "| improved",
            f"intact={n['identities_fully_intact']} "
            f"P={n['pairwise_precision']} R={n['pairwise_recall']} F1={n['pairwise_f1']} "
            f"split={n['identities_split']} all_noise={n['identities_all_noise']} "
            f"mixed={n['mixed_clusters']}",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
