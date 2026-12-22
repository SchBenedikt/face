#!/usr/bin/env python3
"""Measure grouping scalability and quality on a labeled embedding archive.

Example:
    .venv/bin/python scripts/benchmark_scaling.py \
        --embeddings datasets/cache/large_scale_100k/casia_100k.npz \
        --sizes 1000,10000,100000 --backend ivf \
        --out docs/benchmarks/scaling_results.json

The input ``.npz`` must contain ``vectors`` (N x D), optional ``labels``
(identity strings) and optional ``ids``. Sampling is deterministic for a
given seed. Timings include vector normalization, neighbor search, graph
construction, refinement and diagnostic serialization (but not archive
loading or pairwise metric calculation). Peak RSS is the process high-water
mark on Linux/macOS, so repeated sizes in one invocation keep the largest
value observed so far.
"""
from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from face_core.face_grouping import group_embeddings_staged


def _peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB, macOS reports bytes.
    if sys.platform == "darwin":
        return round(usage / (1024 * 1024), 1)
    return round(usage / 1024, 1)


def _pairwise_metrics(labels, clusters):
    label_counts = Counter(labels)
    cluster_counts = Counter(clusters)
    true_pairs = sum(c * (c - 1) // 2 for c in label_counts.values())
    pred_pairs = sum(c * (c - 1) // 2 for c in cluster_counts.values())
    joint = Counter(zip(labels, clusters))
    true_positive = sum(c * (c - 1) // 2 for c in joint.values())
    precision = true_positive / pred_pairs if pred_pairs else 0.0
    recall = true_positive / true_pairs if true_pairs else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "pairwise_precision": round(precision, 6),
        "pairwise_recall": round(recall, 6),
        "pairwise_f1": round(f1, 6),
        "true_pairs": int(true_pairs),
        "predicted_pairs": int(pred_pairs),
        "true_positive_pairs": int(true_positive),
    }


def _run_size(args, archive, size: int) -> dict:
    vectors_all = np.asarray(archive["vectors"], dtype=np.float32)
    labels_all = (
        [str(value) for value in archive["labels"].tolist()]
        if "labels" in archive
        else None
    )
    total = int(vectors_all.shape[0])
    effective_size = min(int(size), total)
    rng = np.random.default_rng(int(args.seed))
    if effective_size < total:
        indices = np.sort(
            rng.choice(total, size=effective_size, replace=False)
        )
    else:
        indices = np.arange(total)
    vectors = vectors_all[indices]
    vectors = vectors / np.maximum(
        np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12
    )
    vectors = vectors.astype(np.float32, copy=False)
    face_ids = [f"f{i}" for i in range(effective_size)]
    labels = [labels_all[int(index)] for index in indices] if labels_all else None

    started = time.perf_counter()
    result = group_embeddings_staged(
        face_ids,
        vectors,
        threshold=args.threshold,
        weak_threshold=args.weak_threshold,
        margin=args.margin,
        core_min_size=args.core_min_size,
        k_neighbors=args.k_neighbors,
        refine=True,
        pair_recovery_margin=args.pair_recovery_margin,
        neighbor_backend=args.backend,
        ivf_nlist=args.ivf_nlist,
        ivf_nprobe=args.ivf_nprobe,
    )
    elapsed = time.perf_counter() - started

    cluster_of = {}
    for group_index, group in enumerate(result["groups"]):
        for face_id in group["face_ids"]:
            cluster_of[face_id] = group_index
    multi_face = sum(
        1 for group in result["groups"] if len(group["face_ids"]) >= 2
    )
    singleton_groups = sum(
        1 for group in result["groups"] if len(group["face_ids"]) == 1
    )
    assigned_multi = sum(
        len(group["face_ids"])
        for group in result["groups"]
        if len(group["face_ids"]) >= 2
    )
    clusters = [
        cluster_of.get(face_id, effective_size + i)
        for i, face_id in enumerate(face_ids)
    ]
    metrics = {}
    if labels is not None:
        metrics = _pairwise_metrics(labels, clusters)
        label_lookup = dict(zip(face_ids, labels))
        mixed_clusters = 0
        mixed_faces = 0
        for group in result["groups"]:
            if len(group["face_ids"]) < 2:
                continue
            group_labels = {label_lookup[face_id] for face_id in group["face_ids"]}
            if len(group_labels) > 1:
                mixed_clusters += 1
                mixed_faces += len(group["face_ids"])
        metrics.update(
            {
                "clusters": len(result["groups"]),
                "multi_face_groups": int(multi_face),
                "singleton_groups": int(singleton_groups),
                "assigned_to_multi_face_group": int(assigned_multi),
                "unassigned_faces": int(effective_size - assigned_multi),
                "mixed_clusters": mixed_clusters,
                "mixed_faces": mixed_faces,
            }
        )
    stage_b = result["stages"].get("B_neighbor_graph", {})
    stage_d = result["stages"].get("D_cluster_refinement", {})
    return {
        "input": str(args.embeddings),
        "seed": int(args.seed),
        "requested_size": int(size),
        "effective_size": effective_size,
        "backend_requested": args.backend,
        "backend_used": stage_b.get("neighbor_backend", "exact"),
        "threshold": args.threshold,
        "weak_threshold": args.weak_threshold,
        "margin": args.margin,
        "core_min_size": args.core_min_size,
        "k_neighbors": args.k_neighbors,
        "pair_recovery_margin": args.pair_recovery_margin,
        "seconds": round(elapsed, 4),
        "stage_seconds": {
            key: value.get("seconds")
            for key, value in result["stages"].items()
            if isinstance(value, dict)
        },
        "stage_b": {
            key: stage_b.get(key)
            for key in (
                "neighbors",
                "candidate_edges",
                "mutual_edges",
                "strong_edges",
                "weak_edges",
                "weak_attachments",
                "bridge_removed",
                "neighbor_backend",
                "index",
            )
        },
        "stage_d": {
            key: stage_d.get(key)
            for key in (
                "skipped",
                "clusters_before",
                "clusters_after",
                "recovered_singleton_pairs",
                "attach_tolerance",
                "pair_recovery_enabled",
                "pair_recovery_threshold",
                "pair_recovery_margin",
            )
        },
        "metrics": metrics,
        "peak_rss_mb_process_high_water": _peak_rss_mb(),
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", required=True, type=Path)
    parser.add_argument("--sizes", default="1000,10000,100000")
    parser.add_argument(
        "--backend",
        choices=("exact", "ivf", "auto"),
        default="exact",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--weak-threshold", type=float, default=0.36)
    parser.add_argument("--margin", type=float, default=0.04)
    parser.add_argument("--core-min-size", type=int, default=3)
    parser.add_argument("--k-neighbors", type=int, default=20)
    parser.add_argument("--ivf-nlist", type=int, default=None)
    parser.add_argument("--ivf-nprobe", type=int, default=None)
    parser.add_argument("--pair-recovery-margin", type=float, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    sizes = [int(part) for part in args.sizes.split(",") if part.strip()]
    archive = np.load(args.embeddings, allow_pickle=False)
    results = []
    for size in sizes:
        record = _run_size(args, archive, size)
        results.append(record)
        print(json.dumps(record, sort_keys=True), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        existing = []
        if args.out.exists():
            try:
                existing = json.loads(args.out.read_text())
            except json.JSONDecodeError:
                existing = []
            if not isinstance(existing, list):
                existing = [existing]
        incoming_keys = {
            (record["backend_requested"], record["effective_size"])
            for record in results
        }
        merged = [
            record
            for record in existing
            if (record.get("backend_requested"), record.get("effective_size"))
            not in incoming_keys
        ]
        merged.extend(results)
        args.out.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
