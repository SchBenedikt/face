#!/usr/bin/env python3
"""Reproduce the 1.8.0 synthetic refinement ablation.

Compares, on deterministic synthetic embeddings from ``benchmark_grouping``:

* ``v170_refine_off``: mutual-kNN grouping without stage D (1.7.0 behavior),
* ``v180_default``: default stage D bounded core attachment with max-affinity
  guard (attach tolerance 0.015),
* ``v180_pair_recovery``: default plus opt-in singleton-pair recovery
  (margin 0.04).

Synthetic embeddings test graph/refinement mechanics, not photo accuracy.

Usage:
    .venv/bin/python scripts/benchmark_refinement_ablation.py \
        --out docs/benchmarks/synthetic_refinement_ablation.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
for entry in (str(ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import benchmark_grouping as bg  # noqa: E402
from face_core.evaluation_metrics import clustering_metrics  # noqa: E402
from face_core.face_grouping import group_embeddings_staged  # noqa: E402

DATASETS = (
    ("200 ids x8", dict(n_ids=200, per_id=8, seed=7, noise=80, lookalike_pairs=15)),
    ("400 ids x8", dict(n_ids=400, per_id=8, seed=7, noise=100, lookalike_pairs=50)),
    ("1000 ids x4", dict(n_ids=1000, per_id=4, seed=7, noise=100, lookalike_pairs=50)),
)
THRESHOLDS = (0.45, 0.50, 0.55)


def _metrics(result: dict, index: dict[str, int], labels: np.ndarray) -> dict:
    clusters = [
        [index[fid] for fid in group["face_ids"]] for group in result["groups"]
    ]
    assignment = np.full(len(labels), -1, dtype=np.int64)
    for cluster_index, members in enumerate(clusters):
        for member in members:
            assignment[member] = cluster_index
    predicted = [
        None if int(label) < 0 else int(label) for label in assignment.tolist()
    ]
    quality = clustering_metrics(labels.tolist(), predicted)
    cluster_labels: dict[int, set[int]] = {}
    identity_clusters: dict[int, set[int]] = {}
    for member, label in enumerate(labels.tolist()):
        if int(label) < 0:
            continue
        cluster_index = int(assignment[member])
        if cluster_index < 0:
            continue
        cluster_labels.setdefault(cluster_index, set()).add(int(label))
        identity_clusters.setdefault(int(label), set()).add(cluster_index)
    false_merge_clusters = sum(
        1 for identities in cluster_labels.values() if len(identities) > 1
    )
    fully = fragmented = mixed = 0
    for cluster_indices in identity_clusters.values():
        if any(len(cluster_labels[c]) > 1 for c in cluster_indices):
            mixed += 1
        elif len(cluster_indices) > 1:
            fragmented += 1
        else:
            fully += 1
    stage = result.get("stages", {}).get("D_cluster_refinement", {})
    skipped = bool(stage.get("skipped")) if stage else True
    stage_d = {
        "clusters_after": None if skipped else stage.get("clusters_after"),
        "clusters_before": None if skipped else stage.get("clusters_before"),
        "recovered_singleton_pairs": (
            None if skipped else stage.get("recovered_singleton_pairs")
        ),
        "skipped": skipped,
    }
    return {
        "F1": round(float(quality.get("pairwise_f1") or 0.0), 4),
        "P": round(float(quality.get("pairwise_precision") or 0.0), 4),
        "R": round(float(quality.get("pairwise_recall") or 0.0), 4),
        "false_merge_clusters": int(false_merge_clusters),
        "fragmented_identity": fragmented,
        "fully_grouped": fully,
        "mixed_identity": mixed,
        "stageD": stage_d,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    runs = []
    for dataset_name, data_kwargs in DATASETS:
        ids, embeddings, labels = bg.make_data(**data_kwargs)
        index = {fid: position for position, fid in enumerate(ids)}
        for threshold in THRESHOLDS:
            common = dict(
                threshold=threshold,
                weak_threshold=round(threshold - 0.09, 6),
                margin=0.05,
                core_min_size=3,
                k_neighbors=20,
                include_proposals=False,
            )
            v170 = group_embeddings_staged(
                ids, embeddings, refine=False, **common
            )
            v180 = group_embeddings_staged(
                ids, embeddings, refine=True, **common
            )
            pair = group_embeddings_staged(
                ids,
                embeddings,
                refine=True,
                pair_recovery_margin=0.04,
                **common,
            )
            run = {
                "dataset": dataset_name,
                "threshold": threshold,
                "v170_refine_off": _metrics(v170, index, labels),
                "v180_default": _metrics(v180, index, labels),
                "v180_pair_recovery": _metrics(pair, index, labels),
            }
            runs.append(run)
            print(
                dataset_name,
                threshold,
                "off",
                run["v170_refine_off"]["P"],
                run["v170_refine_off"]["R"],
                run["v170_refine_off"]["F1"],
                run["v170_refine_off"]["false_merge_clusters"],
                "| default",
                run["v180_default"]["P"],
                run["v180_default"]["R"],
                run["v180_default"]["F1"],
                run["v180_default"]["false_merge_clusters"],
            )
    payload = {
        "config": {
            "pair_recovery_margin": 0.04,
            "refine": (
                "attach-only default tolerance 0.015 with max-affinity margin guard"
            ),
            "seed": 7,
            "thresholds": list(THRESHOLDS),
        },
        "runs": runs,
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
