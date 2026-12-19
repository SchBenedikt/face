#!/usr/bin/env python3
"""Compare clustering results with identical metrics.

This is the reproducible comparison harness for face-grouping experiments.
Export clusters from another application (for example Immich or Nextcloud
Recognize) or from this project's ``scripts/evaluate_face_search.py`` and
score all results against the same truth file:

    python scripts/compare_clustering_results.py \\
        --truth truth.json \\
        --result ours=ours_clusters.json \\
        --result immich=immich_clusters.json \\
        --result nextcloud=nextcloud_clusters.json

Truth JSON may be ``{"labels": {"face_id": "identity", ...}}`` or a plain
``{"face_id": "identity"}`` mapping. Each result JSON may be:

* ``{"assignments": {"face_id": "cluster_id", ...}}``
* ``{"clusters": [["face_id", ...], ...]}``
* a bare list of face-id clusters.

Faces missing from a result are scored as unassigned singletons. Using
identical truth labels and metrics on all inputs makes comparisons
reproducible; it does not make exported third-party results valid unless the
same face set and protocol were actually used.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from face_core.evaluation_metrics import clustering_metrics


def load_truth(path: Path) -> Dict[str, str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("labels"), dict):
        raw = raw["labels"]
    if not isinstance(raw, dict):
        raise ValueError("truth JSON must map face_id to identity")
    return {str(face_id): str(label) for face_id, label in raw.items()}


def load_result_assignments(path: Path) -> Dict[str, str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("assignments"), dict):
        return {
            str(face_id): str(cluster_id)
            for face_id, cluster_id in raw["assignments"].items()
            if cluster_id is not None and str(cluster_id) != ""
        }
    if isinstance(raw, dict) and isinstance(raw.get("clusters"), list):
        clusters = raw["clusters"]
    elif isinstance(raw, list):
        clusters = raw
    else:
        raise ValueError("result JSON must contain clusters or assignments")
    assignments: Dict[str, str] = {}
    for cluster_index, cluster in enumerate(clusters):
        if not isinstance(cluster, list):
            continue
        for face_id in cluster:
            assignments[str(face_id)] = f"cluster_{cluster_index}"
    return assignments


def compare_assignments(
    truth: Dict[str, str], assignments: Iterable[Dict[str, str]]
) -> list[Dict[str, Any]]:
    face_ids = sorted(truth)
    true_labels = [truth[face_id] for face_id in face_ids]
    rows: list[Dict[str, Any]] = []
    for index, result in enumerate(assignments):
        predicted = [result.get(face_id) for face_id in face_ids]
        metrics = clustering_metrics(true_labels, predicted)
        metrics["missing_faces"] = sum(
            1 for face_id in face_ids if face_id not in result
        )
        metrics["extra_faces"] = sum(
            1 for face_id in result if face_id not in truth
        )
        metrics["result_index"] = index
        rows.append(metrics)
    return rows


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", required=True, type=Path)
    parser.add_argument(
        "--result",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="named clustering result JSON; repeat for each method",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    truth = load_truth(args.truth)
    named_results = []
    for spec in args.result:
        if "=" not in spec:
            raise SystemExit(f"--result must be NAME=PATH, got: {spec}")
        name, raw_path = spec.split("=", 1)
        named_results.append((name.strip(), load_result_assignments(Path(raw_path))))

    rows = compare_assignments(truth, [assignments for _, assignments in named_results])
    output = []
    for (name, _), metrics in zip(named_results, rows):
        entry = {"name": name, **metrics}
        output.append(entry)
        print(
            f"{name:20s} samples={metrics['samples']} clusters={metrics['clusters']} "
            f"pairwise_f1={metrics['pairwise_f1']} bcubed_f1={metrics['bcubed_f1']} "
            f"ari={metrics['ari']} fragmentation={metrics['identity_fragmentation']} "
            f"false_merges={metrics['false_merge_clusters']} "
            f"missing={metrics['missing_faces']} extra={metrics['extra_faces']}"
        )
    if args.json_out:
        args.json_out.write_text(
            json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
