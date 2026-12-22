#!/usr/bin/env python3
"""Sweep IVF-Flat list/probe operating points at one archive size.

This reuses the grouping benchmark harness from ``benchmark_scaling.py`` so
timings and pairwise quality metrics are directly comparable with
``docs/benchmarks/scaling_results.json``. Every configuration runs on the same
deterministic sample from the archive and uses the same grouping parameters.

Example:
    .venv/bin/python scripts/benchmark_ivf_sweep.py \\
        --embeddings ../../datasets/cache/large_scale_100k/casia_100k.npz \\
        --size 100000 \\
        --out docs/benchmarks/ivf_sweep_100k.json

Configurations are measured in the listed order. Peak RSS is the process
high-water mark and therefore includes earlier configurations.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmark_scaling import _run_size


def _default_nlist(size: int) -> int:
    return max(1, min(1024, round(math.sqrt(max(1, size)))))


def _default_nprobe(nlist: int) -> int:
    if nlist <= 1:
        return 1
    return max(1, min(nlist, max(8, round(nlist * 0.15))))


def sweep_configs(size: int) -> list[dict]:
    nlist = _default_nlist(size)
    nprobe = _default_nprobe(nlist)
    return [
        {"label": "default (auto)", "ivf_nlist": None, "ivf_nprobe": None},
        {"label": f"nlist={nlist}, nprobe=8", "ivf_nlist": nlist, "ivf_nprobe": min(8, nlist)},
        {"label": f"nlist={nlist}, nprobe=16", "ivf_nlist": nlist, "ivf_nprobe": min(16, nlist)},
        {"label": f"nlist={nlist}, nprobe=32", "ivf_nlist": nlist, "ivf_nprobe": min(32, nlist)},
        {
            "label": f"nlist={nlist}, nprobe={nprobe * 2}",
            "ivf_nlist": nlist,
            "ivf_nprobe": min(nprobe * 2, nlist),
        },
        {"label": "nlist=128, nprobe=19", "ivf_nlist": min(128, nlist), "ivf_nprobe": min(19, nlist)},
        {
            "label": "nlist=512, nprobe=77",
            "ivf_nlist": min(512, max(1, nlist * 2)),
            "ivf_nprobe": min(77, max(1, nlist * 2)),
        },
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", required=True, type=Path)
    parser.add_argument("--size", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--weak-threshold", type=float, default=0.36)
    parser.add_argument("--margin", type=float, default=0.04)
    parser.add_argument("--core-min-size", type=int, default=3)
    parser.add_argument("--k-neighbors", type=int, default=20)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    archive = np.load(args.embeddings, allow_pickle=False)
    records = []
    for config in sweep_configs(int(args.size)):
        run_args = SimpleNamespace(
            embeddings=args.embeddings,
            seed=args.seed,
            threshold=args.threshold,
            weak_threshold=args.weak_threshold,
            margin=args.margin,
            core_min_size=args.core_min_size,
            k_neighbors=args.k_neighbors,
            backend="ivf",
            ivf_nlist=config["ivf_nlist"],
            ivf_nprobe=config["ivf_nprobe"],
            pair_recovery_margin=None,
        )
        record = _run_size(run_args, archive, int(args.size))
        record["sweep_label"] = config["label"]
        record["ivf_nlist_requested"] = config["ivf_nlist"]
        record["ivf_nprobe_requested"] = config["ivf_nprobe"]
        records.append(record)
        print(json.dumps(record, sort_keys=True), flush=True)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
