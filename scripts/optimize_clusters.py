#!/usr/bin/env python3
"""Run continuous cluster optimization manually from the command line.

By default this is a preview: duplicate merges, outlier/split proposals and
unassigned-face matches are reported but nothing is changed. Pass
``--apply-auto`` to apply only validated duplicate merges of unprotected
groups. ``--rollback`` undoes the actions stored in the latest checkpoint.

Usage:
  python scripts/optimize_clusters.py
  python scripts/optimize_clusters.py --apply-auto --json
  python scripts/optimize_clusters.py --rollback
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _progress(processed: int, total: int) -> None:
    percent = 100.0 * processed / max(1, total)
    print(f"\rprogress: {processed}/{total} ({percent:5.1f}%)", end="", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Optimize face identity clusters")
    parser.add_argument("--apply-auto", action="store_true", help="Merge validated high-confidence duplicate groups")
    parser.add_argument("--apply-unassigned", action="store_true", help="Also apply high-confidence unassigned matches")
    parser.add_argument("--rollback", action="store_true", help="Undo the latest optimization checkpoint")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    args = parser.parse_args(argv)

    from face_core.cluster_optimization_job import cluster_optimization_jobs
    from face_core.vector_store import FaceVectorStore

    store = FaceVectorStore()
    if args.rollback:
        outcome = cluster_optimization_jobs.rollback_last(store, actor="cli-user")
        print(json.dumps(outcome, indent=2) if args.json else outcome)
        return 0 if outcome.get("success") else 1

    result = store.optimize_clusters(
        apply_auto=args.apply_auto,
        apply_unassigned=args.apply_unassigned,
        progress_callback=_progress,
    )
    print()
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    elif not result.get("success"):
        print(f"optimization failed: {result.get('error')}")
    else:
        summary = result.get("summary") or {}
        print("Cluster optimization summary:")
        for key, value in summary.items():
            print(f"  {key}: {value}")
        applied = result.get("applied_actions") or []
        if applied:
            print(f"  applied actions checkpointed: {len(applied)}")
    return 0 if result.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
