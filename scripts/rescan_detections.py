#!/usr/bin/env python3
"""Preview or apply missed-face recovery on already indexed images.

This does not delete the index. Existing face IDs, person assignments and
feedback are preserved; new detections are matched by box overlap or added
with a new stable face ID. Use ``--preview`` (default) to inspect the plan,
``--apply`` to write changes, and ``--resume`` to continue an interrupted run.

Usage:
  python scripts/rescan_detections.py --preview
  python scripts/rescan_detections.py --apply --limit 20
  python scripts/rescan_detections.py --status
  python scripts/rescan_detections.py --cancel
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Recover missed faces in an existing library")
    parser.add_argument("--preview", action="store_true", help="Plan only; no database writes")
    parser.add_argument("--apply", action="store_true", help="Write newly detected faces")
    parser.add_argument("--resume", action="store_true", help="Continue an unfinished checkpoint")
    parser.add_argument("--limit", type=int, default=None, help="Maximum images to inspect")
    parser.add_argument("--paths", nargs="*", help="Optional explicit image paths")
    parser.add_argument("--profile", default=None, help="Detection profile override")
    parser.add_argument("--min-confidence", type=float, default=None)
    parser.add_argument("--min-face-size", type=int, default=None)
    parser.add_argument("--status", action="store_true", help="Show job status")
    parser.add_argument("--cancel", action="store_true", help="Cancel the running job")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    args = parser.parse_args(argv)

    from face_core.detection_rescan_job import detection_rescan_jobs
    from face_core.vector_store import FaceVectorStore

    store = FaceVectorStore()
    if args.status:
        status = detection_rescan_jobs.status(store)
        print(json.dumps(status, indent=2) if args.json else status)
        return 0
    if args.cancel:
        print(json.dumps({"cancelled": detection_rescan_jobs.cancel(store)}))
        return 0

    from face_core.face_recognition_engine import FaceRecognitionEngine

    engine = FaceRecognitionEngine()
    if args.profile or args.min_confidence is not None or args.min_face_size is not None:
        changes = {}
        if args.min_confidence is not None:
            changes["min_confidence"] = args.min_confidence
        if args.min_face_size is not None:
            changes["min_face_size"] = args.min_face_size
        if args.profile:
            from face_core.detection_policy import get_detection_policy
            from face_core.recognition_policy import normalise_profile

            policy = get_detection_policy(normalise_profile(args.profile)).with_overrides(**changes)
        else:
            policy = engine.detection_policy.with_overrides(**changes)
        engine.set_detection_policy(policy)

    apply = bool(args.apply)
    job = detection_rescan_jobs.start(
        store,
        engine,
        paths=args.paths,
        preview=not apply,
        apply=apply,
        limit=args.limit,
        resume=args.resume,
    )
    if job is None:
        print("A detection rescan job is already running; use --status or --cancel.")
        return 2
    while job.state in {"starting", "running", "cancelling"}:
        time.sleep(0.2)
    status = job.status()
    if args.json:
        print(json.dumps(status, indent=2, default=str))
    else:
        mode = "apply" if apply else "preview"
        print(f"Detection rescan ({mode}) finished: {status['state']}")
        for key, value in (status.get("summary") or {}).items():
            print(f"  {key}: {value}")
    return 0 if status["state"] in {"done", "cancelled"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
