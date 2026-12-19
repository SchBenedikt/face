#!/usr/bin/env python3
"""Backfill missing face-quality metadata for old index rows.

This resumable job reads source images and stored face boxes, computes the
same quality hint as new processing, and writes only the optional quality
fields. It does not re-run face detection or embedding extraction and keeps
already-scored rows untouched. Missing images are skipped, never deleted.

Usage:
    python scripts/refine_quality.py [--limit N]
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse

from face_core.config import COLLECTION_NAME, VECTOR_DB_PATH
from face_core.quality_backfill import backfill_quality_metadata
from face_core.vector_store import get_shared_vector_store


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="maximum unscored faces to process in this run (default: all)",
    )
    args = parser.parse_args(argv)
    store = get_shared_vector_store(db_path=VECTOR_DB_PATH, collection_name=COLLECTION_NAME)

    last = {"processed": 0}

    def progress(processed: int, total: int) -> None:
        if processed == total or processed - last["processed"] >= 100:
            last["processed"] = processed
            print(f"Quality backfill: {processed}/{total}", flush=True)

    result = backfill_quality_metadata(store, limit=args.limit, progress_callback=progress)
    print(
        "Done: "
        f"updated={result['updated_faces']}, "
        f"unscored_before={result['unscored_faces']}, "
        f"remaining_unscored={result['remaining_unscored']}, "
        f"skipped_missing_image={result['skipped_missing_image']}, "
        f"skipped_invalid_box={result['skipped_invalid_box']}"
    )
    return 0 if result["updated_faces"] or not result["unscored_faces"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
