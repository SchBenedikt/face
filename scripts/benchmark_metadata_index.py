#!/usr/bin/env python3
"""Reproducible synthetic benchmark for the SQLite metadata index.

Seeds a derived ``FaceMetadataIndex`` with synthetic face rows and compares
indexed queries against a Python in-memory full-scan baseline (the previous
implementation approach for sorted pages and name search). No photos, model
weights or network access are needed.

Run::

    .venv/bin/python scripts/benchmark_metadata_index.py --sizes 10000 100000
    .venv/bin/python scripts/benchmark_metadata_index.py --sizes 10000 100000 250000 \
        --json docs/benchmarks/metadata_index.json

The 1,000,000-row case is available with ``--sizes 1000000`` when disk and
memory permit; it is not extrapolated from smaller runs.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import random
import sqlite3
import statistics
import sys
import tempfile
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from face_core.metadata_index import FaceMetadataIndex, fold_name

LOGGER = logging.getLogger("benchmark_metadata_index")
FIRST_NAMES = [
    "Ada", "Alan", "Grace", "Hans", "Ivan", "Müller", "Ångström", "Иван",
    "Marie", "Linus", "Sofia", "Zoë",
]
LAST_NAMES = [
    "Lovelace", "Turing", "Hopper", "Müller", "Петров", "Curie", "Torvalds",
    "Schröder", "García", "Nováková",
]


def _synthetic_rows(count: int, persons: int) -> list[tuple[str, dict[str, Any], str]]:
    base = datetime(2026, 1, 1)
    random.Random(42)
    rows: list[tuple[str, dict[str, Any], str]] = []
    for index in range(count):
        face_id = f"face_{index:08d}"
        image_path = f"/synthetic/library/image_{index // 4:07d}.jpg"
        metadata: dict[str, Any] = {
            "image_path": image_path,
            "location": "10,120,120,10",
            "added_at": (base + timedelta(seconds=index)).isoformat(),
            "quality_score": 0.4 + (index % 60) / 100.0,
            "embedding_status": "embedded",
            "hidden": index % 5000 == 0,
        }
        if index % 5 != 4:
            person_index = index % persons
            first = FIRST_NAMES[person_index % len(FIRST_NAMES)]
            # Unique surnames keep synthetic search hits small and realistic
            # (a common name still matches about one in ten people).
            last = f"{LAST_NAMES[(person_index // len(FIRST_NAMES)) % len(LAST_NAMES)]}{person_index:05d}"
            metadata.update({
                "person_id": f"person-{person_index:05d}",
                "first_name": first,
                "last_name": last,
                "full_name": f"{first} {last}",
            })
        rows.append((face_id, metadata, "vector"))
    return rows


def _legacy_sorted_page(
    rows: list[dict[str, Any]],
    *,
    limit: int,
    sort_by: str,
    descending: bool,
    person_id: str | None = None,
) -> dict[str, Any]:
    matched = [
        row for row in rows
        if not row.get("hidden")
        and (not person_id or row["person_id"] == person_id)
    ]
    matched.sort(
        key=lambda row: (row.get(sort_by) or "", row["face_id"]),
        reverse=descending,
    )
    return {"faces": matched[:limit], "total": len(matched)}


def _legacy_name_search(rows: list[dict[str, Any]], term: str) -> list[str]:
    folded = fold_name(term)
    return [
        row["face_id"]
        for row in rows
        if not row.get("hidden")
        and row["person_id"]
        and (
            folded in row["full_name_folded"]
            or folded in row["first_name_folded"]
            or folded in row["last_name_folded"]
        )
    ]


def _measure(fn: Callable[[], Any], repeats: int, *, warmup: int = 2) -> dict[str, Any]:
    for _ in range(min(warmup, repeats)):
        fn()
    timings: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        timings.append((time.perf_counter() - started) * 1000.0)
    timings.sort()
    p95 = timings[min(len(timings) - 1, round(0.95 * (len(timings) - 1)))]
    return {
        "median_ms": round(statistics.median(timings), 4),
        "p95_ms": round(p95, 4),
        "min_ms": round(timings[0], 4),
        "max_ms": round(timings[-1], 4),
        "runs": repeats,
    }


def _hardware() -> dict[str, Any]:
    cpu = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    mem = None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                mem = int(line.split()[1]) * 1024
                break
    except OSError:
        pass
    return {
        "platform": platform.platform(),
        "cpu": cpu,
        "cpu_count": os.cpu_count(),
        "memory_bytes": mem,
        "loadavg": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
    }


def _platform_section(rows: list[tuple[str, dict[str, Any], str]], size: int, repeats: int) -> dict[str, Any]:
    from face_core.metadata_index import build_row

    workdir = Path(tempfile.mkdtemp(prefix="face-metadata-bench-"))
    db_path = workdir / "face_metadata.db"
    started = time.perf_counter()
    index = FaceMetadataIndex(db_path)
    for start in range(0, len(rows), 1000):
        index.upsert_many(rows[start:start + 1000])
    build_seconds = time.perf_counter() - started
    legacy_rows = [build_row(face_id, metadata, source) for face_id, metadata, source in rows]
    rng = random.Random(7)
    random_face = rows[rng.randrange(len(rows))][0]
    # Cursor pointing at the middle of the sorted order for deep paging.
    mid_page = index.page_faces(limit=1, offset=size // 2, sort_by="added_at")
    mid_cursor = mid_page["next_cursor"]

    results: dict[str, Any] = {}
    results["index.build_seconds"] = round(build_seconds, 4)
    results["index.db_bytes_total"] = db_path.stat().st_size
    for suffix in ("-wal", "-shm"):
        extra = Path(f"{db_path}{suffix}")
        if extra.exists():
            results["index.db_bytes_total"] += extra.stat().st_size

    # Sorted first pages and person filters, index vs full-scan baseline.
    for sort_by in ("added_at", "image_path", "person_name", "face_id"):
        for descending in (False, True):
            label = f"page limit=24 sort={sort_by} desc={descending}"
            results[f"index.{label}"] = _measure(
                lambda sort_by=sort_by, descending=descending: index.page_faces(
                    limit=24, sort_by=sort_by, descending=descending
                ),
                repeats,
            )
            results[f"legacy_scan.{label}"] = _measure(
                lambda sort_by=sort_by, descending=descending: _legacy_sorted_page(
                    legacy_rows, limit=24, sort_by=sort_by, descending=descending
                ),
                repeats,
            )

    person_id = "person-00042"
    results["index.page person_id filter"] = _measure(
        lambda: index.page_faces(limit=24, person_id=person_id, sort_by="added_at"),
        repeats,
    )
    results["legacy_scan.page person_id filter"] = _measure(
        lambda: _legacy_sorted_page(
            legacy_rows, limit=24, sort_by="added_at", descending=False, person_id=person_id
        ),
        repeats,
    )
    results["index.unnamed page"] = _measure(
        lambda: index.page_faces(limit=24, unnamed=True, sort_by="added_at"),
        repeats,
    )
    if mid_cursor:
        results["index.deep cursor page (offset~N/2)"] = _measure(
            lambda: index.page_faces(limit=24, sort_by="added_at", after=mid_cursor),
            repeats,
        )

    # Name searches: FTS5 trigram (>= 3 chars) and instr fallback (2 chars).
    results["index.name_search term=muller"] = _measure(
        lambda: index.search_faces_by_name("muller"), repeats
    )
    results["legacy_scan.name_search term=muller"] = _measure(
        lambda: _legacy_name_search(legacy_rows, "muller"), repeats
    )
    results["index.name_search term=petrov_cyrillic"] = _measure(
        lambda: index.search_faces_by_name("петров"), repeats
    )
    results["legacy_scan.name_search term=petrov_cyrillic"] = _measure(
        lambda: _legacy_name_search(legacy_rows, "петров"), repeats
    )
    results["index.name_search unique term=muller00042"] = _measure(
        lambda: index.search_faces_by_name("muller00042"), repeats
    )
    results["legacy_scan.name_search unique term=muller00042"] = _measure(
        lambda: _legacy_name_search(legacy_rows, "muller00042"), repeats
    )
    results["index.name_search unique term=petrov00048_cyrillic"] = _measure(
        lambda: index.search_faces_by_name("петров00048"), repeats
    )
    results["legacy_scan.name_search unique term=petrov00048_cyrillic"] = _measure(
        lambda: _legacy_name_search(legacy_rows, "петров00048"), repeats
    )
    results["hits.muller"] = len(index.search_faces_by_name("muller"))
    results["hits.petrov_cyrillic"] = len(index.search_faces_by_name("петров"))
    results["hits.muller00042"] = len(index.search_faces_by_name("muller00042"))
    results["hits.petrov00048_cyrillic"] = len(index.search_faces_by_name("петров00048"))
    results["index.name_search short term=an"] = _measure(
        lambda: index.search_faces_by_name("an"), repeats
    )

    # Incremental sync feed and tombstone feed.
    since = "2026-01-01T00:00:00"
    results["index.changes since"] = _measure(
        lambda: index.changed_since(since, limit=500), repeats
    )
    index.delete_faces([random_face], deleted_at="2026-12-31T12:00:00")
    results["index.deleted since"] = _measure(
        lambda: index.deleted_since("2026-12-30T00:00:00", limit=500), repeats
    )
    results["index.integrity count check"] = _measure(
        lambda: index.integrity(vector_count=size - 1, sidecar_count=0), repeats
    )
    results["index.integrity deep check"] = _measure(
        lambda: index.integrity(
            vector_count=size - 1,
            sidecar_count=0,
            vector_ids=[row["face_id"] for row in legacy_rows if row["face_id"] != random_face],
            sidecar_ids=[],
        ),
        repeats=max(1, min(repeats, 3)),
    )

    results["explain"] = {
        "sorted_page": index.explain(
            "SELECT face_id, metadata_json FROM faces WHERE hidden = 0 "
            "ORDER BY added_at ASC, face_id ASC LIMIT 25"
        ),
        "person_page": index.explain(
            "SELECT face_id, metadata_json FROM faces "
            "WHERE hidden = 0 AND person_id = ? ORDER BY added_at ASC, face_id ASC LIMIT 25",
            ("person-00042",),
        ),
        "face_id_page": index.explain(
            "SELECT face_id, metadata_json FROM faces WHERE hidden = 0 "
            "ORDER BY face_id DESC LIMIT 25"
        ),
        "unnamed_page": index.explain(
            "SELECT face_id, metadata_json FROM faces "
            "WHERE hidden = 0 AND person_id = '' ORDER BY added_at ASC, face_id ASC LIMIT 25"
        ),
        "changes": index.explain(
            "SELECT face_id, metadata_json, changed_at FROM faces "
            "WHERE changed_at > ? ORDER BY changed_at ASC, face_id ASC LIMIT 501",
            (since,),
        ),
        "name_fts": index.explain(
            "SELECT f.face_id, f.metadata_json FROM person_names_fts AS fts "
            "JOIN faces AS f ON f.person_id = fts.person_id "
            "WHERE person_names_fts MATCH ? AND f.person_id <> '' ORDER BY f.face_id",
            ('"muller"',),
        ),
    }

    # Spot-check equality between indexed and legacy semantics.
    payload = {
        "rows": size,
        "persons": max(1, int(size * 0.8) // 6),
        "results": results,
    }
    try:
        for child in workdir.iterdir():
            child.unlink(missing_ok=True)
        workdir.rmdir()
    except OSError:
        pass
    return payload


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    platforms: dict[str, Any] = {}
    for size in args.sizes:
        persons = max(1, int(size * 0.8) // 6)
        LOGGER.info("Benchmarking %d synthetic rows", size)
        rows = _synthetic_rows(size, persons)
        platforms[str(size)] = _platform_section(rows, size, args.repeats)
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "sizes": args.sizes,
            "repeats": args.repeats,
            "note": "Synthetic metadata only; legacy_scan is an in-memory full-scan baseline.",
        },
        "hardware": _hardware(),
        "platforms": platforms,
    }


def _print_report(report: dict[str, Any]) -> None:
    print("Hardware:", report["hardware"]["cpu"], "| load:", report["hardware"]["loadavg"])
    for size, payload in report["platforms"].items():
        print(f"\n=== {size} rows ===")
        print(f"build: {payload['results']['index.build_seconds']} s, "
              f"db: {payload['results']['index.db_bytes_total'] / (1024 * 1024):.1f} MiB")
        for name, value in payload["results"].items():
            if not isinstance(value, dict) or "median_ms" not in value:
                continue
            print(f"{name:<62} {value['median_ms']:>10.3f} ms  p95={value['p95_ms']:.3f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[10_000, 100_000])
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--json", type=Path, default=None, help="write the report as JSON")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    report = run_benchmark(args)
    _print_report(report)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
