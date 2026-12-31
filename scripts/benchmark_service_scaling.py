#!/usr/bin/env python3
"""Reproducible synthetic benchmark for the Face service read and API paths.

The benchmark seeds a real local ChromaDB store (in a temporary directory) with
synthetic face embeddings and person metadata, plus a metadata-only sidecar
store. It needs no private photos, no model weights and no network access.

It measures the calls that dominate API latency on large libraries:

* ``FaceService.list_faces`` (first page, unsorted and sorted)
* ``FaceService.get_person`` / ``faces_of_person``
* ``FaceService.search_by_name`` / ``list_persons``
* ``FaceService.candidates_for_person``
* the metadata-only ``DetectedFaceStore`` person/name lookups
* the matching HTTP endpoints via an in-process test client

Run before and after a change and compare the two JSON reports::

    .venv/bin/python scripts/benchmark_service_scaling.py --json before.json
    .venv/bin/python scripts/benchmark_service_scaling.py --json after.json

Single local runs depend on hardware, storage and background load. They are
scalability diagnostics, not face-recognition accuracy measurements.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import sqlite3
import statistics
import sys
import tempfile
import time
import tracemalloc
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from face_core.detected_faces import DetectedFaceStore
from face_core.vector_store import FaceVectorStore
from face_service import FaceService, FaceServiceConfig


def _vectors(count: int, dimension: int = 512, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(count, dimension)).astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-9)


def seed_store(
    store: FaceVectorStore,
    *,
    faces: int,
    images: int,
    persons: int,
    batch_size: int = 500,
) -> dict[str, Any]:
    """Write deterministic synthetic faces and return seed facts."""
    vectors = _vectors(faces)
    faces_per_image = max(1, faces // max(1, images))
    named_faces = int(faces * 0.8)
    base_time = datetime(2026, 1, 1, 0, 0, 0)
    facts: dict[str, Any] = {"faces": faces, "images": images, "persons": persons}

    for start in range(0, faces, batch_size):
        end = min(faces, start + batch_size)
        ids: list[str] = []
        embeddings: list[np.ndarray] = []
        metadatas: list[dict[str, Any]] = []
        for index in range(start, end):
            face_id = f"face_{index:08d}"
            image_index = index // faces_per_image
            metadata: dict[str, Any] = {
                "face_id": face_id,
                "image_path": f"/synthetic/library/image_{image_index:07d}.jpg",
                "location": f"{10 + index % 50},120,120,10",
                "added_at": (base_time + timedelta(seconds=index)).isoformat(),
                "quality_score": 0.5 + (index % 50) / 100.0,
                "embedding_status": "embedded",
            }
            if index < named_faces:
                person_index = index % persons
                person_id = f"person-{person_index:04d}"
                first = f"Person{person_index:04d}"
                last = "Example"
                metadata.update({
                    "person_id": person_id,
                    "first_name": first,
                    "middle_names": "",
                    "last_name": last,
                    "full_name": f"{first} {last}",
                })
            ids.append(face_id)
            embeddings.append(vectors[index])
            metadatas.append(metadata)
        written = store.add_face_embeddings_batch(ids, embeddings, metadatas)
        if written <= 0:
            raise RuntimeError("could not seed the synthetic store")
    facts["faces_per_person"] = named_faces // max(1, persons)
    return facts


def seed_sidecar(path: Path, *, rows: int, persons: int) -> DetectedFaceStore:
    """Create metadata-only detections (SQLite sidecar) without embeddings."""
    sidecar = DetectedFaceStore(path)
    base_time = datetime(2026, 1, 1, 0, 0, 0)
    now = base_time.isoformat()
    payload: list[tuple[str, str, str, str]] = []
    for index in range(rows):
        face_id = f"side_{index:08d}"
        image_path = f"/synthetic/sidecar/image_{index // 4:07d}.jpg"
        metadata: dict[str, Any] = {
            "image_path": image_path,
            "location": "10,80,80,10",
            "face_id": face_id,
            "detection_state": "detected",
            "embedding_status": "unavailable",
            "recognition_state": "recognition_unavailable",
            "added_at": (base_time + timedelta(seconds=index)).isoformat(),
        }
        if index < int(rows * 0.8):
            person_index = index % persons
            metadata.update({
                "person_id": f"sideperson-{person_index:04d}",
                "first_name": f"Side{person_index:04d}",
                "last_name": "Synthetic",
                "full_name": f"Side{person_index:04d} Synthetic",
            })
        payload.append((face_id, image_path, json.dumps(metadata), now))
    with sqlite3.connect(str(path)) as connection:
        connection.executemany(
            "INSERT INTO detected_faces(face_id, image_path, metadata, updated_at) "
            "VALUES (?, ?, ?, ?)",
            payload,
        )
    return sidecar


LOGGER = logging.getLogger(__name__)


def measure_ms(fn: Callable[[], Any], *, repeats: int = 3, warmup: bool = True) -> dict[str, float]:
    """Median latency in milliseconds and peak traced Python memory in MiB."""
    if warmup:
        try:
            fn()
        except Exception:
            LOGGER.debug("warmup call failed; the measured run reports the error", exc_info=True)
    timings: list[float] = []
    for _ in range(max(1, repeats)):
        gc.collect()
        started = time.perf_counter()
        fn()
        timings.append((time.perf_counter() - started) * 1000.0)
    gc.collect()
    tracemalloc.start()
    try:
        fn()
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {
        "median_ms": round(statistics.median(timings), 3),
        "min_ms": round(min(timings), 3),
        "peak_mib": round(peak / (1024 * 1024), 2),
    }


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    tmp = Path(tempfile.mkdtemp(prefix="face-scaling-bench-"))
    store = FaceVectorStore(
        db_path=str(tmp / "face_vectors.db"), collection_name="scaling-bench"
    )
    facts = seed_store(
        store, faces=args.faces, images=args.images, persons=args.persons
    )
    sidecar = seed_sidecar(
        tmp / "detected_faces.db", rows=args.sidecar, persons=args.sidecar_persons
    )
    engine = SimpleNamespace(primary_model="Buffalo_L")
    service = FaceService(
        FaceServiceConfig(data_dir=tmp, default_limit=10),
        engine=engine,
        store=store,
    )
    target_person = "person-0001"
    target_side_person = "sideperson-0001"
    results: dict[str, dict[str, float]] = {}

    jobs: list[tuple[str, Callable[[], Any]]] = [
        ("service.list_faces(limit=50)", lambda: service.list_faces(limit=50)),
        (
            "service.list_faces(limit=50, sort_by=image_path)",
            lambda: service.list_faces(limit=50, sort_by="image_path"),
        ),
        ("service.get_person", lambda: service.get_person(target_person)),
        ("service.faces_of_person", lambda: service.faces_of_person(target_person)),
        ("service.search_by_name", lambda: service.search_by_name("Person0042")),
        ("service.list_persons", lambda: service.list_persons()),
        (
            "service.candidates_for_person(limit=10)",
            lambda: service.candidates_for_person(target_person, limit=10),
        ),
        (
            "sidecar.get_faces_by_person_id",
            lambda: sidecar.get_faces_by_person_id(target_side_person),
        ),
        (
            "sidecar.search_faces_by_name",
            lambda: sidecar.search_faces_by_name("Side0042"),
        ),
    ]
    for label, fn in jobs:
        results[label] = measure_ms(fn, repeats=args.repeats)

    try:
        from fastapi.testclient import TestClient

        from face_service.http_api import create_app

        client = TestClient(create_app(service))
        http_jobs: list[tuple[str, Callable[[], Any]]] = [
            (
                "http.GET /persons/{person_id}",
                lambda: client.get(f"/persons/{target_person}"),
            ),
            (
                "http.GET /persons/{person_id}/faces",
                lambda: client.get(f"/persons/{target_person}/faces"),
            ),
            ("http.GET /persons", lambda: client.get("/persons")),
            ("http.GET /faces?limit=50", lambda: client.get("/faces?limit=50")),
        ]
        for label, fn in http_jobs:
            results[label] = measure_ms(fn, repeats=args.repeats)
    except Exception as exc:  # noqa: BLE001 - optional service extra
        results["http.error"] = {"median_ms": 0.0, "min_ms": 0.0, "peak_mib": 0.0}
        facts["http_note"] = f"HTTP measurements skipped: {type(exc).__name__}: {exc}"

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "faces": args.faces,
            "images": args.images,
            "persons": args.persons,
            "sidecar_faces": args.sidecar,
            "sidecar_persons": args.sidecar_persons,
            "repeats": args.repeats,
        },
        "seed": facts,
        "results": results,
    }
    return report


def _print_report(report: dict[str, Any]) -> None:
    print("Faces:", report["config"]["faces"], "Images:", report["config"]["images"],
          "Persons:", report["config"]["persons"])
    print(f"{'operation':<52} {'median ms':>10} {'min ms':>9} {'peak MiB':>9}")
    for name, values in report["results"].items():
        print(
            f"{name:<52} {values['median_ms']:>10.2f} "
            f"{values['min_ms']:>9.2f} {values['peak_mib']:>9.2f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faces", type=int, default=10_000)
    parser.add_argument("--images", type=int, default=None)
    parser.add_argument("--persons", type=int, default=200)
    parser.add_argument("--sidecar", type=int, default=3_000)
    parser.add_argument("--sidecar-persons", type=int, default=300)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json", type=Path, default=None, help="write the report as JSON")
    args = parser.parse_args(argv)
    if args.images is None:
        args.images = max(1, args.faces // 4)
    report = run_benchmark(args)
    _print_report(report)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
