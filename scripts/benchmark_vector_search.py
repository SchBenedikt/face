#!/usr/bin/env python3
"""Measure local Chroma index-build and query latency with synthetic vectors.

This isolates vector-store overhead. It does not measure face detection,
embedding quality, or identity retrieval accuracy; use evaluate_face_search.py
for a labeled retrieval benchmark.
"""
from __future__ import annotations

# Allow running as `python scripts/<this file>` from the repository root:
# the application modules live at the top level.
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import gc
import logging
import statistics
import tempfile
import time

import numpy as np

from face_core.vector_store import FaceVectorStore

logging.getLogger("vector_store").setLevel(logging.WARNING)


def benchmark(size: int, query_count: int, batch_size: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(size, 512)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    queries = vectors[: min(size, query_count)].copy()
    top_k = 50

    with tempfile.TemporaryDirectory(prefix=f"face-vector-bench-{size}-") as db_path:
        store = FaceVectorStore(db_path=db_path)
        written = 0
        build_started = time.perf_counter()
        for start in range(0, size, batch_size):
            stop = min(start + batch_size, size)
            face_ids = [f"synthetic_{index}" for index in range(start, stop)]
            metadata = [
                {"image_path": f"/synthetic/{index}.jpg"}
                for index in range(start, stop)
            ]
            written += store.add_face_embeddings_batch(
                face_ids, vectors[start:stop], metadata
            )
        build_seconds = time.perf_counter() - build_started

        latencies_ms = []
        recall_10 = []
        recall_50 = []
        top1_matches = 0
        returned_hits = []
        score_errors = []
        for query in queries:
            query_started = time.perf_counter()
            hits = store.search_similar_faces(
                query, n_results=top_k, min_similarity=-1.0
            )
            latencies_ms.append((time.perf_counter() - query_started) * 1000)
            approx_ids = [str(hit.get("face_id") or "") for hit in hits]
            returned_hits.append(len(approx_ids))

            exact_scores = vectors @ query
            if size > top_k:
                candidates = np.argpartition(-exact_scores, top_k - 1)[:top_k]
            else:
                candidates = np.arange(size)
            exact_order = candidates[np.argsort(-exact_scores[candidates])]
            exact_ids = [
                f"synthetic_{int(index)}" for index in exact_order.tolist()
            ]
            limit_10 = min(10, len(exact_ids))
            limit_50 = min(top_k, len(exact_ids))
            recall_10.append(
                len(set(approx_ids[:limit_10]) & set(exact_ids[:limit_10]))
                / max(1, limit_10)
            )
            recall_50.append(
                len(set(approx_ids[:limit_50]) & set(exact_ids[:limit_50]))
                / max(1, limit_50)
            )
            top1_matches += int(bool(approx_ids) and approx_ids[0] == exact_ids[0])
            for hit in hits:
                try:
                    index = int(str(hit.get("face_id")).rsplit("_", 1)[1])
                    similarity = float(hit.get("similarity", 0.0))
                except (IndexError, TypeError, ValueError):
                    continue
                if 0 <= index < size:
                    score_errors.append(abs(similarity - float(exact_scores[index])))

        result = {
            "index_size": size,
            "written": written,
            "queries": len(queries),
            "build_seconds": round(build_seconds, 2),
            "search_p50_ms": round(statistics.median(latencies_ms), 2),
            "search_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
            "search_max_ms": round(max(latencies_ms), 2),
            "ann_recall_at_10": round(float(np.mean(recall_10)), 4),
            "ann_recall_at_50": round(float(np.mean(recall_50)), 4),
            "exact_top1_match_rate": round(top1_matches / max(1, len(queries)), 4),
            "mean_returned_hits": round(float(np.mean(returned_hits)), 2),
            "mean_abs_score_error": round(
                float(np.mean(score_errors)) if score_errors else 0.0, 6
            ),
        }
        del store

    del vectors, queries
    gc.collect()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", default="1000,10000,100000",
        help="Comma-separated vector counts (default: 1000,10000,100000)",
    )
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    sizes = [int(value) for value in args.sizes.split(",")]
    if any(size < 1 for size in sizes) or args.queries < 1 or args.batch_size < 1:
        parser.error("sizes, queries and batch-size must be positive")

    for size in sizes:
        print(benchmark(size, args.queries, args.batch_size, args.seed))


if __name__ == "__main__":
    main()
