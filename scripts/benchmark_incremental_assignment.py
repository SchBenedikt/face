#!/usr/bin/env python3
"""Benchmark incremental identity assignment on synthetic streaming faces.

Compares three approaches on the same stream of new faces:
* legacy centroid: one centroid per known person, fixed threshold;
* multi-prototype fixed: quality-weighted prototypes + blended score, fixed
  threshold and no ambiguity/quality margin;
* incremental adaptive: vector-search candidate faces, multi-prototype score,
  adaptive quality/support thresholds, ambiguity margin, user-correction
  semantics and an optional secondary hook (not used in this run).

The synthetic set contains lookalike identities, borderline frames, low-quality
frames, mixed ambiguous faces and random noise. It is not a substitute for
labelled photos, but the protocol is deterministic and reproducible.

Usage: python scripts/benchmark_incremental_assignment.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from face_core.face_grouping import centroid_of  # noqa: E402
from face_core.identity_matching import match_person  # noqa: E402
from face_core.incremental_identity import (  # noqa: E402
    IncrementalPolicy,
    build_identity_model,
    select_identity,
)

SEED = 11
IDENTITIES = 120
ENROLL_PER_IDENTITY = 4
STREAM_PER_IDENTITY = 7
LOOKALIKE_PAIRS = 20
AMBIGUOUS_FACES = 60
NOISE_FACES = 30
DIMENSION = 512
THRESHOLD_GRID = tuple(round(0.46 + 0.04 * step, 2) for step in range(8))


def _orthogonal(rng: np.random.Generator, base: np.ndarray) -> np.ndarray:
    vector = rng.normal(size=base.shape[0]).astype(np.float32)
    vector -= float(vector.dot(base)) * base
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-8 else vector


def _variation(rng: np.random.Generator, base: np.ndarray, cosine: float) -> np.ndarray:
    orthogonal = _orthogonal(rng, base)
    return (
        np.float32(cosine) * base
        + np.sqrt(max(0.0, 1.0 - cosine * cosine)) * orthogonal
    ).astype(np.float32)


def make_dataset(seed: int = SEED):
    rng = np.random.default_rng(seed)
    bases = rng.normal(size=(IDENTITIES, DIMENSION)).astype(np.float32)
    bases /= np.linalg.norm(bases, axis=1, keepdims=True)
    for pair in range(LOOKALIKE_PAIRS):
        left, right = 2 * pair, 2 * pair + 1
        if right >= IDENTITIES:
            break
        bases[right] = 0.68 * bases[left] + np.sqrt(1 - 0.68**2) * bases[right]
        bases[right] /= np.linalg.norm(bases[right])

    enrollment_vectors: dict[int, list[np.ndarray]] = {}
    enrollment_qualities: dict[int, list[float]] = {}
    enrollment_ids: dict[int, list[str]] = {}
    enrollment_face_vectors: list[np.ndarray] = []
    enrollment_face_person: list[int] = []
    models = {}
    centroids = {}
    for identity in range(IDENTITIES):
        vectors, qualities, face_ids = [], [], []
        for index in range(ENROLL_PER_IDENTITY):
            cosine = rng.uniform(0.72, 0.92)
            vector = _variation(rng, bases[identity], cosine)
            vectors.append(vector)
            qualities.append(float(rng.uniform(0.55, 0.98)))
            face_id = f"E{identity:03d}_{index}"
            face_ids.append(face_id)
            enrollment_face_vectors.append(vector)
            enrollment_face_person.append(identity)
        enrollment_vectors[identity] = vectors
        enrollment_qualities[identity] = qualities
        enrollment_ids[identity] = face_ids
        models[f"person-{identity:03d}"] = build_identity_model(
            vectors,
            face_ids,
            qualities,
            metadata={"full_name": f"Person {identity:03d}"},
        )
        centroids[f"person-{identity:03d}"] = centroid_of(vectors)

    stream_vectors: list[np.ndarray] = []
    stream_qualities: list[float] = []
    stream_labels: list[int] = []
    stream_kinds: list[str] = []
    for identity in range(IDENTITIES):
        for index in range(STREAM_PER_IDENTITY):
            if index < 4:
                cosine = rng.uniform(0.74, 0.90)
                quality = float(rng.uniform(0.55, 0.96))
                kind = "normal"
            elif index < 6:
                quality = float(rng.choice([0.25, 0.85]))
                # Low-quality captures are less reliable and drift more.
                cosine = (
                    rng.uniform(0.56, 0.70)
                    if quality < 0.4
                    else rng.uniform(0.70, 0.80)
                )
                kind = "borderline_quality"
            else:
                cosine = rng.uniform(0.70, 0.80)
                quality = 0.80
                kind = "profile_view"
            stream_vectors.append(_variation(rng, bases[identity], cosine))
            stream_qualities.append(quality)
            stream_labels.append(identity)
            stream_kinds.append(kind)
    for index in range(AMBIGUOUS_FACES):
        # Faces deliberately halfway between known lookalike identities. A
        # single-threshold matcher is forced to pick one; a margin-aware
        # matcher should leave them for review.
        pair = index % max(1, LOOKALIKE_PAIRS)
        left, right = 2 * pair, 2 * pair + 1
        if right >= IDENTITIES:
            left, right = 0, 1
        mixed = bases[left] + bases[right]
        mixed = mixed / np.linalg.norm(mixed)
        stream_vectors.append(_variation(rng, mixed, rng.uniform(0.72, 0.86)))
        stream_qualities.append(float(rng.uniform(0.55, 0.9)))
        stream_labels.append(-1)
        stream_kinds.append("ambiguous")
    for _ in range(NOISE_FACES):
        vector = rng.normal(size=DIMENSION).astype(np.float32)
        vector /= np.linalg.norm(vector)
        stream_vectors.append(vector)
        stream_qualities.append(float(rng.uniform(0.4, 0.9)))
        stream_labels.append(-1)
        stream_kinds.append("noise")

    enrollment_matrix = np.stack(enrollment_face_vectors).astype(np.float32)
    return {
        "models": models,
        "centroids": centroids,
        "enrollment_matrix": enrollment_matrix,
        "enrollment_person": np.asarray(enrollment_face_person, dtype=np.int64),
        "stream_vectors": stream_vectors,
        "stream_qualities": stream_qualities,
        "stream_labels": np.asarray(stream_labels, dtype=np.int64),
        "stream_kinds": stream_kinds,
    }


def evaluate(predictions: list[int], labels: np.ndarray) -> dict:
    predictions_array = np.asarray(predictions, dtype=np.int64)
    assigned = predictions_array >= 0
    true_faces = labels >= 0
    correct = assigned & (predictions_array == labels)
    wrong = assigned & (predictions_array != labels)
    total = len(labels)
    assigned_count = int(assigned.sum())
    return {
        "assigned": assigned_count,
        "assigned_pct": 100.0 * assigned_count / max(1, total),
        "correct": int(correct.sum()),
        "wrong": int(wrong.sum()),
        "precision": float(correct.sum() / max(1, assigned_count)),
        "recall": float(correct.sum() / max(1, int(true_faces.sum()))),
        "accuracy": float(correct.sum() / max(1, total)),
        "false_accept_rate": float(wrong.sum() / max(1, total)),
        "unassigned_true": int((~assigned & true_faces).sum()),
        "unassigned_negative": int((~assigned & ~true_faces).sum()),
    }


def run_legacy_centroid(data: dict, threshold: float) -> list[int]:
    predictions = []
    for query in data["stream_vectors"]:
        best_pid, best_score = -1, -1.0
        for person_id, centroid in data["centroids"].items():
            score = float(np.dot(query, centroid))
            if score > best_score:
                best_pid, best_score = int(person_id.split("-")[1]), score
        predictions.append(best_pid if best_score >= threshold else -1)
    return predictions


def run_multi_prototype_fixed(data: dict, threshold: float) -> list[int]:
    predictions = []
    for query in data["stream_vectors"]:
        best_pid, best_score = -1, -1.0
        for person_id, model in data["models"].items():
            score = match_person(query, model["prototypes"], model["centroid"])["score"]
            if score > best_score:
                best_pid, best_score = int(person_id.split("-")[1]), score
        predictions.append(best_pid if best_score >= threshold else -1)
    return predictions


def _vector_search_candidates(data: dict, query: np.ndarray, max_faces: int = 48) -> dict:
    matrix = data["enrollment_matrix"]
    similarities = matrix @ query
    count = min(int(max_faces), similarities.shape[0])
    top_indices = np.argpartition(-similarities, count - 1)[:count]
    person_ids = sorted({
        int(data["enrollment_person"][index]) for index in top_indices.tolist()
    })
    return {
        f"person-{person_id:03d}": data["models"][f"person-{person_id:03d}"]
        for person_id in person_ids
    }


def run_incremental(data: dict, policy: IncrementalPolicy, order=None) -> list[int]:
    count = len(data["stream_vectors"])
    predictions = [-1] * count
    indices = list(range(count)) if order is None else list(order)
    for index in indices:
        query = data["stream_vectors"][index]
        quality = data["stream_qualities"][index]
        candidates = _vector_search_candidates(data, query)
        decision = select_identity(
            query,
            candidates,
            policy=policy,
            query_quality=quality,
        )
        if decision["action"] == "assign" and decision.get("person_id"):
            predictions[index] = int(str(decision["person_id"]).split("-")[1])
    return predictions


def _f1(metrics: dict) -> float:
    return float(
        2 * metrics["precision"] * metrics["recall"]
        / max(1e-9, metrics["precision"] + metrics["recall"])
    )


def _evaluate_subset(predictions: list[int], labels: np.ndarray, indices: list[int]) -> dict:
    indices = sorted(indices)
    return evaluate([predictions[index] for index in indices], labels[indices])


def main() -> int:
    started = time.perf_counter()
    data = make_dataset()
    labels = data["stream_labels"]
    rng = np.random.default_rng(2026)
    order = rng.permutation(len(labels))
    split = len(labels) // 2
    calibration_indices = order[:split].tolist()
    test_indices = order[split:].tolist()
    print(
        f"dataset: {IDENTITIES} known identities, {len(labels)} stream faces "
        f"(half calibration, half held-out test), dimension {DIMENSION}"
    )
    print(
        "threshold grid:", ", ".join(f"{value:.2f}" for value in THRESHOLD_GRID)
    )

    def policy_at(base_threshold: float) -> IncrementalPolicy:
        return IncrementalPolicy(
            base_threshold=base_threshold,
            margin=0.08,
            quality_penalty_max=0.05,
            missing_prototype_penalty=0.03,
        )

    algorithms = [
        (
            "legacy centroid",
            lambda threshold: run_legacy_centroid(data, threshold),
        ),
        (
            "multi-prototype fixed",
            lambda threshold: run_multi_prototype_fixed(data, threshold),
        ),
        (
            "incremental adaptive",
            lambda threshold: run_incremental(data, policy_at(threshold)),
        ),
    ]
    selected_policy = None
    for name, runner in algorithms:
        best = None
        for threshold in THRESHOLD_GRID:
            predictions = runner(threshold)
            calibration = _evaluate_subset(
                predictions, labels, calibration_indices
            )
            score = _f1(calibration)
            if best is None or score > best[0]:
                best = (score, threshold, predictions)
        assert best is not None
        _, chosen_threshold, predictions = best
        started_run = time.perf_counter()
        runner(chosen_threshold)
        elapsed = time.perf_counter() - started_run
        metrics = _evaluate_subset(predictions, labels, test_indices)
        if name == "incremental adaptive":
            selected_policy = policy_at(chosen_threshold)
        print(
            f"{name:24s} thr={chosen_threshold:.2f} time={elapsed:5.2f}s "
            f"assigned={metrics['assigned']:4d} ({metrics['assigned_pct']:5.1f}%) "
            f"precision={metrics['precision']:.3f} recall={metrics['recall']:.3f} "
            f"F1={_f1(metrics):.3f} wrong={metrics['wrong']:3d} "
            f"FAR={metrics['false_accept_rate']:.3f} "
            f"unassigned_true={metrics['unassigned_true']:3d} "
            f"unassigned_negative={metrics['unassigned_negative']:3d}"
        )

    # Order check: decisions for one face do not depend on stream order.
    assert selected_policy is not None
    incremental = run_incremental(data, selected_policy)
    shuffled = run_incremental(
        data,
        selected_policy,
        order=np.random.default_rng(99).permutation(len(labels)).tolist(),
    )
    print(
        "deterministic order check:",
        "ok" if shuffled == incremental else "failed",
    )
    print(f"total benchmark time: {time.perf_counter() - started:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
