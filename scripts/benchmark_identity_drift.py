#!/usr/bin/env python3
"""Simulate long-term incremental ingestion and measure identity drift.

This benchmark uses deterministic synthetic embeddings with lookalike
identities, genuine appearance variation, low-quality borderline captures,
ambiguous between-identity faces and random noise. It compares two prototype
update policies through the real ``select_identity`` and
``build_prototype_model`` production helpers:

* ``legacy``: every automatic assignment has trust weight 1.0 and can replace
  reference prototypes immediately;
* ``bounded``: unreviewed automatic assignments use ``assignment_trust_weight``
  (0.5 for high-tier, 0.15 for provisional decisions) and can only add
  supplemental prototype diversity after manually trusted anchors.

Each arrival updates the assigned identity's model before the next face, so
arrival order matters. Three shuffled arrival orders are evaluated for each
mode. Synthetic data tests drift/anchoring behavior, not real-world accuracy.

Usage:
    python scripts/benchmark_identity_drift.py \
        --out docs/benchmarks/identity_drift_results.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from face_core.identity_matching import build_prototype_model  # noqa: E402
from face_core.incremental_identity import (  # noqa: E402
    IncrementalPolicy,
    assignment_trust_weight,
    select_identity,
)

SEED = 180
IDENTITIES = 24
LOOKALIKE_PAIRS = 6
MANUAL_ANCHORS = 5
SESSIONS = 4
MAX_PROTOTYPES = 4
DIMENSION = 128
ORDER_SEEDS = (0, 1, 2)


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


def _make_dataset(seed: int = SEED):
    rng = np.random.default_rng(seed)
    bases = rng.normal(size=(IDENTITIES, DIMENSION)).astype(np.float32)
    bases /= np.linalg.norm(bases, axis=1, keepdims=True)
    for pair in range(LOOKALIKE_PAIRS):
        left, right = 2 * pair, 2 * pair + 1
        if right >= IDENTITIES:
            break
        bases[right] = (
            0.68 * bases[left]
            + np.sqrt(1 - 0.68**2) * _orthogonal(rng, bases[left])
        )
        bases[right] /= np.linalg.norm(bases[right])

    manual_records = {}
    for identity in range(IDENTITIES):
        records = []
        for index in range(MANUAL_ANCHORS):
            records.append(
                {
                    "face_id": f"M{identity:02d}_{index}",
                    "vector": _variation(
                        rng, bases[identity], float(rng.uniform(0.82, 0.96))
                    ),
                    "quality": float(rng.uniform(0.60, 0.98)),
                    "trust": 1.0,
                    "manual": True,
                }
            )
        manual_records[str(identity)] = records

    session_queries = [[] for _ in range(SESSIONS)]
    query_index = 0
    for session in range(SESSIONS):
        for identity in range(IDENTITIES):
            # Two ordinary views and one harder/low-quality view per session.
            for slot in range(3):
                if slot < 2:
                    cosine = float(rng.uniform(0.72, 0.90))
                    quality = float(rng.uniform(0.50, 0.96))
                    kind = "normal"
                else:
                    cosine = float(rng.uniform(0.64, 0.76))
                    quality = float(rng.uniform(0.25, 0.68))
                    kind = "borderline"
                session_queries[session].append(
                    {
                        "face_id": f"Q{query_index:05d}",
                        "vector": _variation(rng, bases[identity], cosine),
                        "quality": quality,
                        "label": identity,
                        "kind": kind,
                    }
                )
                query_index += 1
        for pair in range(LOOKALIKE_PAIRS):
            left, right = 2 * pair, 2 * pair + 1
            if right >= IDENTITIES:
                break
            mixed = bases[left] + bases[right]
            mixed /= np.linalg.norm(mixed)
            session_queries[session].append(
                {
                    "face_id": f"Q{query_index:05d}",
                    "vector": _variation(rng, mixed, float(rng.uniform(0.76, 0.88))),
                    "quality": float(rng.uniform(0.55, 0.90)),
                    "label": -1,
                    "kind": "ambiguous",
                }
            )
            query_index += 1
        for _ in range(LOOKALIKE_PAIRS):
            noise = rng.normal(size=DIMENSION).astype(np.float32)
            noise /= np.linalg.norm(noise)
            session_queries[session].append(
                {
                    "face_id": f"Q{query_index:05d}",
                    "vector": noise,
                    "quality": float(rng.uniform(0.40, 0.90)),
                    "label": -1,
                    "kind": "noise",
                }
            )
            query_index += 1
    return bases, manual_records, session_queries


def _build_model(records: list[dict]) -> dict:
    return build_prototype_model(
        [record["face_id"] for record in records],
        [record["vector"] for record in records],
        [record["quality"] for record in records],
        trust_weights=[record["trust"] for record in records],
        max_prototypes=MAX_PROTOTYPES,
    )


def _identity_diagnostics(bases, records_by_id: dict[str, list[dict]], models: dict[str, dict]):
    centroid_similarities = []
    manual_prototype_fractions = []
    for identity in range(IDENTITIES):
        pid = str(identity)
        centroid = models[pid]["centroid"]
        centroid_similarities.append(float(np.dot(centroid, bases[identity])))
        records = records_by_id[pid]
        manual_ids = {record["face_id"] for record in records if record["manual"]}
        prototype_ids = models[pid]["prototype_face_ids"]
        manual_prototype_fractions.append(
            len(set(prototype_ids) & manual_ids) / max(1, len(prototype_ids))
        )
    return {
        "mean_centroid_similarity_to_true_base": round(
            float(np.mean(centroid_similarities)), 6
        ),
        "min_centroid_similarity_to_true_base": round(
            float(np.min(centroid_similarities)), 6
        ),
        "mean_manual_prototype_fraction": round(
            float(np.mean(manual_prototype_fractions)), 6
        ),
    }


def run_mode(mode: str, order_seed: int, bases, manual_records, session_queries):
    policy = IncrementalPolicy()
    records_by_id = {
        pid: [dict(record) for record in records]
        for pid, records in manual_records.items()
    }
    models = {
        pid: {**_build_model(records), "metadata": {"full_name": f"Person {pid}"}}
        for pid, records in records_by_id.items()
    }
    rng = np.random.default_rng(int(order_seed) + 9000)
    ordered_queries = []
    for session in range(SESSIONS):
        queries = list(session_queries[session])
        order = rng.permutation(len(queries))
        for position in order:
            query = dict(queries[int(position)])
            query["session"] = session
            ordered_queries.append(query)

    totals = {
        "processed": 0,
        "true_faces": 0,
        "assigned": 0,
        "correct": 0,
        "wrong": 0,
        "ambiguous_assigned": 0,
        "noise_assigned": 0,
        "high_tier": 0,
        "provisional_tier": 0,
    }
    session_stats = []
    current_session = -1
    for query in ordered_queries:
        if query["session"] != current_session:
            if current_session >= 0:
                diagnostics = _identity_diagnostics(bases, records_by_id, models)
                session_stats.append(
                    {
                        "session": current_session,
                        **totals,
                        **diagnostics,
                        "precision": round(
                            totals["correct"] / max(1, totals["assigned"]), 6
                        ),
                        "recall": round(
                            totals["correct"] / max(1, totals["true_faces"]), 6
                        ),
                        "false_assignments_per_100_processed": round(
                            100.0 * totals["wrong"] / max(1, totals["processed"]), 3
                        ),
                    }
                )
            current_session = query["session"]
        decision = select_identity(
            query["vector"],
            models,
            face_id=query["face_id"],
            policy=policy,
            query_quality=query["quality"],
        )
        totals["processed"] += 1
        true_label = int(query["label"])
        if true_label >= 0:
            totals["true_faces"] += 1
        if decision["action"] == "assign":
            totals["assigned"] += 1
            predicted = int(str(decision["person_id"]))
            if true_label >= 0 and predicted == true_label:
                totals["correct"] += 1
            else:
                totals["wrong"] += 1
                if query["kind"] == "ambiguous":
                    totals["ambiguous_assigned"] += 1
                elif query["kind"] == "noise":
                    totals["noise_assigned"] += 1
            tier = str(decision.get("confidence_tier") or "provisional")
            if tier == "high":
                totals["high_tier"] += 1
            else:
                totals["provisional_tier"] += 1
            if mode == "bounded":
                metadata = {
                    "assignment_history": json.dumps(
                        [
                            {
                                "action": "assigned",
                                "source": "incremental_identity",
                                "reviewed": False,
                                "confidence_tier": tier,
                            }
                        ]
                    )
                }
                trust = assignment_trust_weight(metadata)
            else:
                trust = 1.0
            pid = str(decision["person_id"])
            records_by_id[pid].append(
                {
                    "face_id": query["face_id"],
                    "vector": query["vector"],
                    "quality": query["quality"],
                    "trust": trust,
                    "manual": False,
                    "tier": tier,
                }
            )
            models[pid] = {
                **_build_model(records_by_id[pid]),
                "metadata": {"full_name": f"Person {pid}"},
            }
    if current_session >= 0:
        diagnostics = _identity_diagnostics(bases, records_by_id, models)
        session_stats.append(
            {
                "session": current_session,
                **totals,
                **diagnostics,
                "precision": round(
                    totals["correct"] / max(1, totals["assigned"]), 6
                ),
                "recall": round(totals["correct"] / max(1, totals["true_faces"]), 6),
                "false_assignments_per_100_processed": round(
                    100.0 * totals["wrong"] / max(1, totals["processed"]), 3
                ),
            }
        )
    final = {
        **totals,
        **diagnostics,
        "precision": round(totals["correct"] / max(1, totals["assigned"]), 6),
        "recall": round(totals["correct"] / max(1, totals["true_faces"]), 6),
        "false_assignments_per_100_processed": round(
            100.0 * totals["wrong"] / max(1, totals["processed"]), 3
        ),
    }
    return {
        "mode": mode,
        "order_seed": int(order_seed),
        "final": final,
        "sessions": session_stats,
    }


def _summarize(records: list[dict]) -> dict:
    keys = (
        "precision",
        "recall",
        "wrong",
        "false_assignments_per_100_processed",
        "mean_centroid_similarity_to_true_base",
        "min_centroid_similarity_to_true_base",
        "mean_manual_prototype_fraction",
    )
    summary = {}
    for key in keys:
        values = [float(record["final"][key]) for record in records]
        summary[key] = {
            "mean": round(float(np.mean(values)), 6),
            "min": round(float(np.min(values)), 6),
            "max": round(float(np.max(values)), 6),
            "range": round(float(np.max(values) - np.min(values)), 6),
            "values": values,
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "benchmarks" / "identity_drift_results.json",
    )
    args = parser.parse_args()
    bases, manual_records, session_queries = _make_dataset()
    results = []
    for mode in ("legacy", "bounded"):
        for order_seed in ORDER_SEEDS:
            results.append(
                run_mode(mode, order_seed, bases, manual_records, session_queries)
            )
    summary = {
        mode: _summarize([r for r in results if r["mode"] == mode])
        for mode in ("legacy", "bounded")
    }
    deltas = {}
    for key in summary["legacy"]:
        legacy = summary["legacy"][key]["mean"]
        bounded = summary["bounded"][key]["mean"]
        deltas[key] = round(bounded - legacy, 6)
    payload = {
        "protocol": {
            "seed": SEED,
            "identities": IDENTITIES,
            "lookalike_pairs": LOOKALIKE_PAIRS,
            "manual_anchors_per_identity": MANUAL_ANCHORS,
            "sessions": SESSIONS,
            "max_prototypes": MAX_PROTOTYPES,
            "dimension": DIMENSION,
            "order_seeds": list(ORDER_SEEDS),
            "policy": IncrementalPolicy().to_dict(),
            "data_kind": "synthetic",
            "note": (
                "Synthetic embeddings test anchoring and drift protection; "
                "they are not evidence of real-world recognition accuracy."
            ),
        },
        "results": results,
        "summary": summary,
        "bounded_minus_legacy_mean": deltas,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    for mode in ("legacy", "bounded"):
        print(
            mode,
            json.dumps(
                {
                    key: summary[mode][key]["mean"]
                    for key in (
                        "precision",
                        "recall",
                        "wrong",
                        "mean_centroid_similarity_to_true_base",
                        "mean_manual_prototype_fraction",
                    )
                },
                sort_keys=True,
            ),
        )
    print("delta", json.dumps(deltas, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
