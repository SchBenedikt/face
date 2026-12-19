#!/usr/bin/env python3
"""End-to-end demo evaluation for continuous cluster optimization.

This script builds a temporary demo photo collection from drawn synthetic
portraits (same style as ``scripts/demo_data.py``), indexes it in a temporary
``FaceVectorStore`` and measures the optimizer on a fragmented starting state.

It reports clustering precision, recall, F1, fragmentation and false merges
before and after optimization, plus runtime, memory, candidate reduction,
unassigned-face suggestions, manual-identity protection and rollback
correctness. No personal photos or external datasets are needed.

Usage:
  python scripts/evaluate_demo_cluster_optimization.py
  python scripts/evaluate_demo_cluster_optimization.py --identities 12 --output report.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from demo_data import PEOPLE, draw_portrait  # noqa: E402
from face_core.cluster_optimizer import OptimizationPolicy  # noqa: E402
from face_core.evaluation_metrics import clustering_metrics  # noqa: E402
from face_core.vector_store import FaceVectorStore  # noqa: E402

logging.getLogger("face_core.vector_store").setLevel(logging.WARNING)

DIMENSION = 512
POLICY = OptimizationPolicy(
    proposal_threshold=0.62,
    auto_merge_threshold=0.76,
    auto_merge_centroid_threshold=0.68,
    consistency_threshold=0.5,
    support_offset=0.08,
    auto_merge_min_prototypes=2,
    outlier_threshold=0.55,
)


def _normalise(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector


def _make_people(identities: int) -> list[dict]:
    people = []
    for index in range(identities):
        base = dict(PEOPLE[index % len(PEOPLE)])
        base["Synthetic"] = True
        shift = (index // len(PEOPLE)) * 17
        base["skin"] = tuple(max(0, min(255, c + shift % 25 - 12)) for c in base["skin"])
        base["shirt"] = tuple(max(0, min(255, c + shift % 31 - 15)) for c in base["shirt"])
        base["background"] = tuple(
            max(0, min(255, c + shift % 19 - 9)) for c in base["background"]
        )
        base["seed"] = int(base["seed"]) + index * 1000
        people.append(base)
    return people


def _select_metrics(metrics: dict) -> dict:
    return {
        "pairwise_precision": metrics.get("pairwise_precision"),
        "pairwise_recall": metrics.get("pairwise_recall"),
        "pairwise_f1": metrics.get("pairwise_f1"),
        "bcubed_f1": metrics.get("bcubed_f1"),
        "ari": metrics.get("ari"),
        "identity_fragmentation": metrics.get("identity_fragmentation"),
        "false_merge_clusters": metrics.get("false_merge_clusters"),
        "clusters": metrics.get("clusters"),
    }


def _face_person_map(store, face_ids):
    result = {}
    for face_id in face_ids:
        face = store.get_face_by_id(face_id) or {}
        result[face_id] = str((face.get("metadata") or {}).get("person_id") or "")
    return result


def evaluate(identities: int = 20, faces_per_identity: int = 6, seed: int = 42) -> dict:
    if identities < 4 or faces_per_identity < 2:
        raise ValueError("identities must be >= 4 and faces_per_identity >= 2")
    rng = np.random.default_rng(seed)
    people = _make_people(identities)

    with tempfile.TemporaryDirectory(prefix="face-demo-eval-") as temporary:
        root = Path(temporary)
        images_dir = root / "demo-images"
        images_dir.mkdir(parents=True, exist_ok=True)
        store = FaceVectorStore(
            db_path=str(root / "demo-vectors"),
            collection_name="demo-cluster-evaluation",
        )

        # Base embeddings for demo identities. A few lookalike pairs make the
        # duplicate detector prove that it can reject risky merges.
        bases = rng.normal(size=(identities, DIMENSION)).astype(np.float32)
        bases = np.stack([_normalise(row) for row in bases])
        lookalike_pairs = min(4, identities // 4)
        for pair in range(lookalike_pairs):
            left, right = 2 * pair, 2 * pair + 1
            orthogonal = _normalise(rng.normal(size=DIMENSION))
            bases[right] = _normalise(
                0.64 * bases[left] + np.sqrt(1.0 - 0.64**2) * orthogonal
            )

        truth: dict[str, str] = {}
        assigned_ids: list[str] = []
        unassigned_ids: list[str] = []
        low_quality_ids: set[str] = set()
        initial_clusters = 0

        for identity, person in enumerate(people):
            # Draw two distinct demo portraits per identity and reuse them for
            # the remaining views (with different face boxes).
            image_paths = []
            for variant in (0, 1):
                path = images_dir / f"demo-{identity:03d}-{variant + 1}.jpg"
                draw_portrait(person, variant).save(path, quality=88)
                image_paths.append(path)
            full_name = f"Demo Person {identity + 1:03d}"
            half = faces_per_identity // 2
            first_person_id = f"demo-{identity:03d}-a"
            second_person_id = f"demo-{identity:03d}-b"
            initial_clusters += 2
            for index in range(faces_per_identity):
                face_id = f"demo-{identity:03d}-face-{index}"
                cosine = float(rng.uniform(0.86, 0.94))
                orthogonal = _normalise(rng.normal(size=DIMENSION))
                vector = cosine * bases[identity] + np.sqrt(1.0 - cosine**2) * orthogonal
                quality = float(rng.uniform(0.72, 0.98))
                if identity in {0, 1} and index == faces_per_identity - 1:
                    quality = 0.1
                    low_quality_ids.add(face_id)
                image = image_paths[index % 2]
                location = f"{10 + index * 4},210,210,10"
                store.add_face_embedding(
                    face_id,
                    _normalise(vector),
                    {
                        "face_id": face_id,
                        "image_path": str(image),
                        "location": location,
                        "quality_score": quality,
                        "notes": "Synthetic demo portrait for optimizer evaluation",
                    },
                )
                target_person = first_person_id if index < half else second_person_id
                assigned = store.assign_person_name(
                    face_id,
                    {"first_name": "Demo", "last_name": f"Person {identity + 1:03d}"},
                    person_id=target_person,
                    assignment_source="incremental_identity",
                    reviewed=False,
                )
                assert assigned == target_person
                truth[face_id] = f"identity-{identity:03d}"
                assigned_ids.append(face_id)

        # A manually confirmed identity close to demo identity 0 must stay
        # protected from automatic merging.
        manual_ids = []
        manual_person_id = "manual-reference"
        for index in range(2):
            face_id = f"manual-face-{index}"
            vector = _normalise(
                0.90 * bases[0] + np.sqrt(1.0 - 0.90**2) * _normalise(rng.normal(size=DIMENSION))
            )
            store.add_face_embedding(
                face_id,
                vector,
                {
                    "face_id": face_id,
                    "image_path": str(images_dir / "demo-000-1.jpg"),
                    "location": f"{50 + index * 6},210,210,10",
                    "quality_score": 0.95,
                    "notes": "Manual reference identity for protection test",
                },
            )
            assert store.assign_person_name(
                face_id,
                {"first_name": "Manual", "last_name": "Reference"},
                person_id=manual_person_id,
            ) == manual_person_id
            truth[face_id] = "identity-manual"
            assigned_ids.append(face_id)
            manual_ids.append(face_id)

        # Unassigned demo faces: four match existing identities, two are noise.
        for identity in range(min(4, identities)):
            face_id = f"unassigned-{identity:03d}"
            cosine = 0.92
            orthogonal = _normalise(rng.normal(size=DIMENSION))
            vector = cosine * bases[identity] + np.sqrt(1.0 - cosine**2) * orthogonal
            store.add_face_embedding(
                face_id,
                _normalise(vector),
                {
                    "face_id": face_id,
                    "image_path": str(images_dir / f"demo-{identity:03d}-1.jpg"),
                    "location": "260,210,210,10",
                    "quality_score": 0.9,
                    "notes": "Unassigned demo face near an existing identity",
                },
            )
            unassigned_ids.append(face_id)
        for index in range(2):
            face_id = f"noise-{index}"
            store.add_face_embedding(
                face_id,
                _normalise(rng.normal(size=DIMENSION)),
                {
                    "face_id": face_id,
                    "image_path": str(images_dir / "demo-000-1.jpg"),
                    "location": f"{280 + index * 4},210,210,10",
                    "quality_score": 0.8,
                    "notes": "Unassigned demo noise face",
                },
            )
            unassigned_ids.append(face_id)

        before_map = _face_person_map(store, assigned_ids)
        initial_metrics = _select_metrics(
            clustering_metrics(
                [truth[face_id] for face_id in assigned_ids],
                [before_map[face_id] for face_id in assigned_ids],
            )
        )

        tracemalloc.start()
        started = time.perf_counter()
        result = store.optimize_clusters(
            policy=POLICY,
            apply_auto=True,
            apply_unassigned=False,
            reevaluate_unassigned=True,
        )
        optimize_seconds = time.perf_counter() - started
        _current_memory, peak_memory = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        if not result.get("success"):
            raise RuntimeError(result.get("error") or "Optimization failed")

        after_map = _face_person_map(store, assigned_ids)
        optimized_metrics = _select_metrics(
            clustering_metrics(
                [truth[face_id] for face_id in assigned_ids],
                [after_map[face_id] for face_id in assigned_ids],
            )
        )
        manual_preserved = (
            {face_id for face_id, person_id in after_map.items() if person_id == manual_person_id}
            == set(manual_ids)
        )
        profiles = result["summary"].get("profiles", 0)
        all_pairs = max(0, profiles * (profiles - 1) // 2)

        rollback_started = time.perf_counter()
        rollback = store.rollback_cluster_optimization(result.get("applied_actions") or [])
        rollback_seconds = time.perf_counter() - rollback_started
        restored_map = _face_person_map(store, assigned_ids)
        restored = restored_map == before_map

        reevaluation = result.get("unassigned_reevaluation") or {}
        suggestions = [item.get("face_id") for item in reevaluation.get("suggestions") or []]
        known_unassigned = {
            face_id for face_id in unassigned_ids if face_id.startswith("unassigned-")
        }
        noise_unassigned = {
            face_id for face_id in unassigned_ids if face_id.startswith("noise-")
        }

        report = {
            "dataset": {
                "source": "drawn synthetic demo portraits (scripts/demo_data.py style)",
                "identities": identities,
                "manual_identities": 1,
                "faces": len(assigned_ids) + len(unassigned_ids),
                "assigned_faces": len(assigned_ids),
                "unassigned_faces": len(unassigned_ids),
                "initial_clusters": initial_clusters + 2,
                "lookalike_pairs": lookalike_pairs,
                "low_quality_faces": len(low_quality_ids),
            },
            "policy": POLICY.to_dict(),
            "initial": initial_metrics,
            "optimized": optimized_metrics,
            "optimizer": result.get("summary") or {},
            "protected": {
                "manual_faces": len(manual_ids),
                "manual_preserved": manual_preserved,
                "manual_merge_proposals": sum(
                    1
                    for item in (result.get("report") or {}).get("merge_proposals") or []
                    if manual_person_id
                    in {item.get("left_cluster_id"), item.get("right_cluster_id")}
                ),
            },
            "unassigned": {
                "examined": reevaluation.get("examined", 0),
                "planned_assignments": reevaluation.get("planned_assignments", 0),
                "suggestions": suggestions,
                "matched_near_faces": len(set(suggestions) & known_unassigned),
                "noise_suggested": len(set(suggestions) & noise_unassigned),
            },
            "rollback": {
                "success": bool(rollback.get("success")),
                "undone": rollback.get("undone", 0),
                "skipped": rollback.get("skipped", 0),
                "restored_all_assignments": restored,
            },
            "performance": {
                "optimize_seconds": round(optimize_seconds, 3),
                "faces_per_second": round(
                    (len(assigned_ids) + len(unassigned_ids)) / max(optimize_seconds, 1e-9),
                    1,
                ),
                "rollback_seconds": round(rollback_seconds, 3),
                "peak_python_memory_mb": round(peak_memory / (1024 * 1024), 2),
                "candidate_pairs": result.get("summary", {}).get("candidate_pairs", 0),
                "all_cluster_pairs": all_pairs,
                "candidate_reduction_percent": round(
                    100.0
                    * (
                        1.0
                        - (result.get("summary", {}).get("candidate_pairs", 0) / all_pairs)
                    )
                    if all_pairs
                    else 0.0,
                    1,
                ),
            },
        }
        return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identities", type=int, default=20)
    parser.add_argument("--faces-per-identity", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    report = evaluate(
        identities=args.identities,
        faces_per_identity=args.faces_per_identity,
        seed=args.seed,
    )
    if args.output:
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        dataset = report["dataset"]
        print(
            f"demo dataset: {dataset['faces']} faces, "
            f"{dataset['identities']} identities, "
            f"{dataset['initial_clusters']} initial clusters, "
            f"{dataset['lookalike_pairs']} lookalike pairs"
        )
        for label in ("initial", "optimized"):
            values = report[label]
            print(
                f"{label:10s} clusters={values['clusters']} "
                f"precision={values['pairwise_precision']:.3f} "
                f"recall={values['pairwise_recall']:.3f} "
                f"F1={values['pairwise_f1']:.3f} "
                f"fragmentation={values['identity_fragmentation']:.3f} "
                f"false_merges={values['false_merge_clusters']}"
            )
        summary = report["optimizer"]
        performance = report["performance"]
        print(
            f"optimizer: {summary.get('auto_merges_applied', 0)} auto merges, "
            f"{summary.get('candidate_pairs', 0)} candidates vs "
            f"{performance['all_cluster_pairs']} all pairs, "
            f"{performance['optimize_seconds']} s, "
            f"{performance['peak_python_memory_mb']} MiB peak Python memory"
        )
        print(
            f"protected manual identity: preserved={report['protected']['manual_preserved']}; "
            f"unassigned suggestions={report['unassigned']['planned_assignments']} "
            f"(near={report['unassigned']['matched_near_faces']}, "
            f"noise={report['unassigned']['noise_suggested']}); "
            f"rollback restored={report['rollback']['restored_all_assignments']} "
            f"in {performance['rollback_seconds']} s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
