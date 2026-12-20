#!/usr/bin/env python3
"""Benchmark continuous cluster optimization on synthetic fragmented clusters.

The initial state splits each known identity into two clusters (simulating
fragmented batches). The optimizer builds quality-filtered multi-prototype
profiles, finds candidates through nearest-face lookup and merges only
high-confidence duplicate clusters. The existing hybrid grouping is shown as
a reference on the same data.

Usage: python scripts/benchmark_cluster_optimization.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from face_core.cluster_optimizer import (  # noqa: E402
    OptimizationPolicy,
    build_cluster_profile,
    detect_cluster_outliers,
    find_candidate_pairs_indexed,
    optimize_clusters,
)
from face_core.evaluation_metrics import clustering_metrics  # noqa: E402
from face_core.face_grouping import group_embeddings  # noqa: E402

SEED = 21
IDENTITIES = 150
FACES_PER_IDENTITY = 8
LOOKALIKE_PAIRS = 15
DIMENSION = 256
GROUPING_THRESHOLD = 0.55
POLICY = OptimizationPolicy(
    proposal_threshold=0.62,
    auto_merge_threshold=0.76,
    auto_merge_centroid_threshold=0.68,
    consistency_threshold=0.5,
    support_offset=0.08,
    auto_merge_min_prototypes=2,
    outlier_threshold=0.55,
)


def _make_dataset(seed: int = SEED):
    rng = np.random.default_rng(seed)
    bases = rng.normal(size=(IDENTITIES, DIMENSION)).astype(np.float32)
    bases /= np.linalg.norm(bases, axis=1, keepdims=True)
    for pair in range(LOOKALIKE_PAIRS):
        left, right = 2 * pair, 2 * pair + 1
        if right >= IDENTITIES:
            break
        bases[right] = 0.62 * bases[left] + np.sqrt(1 - 0.62**2) * bases[right]
        bases[right] /= np.linalg.norm(bases[right])

    face_ids, embeddings, labels = [], [], []
    for identity in range(IDENTITIES):
        for index in range(FACES_PER_IDENTITY):
            cosine = rng.uniform(0.78, 0.92)
            orthogonal = rng.normal(size=DIMENSION).astype(np.float32)
            orthogonal -= float(orthogonal.dot(bases[identity])) * bases[identity]
            orthogonal /= np.linalg.norm(orthogonal)
            vector = cosine * bases[identity] + np.sqrt(1 - cosine * cosine) * orthogonal
            face_ids.append(f"id{identity:03d}_{index}")
            embeddings.append(vector.astype(np.float32))
            labels.append(identity)

    metadata = {
        face_id: {"face_id": face_id, "quality_score": float(rng.uniform(0.6, 0.95))}
        for face_id in face_ids
    }
    return face_ids, embeddings, np.asarray(labels), metadata


def _split_initial_clusters(face_ids, labels):
    clusters: dict[str, list[str]] = {}
    for face_id, label in zip(face_ids, labels.tolist()):
        suffix = face_id.rsplit("_", 1)[1]
        half = "0" if int(suffix) < FACES_PER_IDENTITY // 2 else "1"
        clusters.setdefault(f"initial-{label:03d}-{half}", []).append(face_id)
    return clusters


def _metrics_from_clusters(clusters: dict[str, list[str]], face_ids, labels) -> dict:
    index = {face_id: position for position, face_id in enumerate(face_ids)}
    assignment = np.full(len(face_ids), -1)
    for cluster_index, members in enumerate(clusters.values()):
        for face_id in members:
            assignment[index[face_id]] = cluster_index
    return clustering_metrics(labels.tolist(), assignment.tolist())


def _merge_cluster_records(clusters, merges):
    merged = {cluster_id: list(members) for cluster_id, members in clusters.items()}
    for proposal in merges:
        left = proposal["left_cluster_id"]
        right = proposal["right_cluster_id"]
        if left not in merged or right not in merged or left == right:
            continue
        if len(merged[left]) >= len(merged[right]):
            target, source = left, right
        else:
            target, source = right, left
        merged[target].extend(merged.pop(source))
    return merged


def run_benchmark(verbose: bool = True) -> dict:
    face_ids, embeddings, labels, metadata = _make_dataset()
    embedding_by_id = dict(zip(face_ids, embeddings))
    initial = _split_initial_clusters(face_ids, labels)
    if verbose:
        print(
            f"dataset: {len(face_ids)} faces, {IDENTITIES} identities, "
            f"{len(initial)} initial fragmented clusters, dimension {DIMENSION}"
        )

    started = time.perf_counter()
    profiles = {
        cluster_id: build_cluster_profile(
            cluster_id, members, embedding_by_id, metadata,
            max_prototypes=POLICY.max_prototypes,
            min_profile_quality=POLICY.min_profile_quality,
        )
        for cluster_id, members in initial.items()
    }
    matrix = np.stack(embeddings).astype(np.float32)
    lookup_lower_bound = POLICY.proposal_threshold - 0.10

    def neighbor_lookup(face_id, embedding, k):
        similarities = matrix @ embedding
        candidates = np.where(similarities >= lookup_lower_bound)[0]
        if candidates.size == 0:
            return []
        if candidates.size > int(k):
            top = candidates[np.argpartition(-similarities[candidates], int(k) - 1)[: int(k)]]
        else:
            top = candidates
        order = top[np.argsort(-similarities[top])]
        return [face_ids[int(index)] for index in order.tolist()]

    candidate_pairs = find_candidate_pairs_indexed(
        profiles,
        neighbor_lookup,
        max_neighbors=32,
    )
    report = optimize_clusters(
        profiles,
        candidate_pairs=candidate_pairs,
        policy=POLICY,
    )
    elapsed = time.perf_counter() - started
    auto_merges = report["auto_merges"]
    optimized = _merge_cluster_records(initial, auto_merges)
    all_pairs = len(profiles) * (len(profiles) - 1) // 2
    if verbose:
        print(
            f"optimizer indexed candidates={len(candidate_pairs)} vs all_pairs="
            f"{all_pairs}, proposals={len(report['merge_proposals'])}, "
            f"auto_merges={len(auto_merges)}, time={elapsed:.2f}s"
        )

    reference_groups = group_embeddings(
        face_ids, embeddings, threshold=GROUPING_THRESHOLD
    )
    reference_clusters = {
        f"hybrid-{index}": list(group["face_ids"])
        for index, group in enumerate(reference_groups)
    }

    states: dict[str, dict] = {}
    for name, clusters in (
        ("initial fragmented (2x)", initial),
        ("existing hybrid grouping", reference_clusters),
        ("optimized (indexed auto merges)", optimized),
    ):
        metrics = _metrics_from_clusters(clusters, face_ids, labels)
        states[name] = {"clusters": len(clusters), **metrics}
        if verbose:
            print(
                f"{name:32s} clusters={len(clusters):4d} "
                f"precision={metrics['pairwise_precision']:.3f} "
                f"recall={metrics['pairwise_recall']:.3f} "
                f"F1={metrics['pairwise_f1']:.3f} "
                f"bcubed_f1={metrics['bcubed_f1']:.3f} "
                f"ari={metrics['ari']:.3f} "
                f"fragmentation={metrics['identity_fragmentation']:.3f} "
                f"false_merges={metrics['false_merge_clusters']}"
            )

    # Incremental stability: add new faces assigned to existing clusters and
    # rerun optimization; old face membership should stay unchanged.
    new_clusters = {cluster_id: list(members) for cluster_id, members in initial.items()}
    rng = np.random.default_rng(SEED + 1)
    for identity in range(30):
        extra_id = f"new{identity:03d}_0"
        vector = embeddings[identity * FACES_PER_IDENTITY] + rng.normal(
            scale=0.01, size=DIMENSION
        ).astype(np.float32)
        vector /= np.linalg.norm(vector)
        face_ids.append(extra_id)
        embeddings.append(vector.astype(np.float32))
        labels = np.append(labels, identity)
        embedding_by_id[extra_id] = vector.astype(np.float32)
        metadata[extra_id] = {"face_id": extra_id, "quality_score": 0.9}
        new_clusters[f"initial-{identity:03d}-0"].append(extra_id)
    profiles_after = {
        cluster_id: build_cluster_profile(
            cluster_id, members, embedding_by_id, metadata,
            max_prototypes=POLICY.max_prototypes,
            min_profile_quality=POLICY.min_profile_quality,
        )
        for cluster_id, members in new_clusters.items()
    }
    matrix_after = np.stack(embeddings).astype(np.float32)

    def neighbor_lookup_after(face_id, embedding, k):
        similarities = matrix_after @ embedding
        candidates = np.where(similarities >= lookup_lower_bound)[0]
        if candidates.size == 0:
            return []
        if candidates.size > int(k):
            top = candidates[np.argpartition(-similarities[candidates], int(k) - 1)[: int(k)]]
        else:
            top = candidates
        order = top[np.argsort(-similarities[top])]
        return [face_ids[int(index)] for index in order.tolist()]

    report_after = optimize_clusters(
        profiles_after,
        candidate_pairs=find_candidate_pairs_indexed(
            profiles_after, neighbor_lookup_after, max_neighbors=32
        ),
        policy=POLICY,
    )
    optimized_after = _merge_cluster_records(new_clusters, report_after["auto_merges"])
    old_membership_before = {
        face_id: cluster_id
        for cluster_id, members in optimized.items()
        for face_id in members
    }
    old_membership_after = {
        face_id: cluster_id
        for cluster_id, members in optimized_after.items()
        for face_id in members
        if face_id in old_membership_before
    }
    unchanged = sum(
        1 for face_id, cluster_id in old_membership_before.items()
        if old_membership_after.get(face_id) == cluster_id
    )
    stability = unchanged / max(1, len(old_membership_before))
    if verbose:
        print(f"incremental stability (old face cluster membership): {stability:.3f}")

    # Outlier detection rate: inject 20 unrelated faces into clusters.
    outlier_ids = []
    for index in range(20):
        outlier_id = f"outlier{index:02d}"
        vector = rng.normal(size=DIMENSION).astype(np.float32)
        vector /= np.linalg.norm(vector)
        outlier_ids.append(outlier_id)
        embedding_by_id[outlier_id] = vector
        metadata[outlier_id] = {"face_id": outlier_id, "quality_score": 0.9}
        new_clusters["initial-000-0"].append(outlier_id)
    profiles_outlier = {
        cluster_id: build_cluster_profile(
            cluster_id, members, embedding_by_id, metadata,
            max_prototypes=POLICY.max_prototypes,
            min_profile_quality=POLICY.min_profile_quality,
        )
        for cluster_id, members in new_clusters.items()
    }
    found = 0
    for cluster_id, profile in profiles_outlier.items():
        detected = {
            item["face_id"] for item in detect_cluster_outliers(profile, policy=POLICY)
        }
        found += len(detected & set(outlier_ids))
    if verbose:
        print(f"injected outlier detection rate: {found}/{len(outlier_ids)}")
    return {
        "dataset": {
            "faces": IDENTITIES * FACES_PER_IDENTITY,
            "identities": IDENTITIES,
            "faces_per_identity": FACES_PER_IDENTITY,
            "initial_clusters": len(initial),
            "lookalike_pairs": LOOKALIKE_PAIRS,
            "dimension": DIMENSION,
            "seed": SEED,
        },
        "config": {
            "grouping_threshold": GROUPING_THRESHOLD,
            "proposal_threshold": POLICY.proposal_threshold,
            "auto_merge_threshold": POLICY.auto_merge_threshold,
        },
        "candidate_pairs": len(candidate_pairs),
        "all_pairs": all_pairs,
        "proposals": len(report["merge_proposals"]),
        "auto_merges": len(auto_merges),
        "optimizer_seconds": round(float(elapsed), 4),
        "states": states,
        "incremental_stability": round(float(stability), 4),
        "outliers_injected": len(outlier_ids),
        "outliers_found": found,
        "outlier_detection_rate": round(found / max(1, len(outlier_ids)), 4),
    }


def main() -> int:
    run_benchmark(verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
