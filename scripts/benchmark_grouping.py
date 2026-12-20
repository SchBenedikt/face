#!/usr/bin/env python3
"""Compare face-grouping algorithms on synthetic embeddings.

Synthetic data is not a substitute for labelled photos; it makes the
trade-offs reproducible. The script compares:

* ``legacy``: the previous per-face centroid loop with a 300-cluster merge cap.
* ``hybrid``: this project's blocked centroid clustering + bounded-memory
  merge + DBSCAN-style density refinement.
* ``immich``: an incremental k-nearest-neighbour / core-point variant based
  on Immich's documented approach (``minFaces=3``, sequential assignment).

Usage: python scripts/benchmark_grouping.py
"""
from __future__ import annotations

import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from face_core.evaluation_metrics import clustering_metrics  # noqa: E402
from face_core.face_grouping import (  # noqa: E402
    ASSIGNMENT_BLOCK_SIZE,
    DEFAULT_CORE_MIN_SIZE,
    _assign_block,
    _merge_close_clusters,
    _refine_small_clusters,
    group_embeddings,
)
from face_core.similarity import normalise_embedding  # noqa: E402

THRESHOLD = 0.55


def make_data(n_ids=200, per_id=8, dim=512, seed=7, noise=80, lookalike_pairs=15):
    rng = np.random.default_rng(seed)
    bases = rng.normal(size=(n_ids, dim)).astype(np.float32)
    bases /= np.linalg.norm(bases, axis=1, keepdims=True)
    for pair in range(lookalike_pairs):
        left, right = 2 * pair, 2 * pair + 1
        if right >= n_ids:
            break
        bases[right] = 0.62 * bases[left] + np.sqrt(1 - 0.62**2) * bases[right]
        bases[right] /= np.linalg.norm(bases[right])
    ids, embeddings, labels = [], [], []
    for identity in range(n_ids):
        count = per_id if identity % 5 else max(1, per_id // 2)
        for index in range(count):
            cosine = rng.uniform(0.55, 0.9)
            orthogonal = rng.normal(size=dim).astype(np.float32)
            orthogonal -= orthogonal.dot(bases[identity]) * bases[identity]
            orthogonal /= np.linalg.norm(orthogonal)
            vector = cosine * bases[identity] + np.sqrt(1 - cosine * cosine) * orthogonal
            ids.append(f"id{identity:04d}_{index:03d}")
            embeddings.append(vector.astype(np.float32))
            labels.append(identity)
    for index in range(noise):
        vector = rng.normal(size=dim).astype(np.float32)
        vector /= np.linalg.norm(vector)
        ids.append(f"noise{index:04d}")
        embeddings.append(vector)
        labels.append(-1 - index)
    return ids, embeddings, np.asarray(labels)


def evaluate(clusters: list[list[int]], labels: np.ndarray) -> tuple:
    """Exact pairwise/B-Cubed metrics plus purity (no random sampling)."""
    count = len(labels)
    assignment = np.full(count, -1, dtype=np.int64)
    for cluster_index, indices in enumerate(clusters):
        for index in indices:
            if 0 <= index < count:
                assignment[index] = cluster_index
    purity_correct = 0
    for cluster_index in range(len(clusters)):
        members = np.where(assignment == cluster_index)[0]
        if len(members):
            _, counts = np.unique(labels[members], return_counts=True)
            purity_correct += int(counts.max())
    purity = purity_correct / count
    predicted_labels = [
        None if int(label) < 0 else int(label) for label in assignment.tolist()
    ]
    quality = clustering_metrics(labels.tolist(), predicted_labels)
    precision = float(quality.get("pairwise_precision") or 0.0)
    recall = float(quality.get("pairwise_recall") or 0.0)
    f1 = float(quality.get("pairwise_f1") or 0.0)
    return purity, precision, recall, f1, len(clusters), quality


def identity_breakdown(
    clusters: list[list[int]], labels: np.ndarray
) -> dict[str, int]:
    """Count fully grouped, fragmented and mixed (falsely merged) identities."""
    assignment: dict[int, int] = {}
    for cluster_index, indices in enumerate(clusters):
        for index in indices:
            assignment[index] = cluster_index
    identity_clusters: dict[int, set[int]] = {}
    cluster_identities: dict[int, set[int]] = {}
    for index, label in enumerate(labels.tolist()):
        if int(label) < 0 or index not in assignment:
            continue
        cluster_index = assignment[index]
        identity_clusters.setdefault(int(label), set()).add(cluster_index)
        cluster_identities.setdefault(cluster_index, set()).add(int(label))
    fully = fragmented = mixed = 0
    for identity, cluster_indices in identity_clusters.items():
        if any(len(cluster_identities[c]) > 1 for c in cluster_indices):
            mixed += 1
        elif len(cluster_indices) > 1:
            fragmented += 1
        else:
            fully += 1
    return {
        "identities": len(identity_clusters),
        "fully_grouped": fully,
        "fragmented": fragmented,
        "mixed": mixed,
        "singletons": sum(1 for cluster in clusters if len(cluster) == 1),
    }


def hybrid_baseline_group(
    ids, embeddings, threshold, margin: float = 0.04,
    core_min_size: int = DEFAULT_CORE_MIN_SIZE,
):
    """Unchanged pre-cohesion-split hybrid for direct baseline comparison."""
    items = sorted(
        (
            (str(face_id), normalise_embedding(vector))
            for face_id, vector in zip(ids, embeddings)
        ),
        key=lambda item: item[0],
    )
    items = [(face_id, vector) for face_id, vector in items if np.any(vector)]
    if not items:
        return []
    dimension = int(items[0][1].shape[0])
    centroid_matrix = np.zeros((len(items), dimension), dtype=np.float32)
    sums = np.zeros((len(items), dimension), dtype=np.float32)
    members: list = []
    centroid_count = 0
    block_size = max(1, ASSIGNMENT_BLOCK_SIZE)
    for start in range(0, len(items), block_size):
        block = items[start:start + block_size]
        block_ids = [face_id for face_id, _ in block]
        block_vectors = np.stack([vector for _, vector in block]).astype(np.float32)
        centroid_count = _assign_block(
            block_ids, block_vectors, members, centroid_matrix, sums,
            centroid_count, threshold, margin, None,
        )
    members = _merge_close_clusters(
        members, centroid_matrix[:centroid_count].copy(), threshold, None
    )
    members = _refine_small_clusters(
        members, core_min_size, threshold, margin, None,
        tolerance=0.0, rounds=1,
    )
    index_by_id = {str(face_id): index for index, face_id in enumerate(ids)}
    return [
        [index_by_id[face_id] for face_id, _ in cluster]
        for cluster in members
        if all(face_id in index_by_id for face_id, _ in cluster)
    ]


def legacy_group(ids, embeddings, threshold, margin=0.04):
    items = sorted(
        (
            (str(face_id), np.asarray(vector, dtype=np.float32) / np.linalg.norm(vector))
            for face_id, vector in zip(ids, embeddings)
        ),
        key=lambda item: item[0],
    )
    dimension = items[0][1].shape[0]
    centroids = np.zeros((len(items), dimension), dtype=np.float32)
    sums = np.zeros((len(items), dimension), dtype=np.float32)
    members, cluster_count = [], 0
    for face_id, vector in items:
        best_index, best_similarity, second_similarity = -1, -1.0, -1.0
        if cluster_count:
            similarities = centroids[:cluster_count] @ vector
            if cluster_count == 1:
                best_index, best_similarity = 0, float(similarities[0])
            else:
                top_two = np.argpartition(similarities, -2)[-2:]
                first, second = int(top_two[0]), int(top_two[1])
                if similarities[first] < similarities[second]:
                    first, second = second, first
                best_index = first
                best_similarity = float(similarities[first])
                second_similarity = float(similarities[second])
        unambiguous = second_similarity < 0 or (best_similarity - second_similarity) >= margin
        if best_index >= 0 and best_similarity >= threshold and unambiguous:
            members[best_index].append((face_id, vector))
            sums[best_index] += vector
            centroids[best_index] = sums[best_index] / np.linalg.norm(sums[best_index])
        else:
            members.append([(face_id, vector)])
            sums[cluster_count] = vector
            centroids[cluster_count] = vector
            cluster_count += 1
    members = _merge_close_clusters(members, centroids[:cluster_count].copy(), threshold)
    index_by_id = {face_id: index for index, face_id in enumerate(ids)}
    return [[index_by_id[face_id] for face_id, _ in cluster] for cluster in members]


def agglomerative_average_group(ids, embeddings, threshold):
    """Optional reference: average-linkage agglomerative clustering.

    Uses precomputed cosine distances and requires scikit-learn, which is an
    optional evaluation dependency (not part of the runtime requirements).
    """
    from sklearn.cluster import AgglomerativeClustering

    matrix = np.stack(embeddings).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    distances = np.clip(1.0 - matrix @ matrix.T, 0.0, 2.0)
    labels = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=1.0 - threshold,
    ).fit_predict(distances)
    clusters: dict[int, list[int]] = {}
    for index, label in enumerate(labels.tolist()):
        clusters.setdefault(int(label), []).append(index)
    return list(clusters.values())


def hdbscan_group(ids, embeddings, threshold, min_cluster_size=3):
    """Optional reference: HDBSCAN if the optional hdbscan package is installed."""
    import hdbscan

    matrix = np.stack(embeddings).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    distances = np.clip(1.0 - matrix @ matrix.T, 0.0, 2.0)
    labels = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        metric="precomputed",
        cluster_selection_epsilon=1.0 - threshold,
    ).fit_predict(distances)
    clusters: dict[int, list[int]] = {}
    next_singleton = -1
    for index, label in enumerate(labels.tolist()):
        if label < 0:
            # Keep noise points reviewable as single-face groups.
            clusters[next_singleton] = [index]
            next_singleton -= 1
        else:
            clusters.setdefault(int(label), []).append(index)
    return list(clusters.values())


def immich_group(ids, embeddings, threshold, min_faces=3):
    order = sorted(range(len(ids)), key=lambda index: ids[index])
    matrix = np.stack(embeddings).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    assignment = np.full(len(ids), -1)
    clusters: list[list[int]] = []
    for index in order:
        similarities = matrix @ matrix[index]
        above = np.where(similarities >= threshold)[0]
        if len(above) == 0:
            above = np.array([index])
        if len(above) > min_faces:
            top = above[np.argpartition(similarities[above], -min_faces)[-min_faces:]]
        else:
            top = above
        top = top[np.argsort(-similarities[top])]
        target = next((assignment[j] for j in top if assignment[j] >= 0), -1)
        if target < 0 and len(top) >= min_faces:
            target = len(clusters)
            clusters.append([])
        if target >= 0:
            assignment[index] = target
            clusters[target].append(index)
    for index in order:
        if assignment[index] >= 0:
            continue
        similarities = matrix @ matrix[index]
        best_cluster, best_similarity = -1, threshold
        for cluster_index, members in enumerate(clusters):
            if members:
                score = float(np.max(similarities[members]))
                if score > best_similarity:
                    best_similarity, best_cluster = score, cluster_index
        if best_cluster >= 0:
            assignment[index] = best_cluster
            clusters[best_cluster].append(index)
    assigned = {index for cluster in clusters for index in cluster}
    clusters.extend([index] for index in range(len(ids)) if index not in assigned)
    return clusters


def _format_row(
    name: str,
    clusters: list[list[int]],
    labels: np.ndarray,
    elapsed: float,
) -> str:
    _purity, precision, recall, f1, cluster_count, quality = evaluate(clusters, labels)
    breakdown = identity_breakdown(clusters, labels)
    bc_precision = float(quality.get("bcubed_precision") or 0.0)
    bc_recall = float(quality.get("bcubed_recall") or 0.0)
    bc_f1 = float(quality.get("bcubed_f1") or 0.0)
    return (
        f"{name:36s} time={elapsed:5.2f}s clusters={cluster_count:5d} "
        f"singletons={breakdown['singletons']:4d} "
        f"P={precision:.3f} R={recall:.3f} F1={f1:.3f} "
        f"bcP={bc_precision:.3f} bcR={bc_recall:.3f} bcF1={bc_f1:.3f} "
        f"ARI={float(quality.get('ari') or 0.0):.3f} "
        f"frag={float(quality.get('identity_fragmentation') or 0.0):.3f} "
        f"false={quality.get('false_merge_clusters')} "
        f"fully/frag/mixed={breakdown['fully_grouped']}/{breakdown['fragmented']}/{breakdown['mixed']}"
    )


def main() -> int:
    ids, embeddings, labels = make_data()
    identities = len({label for label in labels if label >= 0})
    print(f"dataset: {len(ids)} faces, {identities} identities, threshold {THRESHOLD}")
    index_by_id = {face_id: index for index, face_id in enumerate(ids)}

    def hybrid_clusters(**kwargs):
        groups = group_embeddings(ids, embeddings, threshold=THRESHOLD, **kwargs)
        return [
            [index_by_id[face_id] for face_id in group["face_ids"]]
            for group in groups
        ]

    runs = [
        ("legacy centroid", lambda: legacy_group(ids, embeddings, THRESHOLD)),
        ("hybrid baseline (pre-split)", lambda: hybrid_baseline_group(ids, embeddings, THRESHOLD)),
        ("hybrid improved (default)", lambda: hybrid_clusters()),
        ("hybrid (core_min_size=1, core refinement off)", lambda: hybrid_clusters(core_min_size=1)),
        ("immich-style kNN (min_faces=3)", lambda: immich_group(ids, embeddings, THRESHOLD)),
    ]
    try:
        import sklearn  # noqa: F401
        runs.append((
            "agglomerative avg (sklearn)",
            lambda: agglomerative_average_group(ids, embeddings, THRESHOLD),
        ))
    except Exception:
        print("note: scikit-learn not installed; skipping agglomerative baseline")
    try:
        import hdbscan  # noqa: F401
        runs.append((
            "HDBSCAN (optional)",
            lambda: hdbscan_group(ids, embeddings, THRESHOLD),
        ))
    except Exception:
        print("note: hdbscan not installed; skipping HDBSCAN baseline")
    for name, runner in runs:
        started = time.perf_counter()
        clusters = runner()
        elapsed = time.perf_counter() - started
        print(_format_row(name, clusters, labels, elapsed))

    print("\nrobustness across thresholds (hybrid baseline vs improved):")
    for dataset_name, data_kwargs in (
        ("200 ids x8", dict(n_ids=200, per_id=8, seed=7, noise=80, lookalike_pairs=15)),
        ("400 ids x8", dict(n_ids=400, per_id=8, seed=7, noise=100, lookalike_pairs=50)),
        ("1000 ids x4", dict(n_ids=1000, per_id=4, seed=7, noise=100, lookalike_pairs=50)),
    ):
        r_ids, r_embeddings, r_labels = make_data(**data_kwargs)
        r_index = {face_id: index for index, face_id in enumerate(r_ids)}
        for threshold in (0.45, 0.50, 0.55):
            started = time.perf_counter()
            baseline_clusters = hybrid_baseline_group(
                r_ids, r_embeddings, threshold
            )
            baseline_elapsed = time.perf_counter() - started
            print(
                f"[robustness] {dataset_name} th={threshold:.2f} "
                + _format_row("hybrid baseline", baseline_clusters, r_labels, baseline_elapsed)
            )
            started = time.perf_counter()
            groups = group_embeddings(r_ids, r_embeddings, threshold=threshold)
            elapsed = time.perf_counter() - started
            improved_clusters = [
                [r_index[face_id] for face_id in group["face_ids"]]
                for group in groups
            ]
            print(
                f"[robustness] {dataset_name} th={threshold:.2f} "
                + _format_row("hybrid improved", improved_clusters, r_labels, elapsed)
            )

    print("\norder stability (400 ids x8, improved, shuffled IDs):")
    stability_ids, stability_embeddings, stability_labels = make_data(
        n_ids=400, per_id=8, seed=7, noise=100, lookalike_pairs=50
    )
    stability_index = {
        face_id: index for index, face_id in enumerate(stability_ids)
    }
    for threshold in (0.45, 0.55):
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            permutation = rng.permutation(len(stability_ids))
            shuffled_ids = [
                f"perm{int(permutation[index]):05d}"
                for index in range(len(stability_ids))
            ]
            shuffled_embeddings = [
                stability_embeddings[int(permutation[index])]
                for index in range(len(stability_ids))
            ]
            shuffled_labels = stability_labels[permutation]
            shuffled_index = {
                face_id: index for index, face_id in enumerate(shuffled_ids)
            }
            started = time.perf_counter()
            groups = group_embeddings(
                shuffled_ids, shuffled_embeddings, threshold=threshold
            )
            elapsed = time.perf_counter() - started
            clusters = [
                [shuffled_index[face_id] for face_id in group["face_ids"]]
                for group in groups
            ]
            print(
                f"[order] th={threshold:.2f} seed={seed} "
                + _format_row("hybrid improved", clusters, shuffled_labels, elapsed)
            )

    print("\nblock-size stability (400 ids x8, improved):")
    import face_core.face_grouping as grouping_module

    original_block_size = grouping_module.ASSIGNMENT_BLOCK_SIZE
    try:
        for threshold in (0.45, 0.55):
            for block_size in (64, 512, 4096):
                grouping_module.ASSIGNMENT_BLOCK_SIZE = block_size
                started = time.perf_counter()
                groups = group_embeddings(
                    stability_ids, stability_embeddings, threshold=threshold
                )
                elapsed = time.perf_counter() - started
                clusters = [
                    [stability_index[face_id] for face_id in group["face_ids"]]
                    for group in groups
                ]
                print(
                    f"[block] th={threshold:.2f} size={block_size:4d} "
                    + _format_row("hybrid improved", clusters, stability_labels, elapsed)
                )
    finally:
        grouping_module.ASSIGNMENT_BLOCK_SIZE = original_block_size

    rng = np.random.default_rng(3)
    dimension = 512
    print("\nscaling (improved hybrid; peak memory from traced second pass):")
    for identity_count, per_identity in ((600, 8), (1500, 8), (3000, 8)):
        bases = rng.normal(size=(identity_count, dimension)).astype(np.float32)
        bases /= np.linalg.norm(bases, axis=1, keepdims=True)
        scale_ids, scale_embeddings = [], []
        for identity in range(identity_count):
            for index in range(per_identity):
                cosine = rng.uniform(0.55, 0.9)
                orthogonal = rng.normal(size=dimension).astype(np.float32)
                orthogonal -= orthogonal.dot(bases[identity]) * bases[identity]
                orthogonal /= np.linalg.norm(orthogonal)
                scale_ids.append(f"{identity:05d}_{index}")
                scale_embeddings.append(
                    (cosine * bases[identity] + np.sqrt(1 - cosine * cosine) * orthogonal).astype(np.float32)
                )
        started = time.perf_counter()
        groups = group_embeddings(scale_ids, scale_embeddings, threshold=THRESHOLD)
        elapsed = time.perf_counter() - started
        tracemalloc.start()
        traced_groups = group_embeddings(scale_ids, scale_embeddings, threshold=THRESHOLD)
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(
            f"faces={len(scale_ids):6d} identities={identity_count:4d} "
            f"time={elapsed:5.2f}s groups={len(groups)} "
            f"peak_python_mib={peak / (1024 * 1024):6.1f} traced_groups={len(traced_groups)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
