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
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from face_core.evaluation_metrics import clustering_metrics  # noqa: E402
from face_core.face_grouping import (  # noqa: E402
    _merge_close_clusters,
    group_embeddings,
)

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
    count = len(labels)
    assignment = np.full(count, -1)
    for cluster_index, indices in enumerate(clusters):
        for index in indices:
            assignment[index] = cluster_index
    purity_correct = 0
    for cluster_index in range(len(clusters)):
        members = np.where(assignment == cluster_index)[0]
        if len(members):
            _, counts = np.unique(labels[members], return_counts=True)
            purity_correct += int(counts.max())
    purity = purity_correct / count
    rng = np.random.default_rng(1)
    left = rng.integers(0, count, size=200_000)
    right = rng.integers(0, count, size=200_000)
    mask = left != right
    left, right = left[mask], right[mask]
    same_true = labels[left] == labels[right]
    same_pred = assignment[left] == assignment[right]
    tp = int(np.sum(same_true & same_pred))
    fp = int(np.sum(~same_true & same_pred))
    fn = int(np.sum(same_true & ~same_pred))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    quality = clustering_metrics(labels.tolist(), assignment.tolist())
    return purity, precision, recall, f1, len(clusters), quality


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
        ("legacy", lambda: legacy_group(ids, embeddings, THRESHOLD)),
        ("hybrid (core_min_size=3)", lambda: hybrid_clusters()),
        ("hybrid (core_min_size=1)", lambda: hybrid_clusters(core_min_size=1)),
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
        purity, precision, recall, f1, cluster_count, quality = evaluate(
            clusters, labels
        )
        bcubed_f1 = quality["bcubed_f1"]
        ari = quality["ari"]
        fragmentation = quality["identity_fragmentation"]
        false_merges = quality["false_merge_clusters"]
        print(
            f"{name:32s} time={elapsed:5.2f}s clusters={cluster_count:4d} "
            f"purity={purity:.3f} precision={precision:.3f} "
            f"recall={recall:.3f} f1={f1:.3f} "
            f"bcubed_f1={bcubed_f1:.3f} ari={ari:.3f} "
            f"fragmentation={fragmentation:.3f} false_merges={false_merges}"
        )

    rng = np.random.default_rng(3)
    dimension = 512
    print("\nscaling (hybrid):")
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
        print(
            f"faces={len(scale_ids):6d} identities={identity_count:4d} "
            f"time={elapsed:5.2f}s groups={len(groups)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
