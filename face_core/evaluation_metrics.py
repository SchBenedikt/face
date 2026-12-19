"""Reusable evaluation metrics for face recognition and identity grouping.

Pure NumPy implementations (no scikit-learn required) so the metrics can be
unit tested and used offline. Cosine similarity scores are evaluated on their
full [-1, 1] range; clipping negative scores to zero would destroy ranking
information for ROC/AUC/EER diagnostics.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, Sequence

import numpy as np


# -- clustering -----------------------------------------------------------------

def _pair_count(count: int) -> int:
    return count * (count - 1) // 2


def clustering_metrics(
    true_labels: Sequence[Any],
    predicted_labels: Sequence[Any],
) -> Dict[str, Any]:
    """Pairwise and B-Cubed clustering quality plus ARI and fragmentation.

    ``predicted_labels`` may use ``None`` or ``""`` for unassigned faces;
    each unassigned face is treated as its own singleton cluster, matching the
    grouping suggestion semantics where every face is placed in one group.
    """
    if len(true_labels) != len(predicted_labels):
        raise ValueError("true_labels and predicted_labels must have the same length")
    n = len(true_labels)
    if n == 0:
        return {
            "samples": 0,
            "pairwise_precision": None,
            "pairwise_recall": None,
            "pairwise_f1": None,
            "bcubed_precision": None,
            "bcubed_recall": None,
            "bcubed_f1": None,
            "ari": None,
            "ami": None,
            "identities": 0,
            "clusters": 0,
            "identity_fragmentation": None,
            "average_clusters_per_identity": None,
            "singleton_rate": None,
            "unassigned_rate": None,
        }

    unassigned = sum(1 for label in predicted_labels if label is None or str(label) == "")
    predicted = [
        f"__unassigned__{index}"
        if label is None or str(label) == ""
        else str(label)
        for index, label in enumerate(predicted_labels)
    ]
    true = [str(label) for label in true_labels]

    # Pairwise precision/recall.
    joint = Counter(zip(true, predicted))
    true_counts = Counter(true)
    pred_counts = Counter(predicted)
    true_pairs = sum(_pair_count(count) for count in true_counts.values())
    pred_pairs = sum(_pair_count(count) for count in pred_counts.values())
    true_positive_pairs = sum(_pair_count(count) for count in joint.values())
    pairwise_precision = true_positive_pairs / pred_pairs if pred_pairs else None
    pairwise_recall = true_positive_pairs / true_pairs if true_pairs else None

    # B-Cubed precision/recall (per-item cluster overlap).
    bc_precision_sum = 0.0
    bc_recall_sum = 0.0
    for true_label, predicted_label in zip(true, predicted):
        overlap = joint[(true_label, predicted_label)]
        bc_precision_sum += overlap / pred_counts[predicted_label]
        bc_recall_sum += overlap / true_counts[true_label]
    bc_precision = bc_precision_sum / n
    bc_recall = bc_recall_sum / n

    # Adjusted Rand Index.
    square_sum = sum(_pair_count(count) for count in joint.values())
    expected = (true_pairs * pred_pairs) / _pair_count(n) if _pair_count(n) else 0.0
    max_index = 0.5 * (true_pairs + pred_pairs)
    denominator = max_index - expected
    ari = (square_sum - expected) / denominator if denominator else 1.0

    # Adjusted Mutual Information (optional sklearn fallback).
    ami = None
    try:
        from sklearn.metrics import adjusted_mutual_info_score

        ami = float(adjusted_mutual_info_score(true, predicted))
    except Exception:  # noqa: BLE001 - keep metrics usable without sklearn
        ami = None

    # Fragmentation: how many predicted clusters each true identity spans.
    identity_clusters: Dict[str, set[str]] = {}
    cluster_identities: Dict[str, set[str]] = {}
    for true_label, predicted_label in zip(true, predicted):
        identity_clusters.setdefault(true_label, set()).add(predicted_label)
        cluster_identities.setdefault(predicted_label, set()).add(true_label)
    clusters_per_identity = [len(values) for values in identity_clusters.values()]
    split_identities = sum(1 for count in clusters_per_identity if count > 1)
    # A cluster that already contains multiple true identities is a false merge;
    # report fragmentation only for identities that are not falsely merged.
    fragmented_identities = 0
    for identity, clusters in identity_clusters.items():
        if len(clusters) > 1 and all(
            len(cluster_identities[cluster]) == 1 for cluster in clusters
        ):
            fragmented_identities += 1
    singleton_clusters = sum(1 for label, count in pred_counts.items() if count == 1)

    def _f1(precision: float | None, recall: float | None) -> float | None:
        if precision is None or recall is None:
            return None
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    return {
        "samples": n,
        "pairwise_precision": pairwise_precision,
        "pairwise_recall": pairwise_recall,
        "pairwise_f1": _f1(pairwise_precision, pairwise_recall),
        "bcubed_precision": bc_precision,
        "bcubed_recall": bc_recall,
        "bcubed_f1": _f1(bc_precision, bc_recall),
        "ari": float(ari),
        "ami": ami,
        "identities": len(true_counts),
        "clusters": len(pred_counts),
        "identity_fragmentation": fragmented_identities / len(true_counts),
        "split_identities": fragmented_identities,
        "split_identity_rate_including_merged": split_identities / len(true_counts),
        "average_clusters_per_identity": float(np.mean(clusters_per_identity)),
        "singleton_rate": singleton_clusters / len(pred_counts) if pred_counts else None,
        "unassigned_rate": unassigned / n,
        "false_merge_clusters": sum(
            1 for identities in cluster_identities.values() if len(identities) > 1
        ),
    }


# -- verification ---------------------------------------------------------------

def _average_ranks(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    index = 0
    while index < len(scores):
        end = index + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[index]:
            end += 1
        average_rank = (index + 1 + end) / 2.0
        ranks[order[index:end]] = average_rank
        index = end
    return ranks


def roc_auc(labels: Sequence[bool], scores: Sequence[float]) -> float | None:
    """Rank-based ROC AUC with tie handling; supports any real-valued scores."""
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    if y.size == 0 or not np.any(y) or np.all(y):
        return None
    ranks = _average_ranks(s)
    positives = int(np.count_nonzero(y))
    negatives = int(y.size - positives)
    rank_sum = float(np.sum(ranks[y]))
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def roc_points(
    labels: Sequence[bool], scores: Sequence[float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(fpr, tpr, thresholds)`` ordered for descending thresholds."""
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    positives = int(np.count_nonzero(y))
    negatives = int(y.size - positives)
    if positives == 0 or negatives == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty
    thresholds = np.unique(s)[::-1]
    tpr = np.array([np.mean(s[y] >= threshold) for threshold in thresholds])
    fpr = np.array([np.mean(s[~y] >= threshold) for threshold in thresholds])
    return fpr, tpr, thresholds


def wilson_interval(
    successes: int, total: int, confidence: float = 0.95
) -> tuple[float, float] | None:
    """Wilson score interval for a binomial proportion (fast, small samples)."""
    if total <= 0:
        return None
    try:
        from statistics import NormalDist

        z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    except Exception:  # noqa: BLE001 - fixed fallback for 95%
        z = 1.959963984540054
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    margin = (
        z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def verification_metrics(
    labels: Sequence[bool],
    scores: Sequence[float],
    threshold: float = 0.40,
    thresholds: Sequence[float] = (),
    far_targets: Sequence[float] = (0.10, 0.01, 0.001),
    confidence: float = 0.95,
) -> Dict[str, Any]:
    """TAR/FAR, ROC AUC, EER, TAR at fixed FAR and threshold sweep."""
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    if y.size == 0 or not np.any(y) or np.all(y):
        return {
            "pairs_scored": int(y.size),
            "auc": None,
            "eer": None,
            "error": "Both same-person and different-person pairs are required.",
        }
    same = s[y]
    different = s[~y]
    fpr, tpr, roc_thresholds = roc_points(y, s)
    fnr = 1.0 - tpr
    eer_index = int(np.argmin(np.abs(fpr - fnr)))
    accepted = s >= threshold
    same_accepted = int(np.count_nonzero(same >= threshold))
    different_accepted = int(np.count_nonzero(different >= threshold))
    tar = same_accepted / same.size
    far = different_accepted / different.size

    tar_at_far: Dict[str, Any] = {}
    for target in far_targets:
        # Highest threshold whose false-accept rate is at most the target.
        eligible = np.flatnonzero(fpr <= target)
        if eligible.size == 0:
            tar_at_far[f"far_{target:g}"] = None
            continue
        best = int(eligible[0])  # fpr is not strictly monotonic; scan all
        for index in eligible.tolist():
            if tpr[index] > tpr[best] or (
                tpr[index] == tpr[best] and fpr[index] < fpr[best]
            ):
                best = index
        tar_at_far[f"far_{target:g}"] = {
            "far": float(fpr[best]),
            "tar": float(tpr[best]),
            "threshold": float(roc_thresholds[best]),
        }

    sweep = {}
    for candidate in thresholds:
        candidate_scores = s >= float(candidate)
        sweep[f"{float(candidate):.2f}"] = {
            "accuracy": float(np.mean(candidate_scores == y)),
            "true_accept_rate": float(np.mean(same >= candidate)),
            "false_accept_rate": float(np.mean(different >= candidate)),
        }

    return {
        "pairs_scored": int(y.size),
        "same_pairs_scored": int(same.size),
        "different_pairs_scored": int(different.size),
        "auc": roc_auc(y, s),
        "eer": float((fpr[eer_index] + fnr[eer_index]) / 2.0),
        "eer_threshold": float(roc_thresholds[eer_index]),
        "threshold": float(threshold),
        "accuracy_at_threshold": float(np.mean(accepted == y)),
        "true_accept_rate_at_threshold": float(tar),
        "false_accept_rate_at_threshold": float(far),
        "true_accept_rate_ci": wilson_interval(same_accepted, same.size, confidence),
        "false_accept_rate_ci": wilson_interval(
            different_accepted, different.size, confidence
        ),
        "tar_at_far": tar_at_far,
        "threshold_sweep": sweep,
    }


# -- retrieval ------------------------------------------------------------------

def retrieval_metrics(
    query_labels: Sequence[Any],
    gallery_labels: Sequence[Any],
    score_matrix: np.ndarray,
    *,
    exclude_self: bool = False,
    ks: Sequence[int] = (1, 5, 10),
) -> Dict[str, Any]:
    """Closed-set retrieval metrics: Top-k, MRR and Mean Average Precision.

    Only queries whose identity appears at least once in the gallery (after
    optional self-exclusion) are scored. ``score_matrix`` has shape
    ``(queries, gallery)`` and higher values mean more similar.
    """
    query = [str(label) for label in query_labels]
    gallery = [str(label) for label in gallery_labels]
    matrix = np.asarray(score_matrix, dtype=np.float64)
    if matrix.shape != (len(query), len(gallery)):
        raise ValueError("score_matrix must have shape (queries, gallery)")
    hits = {k: 0 for k in ks}
    reciprocal_rank_sum = 0.0
    average_precision_sum = 0.0
    scored = 0
    for index, identity in enumerate(query):
        scores = matrix[index].copy()
        if exclude_self and index < scores.size:
            scores[index] = -np.inf
        relevant = np.array([label == identity for label in gallery], dtype=bool)
        if exclude_self and index < relevant.size:
            relevant[index] = False
        relevant_count = int(np.count_nonzero(relevant))
        if relevant_count == 0:
            continue
        scored += 1
        order = np.argsort(-scores, kind="mergesort")
        ranked_relevant = relevant[order]
        for k in ks:
            hits[k] += int(np.any(ranked_relevant[:k]))
        first_relevant = int(np.flatnonzero(ranked_relevant)[0])
        reciprocal_rank_sum += 1.0 / (first_relevant + 1)
        # Average precision over all relevant gallery items.
        cumulative = 0
        precision_sum = 0.0
        for position, is_relevant in enumerate(ranked_relevant, start=1):
            if not is_relevant:
                continue
            cumulative += 1
            precision_sum += cumulative / position
        average_precision_sum += precision_sum / relevant_count
        # Early stop is unsafe for MAP; only the top max_k loop above is bounded.

    result: Dict[str, Any] = {"queries": scored}
    for k in ks:
        result[f"top{k}"] = hits[k] / scored if scored else None
    result["mrr"] = reciprocal_rank_sum / scored if scored else None
    result["map"] = average_precision_sum / scored if scored else None
    return result
