"""Tests for the reusable evaluation metrics (no fabricated dataset claims)."""
from __future__ import annotations

import numpy as np
import pytest

from face_core.evaluation_metrics import (
    clustering_metrics,
    retrieval_metrics,
    roc_auc,
    verification_metrics,
    wilson_interval,
)


def test_clustering_metrics_match_known_example():
    true = ["A", "A", "A", "B", "B", "C"]
    predicted = ["X", "X", "Y", "Y", "Y", "Z"]
    metrics = clustering_metrics(true, predicted)

    # Predicted pairs: X=1, Y=3 -> 4; correct pairs: A pair in X, B pair in Y -> 2
    assert metrics["pairwise_precision"] == pytest.approx(2 / 4)
    # True pairs: A=3, B=1 -> 4
    assert metrics["pairwise_recall"] == pytest.approx(2 / 4)
    assert metrics["pairwise_f1"] == pytest.approx(0.5)
    # B-Cubed precision: A in X (two items): 2/2 each; A in Y: 1/3;
    # B in Y (two items): 2/3 each; C in Z: 1/1.
    assert metrics["bcubed_precision"] == pytest.approx(
        (1 + 1 + 1 / 3 + 2 / 3 + 2 / 3 + 1) / 6
    )
    # B-Cubed recall: A in X: 2/3 each; A in Y: 1/3; B in Y: 2/2 each; C: 1
    assert metrics["bcubed_recall"] == pytest.approx(
        (2 / 3 + 2 / 3 + 1 / 3 + 1 + 1 + 1) / 6
    )
    # A is split, but one of its clusters also contains B (a false merge), so
    # it is not counted as pure fragmentation.
    assert metrics["identity_fragmentation"] == pytest.approx(0.0)
    assert metrics["false_merge_clusters"] == 1  # Y contains A and B


def test_clustering_metrics_compare_with_sklearn_when_available():
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(7)
    true = [f"id{index % 6}" for index in range(60)]
    predicted = [
        f"c{(index % 6) if rng.random() > 0.2 else rng.integers(0, 8)}"
        for index in range(60)
    ]
    metrics = clustering_metrics(true, predicted)
    assert metrics["ari"] == pytest.approx(
        sklearn_metrics.adjusted_rand_score(true, predicted)
    )
    assert metrics["ami"] == pytest.approx(
        sklearn_metrics.adjusted_mutual_info_score(true, predicted)
    )


def test_clustering_metrics_handle_unassigned_as_singletons():
    metrics = clustering_metrics(["A", "A", "B"], ["A", None, ""])
    assert metrics["unassigned_rate"] == pytest.approx(2 / 3)
    assert metrics["clusters"] == 3
    assert metrics["pairwise_precision"] is None
    assert metrics["pairwise_recall"] == pytest.approx(0.0)


def test_verification_metrics_auc_eer_and_tar_at_far():
    # 10 genuine pairs at 0.8, 10 impostor pairs at 0.2 -> perfect separation.
    labels = [True] * 10 + [False] * 10
    scores = [0.8] * 10 + [0.2] * 10
    metrics = verification_metrics(
        labels, scores, threshold=0.5, thresholds=(0.4, 0.5), far_targets=(0.01,)
    )
    assert metrics["auc"] == pytest.approx(1.0)
    assert metrics["eer"] == pytest.approx(0.0)
    assert metrics["true_accept_rate_at_threshold"] == pytest.approx(1.0)
    assert metrics["false_accept_rate_at_threshold"] == pytest.approx(0.0)
    assert metrics["tar_at_far"]["far_0.01"]["tar"] == pytest.approx(1.0)
    assert metrics["true_accept_rate_ci"][0] <= 1.0
    assert metrics["false_accept_rate_ci"][1] >= 0.0
    assert "0.50" in metrics["threshold_sweep"]

    # Negative scores must not be clipped: they still separate impostors.
    assert roc_auc([True, True, False, False], [0.2, 0.1, -0.4, -0.9]) == pytest.approx(1.0)
    assert roc_auc([True, False], [0.1, 0.2]) == pytest.approx(0.0)


def test_wilson_interval_is_bounded_and_wider_for_small_samples():
    small = wilson_interval(8, 10)
    large = wilson_interval(800, 1000)
    assert small is not None and large is not None
    assert 0.0 <= small[0] <= small[1] <= 1.0
    assert (large[1] - large[0]) < (small[1] - small[0])
    assert wilson_interval(0, 0) is None


def test_retrieval_metrics_top_k_mrr_and_map():
    labels = ["A", "B", "A", "C"]
    scores = np.array(
        [
            [-9.0, 0.9, 0.8, 0.1],  # query A: relevant at rank 2
            [0.95, -9.0, 0.2, 0.1],  # query B: not in gallery -> skipped
            [0.9, 0.2, -9.0, 0.1],  # query A: relevant rank 1, rank 2 not checked
            [0.3, 0.4, 0.5, -9.0],  # query C: only itself, skipped
        ]
    )
    metrics = retrieval_metrics(
        labels, labels, scores, exclude_self=True, ks=(1, 2, 5)
    )
    # Only the two "A" queries have another A in the gallery.
    assert metrics["queries"] == 2
    assert metrics["top1"] == pytest.approx(0.5)
    # second A pair appears at rank 2 for the first query, rank 1 for second
    assert metrics["top2"] == pytest.approx(1.0)
    assert metrics["mrr"] == pytest.approx((0.5 + 1.0) / 2)
    # AP: query 1 relevant at rank 2 -> 1/2; query 2 relevant at rank 1 -> 1
    assert metrics["map"] == pytest.approx((0.5 + 1.0) / 2)
