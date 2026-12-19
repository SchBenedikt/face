"""Smoke test for the end-to-end demo cluster optimization evaluation."""
from __future__ import annotations


def test_demo_optimization_evaluation_reports_metrics_and_rollback():
    from scripts.evaluate_demo_cluster_optimization import evaluate

    report = evaluate(identities=4, faces_per_identity=4, seed=3)

    dataset = report["dataset"]
    assert dataset["faces"] == 24
    assert dataset["assigned_faces"] == 18
    assert dataset["unassigned_faces"] == 6
    assert dataset["initial_clusters"] == 10

    assert report["initial"]["pairwise_f1"] < report["optimized"]["pairwise_f1"]
    assert report["optimized"]["pairwise_precision"] == 1.0
    assert report["optimized"]["false_merge_clusters"] == 0
    assert report["protected"]["manual_preserved"] is True
    assert report["unassigned"]["noise_suggested"] == 0
    assert report["rollback"]["restored_all_assignments"] is True
    assert report["rollback"]["success"] is True
    assert report["performance"]["candidate_pairs"] <= report["performance"]["all_cluster_pairs"]
    assert report["performance"]["optimize_seconds"] > 0
    assert report["performance"]["peak_python_memory_mb"] > 0
