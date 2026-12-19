"""Tests for the reproducible clustering-result comparison harness."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "compare_clustering_results.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("compare_clustering_results", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_compare_assignments_scores_clusters_and_missing_faces(tmp_path):
    module = _load_script()
    truth_file = tmp_path / "truth.json"
    truth_file.write_text(
        json.dumps({"labels": {"a1": "A", "a2": "A", "b1": "B", "b2": "B"}}),
        encoding="utf-8",
    )
    good = tmp_path / "good.json"
    good.write_text(
        json.dumps({"clusters": [["a1", "a2"], ["b1", "b2"]]}), encoding="utf-8"
    )
    partial = tmp_path / "partial.json"
    partial.write_text(
        json.dumps({"assignments": {"a1": "x", "a2": "x", "b1": "x"}}),
        encoding="utf-8",
    )
    truth = module.load_truth(truth_file)
    assignments = [
        module.load_result_assignments(good),
        module.load_result_assignments(partial),
    ]

    rows = module.compare_assignments(truth, assignments)

    assert rows[0]["pairwise_precision"] == 1.0
    assert rows[0]["pairwise_recall"] == 1.0
    assert rows[0]["missing_faces"] == 0
    assert rows[1]["pairwise_precision"] < 1.0
    assert rows[1]["missing_faces"] == 1
    assert rows[1]["unassigned_rate"] == 0.25
