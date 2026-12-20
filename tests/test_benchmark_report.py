"""Focused checks for the offline benchmark report generator."""
from __future__ import annotations

import json
from pathlib import Path
from xml.etree import ElementTree

from scripts import benchmark_report, benchmark_vector_search


def _metric(**overrides):
    metric = {
        "clusters": 10,
        "purity": 1.0,
        "precision": 1.0,
        "recall": 0.9,
        "f1": 0.95,
        "bcubed_precision": 1.0,
        "bcubed_recall": 0.9,
        "bcubed_f1": 0.95,
        "ari": 0.9,
        "fragmentation": 0.1,
        "false_merges": 0,
        "identities": 8,
        "fully_grouped": 7,
        "fragmented": 1,
        "mixed": 0,
        "singletons": 2,
        "time_seconds": 0.01,
    }
    metric.update(overrides)
    return metric


def _fixture():
    baseline = _metric(recall=0.8, f1=0.88, fragmentation=0.3, clusters=12)
    improved = _metric(recall=0.92, f1=0.96, fragmentation=0.1, clusters=9)
    robustness = []
    for dataset, threshold in (("200 ids x 8", 0.55), ("400 ids x 8", 0.45), ("1000 ids x 4", 0.45)):
        robustness.append({
            "dataset": dataset,
            "threshold": threshold,
            "faces": 100,
            "baseline": _metric(false_merges=3, recall=0.8, f1=0.88),
            "improved": _metric(false_merges=1, recall=0.9, f1=0.95),
        })
    identity_methods = {
        "core_min_size=3 (default)": _metric(seeds=1, recall=0.5),
        "core_min_size=2": _metric(seeds=1, recall=0.6, false_merges=0.5),
    }
    stability_runs = [
        {"threshold": threshold, "variant": variant, "detail": "1", "clusters": 9, "f1": 0.96, "false_merges": 0, "identical": True}
        for threshold in (0.45, 0.55)
        for variant in ("full recomputation", "shuffled IDs", "assignment block size")
    ]
    algorithms = {
        "legacy centroid": _metric(seconds=0.01, threshold=0.46, f1=0.96, wrong=5, false_accept_rate=0.05, unassigned_true=0, unassigned_negative=2, precision=0.93, recall=1.0),
        "multi-prototype fixed": _metric(seconds=0.02, threshold=0.46, f1=0.96, wrong=5, false_accept_rate=0.05, unassigned_true=0, unassigned_negative=2, precision=0.93, recall=1.0),
        "incremental adaptive": _metric(seconds=0.03, threshold=0.46, f1=0.995, wrong=1, false_accept_rate=0.002, unassigned_true=1, unassigned_negative=4, precision=0.998, recall=0.99),
    }
    for item in algorithms.values():
        item.pop("clusters", None)
    states = {
        "initial fragmented (2x)": {
            "clusters": 20, "pairwise_precision": 1.0, "pairwise_recall": 0.4,
            "pairwise_f1": 0.57, "bcubed_f1": 0.65, "ari": 0.55,
            "identity_fragmentation": 1.0, "false_merge_clusters": 0,
        },
        "existing hybrid grouping": {
            "clusters": 10, "pairwise_precision": 1.0, "pairwise_recall": 1.0,
            "pairwise_f1": 1.0, "bcubed_f1": 1.0, "ari": 1.0,
            "identity_fragmentation": 0.0, "false_merge_clusters": 0,
        },
        "optimized (indexed auto merges)": {
            "clusters": 11, "pairwise_precision": 1.0, "pairwise_recall": 0.95,
            "pairwise_f1": 0.975, "bcubed_f1": 0.98, "ari": 0.97,
            "identity_fragmentation": 0.05, "false_merge_clusters": 0,
        },
    }
    return {
        "generated_at": "2026-01-01T00:00:00+00:00",
        "environment": {
            "python": "3.12", "platform": "test", "machine": "test",
            "numpy": "2.0", "scikit_learn": "1.0", "chromadb": "1.0",
            "package": "not installed",
        },
        "grouping": {
            "main": {
                "dataset": {
                    "faces": 100, "identities": 8, "noise_faces": 4,
                    "lookalike_pairs": 1, "dimension": 512, "seed": 7,
                    "threshold": 0.55,
                },
                "algorithms": {
                    "hybrid baseline (pre-split)": baseline,
                    "hybrid improved (default)": improved,
                },
            },
            "robustness": robustness,
            "identity_size": [
                {"faces_per_identity": faces, "methods": identity_methods}
                for faces in (2, 8)
            ],
            "stability": {"dataset": {"faces": 100}, "runs": stability_runs, "all_identical": True},
            "scaling": [
                {"faces": 100, "identities": 10, "seconds": 0.1, "groups": 12, "peak_python_mib": 5.0},
            ],
        },
        "incremental_assignment": {
            "dataset": {"identities": 120, "stream_faces": 100, "dimension": 512, "seed": 11},
            "algorithms": algorithms,
            "order_check": True,
            "total_seconds": 1.0,
        },
        "cluster_optimization": {
            "dataset": {"faces": 1000},
            "config": {},
            "candidate_pairs": 10,
            "all_pairs": 1000,
            "proposals": 5,
            "auto_merges": 4,
            "optimizer_seconds": 0.1,
            "incremental_stability": 1.0,
            "outliers_injected": 2,
            "outliers_found": 2,
            "states": states,
        },
        "vector_search": {
            "config": {"sizes": [200], "queries_per_size": 3, "batch_size": 50, "seed": 19, "dimension": 512},
            "results": [
                {
                    "index_size": 200, "written": 200, "queries": 3, "build_seconds": 0.1,
                    "search_p50_ms": 1.0, "search_p95_ms": 2.0, "search_max_ms": 3.0,
                    "ann_recall_at_10": 1.0, "ann_recall_at_50": 1.0,
                    "exact_top1_match_rate": 1.0, "mean_returned_hits": 50.0,
                    "mean_abs_score_error": 0.0,
                },
            ],
        },
    }


def _parse_svg(text: str) -> None:
    root = ElementTree.fromstring(text)
    assert root.tag.endswith("svg")
    assert "script" not in text.lower()


def test_svg_helpers_produce_wellformed_deterministic_output():
    bars = benchmark_report.horizontal_grouped_bars_svg(
        "Title <unsafe> & test",
        "Subtitle",
        ["a & b", "c"],
        [
            {"name": "one", "color": "#2563eb", "values": [0.5, 1.0]},
            {"name": "two <x>", "color": "#0d9488", "values": [0.25, 0.75]},
        ],
        value_fmt="{:.2f}",
    )
    first = benchmark_report._xml_header(bars)
    second = benchmark_report._xml_header(
        benchmark_report.horizontal_grouped_bars_svg(
            "Title <unsafe> & test",
            "Subtitle",
            ["a & b", "c"],
            [
                {"name": "one", "color": "#2563eb", "values": [0.5, 1.0]},
                {"name": "two <x>", "color": "#0d9488", "values": [0.25, 0.75]},
            ],
            value_fmt="{:.2f}",
        )
    )
    assert first == second
    _parse_svg(first)
    assert "&lt;unsafe&gt;" in first and "&amp;" in first
    assert "<unsafe>" not in first
    _parse_svg(benchmark_report._xml_header(benchmark_report.pipeline_diagram_svg()))


def test_vector_benchmark_measures_ann_recall_against_exact_scan():
    result = benchmark_vector_search.benchmark(size=120, query_count=3, batch_size=60, seed=19)
    assert result["index_size"] == 120
    assert result["written"] == 120
    assert result["queries"] == 3
    for key in ("ann_recall_at_10", "ann_recall_at_50", "exact_top1_match_rate"):
        assert 0.0 <= result[key] <= 1.0
    assert result["mean_returned_hits"] == 50.0
    assert result["search_p50_ms"] >= 0.0


def test_write_report_creates_json_markdown_dashboard_and_svg_figures(tmp_path):
    results = _fixture()
    written = benchmark_report.write_report(results, tmp_path)
    svg_names = (
        "grouping_pipeline", "grouping_quality", "grouping_threshold_tradeoff",
        "grouping_false_merges", "identity_status", "identity_size",
        "grouping_stability", "grouping_scaling", "incremental_assignment",
        "cluster_optimization", "vector_search",
    )
    for name in svg_names:
        path = tmp_path / "figures" / f"{name}.svg"
        assert path.is_file()
        _parse_svg(path.read_text(encoding="utf-8"))
        assert written[name] == str(path)
    assert Path(written["results"]) == tmp_path / "results.json"
    assert Path(written["readme"]) == tmp_path / "README.md"
    assert Path(written["dashboard"]) == tmp_path / "dashboard.html"

    loaded = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert loaded["generated_at"] == results["generated_at"]
    assert loaded["grouping"]["main"]["algorithms"]["hybrid improved (default)"]["f1"] == 0.96

    markdown = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "../ROADMAP.md" in markdown
    assert "figures/grouping_pipeline.svg" in markdown
    assert "0.960" in markdown
    dashboard = (tmp_path / "dashboard.html").read_text(encoding="utf-8")
    assert "<svg" in dashboard
    assert "results.json" in dashboard
    assert "../ROADMAP.md" in dashboard
    assert "https://" not in dashboard
    assert "http://" not in dashboard.replace("http://www.w3.org/2000/svg", "")
    assert "<script" not in dashboard.lower()
    for text in (markdown, dashboard):
        assert "codebuff" not in text.lower()
        assert "generated with" not in text.lower()
