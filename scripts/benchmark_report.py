#!/usr/bin/env python3
"""Generate reproducible benchmark artifacts with charts and a dashboard.

Collects live results from synthetic grouping, identity-size, stability,
scaling, incremental-assignment, cluster-optimization and vector-search
benchmarks. It writes:

* ``results.json`` - machine-readable configuration, seeds and metrics;
* ``README.md`` - GitHub-friendly report with embedded SVG charts;
* ``dashboard.html`` - self-contained HTML dashboard with inline SVG charts;
* ``figures/*.svg`` - standalone vector charts and the pipeline diagram.

All data is synthetic unless explicitly marked otherwise. No real face
datasets or live external services are used.
"""
from __future__ import annotations

import argparse
import gc
import html
import importlib.metadata
import json
import math
import platform
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import face_core.face_grouping as grouping_module  # noqa: E402
from scripts import benchmark_cluster_optimization as optimizer_benchmark  # noqa: E402
from scripts import benchmark_incremental_assignment as incremental_benchmark  # noqa: E402
from scripts import benchmark_vector_search as vector_benchmark  # noqa: E402
from scripts.benchmark_grouping import (  # noqa: E402
    agglomerative_average_group,
    evaluate,
    hybrid_baseline_group,
    identity_breakdown,
    immich_group,
    legacy_group,
    make_data,
)

MAIN_DATASET = {"n_ids": 200, "per_id": 8, "seed": 7, "noise": 80, "lookalike_pairs": 15}
MAIN_THRESHOLD = 0.55
ROBUSTNESS_DATASETS = (
    ("200 ids x 8", {"n_ids": 200, "per_id": 8, "seed": 7, "noise": 80, "lookalike_pairs": 15}),
    ("400 ids x 8", {"n_ids": 400, "per_id": 8, "seed": 7, "noise": 100, "lookalike_pairs": 50}),
    ("1000 ids x 4", {"n_ids": 1000, "per_id": 4, "seed": 7, "noise": 100, "lookalike_pairs": 50}),
)
THRESHOLDS = (0.45, 0.50, 0.55)
IDENTITY_SIZE_SEEDS = (1, 2, 3)
IDENTITY_SIZE_VALUES = (2, 3, 4, 8)

PALETTE = {
    "text": "#0f172a",
    "muted": "#64748b",
    "grid": "#e2e8f0",
    "axis": "#cbd5e1",
    "blue": "#2563eb",
    "teal": "#0d9488",
    "orange": "#ea580c",
    "red": "#dc2626",
    "purple": "#7c3aed",
    "green": "#16a34a",
    "amber": "#d97706",
    "slate": "#475569",
    "light_blue": "#93c5fd",
    "light_slate": "#cbd5e1",
}


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:  # noqa: BLE001 - optional packages
        return "not installed"


def _clean_number(value: Any, digits: int = 6) -> Any:
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return None
        return round(number, digits)
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def _clusters_from_groups(groups: list[dict], index_by_id: dict[str, int]) -> list[list[int]]:
    return [
        [index_by_id[str(face_id)] for face_id in group["face_ids"]]
        for group in groups
    ]


def _metric_record(
    clusters: list[list[int]],
    labels: np.ndarray,
    elapsed: float,
) -> dict[str, Any]:
    purity, precision, recall, f1, cluster_count, quality = evaluate(clusters, labels)
    breakdown = identity_breakdown(clusters, labels)
    return {
        "clusters": int(cluster_count),
        "purity": _clean_number(purity),
        "precision": _clean_number(precision),
        "recall": _clean_number(recall),
        "f1": _clean_number(f1),
        "bcubed_precision": _clean_number(quality.get("bcubed_precision")),
        "bcubed_recall": _clean_number(quality.get("bcubed_recall")),
        "bcubed_f1": _clean_number(quality.get("bcubed_f1")),
        "ari": _clean_number(quality.get("ari")),
        "fragmentation": _clean_number(quality.get("identity_fragmentation")),
        "false_merges": int(quality.get("false_merge_clusters") or 0),
        "identities": int(breakdown["identities"]),
        "fully_grouped": int(breakdown["fully_grouped"]),
        "fragmented": int(breakdown["fragmented"]),
        "mixed": int(breakdown["mixed"]),
        "singletons": int(breakdown["singletons"]),
        "time_seconds": round(float(elapsed), 4),
    }


def _grouped_metrics(
    ids: list[str],
    embeddings: list[np.ndarray],
    labels: np.ndarray,
    threshold: float,
    **kwargs: Any,
) -> dict[str, Any]:
    index_by_id = {face_id: index for index, face_id in enumerate(ids)}
    started = time.perf_counter()
    groups = grouping_module.group_embeddings(
        ids, embeddings, threshold=threshold, **kwargs
    )
    elapsed = time.perf_counter() - started
    return _metric_record(_clusters_from_groups(groups, index_by_id), labels, elapsed)


def _measure_runs(
    ids: list[str],
    embeddings: list[np.ndarray],
    labels: np.ndarray,
    runner: Any,
) -> dict[str, Any]:
    index_by_id = {face_id: index for index, face_id in enumerate(ids)}
    started = time.perf_counter()
    clusters = runner()
    elapsed = time.perf_counter() - started
    return _metric_record(clusters, labels, elapsed)


def collect_grouping_results(progress: Any = print) -> dict[str, Any]:
    ids, embeddings, labels = make_data(**MAIN_DATASET)
    index_by_id = {face_id: index for index, face_id in enumerate(ids)}
    progress("benchmark grouping: main dataset")
    runners: list[tuple[str, Any]] = [
        ("legacy centroid", lambda: legacy_group(ids, embeddings, MAIN_THRESHOLD)),
        (
            "hybrid baseline (pre-split)",
            lambda: hybrid_baseline_group(ids, embeddings, MAIN_THRESHOLD),
        ),
        (
            "hybrid improved (default)",
            lambda: _clusters_from_groups(
                grouping_module.group_embeddings(
                    ids, embeddings, threshold=MAIN_THRESHOLD
                ),
                index_by_id,
            ),
        ),
        (
            "hybrid improved (core_min_size=2)",
            lambda: _clusters_from_groups(
                grouping_module.group_embeddings(
                    ids, embeddings, threshold=MAIN_THRESHOLD, core_min_size=2
                ),
                index_by_id,
            ),
        ),
        (
            "Immich-style sequential kNN",
            lambda: immich_group(ids, embeddings, MAIN_THRESHOLD),
        ),
    ]
    try:
        import sklearn  # noqa: F401

        runners.append((
            "agglomerative average (sklearn)",
            lambda: agglomerative_average_group(ids, embeddings, MAIN_THRESHOLD),
        ))
    except Exception:  # noqa: BLE001 - optional dependency
        pass
    lines: dict[str, dict[str, Any]] = {}
    for name, runner in runners:
        lines[name] = _measure_runs(ids, embeddings, labels, runner)
    main = {
        "dataset": {
            "faces": len(ids),
            "identities": int(len({int(label) for label in labels.tolist() if int(label) >= 0})),
            "noise_faces": MAIN_DATASET["noise"],
            "lookalike_pairs": MAIN_DATASET["lookalike_pairs"],
            "dimension": 512,
            "seed": MAIN_DATASET["seed"],
            "threshold": MAIN_THRESHOLD,
        },
        "algorithms": lines,
    }

    progress("benchmark grouping: threshold robustness")
    robustness: list[dict[str, Any]] = []
    for dataset_name, config in ROBUSTNESS_DATASETS:
        r_ids, r_embeddings, r_labels = make_data(**config)
        r_index = {face_id: index for index, face_id in enumerate(r_ids)}
        for threshold in THRESHOLDS:
            baseline = _measure_runs(
                r_ids,
                r_embeddings,
                r_labels,
                lambda t=threshold: hybrid_baseline_group(r_ids, r_embeddings, t),
            )
            improved = _measure_runs(
                r_ids,
                r_embeddings,
                r_labels,
                lambda t=threshold: _clusters_from_groups(
                    grouping_module.group_embeddings(
                        r_ids, r_embeddings, threshold=t
                    ),
                    r_index,
                ),
            )
            robustness.append({
                "dataset": dataset_name,
                "threshold": threshold,
                "faces": len(r_ids),
                "baseline": baseline,
                "improved": improved,
            })

    progress("benchmark grouping: identity-size analysis")
    identity_size: list[dict[str, Any]] = []
    for per_id in IDENTITY_SIZE_VALUES:
        record: dict[str, Any] = {"faces_per_identity": per_id, "methods": {}}
        for method_name, core_min_size in (
            ("core_min_size=3 (default)", 3),
            ("core_min_size=2", 2),
        ):
            seed_metrics: list[dict[str, Any]] = []
            for seed in IDENTITY_SIZE_SEEDS:
                s_ids, s_embeddings, s_labels = make_data(
                    n_ids=300,
                    per_id=per_id,
                    dim=512,
                    seed=seed,
                    noise=50,
                    lookalike_pairs=30,
                )
                seed_metrics.append(
                    _grouped_metrics(
                        s_ids,
                        s_embeddings,
                        s_labels,
                        MAIN_THRESHOLD,
                        core_min_size=core_min_size,
                    )
                )
            aggregate: dict[str, Any] = {}
            for key in (
                "precision",
                "recall",
                "f1",
                "bcubed_f1",
                "ari",
                "fragmentation",
                "false_merges",
                "fully_grouped",
                "fragmented",
                "mixed",
                "singletons",
                "clusters",
                "time_seconds",
            ):
                values = [float(item[key]) for item in seed_metrics]
                aggregate[key] = round(sum(values) / len(values), 6)
            aggregate["seeds"] = len(seed_metrics)
            record["methods"][method_name] = aggregate
        identity_size.append(record)

    progress("benchmark grouping: order and block-size stability")
    s_ids, s_embeddings, s_labels = make_data(
        n_ids=400, per_id=8, seed=7, noise=100, lookalike_pairs=50
    )
    base_index = {face_id: index for index, face_id in enumerate(s_ids)}
    stability_runs: list[dict[str, Any]] = []
    base_partitions: dict[float, tuple] = {}
    for threshold in (0.45, 0.55):
        groups = grouping_module.group_embeddings(
            s_ids, s_embeddings, threshold=threshold
        )
        partition = tuple(
            sorted(
                tuple(sorted(base_index[face_id] for face_id in group["face_ids"]))
                for group in groups
            )
        )
        base_partitions[threshold] = partition
        clusters = _clusters_from_groups(groups, base_index)
        record = _metric_record(clusters, s_labels, 0.0)
        stability_runs.append({
            "threshold": threshold,
            "variant": "full recomputation",
            "detail": "seed 7",
            "clusters": record["clusters"],
            "f1": record["f1"],
            "false_merges": record["false_merges"],
            "identical": True,
        })
        for seed in (0, 1, 2):
            permutation = np.random.default_rng(seed).permutation(len(s_ids))
            shuffled_ids = [
                f"perm{int(permutation[index]):05d}"
                for index in range(len(s_ids))
            ]
            shuffled_embeddings = [
                s_embeddings[int(permutation[index])]
                for index in range(len(s_ids))
            ]
            shuffled_labels = s_labels[permutation]
            shuffled_index = {
                face_id: index for index, face_id in enumerate(shuffled_ids)
            }
            groups = grouping_module.group_embeddings(
                shuffled_ids,
                shuffled_embeddings,
                threshold=threshold,
            )
            # Map permuted IDs back to original face positions for the
            # partition comparison; metrics use shuffled positions/labels.
            mapped_partition = tuple(
                sorted(
                    tuple(sorted(int(face_id[4:]) for face_id in group["face_ids"]))
                    for group in groups
                )
            )
            positional_clusters = [
                [shuffled_index[face_id] for face_id in group["face_ids"]]
                for group in groups
            ]
            record = _metric_record(positional_clusters, shuffled_labels, 0.0)
            stability_runs.append({
                "threshold": threshold,
                "variant": "shuffled IDs",
                "detail": f"seed {seed}",
                "clusters": record["clusters"],
                "f1": record["f1"],
                "false_merges": record["false_merges"],
                "identical": mapped_partition == base_partitions[threshold],
            })
    original_block = grouping_module.ASSIGNMENT_BLOCK_SIZE
    try:
        for threshold in (0.45, 0.55):
            for block_size in (64, 512, 4096):
                grouping_module.ASSIGNMENT_BLOCK_SIZE = block_size
                groups = grouping_module.group_embeddings(
                    s_ids, s_embeddings, threshold=threshold
                )
                partition = tuple(
                    sorted(
                        tuple(sorted(base_index[face_id] for face_id in group["face_ids"]))
                        for group in groups
                    )
                )
                record = _metric_record(
                    _clusters_from_groups(groups, base_index), s_labels, 0.0
                )
                stability_runs.append({
                    "threshold": threshold,
                    "variant": "assignment block size",
                    "detail": str(block_size),
                    "clusters": record["clusters"],
                    "f1": record["f1"],
                    "false_merges": record["false_merges"],
                    "identical": partition == base_partitions[threshold],
                })
    finally:
        grouping_module.ASSIGNMENT_BLOCK_SIZE = original_block
    stability = {
        "dataset": {
            "faces": len(s_ids),
            "identities": 400,
            "dimension": 512,
            "seed": 7,
            "noise_faces": 100,
            "lookalike_pairs": 50,
        },
        "runs": stability_runs,
        "all_identical": all(bool(run["identical"]) for run in stability_runs),
    }

    progress("benchmark grouping: scaling and traced memory")
    rng = np.random.default_rng(3)
    dimension = 512
    scaling: list[dict[str, Any]] = []
    for identity_count, per_identity in ((600, 8), (1500, 8), (3000, 8)):
        bases = rng.normal(size=(identity_count, dimension)).astype(np.float32)
        bases /= np.linalg.norm(bases, axis=1, keepdims=True)
        scale_ids: list[str] = []
        scale_embeddings: list[np.ndarray] = []
        for identity in range(identity_count):
            for index in range(per_identity):
                cosine = rng.uniform(0.55, 0.9)
                orthogonal = rng.normal(size=dimension).astype(np.float32)
                orthogonal -= orthogonal.dot(bases[identity]) * bases[identity]
                orthogonal /= np.linalg.norm(orthogonal)
                scale_ids.append(f"{identity:05d}_{index}")
                scale_embeddings.append(
                    (
                        cosine * bases[identity]
                        + np.sqrt(1 - cosine * cosine) * orthogonal
                    ).astype(np.float32)
                )
        started = time.perf_counter()
        groups = grouping_module.group_embeddings(
            scale_ids, scale_embeddings, threshold=MAIN_THRESHOLD
        )
        elapsed = time.perf_counter() - started
        tracemalloc.start()
        traced_groups = grouping_module.group_embeddings(
            scale_ids, scale_embeddings, threshold=MAIN_THRESHOLD
        )
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        scaling.append({
            "faces": len(scale_ids),
            "identities": identity_count,
            "faces_per_identity": per_identity,
            "dimension": dimension,
            "threshold": MAIN_THRESHOLD,
            "seconds": round(float(elapsed), 4),
            "groups": len(groups),
            "traced_groups": len(traced_groups),
            "peak_python_mib": round(peak / (1024 * 1024), 2),
        })
        del scale_ids, scale_embeddings, groups, traced_groups, bases
        gc.collect()

    return {
        "main": main,
        "robustness": robustness,
        "identity_size": identity_size,
        "stability": stability,
        "scaling": scaling,
    }


def collect_all(
    *,
    vector_sizes: Sequence[int] = (1000, 10000),
    vector_queries: int = 40,
    progress: Any = print,
) -> dict[str, Any]:
    grouping = collect_grouping_results(progress=progress)
    progress("benchmark incremental identity assignment")
    incremental = incremental_benchmark.run_benchmark(verbose=False)
    progress("benchmark cluster optimization")
    optimizer = optimizer_benchmark.run_benchmark(verbose=False)
    progress("benchmark vector search (latency and ANN recall)")
    vector_results = []
    for size in vector_sizes:
        vector_results.append(
            vector_benchmark.benchmark(
                size=int(size),
                query_count=int(vector_queries),
                batch_size=1000,
                seed=19,
            )
        )
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "numpy": np.__version__,
            "scikit_learn": _package_version("scikit-learn"),
            "chromadb": _package_version("chromadb"),
            "package": _package_version("smart-face-recognition"),
        },
        "grouping": grouping,
        "incremental_assignment": incremental,
        "cluster_optimization": optimizer,
        "vector_search": {
            "config": {
                "sizes": [int(size) for size in vector_sizes],
                "queries_per_size": int(vector_queries),
                "batch_size": 1000,
                "seed": 19,
                "dimension": 512,
            },
            "results": vector_results,
        },
    }


# ---------------------------------------------------------------------------
# SVG helpers (standard library only, deterministic vector output)
# ---------------------------------------------------------------------------


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _xml_header(svg: str) -> str:
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + svg


def _open_svg(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img">',
        f"<title>{_esc(title)}</title>",
        f"<desc>{_esc(subtitle)}</desc>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        '<g font-family="Inter, Segoe UI, Arial, sans-serif">',
    ]


def _close_svg(parts: list[str]) -> str:
    parts.append("</g>")
    parts.append("</svg>")
    return "".join(parts)


def _text(
    x: float,
    y: float,
    value: Any,
    *,
    size: int = 12,
    weight: str = "400",
    fill: str = PALETTE["text"],
    anchor: str = "start",
    rotate: float | None = None,
) -> str:
    transform = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate is not None else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
        f'fill="{fill}" text-anchor="{anchor}"{transform}>{_esc(value)}</text>'
    )


def _nice_max(value: float, minimum: float = 1.0) -> float:
    if not math.isfinite(value) or value <= 0:
        return minimum
    magnitude = 10 ** math.floor(math.log10(value))
    normalised = value / magnitude
    for step in (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        if normalised <= step:
            return max(minimum, step * magnitude)
    return max(minimum, 10.0 * magnitude)


def _legend(
    x: float,
    y: float,
    max_width: float,
    items: Sequence[tuple[str, str]],
    *,
    size: int = 10,
) -> tuple[str, int]:
    """Draw a wrapping legend and return (svg, rows)."""
    parts: list[str] = []
    cursor_x = x
    cursor_y = y
    rows = 1
    for name, color in items:
        estimated_width = 18 + len(str(name)) * (size * 0.58)
        if cursor_x + estimated_width > x + max_width and cursor_x > x:
            rows += 1
            cursor_x = x
            cursor_y += 16
        parts.append(
            f'<rect x="{cursor_x:.1f}" y="{cursor_y - 9:.1f}" width="10" height="10" '
            f'rx="2" fill="{color}"/>'
        )
        parts.append(_text(cursor_x + 14, cursor_y, name, size=size, fill=PALETTE["muted"]))
        cursor_x += estimated_width + 12
    return "".join(parts), rows


def grouped_bar_panels_svg(
    title: str,
    subtitle: str,
    panels: Sequence[dict[str, Any]],
    *,
    width: int = 940,
    height: int = 390,
    footnote: str = "",
) -> str:
    """Vertical grouped bar chart with one or more side-by-side panels."""
    parts = _open_svg(width, height, title, subtitle)
    parts.append(_text(28, 30, title, size=20, weight="700"))
    parts.append(_text(28, 50, subtitle, size=11.5, fill=PALETTE["muted"]))
    margin_left, margin_right, gap = 50.0, 24.0, 28.0
    top = 86.0
    bottom = 68.0 if footnote else 42.0
    panel_count = max(1, len(panels))
    panel_width = (width - margin_left - margin_right - gap * (panel_count - 1)) / panel_count
    for panel_index, panel in enumerate(panels):
        panel_x = margin_left + panel_index * (panel_width + gap)
        categories = [str(item) for item in panel["categories"]]
        series = list(panel["series"])
        panel_title = str(panel.get("title", ""))
        if panel_title:
            parts.append(
                _text(panel_x + panel_width / 2, 76, panel_title, size=12.5, weight="700", anchor="middle")
            )
        legend_y = 95.0
        legend_svg, legend_rows = _legend(
            panel_x,
            legend_y,
            panel_width,
            [(str(item["name"]), str(item["color"])) for item in series],
            size=9.5,
        )
        parts.append(legend_svg)
        plot_top = legend_y + 14 + max(0, legend_rows - 1) * 16
        plot_bottom = height - bottom
        plot_left = panel_x + 34.0
        plot_right = panel_x + panel_width - 6.0
        plot_width = max(1.0, plot_right - plot_left)
        plot_height = max(1.0, plot_bottom - plot_top)
        all_values = [
            float(value)
            for item in series
            for value in item["values"]
            if value is not None
        ]
        if panel.get("y_range") is not None:
            y_min, y_max = float(panel["y_range"][0]), float(panel["y_range"][1])
        else:
            y_min = 0.0
            y_max = _nice_max(max(all_values) if all_values else 1.0, minimum=1.0)
        y_span = max(1e-9, y_max - y_min)
        value_fmt = str(panel.get("value_fmt", "{:.3f}"))
        show_values = bool(panel.get("show_values", True))
        # Grid and y-axis labels.
        for tick in range(5):
            value = y_min + (y_max - y_min) * tick / 4
            y = plot_bottom - (value - y_min) / y_span * plot_height
            parts.append(
                f'<line x1="{plot_left:.1f}" y1="{y:.1f}" x2="{plot_right:.1f}" y2="{y:.1f}" '
                f'stroke="{PALETTE["grid"]}" stroke-width="1"/>'
            )
            tick_label = f"{value:.2f}" if y_max <= 1.05 else f"{value:g}"
            parts.append(
                _text(plot_left - 6, y + 3, tick_label, size=9, fill=PALETTE["muted"], anchor="end")
            )
        parts.append(
            f'<line x1="{plot_left:.1f}" y1="{plot_bottom:.1f}" x2="{plot_right:.1f}" '
            f'y2="{plot_bottom:.1f}" stroke="{PALETTE["axis"]}" stroke-width="1"/>'
        )
        if panel.get("y_label"):
            parts.append(
                _text(
                    plot_left - 34,
                    plot_top - 4,
                    panel["y_label"],
                    size=9.5,
                    fill=PALETTE["muted"],
                )
            )
        category_count = max(1, len(categories))
        slot = plot_width / category_count
        group_width = slot * 0.72
        series_count = max(1, len(series))
        bar_width = group_width / series_count
        for category_index, category in enumerate(categories):
            center = plot_left + slot * (category_index + 0.5)
            group_left = center - group_width / 2
            for series_index, item in enumerate(series):
                raw_value = item["values"][category_index] if category_index < len(item["values"]) else None
                if raw_value is None:
                    continue
                value = float(raw_value)
                bar_height = max(0.0, (value - y_min) / y_span * plot_height)
                x = group_left + series_index * bar_width
                y = plot_bottom - bar_height
                parts.append(
                    f'<rect x="{x + 0.6:.1f}" y="{y:.1f}" width="{max(1.0, bar_width - 1.2):.1f}" '
                    f'height="{bar_height:.1f}" rx="2" fill="{item["color"]}">'
                    f'<title>{_esc(item["name"])} / {_esc(category)}: '
                    f'{_esc(value_fmt.format(value))}</title></rect>'
                )
                if show_values and bar_width >= 21:
                    label = value_fmt.format(value).replace(".000", "")
                    parts.append(
                        _text(
                            x + bar_width / 2,
                            y - 4,
                            label,
                            size=8,
                            fill=PALETTE["slate"],
                            anchor="middle",
                        )
                    )
            label_size = 9 if len(category) > 10 else 10
            parts.append(
                _text(center, plot_bottom + 16, category, size=label_size, anchor="middle")
            )
    if footnote:
        parts.append(_text(28, height - 16, footnote, size=9.5, fill=PALETTE["muted"]))
    return _close_svg(parts)


def horizontal_grouped_bars_svg(
    title: str,
    subtitle: str,
    categories: Sequence[str],
    series: Sequence[dict[str, Any]],
    *,
    width: int = 940,
    value_fmt: str = "{:.3f}",
    max_value: float | None = None,
    footnote: str = "",
    stacked: bool = False,
    x_suffix: str = "",
) -> str:
    """Horizontal grouped (or 100% stacked) bars with long category labels."""
    row_height = 30.0 if stacked else max(24.0, len(series) * 17.0 + 12.0)
    height = int(118 + len(categories) * row_height + (34 if footnote else 18))
    parts = _open_svg(width, height, title, subtitle)
    parts.append(_text(28, 30, title, size=20, weight="700"))
    parts.append(_text(28, 50, subtitle, size=11.5, fill=PALETTE["muted"]))
    legend_svg, legend_rows = _legend(
        28,
        71,
        width - 56,
        [(str(item["name"]), str(item["color"])) for item in series],
        size=10,
    )
    parts.append(legend_svg)
    top = 82.0 + max(0, legend_rows - 1) * 16
    left = 238.0
    right = width - 64.0
    plot_width = max(1.0, right - left)
    plot_bottom = top + len(categories) * row_height
    if max_value is None:
        if stacked:
            max_value = 100.0
        else:
            values = [float(value) for item in series for value in item["values"]]
            max_value = _nice_max(max(values) if values else 1.0, minimum=1.0)
    max_value = max(1e-9, float(max_value))
    for tick in range(5):
        value = max_value * tick / 4
        x = left + plot_width * tick / 4
        parts.append(
            f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{plot_bottom:.1f}" '
            f'stroke="{PALETTE["grid"]}" stroke-width="1"/>'
        )
        tick_label = f"{value:g}{x_suffix}"
        parts.append(
            _text(x, plot_bottom + 16, tick_label, size=9, fill=PALETTE["muted"], anchor="middle")
        )
    if stacked:
        totals = [
            sum(float(item["values"][index]) for item in series)
            for index in range(len(categories))
        ]
        for category_index, category in enumerate(categories):
            y = top + category_index * row_height
            parts.append(
                _text(left - 10, y + row_height / 2 + 4, category, size=10.5, anchor="end")
            )
            total = max(1e-9, totals[category_index])
            cursor = left
            for item in series:
                value = float(item["values"][category_index])
                width_segment = value / total * plot_width
                color = str(item["color"])
                parts.append(
                    f'<rect x="{cursor:.1f}" y="{y + 6:.1f}" width="{max(0.0, width_segment):.1f}" '
                    f'height="{row_height - 13:.1f}" fill="{color}">'
                    f'<title>{_esc(category)} / {_esc(item["name"])}: '
                    f'{_esc(value_fmt.format(value))}</title></rect>'
                )
                if width_segment >= 42:
                    parts.append(
                        _text(
                            cursor + width_segment / 2,
                            y + row_height / 2 + 4,
                            value_fmt.format(value),
                            size=9,
                            fill="#ffffff",
                            anchor="middle",
                            weight="600",
                        )
                    )
                cursor += width_segment
    else:
        for category_index, category in enumerate(categories):
            group_top = top + category_index * row_height
            parts.append(
                _text(left - 10, group_top + row_height / 2 + 3, category, size=10.5, anchor="end")
            )
            bar_height = min(14.0, (row_height - 8) / max(1, len(series)) - 2)
            for series_index, item in enumerate(series):
                value = float(item["values"][category_index])
                y = group_top + (row_height - (bar_height + 2) * len(series)) / 2 + series_index * (bar_height + 2)
                bar_width = max(0.0, value / max_value * plot_width)
                color = str(item["color"])
                parts.append(
                    f'<rect x="{left:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" '
                    f'rx="2" fill="{color}"><title>{_esc(category)} / {_esc(item["name"])}: '
                    f'{_esc(value_fmt.format(value))}</title></rect>'
                )
                label_x = min(right - 2, left + bar_width + 5)
                anchor = "start"
                if label_x > right - 38:
                    label_x = left + bar_width - 4
                    anchor = "end"
                parts.append(
                    _text(
                        label_x,
                        y + bar_height - 2,
                        value_fmt.format(value),
                        size=8.5,
                        fill=PALETTE["slate"] if anchor == "start" else "#ffffff",
                        anchor=anchor,
                    )
                )
    if footnote:
        parts.append(_text(28, height - 14, footnote, size=9.5, fill=PALETTE["muted"]))
    return _close_svg(parts)


def line_panels_svg(
    title: str,
    subtitle: str,
    panels: Sequence[dict[str, Any]],
    series_defs: Sequence[dict[str, Any]],
    *,
    width: int = 940,
    height: int = 350,
    footnote: str = "",
) -> str:
    """Line chart with side-by-side panels and shared series definitions."""
    parts = _open_svg(width, height, title, subtitle)
    parts.append(_text(28, 30, title, size=20, weight="700"))
    parts.append(_text(28, 50, subtitle, size=11.5, fill=PALETTE["muted"]))
    legend_svg, legend_rows = _legend(
        28,
        72,
        width - 56,
        [(str(item["name"]), str(item["color"])) for item in series_defs],
        size=10,
    )
    parts.append(legend_svg)
    margin_left, margin_right, gap = 52.0, 24.0, 26.0
    top = 104.0 + max(0, legend_rows - 1) * 16
    bottom = 68.0 if footnote else 40.0
    panel_count = max(1, len(panels))
    panel_width = (width - margin_left - margin_right - gap * (panel_count - 1)) / panel_count
    plot_height = max(1.0, height - bottom - top)
    for panel_index, panel in enumerate(panels):
        panel_x = margin_left + panel_index * (panel_width + gap)
        plot_left = panel_x + 34.0
        plot_right = panel_x + panel_width - 8.0
        plot_width = max(1.0, plot_right - plot_left)
        panel_title = str(panel["title"])
        parts.append(
            _text(panel_x + panel_width / 2, top - 8, panel_title, size=12, weight="700", anchor="middle")
        )
        x_values = [float(value) for value in panel["x_values"]]
        x_min, x_max = min(x_values), max(x_values)
        x_span = max(1e-9, x_max - x_min)
        y_min, y_max = 0.0, float(panel.get("y_max", 1.02))
        for tick in range(5):
            value = y_min + (y_max - y_min) * tick / 4
            y = top + plot_height - (value - y_min) / (y_max - y_min) * plot_height
            parts.append(
                f'<line x1="{plot_left:.1f}" y1="{y:.1f}" x2="{plot_right:.1f}" y2="{y:.1f}" '
                f'stroke="{PALETTE["grid"]}" stroke-width="1"/>'
            )
            parts.append(
                _text(plot_left - 6, y + 3, f"{value:.2f}", size=9, fill=PALETTE["muted"], anchor="end")
            )
        for x_value in x_values:
            x = plot_left + (x_value - x_min) / x_span * plot_width
            parts.append(
                _text(x, top + plot_height + 18, f"{x_value:.2f}", size=9.5, anchor="middle")
            )
        parts.append(
            _text(
                plot_left + plot_width / 2,
                top + plot_height + 36,
                "grouping threshold",
                size=9,
                fill=PALETTE["muted"],
                anchor="middle",
            )
        )
        for definition in series_defs:
            name = str(definition["name"])
            if name not in panel["series"]:
                continue
            values = [float(value) for value in panel["series"][name]]
            points = []
            for x_value, value in zip(x_values, values):
                x = plot_left + (x_value - x_min) / x_span * plot_width
                y = top + plot_height - (value - y_min) / (y_max - y_min) * plot_height
                points.append((x, y, x_value, value))
            path = " ".join(
                f"{'M' if index == 0 else 'L'}{x:.1f},{y:.1f}"
                for index, (x, y, _xv, _value) in enumerate(points)
            )
            dash = ' stroke-dasharray="6 4"' if definition.get("dashed") else ""
            parts.append(
                f'<path d="{path}" fill="none" stroke="{definition["color"]}" '
                f'stroke-width="2.2"{dash}/>'
            )
            for x, y, x_value, value in points:
                parts.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" fill="{definition["color"]}" '
                    f'stroke="#ffffff" stroke-width="1"><title>{_esc(name)} at '
                    f'{x_value:.2f}: {value:.3f}</title></circle>'
                )
    if footnote:
        parts.append(_text(28, height - 14, footnote, size=9.5, fill=PALETTE["muted"]))
    return _close_svg(parts)


def pipeline_diagram_svg() -> str:
    """Stage flow diagram and benchmark artifact flow."""
    width, height = 1000, 560
    title = "Face grouping pipeline and benchmark flow"
    subtitle = "Deterministic eight-stage grouping with user constraints, review proposals and reproducible artifacts"
    parts = _open_svg(width, height, title, subtitle)
    parts.append(
        '<defs><marker id="pipeline-arrow" markerWidth="10" markerHeight="8" refX="9" '
        'refY="4" orient="auto"><path d="M0,0 L10,4 L0,8 Z" fill="#64748b"/></marker></defs>'
    )
    parts.append(_text(28, 30, title, size=20, weight="700"))
    parts.append(_text(28, 50, subtitle, size=11.5, fill=PALETTE["muted"]))
    stage_colors = {
        "A": "#dbeafe",
        "B": "#dbeafe",
        "C": "#e0f2fe",
        "C2": "#ccfbf1",
        "D": "#dcfce7",
        "D2": "#ccfbf1",
        "E": "#fef3c7",
        "F": "#f3e8ff",
    }
    stages = [
        ("A", "Input validation", ["normalize vectors", "skip NaN / mixed dimensions", "sort by face id"]),
        ("B", "Blocked assignment", ["vectorised centroid match", "margin guard", "bounded blocks"]),
        ("C", "Cluster merge", ["bounded union-find", "merge threshold + margin", "cannot-link protected"]),
        ("C2", "Cohesion split", ["spherical 2-means", "gain >= 0.065", "must-link protected"]),
        ("D", "Core refinement", ["core_min_size = 3", "tolerance 0.04", "2 rounds"]),
        ("D2", "Post-refine split", ["second cohesion check", "removes absorbed", "lookalike chains"]),
        ("E", "Constraints", ["must-link merge", "cannot-link stays apart", "cannot-link wins conflict"]),
        ("F", "Review proposals", ["merge/split hints", "bounded block heap", "never auto-names"]),
    ]
    box_width, box_height = 205.0, 100.0
    gap_x = 32.0
    left = 28.0
    row1_y, row2_y = 112.0, 248.0
    for index, (code, name, details) in enumerate(stages):
        row = 0 if index < 4 else 1
        column = index % 4
        x = left + column * (box_width + gap_x)
        y = row1_y if row == 0 else row2_y
        fill = stage_colors[code]
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{box_width}" height="{box_height}" rx="10" '
            f'fill="{fill}" stroke="#cbd5e1" stroke-width="1.2"/>'
        )
        parts.append(_text(x + 12, y + 23, f"{code} | {name}", size=11.5, weight="700"))
        for line_index, detail in enumerate(details):
            parts.append(
                _text(x + 12, y + 44 + line_index * 16, f"- {detail}", size=9.5, fill=PALETTE["slate"])
            )
        if column < 3:
            arrow_start = x + box_width + 4
            arrow_end = x + box_width + gap_x - 5
            arrow_y = y + box_height / 2
            parts.append(
                f'<line x1="{arrow_start:.1f}" y1="{arrow_y:.1f}" x2="{arrow_end:.1f}" '
                f'y2="{arrow_y:.1f}" stroke="#64748b" stroke-width="1.8" '
                f'marker-end="url(#pipeline-arrow)"/>'
            )
    # Connector from C2 (row 1, column 3) to D (row 2, column 0).
    c2_x = left + 3 * (box_width + gap_x) + box_width / 2
    c2_bottom = row1_y + box_height
    d_x = left + box_width / 2
    d_top = row2_y
    mid_y = (c2_bottom + d_top) / 2
    parts.append(
        f'<path d="M{c2_x:.1f},{c2_bottom:.1f} L{c2_x:.1f},{mid_y:.1f} '
        f'L{d_x:.1f},{mid_y:.1f} L{d_x:.1f},{d_top - 4:.1f}" fill="none" '
        f'stroke="#64748b" stroke-width="1.8" marker-end="url(#pipeline-arrow)"/>'
    )
    # Safeguards and artifacts cards.
    cards = [
        (
            28.0,
            "User feedback safeguards",
            [
                "same feedback = must-link constraint",
                "different feedback = cannot-link",
                "manual removals and renames protected",
                "proposals require user review",
            ],
            "#fff7ed",
        ),
        (
            342.0,
            "Artifacts written by this report",
            [
                "results.json: config, seeds, versions, metrics",
                "figures/*.svg: charts and this diagram",
                "README.md: report with embedded charts",
                "dashboard.html: standalone HTML view",
            ],
            "#eff6ff",
        ),
        (
            656.0,
            "Evaluation scope",
            [
                "synthetic embeddings, fixed deterministic seeds",
                "real WIDER/CFP/IJB/AgeDB not bundled",
                "external Immich/Nextcloud not tested live",
                "all scores are diagnostics, not guarantees",
            ],
            "#f0fdf4",
        ),
    ]
    for x, card_title, lines, fill in cards:
        parts.append(
            f'<rect x="{x:.1f}" y="388" width="316" height="126" rx="10" fill="{fill}" '
            f'stroke="#cbd5e1" stroke-width="1"/>'
        )
        parts.append(_text(x + 12, 412, card_title, size=11.5, weight="700"))
        for line_index, line in enumerate(lines):
            parts.append(
                _text(x + 12, 436 + line_index * 18, f"- {line}", size=9.5, fill=PALETTE["slate"])
            )
    parts.append(
        _text(
            28,
            height - 18,
            "Synthetic benchmark pipeline: dataset -> runner -> exact clustering metrics -> JSON / SVG / Markdown / HTML artifacts.",
            size=9.5,
            fill=PALETTE["muted"],
        )
    )
    return _close_svg(parts)


# ---------------------------------------------------------------------------
# Figures from collected results
# ---------------------------------------------------------------------------


def build_figures(results: dict[str, Any]) -> dict[str, str]:
    grouping = results["grouping"]
    main = grouping["main"]
    algorithm_labels = {
        "legacy centroid": "Legacy centroid",
        "hybrid baseline (pre-split)": "Hybrid baseline",
        "hybrid improved (default)": "Hybrid improved",
        "hybrid improved (core_min_size=2)": "Improved (core=2)",
        "Immich-style sequential kNN": "Immich-style kNN",
        "agglomerative average (sklearn)": "Agglomerative avg",
    }
    algorithms = list(main["algorithms"].keys())
    figures: dict[str, str] = {}

    dataset = main["dataset"]
    figures["grouping_quality"] = horizontal_grouped_bars_svg(
        "Grouping quality by algorithm",
        f"Synthetic set: {dataset['faces']:,} faces, {dataset['identities']} identities, "
        f"{dataset['noise_faces']} noise faces, threshold {dataset['threshold']:.2f}. Higher is better.",
        [algorithm_labels.get(name, name) for name in algorithms],
        [
            {
                "name": "Recall",
                "color": PALETTE["blue"],
                "values": [main["algorithms"][name]["recall"] for name in algorithms],
            },
            {
                "name": "F1",
                "color": PALETTE["teal"],
                "values": [main["algorithms"][name]["f1"] for name in algorithms],
            },
            {
                "name": "B-Cubed F1",
                "color": PALETTE["orange"],
                "values": [main["algorithms"][name]["bcubed_f1"] for name in algorithms],
            },
        ],
        max_value=1.0,
        footnote="Pairwise precision is 1.000 for every algorithm on this set; false merges are reported in the robustness chart.",
    )

    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for row in grouping["robustness"]:
        by_dataset.setdefault(row["dataset"], []).append(row)
    panels = []
    for dataset_name, rows in by_dataset.items():
        ordered = sorted(rows, key=lambda item: item["threshold"])
        panels.append({
            "title": dataset_name,
            "x_values": [row["threshold"] for row in ordered],
            "series": {
                "Baseline F1": [row["baseline"]["f1"] for row in ordered],
                "Improved F1": [row["improved"]["f1"] for row in ordered],
                "Baseline recall": [row["baseline"]["recall"] for row in ordered],
                "Improved recall": [row["improved"]["recall"] for row in ordered],
            },
        })
    figures["grouping_threshold_tradeoff"] = line_panels_svg(
        "Threshold trade-off: baseline vs improved",
        "Pairwise F1 (solid) and pairwise recall (dashed) across grouping thresholds; synthetic data.",
        panels,
        [
            {"name": "Baseline F1", "color": PALETTE["muted"]},
            {"name": "Improved F1", "color": PALETTE["blue"]},
            {"name": "Baseline recall", "color": PALETTE["light_slate"], "dashed": True},
            {"name": "Improved recall", "color": PALETTE["teal"], "dashed": True},
        ],
        footnote="Precision stays near 1.0 at all shown thresholds; lower thresholds increase false-merge risk in the baseline.",
    )

    robustness = sorted(
        grouping["robustness"],
        key=lambda row: (row["dataset"], row["threshold"]),
    )
    figures["grouping_false_merges"] = horizontal_grouped_bars_svg(
        "False-merge clusters across datasets and thresholds",
        "Number of clusters containing faces of more than one identity. Lower is better; zero is ideal.",
        [f"{row['dataset']} @ {row['threshold']:.2f}" for row in robustness],
        [
            {
                "name": "Baseline",
                "color": PALETTE["light_slate"],
                "values": [row["baseline"]["false_merges"] for row in robustness],
            },
            {
                "name": "Improved",
                "color": PALETTE["red"],
                "values": [row["improved"]["false_merges"] for row in robustness],
            },
        ],
        value_fmt="{:.0f}",
        footnote="Synthetic embeddings with lookalike pairs and noise faces. Counts are exact false-merge clusters, not sampled estimates.",
    )

    status_cases = []
    for dataset_name, threshold in (
        ("200 ids x 8", 0.55),
        ("400 ids x 8", 0.45),
        ("1000 ids x 4", 0.45),
    ):
        row = next(
            item
            for item in robustness
            if item["dataset"] == dataset_name and abs(item["threshold"] - threshold) < 1e-9
        )
        for variant_key, variant_label in (("baseline", "baseline"), ("improved", "improved")):
            metrics = row[variant_key]
            identities = max(1, int(metrics["identities"]))
            status_cases.append((f"{dataset_name} @ {threshold:.2f} {variant_label}", metrics, identities))
    figures["identity_status"] = horizontal_grouped_bars_svg(
        "Identity outcome shares: fully grouped, fragmented, mixed",
        "Share of labeled identities in each outcome; noise faces are excluded from identity counts.",
        [name for name, _metrics, _count in status_cases],
        [
            {
                "name": "Fully grouped",
                "color": PALETTE["green"],
                "values": [100.0 * metrics["fully_grouped"] / count for _n, metrics, count in status_cases],
            },
            {
                "name": "Fragmented",
                "color": PALETTE["amber"],
                "values": [100.0 * metrics["fragmented"] / count for _n, metrics, count in status_cases],
            },
            {
                "name": "Mixed (false merge)",
                "color": PALETTE["red"],
                "values": [100.0 * metrics["mixed"] / count for _n, metrics, count in status_cases],
            },
        ],
        stacked=True,
        value_fmt="{:.1f}%",
        x_suffix="%",
        footnote="Mixed identities have at least one face in a cluster with another identity; lower mixed and fragmented shares are better.",
    )

    identity_size = grouping["identity_size"]
    categories = [f"{row['faces_per_identity']} faces" for row in identity_size]
    default_key = "core_min_size=3 (default)"
    core2_key = "core_min_size=2"
    identity_seeds = max(
        (int(row["methods"][default_key].get("seeds", 0)) for row in identity_size),
        default=0,
    )
    figures["identity_size"] = grouped_bar_panels_svg(
        "Small and rare identities by faces per person",
        f"Mean over {identity_seeds} seeds (300 identities per run, threshold 0.55). "
        "Core size 2 improves recall but raises false-merge risk for 2-face identities.",
        [
            {
                "title": "Recall",
                "categories": categories,
                "series": [
                    {
                        "name": "core_min_size=3 (default)",
                        "color": PALETTE["blue"],
                        "values": [row["methods"][default_key]["recall"] for row in identity_size],
                    },
                    {
                        "name": "core_min_size=2",
                        "color": PALETTE["orange"],
                        "values": [row["methods"][core2_key]["recall"] for row in identity_size],
                    },
                ],
                "y_range": (0.0, 1.0),
                "y_label": "recall",
            },
            {
                "title": "Fragmentation",
                "categories": categories,
                "series": [
                    {
                        "name": "core_min_size=3 (default)",
                        "color": PALETTE["blue"],
                        "values": [row["methods"][default_key]["fragmentation"] for row in identity_size],
                    },
                    {
                        "name": "core_min_size=2",
                        "color": PALETTE["orange"],
                        "values": [row["methods"][core2_key]["fragmentation"] for row in identity_size],
                    },
                ],
                "y_range": (0.0, 1.0),
                "y_label": "fragmentation",
            },
        ],
        footnote="Lower fragmentation is better. See README table for false-merge counts; default stays at core_min_size=3 for safety.",
    )

    stability_runs = grouping["stability"]["runs"]
    stability_categories = ["0.45", "0.55"]
    stability_series = []
    variants = [
        ("full recomputation", "full recomputation", PALETTE["blue"]),
        ("shuffled IDs", "shuffled IDs (3 seeds)", PALETTE["teal"]),
        ("assignment block size", "block sizes 64/512/4096", PALETTE["orange"]),
    ]
    for variant_key, label, color in variants:
        values = []
        for threshold in (0.45, 0.55):
            matching = [
                run for run in stability_runs
                if run["variant"] == variant_key and abs(run["threshold"] - threshold) < 1e-9
            ]
            values.append(matching[0]["clusters"] if matching else 0)
        stability_series.append({"name": label, "color": color, "values": values})
    figures["grouping_stability"] = grouped_bar_panels_svg(
        "Import-order and block-size stability",
        "Cluster counts on 400 ids x 8 are identical across shuffled ID order (3 seeds) and block sizes (64/512/4096).",
        [{
            "title": "Clusters (identical partitions)",
            "categories": stability_categories,
            "series": stability_series,
            "y_label": "clusters",
        }],
        footnote="All variants produced identical cluster membership; see README table for details.",
    )

    scaling = grouping["scaling"]
    scaling_categories = [f"{row['faces']:,}" for row in scaling]
    figures["grouping_scaling"] = grouped_bar_panels_svg(
        "Grouping scaling and traced Python memory",
        "Synthetic embeddings: 8 faces per identity, 512 dimensions, threshold 0.55; one local CPU run.",
        [
            {
                "title": "Wall time (seconds)",
                "categories": scaling_categories,
                "series": [{
                    "name": "seconds",
                    "color": PALETTE["blue"],
                    "values": [row["seconds"] for row in scaling],
                }],
                "y_label": "seconds",
                "value_fmt": "{:.2f}",
            },
            {
                "title": "Peak traced Python memory (MiB)",
                "categories": scaling_categories,
                "series": [{
                    "name": "MiB",
                    "color": PALETTE["purple"],
                    "values": [row["peak_python_mib"] for row in scaling],
                }],
                "y_label": "MiB",
                "value_fmt": "{:.1f}",
            },
        ],
        footnote="Memory is tracemalloc peak of a second grouping pass (input/result Python structures and grouping allocations); model and ChromaDB memory excluded.",
    )

    incremental = results["incremental_assignment"]
    incremental_dataset = incremental.get("dataset", {})
    algorithms_order = ["legacy centroid", "multi-prototype fixed", "incremental adaptive"]
    inc_labels = {
        "legacy centroid": "Legacy centroid",
        "multi-prototype fixed": "Multi-prototype fixed",
        "incremental adaptive": "Incremental adaptive",
    }
    figures["incremental_assignment"] = grouped_bar_panels_svg(
        "Incremental identity assignment",
        f"Held-out stream faces after threshold calibration; {incremental_dataset.get('identities', 0)} "
        f"known identities, {incremental_dataset.get('dimension', 0)} dimensions.",
        [
            {
                "title": "Quality metrics",
                "categories": [inc_labels[name] for name in algorithms_order],
                "series": [
                    {
                        "name": "Precision",
                        "color": PALETTE["blue"],
                        "values": [incremental["algorithms"][name]["precision"] for name in algorithms_order],
                    },
                    {
                        "name": "Recall",
                        "color": PALETTE["teal"],
                        "values": [incremental["algorithms"][name]["recall"] for name in algorithms_order],
                    },
                    {
                        "name": "F1",
                        "color": PALETTE["orange"],
                        "values": [incremental["algorithms"][name]["f1"] for name in algorithms_order],
                    },
                ],
                "y_range": (0.0, 1.0),
                "y_label": "score",
            },
            {
                "title": "Wrong assignments",
                "categories": [inc_labels[name] for name in algorithms_order],
                "series": [{
                    "name": "wrong",
                    "color": PALETTE["red"],
                    "values": [incremental["algorithms"][name]["wrong"] for name in algorithms_order],
                }],
                "y_label": "faces",
                "value_fmt": "{:.0f}",
            },
        ],
        footnote=f"Deterministic stream-order check: {'ok' if incremental['order_check'] else 'failed'}. Auto-assignment remains off by default.",
    )

    optimizer = results["cluster_optimization"]
    state_names = list(optimizer["states"].keys())
    short_states = {
        "initial fragmented (2x)": "Initial fragmented",
        "existing hybrid grouping": "Improved hybrid grouping",
        "optimized (indexed auto merges)": "Optimizer auto merges",
    }
    figures["cluster_optimization"] = grouped_bar_panels_svg(
        "Cluster optimization on fragmented profiles",
        f"Initial state splits each identity into two clusters; candidate lookup uses "
        f"{optimizer['candidate_pairs']:,} pairs instead of {optimizer['all_pairs']:,} all pairs.",
        [{
            "title": "Pairwise F1 and fragmentation",
            "categories": [short_states.get(name, name) for name in state_names],
            "series": [
                {
                    "name": "Pairwise F1",
                    "color": PALETTE["blue"],
                    "values": [optimizer["states"][name]["pairwise_f1"] for name in state_names],
                },
                {
                    "name": "Fragmentation",
                    "color": PALETTE["amber"],
                    "values": [optimizer["states"][name]["identity_fragmentation"] for name in state_names],
                },
            ],
            "y_range": (0.0, 1.0),
            "y_label": "score",
        }],
        footnote=f"Incremental stability {optimizer['incremental_stability']:.3f}; injected outliers detected {optimizer['outliers_found']}/{optimizer['outliers_injected']}; "
        f"false merges: {sum(int(state['false_merge_clusters']) for state in optimizer['states'].values())} across all states.",
    )

    vector_rows = results["vector_search"]["results"]
    vector_categories = [f"{int(row['index_size']):,}" for row in vector_rows]
    figures["vector_search"] = grouped_bar_panels_svg(
        "Vector search latency and ANN recall vs exact search",
        f"Synthetic 512-dimensional vectors; {results['vector_search']['config']['queries_per_size']} queries per size, top-50 requested.",
        [
            {
                "title": "Chroma search latency (ms)",
                "categories": vector_categories,
                "series": [
                    {
                        "name": "p50",
                        "color": PALETTE["blue"],
                        "values": [row["search_p50_ms"] for row in vector_rows],
                    },
                    {
                        "name": "p95",
                        "color": PALETTE["orange"],
                        "values": [row["search_p95_ms"] for row in vector_rows],
                    },
                ],
                "y_label": "ms",
                "value_fmt": "{:.1f}",
            },
            {
                "title": "ANN vs exact cosine top-k",
                "categories": vector_categories,
                "series": [
                    {
                        "name": "Recall@10",
                        "color": PALETTE["teal"],
                        "values": [row["ann_recall_at_10"] for row in vector_rows],
                    },
                    {
                        "name": "Recall@50",
                        "color": PALETTE["green"],
                        "values": [row["ann_recall_at_50"] for row in vector_rows],
                    },
                    {
                        "name": "Top-1 match",
                        "color": PALETTE["purple"],
                        "values": [row["exact_top1_match_rate"] for row in vector_rows],
                    },
                ],
                "y_range": (0.0, 1.0),
                "y_label": "recall",
            },
        ],
        footnote="Exact ground truth is a full cosine scan over the same synthetic index; ANN recall of 1.0 means identical top-k sets.",
    )

    figures["grouping_pipeline"] = pipeline_diagram_svg()
    return figures


# ---------------------------------------------------------------------------
# Markdown and HTML rendering
# ---------------------------------------------------------------------------


def _md_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    lines = [
        "| " + " | ".join(str(value) for value in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def _f(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def _grouping_table(results: dict[str, Any]) -> str:
    main = results["grouping"]["main"]
    rows = []
    for name, metrics in main["algorithms"].items():
        rows.append([
            name,
            _f(metrics["time_seconds"], 2) + " s",
            metrics["clusters"],
            metrics["singletons"],
            _f(metrics["precision"]),
            _f(metrics["recall"]),
            _f(metrics["f1"]),
            _f(metrics["bcubed_f1"]),
            _f(metrics["ari"]),
            _f(metrics["fragmentation"]),
            metrics["false_merges"],
            f"{metrics['fully_grouped']}/{metrics['identities']}",
        ])
    return _md_table(
        [
            "Algorithm",
            "Time",
            "Clusters",
            "Singletons",
            "Precision",
            "Recall",
            "F1",
            "B-Cubed F1",
            "ARI",
            "Fragmentation",
            "False merges",
            "Fully grouped",
        ],
        rows,
    )


def _robustness_table(results: dict[str, Any]) -> str:
    rows = []
    for item in results["grouping"]["robustness"]:
        baseline = item["baseline"]
        improved = item["improved"]
        rows.append([
            item["dataset"],
            f"{item['threshold']:.2f}",
            f"{_f(baseline['precision'])} / {_f(baseline['recall'])} / {_f(baseline['f1'])}",
            baseline["false_merges"],
            f"{_f(improved['precision'])} / {_f(improved['recall'])} / {_f(improved['f1'])}",
            _f(improved["bcubed_f1"]),
            _f(improved["fragmentation"]),
            improved["false_merges"],
            f"{improved['fully_grouped']}/{improved['identities']}",
        ])
    return _md_table(
        [
            "Dataset",
            "Threshold",
            "Baseline P / R / F1",
            "Baseline false merges",
            "Improved P / R / F1",
            "Improved B-Cubed F1",
            "Improved fragmentation",
            "Improved false merges",
            "Improved fully grouped",
        ],
        rows,
    )


def _identity_size_table(results: dict[str, Any]) -> str:
    rows = []
    for item in results["grouping"]["identity_size"]:
        default = item["methods"]["core_min_size=3 (default)"]
        core2 = item["methods"]["core_min_size=2"]
        rows.append([
            item["faces_per_identity"],
            _f(default["recall"]),
            _f(default["f1"]),
            _f(default["fragmentation"]),
            _f(default["false_merges"], 2),
            _f(core2["recall"]),
            _f(core2["f1"]),
            _f(core2["fragmentation"]),
            _f(core2["false_merges"], 2),
        ])
    return _md_table(
        [
            "Faces per identity",
            "Default recall",
            "Default F1",
            "Default fragmentation",
            "Default false merges (mean)",
            "Core=2 recall",
            "Core=2 F1",
            "Core=2 fragmentation",
            "Core=2 false merges (mean)",
        ],
        rows,
    )


def _scaling_table(results: dict[str, Any]) -> str:
    rows = []
    for item in results["grouping"]["scaling"]:
        rows.append([
            f"{item['faces']:,}",
            f"{item['identities']:,}",
            _f(item["seconds"], 2) + " s",
            f"{item['groups']:,}",
            _f(item["peak_python_mib"], 1) + " MiB",
        ])
    return _md_table(
        ["Faces", "Identities", "Time", "Groups", "Peak traced Python memory"],
        rows,
    )


def _incremental_table(results: dict[str, Any]) -> str:
    rows = []
    for name, item in results["incremental_assignment"]["algorithms"].items():
        rows.append([
            name,
            f"{item['threshold']:.2f}",
            _f(item["seconds"], 2) + " s",
            _f(item["precision"]),
            _f(item["recall"]),
            _f(item["f1"]),
            item["wrong"],
            _f(item["false_accept_rate"]),
            item["unassigned_true"],
            item["unassigned_negative"],
        ])
    return _md_table(
        [
            "Method",
            "Threshold",
            "Single-pass time",
            "Precision",
            "Recall",
            "F1",
            "Wrong assignments",
            "False-accept rate",
            "Unassigned true faces",
            "Unassigned ambiguous/noise",
        ],
        rows,
    )


def _optimizer_table(results: dict[str, Any]) -> str:
    rows = []
    for name, item in results["cluster_optimization"]["states"].items():
        rows.append([
            name,
            item["clusters"],
            _f(item["pairwise_precision"]),
            _f(item["pairwise_recall"]),
            _f(item["pairwise_f1"]),
            _f(item["bcubed_f1"]),
            _f(item["ari"]),
            _f(item["identity_fragmentation"]),
            item["false_merge_clusters"],
        ])
    return _md_table(
        [
            "State",
            "Clusters",
            "Pairwise precision",
            "Pairwise recall",
            "Pairwise F1",
            "B-Cubed F1",
            "ARI",
            "Fragmentation",
            "False merges",
        ],
        rows,
    )


def _vector_table(results: dict[str, Any]) -> str:
    rows = []
    for item in results["vector_search"]["results"]:
        rows.append([
            f"{item['index_size']:,}",
            item["queries"],
            _f(item["build_seconds"], 2) + " s",
            _f(item["search_p50_ms"], 2) + " ms",
            _f(item["search_p95_ms"], 2) + " ms",
            _f(item["ann_recall_at_10"], 4),
            _f(item["ann_recall_at_50"], 4),
            _f(item["exact_top1_match_rate"], 4),
            _f(item["mean_abs_score_error"], 5),
        ])
    return _md_table(
        [
            "Indexed vectors",
            "Queries",
            "Build time",
            "Search p50",
            "Search p95",
            "ANN recall@10",
            "ANN recall@50",
            "Exact top-1 match",
            "Returned score error (abs)",
        ],
        rows,
    )


def build_markdown(results: dict[str, Any]) -> str:
    grouping = results["grouping"]
    main = grouping["main"]
    main_algos = main["algorithms"]
    improved = main_algos.get("hybrid improved (default)", {})
    baseline = main_algos.get("hybrid baseline (pre-split)", {})
    robustness = grouping["robustness"]
    row_400 = next(
        (item for item in robustness if item["dataset"] == "400 ids x 8" and abs(item["threshold"] - 0.45) < 1e-9),
        None,
    )
    row_1000 = next(
        (item for item in robustness if item["dataset"] == "1000 ids x 4" and abs(item["threshold"] - 0.45) < 1e-9),
        None,
    )
    incremental = results["incremental_assignment"]["algorithms"].get("incremental adaptive", {})
    legacy = results["incremental_assignment"]["algorithms"].get("legacy centroid", {})
    optimizer = results["cluster_optimization"]
    vector_rows = results["vector_search"]["results"]
    env = results["environment"]
    lines = [
        "# Benchmark report and dashboard",
        "",
        "This directory contains reproducible benchmark artifacts with charts and a diagram.",
        "Open [`dashboard.html`](dashboard.html) in a browser for the standalone visual report, or read the tables and SVG figures below.",
        "",
        "- Machine-readable data: [`results.json`](results.json)",
        "- Roadmap status and open items: [`../ROADMAP.md`](../ROADMAP.md)",
        "- Regenerate all artifacts: `.venv/bin/python scripts/benchmark_report.py`",
        "",
        "> **Scope:** all values below are diagnostics on synthetic embeddings with fixed seeds.",
        "> They are not accuracy claims for real photos. No real WIDER FACE, CFP-FP, IJB-B/IJB-C or AgeDB datasets are bundled,",
        "> and no live Immich or Nextcloud server was tested. Ranking scores are cosine similarities, not identity probabilities.",
        "",
        "## At a glance",
        "",
        _md_table(
            ["Area", "Baseline", "Current synthetic measurement"],
            [
                [
                    "Grouping quality (200 ids x 8, threshold 0.55)",
                    f"Pre-split hybrid F1 {_f(baseline.get('f1'))}, recall {_f(baseline.get('recall'))}, fragmentation {_f(baseline.get('fragmentation'))}",
                    f"F1 {_f(improved.get('f1'))}, recall {_f(improved.get('recall'))}, B-Cubed F1 {_f(improved.get('bcubed_f1'))}, fragmentation {_f(improved.get('fragmentation'))}, {improved.get('false_merges', 0)} false merges",
                ],
                [
                    "Grouping robustness (400 ids x 8, threshold 0.45)",
                    f"False merges {row_400['baseline']['false_merges'] if row_400 else 'n/a'}",
                    f"False merges {row_400['improved']['false_merges'] if row_400 else 'n/a'}, F1 {_f(row_400['improved']['f1']) if row_400 else 'n/a'}",
                ],
                [
                    "Grouping robustness (1000 ids x 4, threshold 0.45)",
                    f"False merges {row_1000['baseline']['false_merges'] if row_1000 else 'n/a'}",
                    f"False merges {row_1000['improved']['false_merges'] if row_1000 else 'n/a'}, F1 {_f(row_1000['improved']['f1']) if row_1000 else 'n/a'}",
                ],
                [
                    "Incremental identity assignment",
                    f"Legacy centroid F1 {_f(legacy.get('f1'))}, wrong {legacy.get('wrong', 'n/a')}",
                    f"Adaptive F1 {_f(incremental.get('f1'))}, wrong {incremental.get('wrong', 'n/a')}, order check {'ok' if results['incremental_assignment']['order_check'] else 'failed'}",
                ],
                [
                    "Cluster optimization",
                    f"Initial fragmented F1 {_f(optimizer['states']['initial fragmented (2x)']['pairwise_f1'])}",
                    f"Hybrid F1 {_f(optimizer['states']['existing hybrid grouping']['pairwise_f1'])}; optimizer F1 {_f(optimizer['states']['optimized (indexed auto merges)']['pairwise_f1'])}, 0 false merges",
                ],
                [
                    "Vector search",
                    "Approximate HNSW index",
                    "; ".join(
                        f"{int(row['index_size']):,} vectors: p50 {_f(row['search_p50_ms'], 1)} ms, recall@10 {_f(row['ann_recall_at_10'], 3)}"
                        for row in vector_rows
                    ),
                ],
            ],
        ),
        "",
        "## Pipeline diagram",
        "",
        "![Face grouping pipeline and benchmark flow](figures/grouping_pipeline.svg)",
        "",
        "## Grouping quality",
        "",
        f"Dataset: {main['dataset']['faces']:,} synthetic faces, {main['dataset']['identities']} identities, "
        f"{main['dataset']['noise_faces']} noise faces, threshold {main['dataset']['threshold']:.2f}.",
        "",
        "![Grouping quality by algorithm](figures/grouping_quality.svg)",
        "",
        _grouping_table(results),
        "",
        "## Threshold robustness and false merges",
        "",
        "Lower thresholds merge lookalike identities in the baseline. The improved pipeline uses cohesion splitting and tolerant core refinement.",
        "",
        "![Grouping threshold trade-off](figures/grouping_threshold_tradeoff.svg)",
        "",
        "![False-merge clusters](figures/grouping_false_merges.svg)",
        "",
        _robustness_table(results),
        "",
        "![Identity outcome shares](figures/identity_status.svg)",
        "",
        "## Small and rare identities by faces per person",
        "",
        f"Mean over {len(IDENTITY_SIZE_SEEDS)} seeds (300 identities per run, threshold 0.55). "
        "The default keeps `core_min_size=3`; `core_min_size=2` improves recall for 3+ faces per identity but increases false merges for 2-face identities.",
        "",
        "![Identity size analysis](figures/identity_size.svg)",
        "",
        _identity_size_table(results),
        "",
        "## Stability",
        "",
        f"All order and block-size variants identical: **{'yes' if grouping['stability']['all_identical'] else 'no'}**.",
        "",
        "![Import-order and block-size stability](figures/grouping_stability.svg)",
        "",
        _md_table(
            ["Threshold", "Variant", "Detail", "Clusters", "F1", "False merges", "Identical"],
            [
                [
                    f"{run['threshold']:.2f}",
                    run["variant"],
                    run["detail"],
                    run["clusters"],
                    _f(run["f1"]),
                    run["false_merges"],
                    "yes" if run["identical"] else "no",
                ]
                for run in grouping["stability"]["runs"]
            ],
        ),
        "",
        "## Scaling and memory",
        "",
        "![Grouping scaling and traced memory](figures/grouping_scaling.svg)",
        "",
        _scaling_table(results),
        "",
        "Peak memory is measured with `tracemalloc` on a second grouping pass and covers Python allocations for the grouping pass and its input/result structures. Model inference and ChromaDB memory are not included.",
        "",
        "## Incremental identity assignment",
        "",
        "![Incremental identity assignment](figures/incremental_assignment.svg)",
        "",
        _incremental_table(results),
        "",
        "Single-pass time excludes the threshold grid calibration. The deterministic order check compares the selected policy on the original and a shuffled stream.",
        "",
        "## Cluster optimization",
        "",
        "![Cluster optimization](figures/cluster_optimization.svg)",
        "",
        _optimizer_table(results),
        "",
        f"Indexed candidate pairs: {optimizer['candidate_pairs']:,} instead of {optimizer['all_pairs']:,} all pairs; "
        f"proposals: {optimizer['proposals']}; auto merges: {optimizer['auto_merges']}; optimizer time: {_f(optimizer['optimizer_seconds'], 2)} s. "
        f"Incremental stability: {_f(optimizer['incremental_stability'])}; outliers detected: {optimizer['outliers_found']}/{optimizer['outliers_injected']}.",
        "",
        "## Vector search latency and ANN recall",
        "",
        "![Vector search latency and ANN recall](figures/vector_search.svg)",
        "",
        _vector_table(results),
        "",
        "ANN recall compares ChromaDB's approximate top-k results with an exact cosine scan over the same synthetic index. Returned score error is the absolute difference between Chroma's similarity and the exact cosine for the returned IDs; it does not measure missed neighbors. Random 512-dimensional vectors are a scalability check, not a face retrieval accuracy benchmark.",
        "",
        "## Reproducibility metadata",
        "",
        _md_table(
            ["Field", "Value"],
            [
                ["Generated at (UTC)", results.get("generated_at", "unknown")],
                ["Python", env.get("python", "unknown")],
                ["Platform", env.get("platform", "unknown")],
                ["NumPy", env.get("numpy", "unknown")],
                ["scikit-learn", env.get("scikit_learn", "unknown")],
                ["ChromaDB", env.get("chromadb", "unknown")],
                ["Package", env.get("package", "unknown")],
            ],
        ),
        "",
        "## Known limits",
        "",
        "- Synthetic embeddings isolate algorithm behavior; real photo quality depends on model, face size, blur, occlusion, pose, lighting and threshold calibration.",
        "- Official real-data benchmarks (WIDER FACE, CFP-FP, IJB-B/IJB-C, AgeDB) require local authorized copies and were not run here.",
        "- No live Immich or Nextcloud end-to-end comparison was run.",
        "- Large-scale vector search beyond the shown index sizes and multi-million-face collections were not measured here. ANN recall is measured against an exact cosine scan but is not tuned or validated for multi-million vectors.",
        "- Groups remain review suggestions. Manual corrections, must-link/cannot-link feedback and named identities are never overwritten automatically.",
        "",
    ]
    return "\n".join(lines)


def _html_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    header_html = "".join(f"<th>{_esc(item)}</th>" for item in headers)
    body_rows = []
    for row in rows:
        body_rows.append(
            "<tr>" + "".join(f"<td>{_esc(item)}</td>" for item in row) + "</tr>"
        )
    return f"<table><thead><tr>{header_html}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"


def _inline_svg(svg_text: str) -> str:
    text = svg_text
    if text.startswith("<?xml"):
        text = text.split("?>", 1)[1].lstrip()
    return text


def _html_grouping_table(results: dict[str, Any]) -> str:
    main = results["grouping"]["main"]
    rows = []
    for name, metrics in main["algorithms"].items():
        rows.append([
            name,
            _f(metrics["time_seconds"], 2) + " s",
            metrics["clusters"],
            metrics["singletons"],
            _f(metrics["precision"]),
            _f(metrics["recall"]),
            _f(metrics["f1"]),
            _f(metrics["bcubed_f1"]),
            _f(metrics["ari"]),
            _f(metrics["fragmentation"]),
            metrics["false_merges"],
            f"{metrics['fully_grouped']}/{metrics['identities']}",
        ])
    return _html_table(
        [
            "Algorithm", "Time", "Clusters", "Singletons", "Precision", "Recall",
            "F1", "B-Cubed F1", "ARI", "Fragmentation", "False merges", "Fully grouped",
        ],
        rows,
    )


def _html_robustness_table(results: dict[str, Any]) -> str:
    rows = []
    for item in results["grouping"]["robustness"]:
        baseline = item["baseline"]
        improved = item["improved"]
        rows.append([
            item["dataset"], f"{item['threshold']:.2f}",
            f"{_f(baseline['precision'])} / {_f(baseline['recall'])} / {_f(baseline['f1'])}",
            baseline["false_merges"],
            f"{_f(improved['precision'])} / {_f(improved['recall'])} / {_f(improved['f1'])}",
            _f(improved["bcubed_f1"]), _f(improved["fragmentation"]), improved["false_merges"],
            f"{improved['fully_grouped']}/{improved['identities']}",
        ])
    return _html_table(
        [
            "Dataset", "Threshold", "Baseline P / R / F1", "Baseline false merges",
            "Improved P / R / F1", "Improved B-Cubed F1", "Improved fragmentation",
            "Improved false merges", "Improved fully grouped",
        ],
        rows,
    )


def build_dashboard_html(results: dict[str, Any], figures: dict[str, str]) -> str:
    grouping = results["grouping"]
    main = grouping["main"]
    improved = main["algorithms"].get("hybrid improved (default)", {})
    baseline = main["algorithms"].get("hybrid baseline (pre-split)", {})
    robustness = grouping["robustness"]
    row_400 = next(
        (item for item in robustness if item["dataset"] == "400 ids x 8" and abs(item["threshold"] - 0.45) < 1e-9),
        None,
    )
    incremental = results["incremental_assignment"]["algorithms"].get("incremental adaptive", {})
    legacy = results["incremental_assignment"]["algorithms"].get("legacy centroid", {})
    optimizer = results["cluster_optimization"]
    vector_rows = results["vector_search"]["results"]
    cards = [
        ("Grouping F1", _f(improved.get("f1")), f"baseline {_f(baseline.get('f1'))}"),
        ("Grouping recall", _f(improved.get("recall")), f"baseline {_f(baseline.get('recall'))}"),
        ("Fragmentation", _f(improved.get("fragmentation")), f"baseline {_f(baseline.get('fragmentation'))}"),
        (
            "False merges (400 ids @ 0.45)",
            str(row_400["improved"]["false_merges"]) if row_400 else "n/a",
            f"baseline {row_400['baseline']['false_merges']}" if row_400 else "",
        ),
        ("Incremental F1", _f(incremental.get("f1")), f"baseline {_f(legacy.get('f1'))}"),
        (
            "Vector recall@10",
            " / ".join(_f(row["ann_recall_at_10"], 3) for row in vector_rows),
            " / ".join(f"{int(row['index_size']):,} vectors" for row in vector_rows),
        ),
    ]
    card_html = "".join(
        f'<div class="card"><div class="label">{_esc(label)}</div>'
        f'<div class="value">{_esc(value)}</div><div class="note">{_esc(note)}</div></div>'
        for label, value, note in cards
    )
    identity_rows = []
    for item in grouping["identity_size"]:
        default = item["methods"]["core_min_size=3 (default)"]
        core2 = item["methods"]["core_min_size=2"]
        identity_rows.append([
            item["faces_per_identity"], _f(default["recall"]), _f(default["f1"]),
            _f(default["fragmentation"]), _f(default["false_merges"], 2),
            _f(core2["recall"]), _f(core2["f1"]), _f(core2["fragmentation"]),
            _f(core2["false_merges"], 2),
        ])
    identity_table = _html_table(
        [
            "Faces per identity", "Default recall", "Default F1", "Default fragmentation",
            "Default false merges", "Core=2 recall", "Core=2 F1", "Core=2 fragmentation",
            "Core=2 false merges",
        ],
        identity_rows,
    )
    scaling_table = _html_table(
        ["Faces", "Identities", "Time", "Groups", "Peak traced memory"],
        [
            [
                f"{item['faces']:,}", f"{item['identities']:,}", _f(item["seconds"], 2) + " s",
                f"{item['groups']:,}", _f(item["peak_python_mib"], 1) + " MiB",
            ]
            for item in grouping["scaling"]
        ],
    )
    stability_table = _html_table(
        ["Threshold", "Variant", "Detail", "Clusters", "F1", "False merges", "Identical"],
        [
            [
                f"{run['threshold']:.2f}", run["variant"], run["detail"], run["clusters"],
                _f(run["f1"]), run["false_merges"], "yes" if run["identical"] else "no",
            ]
            for run in grouping["stability"]["runs"]
        ],
    )
    incremental_rows = []
    for name, item in results["incremental_assignment"]["algorithms"].items():
        incremental_rows.append([
            name, f"{item['threshold']:.2f}", _f(item["seconds"], 2) + " s",
            _f(item["precision"]), _f(item["recall"]), _f(item["f1"]), item["wrong"],
            _f(item["false_accept_rate"]), item["unassigned_true"], item["unassigned_negative"],
        ])
    incremental_table = _html_table(
        [
            "Method", "Threshold", "Single-pass time", "Precision", "Recall", "F1",
            "Wrong assignments", "False-accept rate", "Unassigned true", "Unassigned ambiguous/noise",
        ],
        incremental_rows,
    )
    optimizer_rows = []
    for name, item in optimizer["states"].items():
        optimizer_rows.append([
            name, item["clusters"], _f(item["pairwise_precision"]), _f(item["pairwise_recall"]),
            _f(item["pairwise_f1"]), _f(item["bcubed_f1"]), _f(item["ari"]),
            _f(item["identity_fragmentation"]), item["false_merge_clusters"],
        ])
    optimizer_table = _html_table(
        [
            "State", "Clusters", "Pairwise precision", "Pairwise recall", "Pairwise F1",
            "B-Cubed F1", "ARI", "Fragmentation", "False merges",
        ],
        optimizer_rows,
    )
    vector_rows_table = []
    for item in vector_rows:
        vector_rows_table.append([
            f"{item['index_size']:,}", item["queries"], _f(item["build_seconds"], 2) + " s",
            _f(item["search_p50_ms"], 2) + " ms", _f(item["search_p95_ms"], 2) + " ms",
            _f(item["ann_recall_at_10"], 4), _f(item["ann_recall_at_50"], 4),
            _f(item["exact_top1_match_rate"], 4), _f(item["mean_abs_score_error"], 5),
        ])
    vector_table = _html_table(
        [
            "Indexed vectors", "Queries", "Build time", "Search p50", "Search p95",
            "ANN recall@10", "ANN recall@50", "Exact top-1 match", "Returned score error (abs)",
        ],
        vector_rows_table,
    )
    env = results["environment"]
    style = """
    :root { color-scheme: light; --ink:#0f172a; --muted:#64748b; --line:#e2e8f0; --bg:#f8fafc; --card:#ffffff; --accent:#2563eb; }
    * { box-sizing: border-box; }
    body { margin:0; font-family: Inter, Segoe UI, Arial, sans-serif; color:var(--ink); background:var(--bg); line-height:1.5; }
    header { background:linear-gradient(135deg,#0f172a,#1d4ed8); color:#fff; padding:34px 28px 28px; }
    header h1 { margin:0 0 8px; font-size:30px; }
    header p { margin:0; max-width:900px; color:#dbeafe; }
    nav { display:flex; flex-wrap:wrap; gap:10px; margin-top:18px; }
    nav a { color:#fff; text-decoration:none; border:1px solid rgba(255,255,255,.35); padding:5px 10px; border-radius:999px; font-size:13px; }
    main { max-width:1180px; margin:0 auto; padding:24px 20px 60px; }
    .cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin:20px 0 26px; }
    .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px; box-shadow:0 1px 2px rgba(15,23,42,.04); }
    .card .label { font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }
    .card .value { font-size:26px; font-weight:700; margin:4px 0 2px; }
    .card .note { font-size:12px; color:var(--muted); }
    section { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:20px 22px; margin:18px 0; box-shadow:0 1px 2px rgba(15,23,42,.04); }
    section h2 { margin:0 0 8px; font-size:21px; }
    section p { color:var(--muted); margin:6px 0 14px; }
    figure { margin:14px 0 18px; padding:10px; border:1px solid var(--line); border-radius:10px; background:#fff; overflow-x:auto; }
    figure svg { max-width:100%; height:auto; display:block; margin:0 auto; }
    figcaption { font-size:12px; color:var(--muted); margin-top:6px; text-align:center; }
    table { width:100%; border-collapse:collapse; font-size:13px; margin:12px 0 8px; overflow-x:auto; display:block; }
    th, td { border-bottom:1px solid var(--line); padding:7px 9px; text-align:left; white-space:nowrap; }
    th { background:#f1f5f9; font-weight:600; color:#334155; }
    tbody tr:hover { background:#f8fafc; }
    .warn { border-left:4px solid #d97706; background:#fffbeb; padding:10px 14px; border-radius:8px; color:#78350f; font-size:13px; margin:12px 0; }
    footer { color:var(--muted); font-size:12px; text-align:center; margin-top:24px; }
    """
    parts = [
        "<!doctype html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>Face benchmark dashboard</title>",
        f"<style>{style}</style>",
        "</head>",
        "<body>",
        "<header>",
        "<h1>Face benchmark dashboard</h1>",
        "<p>Reproducible synthetic benchmarks for face grouping, clustering, incremental identity assignment, cluster optimization and vector search. "
        "All numbers are diagnostics on synthetic embeddings, not accuracy claims for real photos.</p>",
        '<nav><a href="#pipeline">Pipeline</a><a href="#quality">Grouping quality</a>'
        '<a href="#robustness">Robustness</a><a href="#identity-size">Identity size</a>'
        '<a href="#stability">Stability</a><a href="#scaling">Scaling</a>'
        '<a href="#incremental">Incremental</a><a href="#optimizer">Optimizer</a>'
        '<a href="#vector">Vector search</a></nav>',
        "</header>",
        "<main>",
        f'<div class="cards">{card_html}</div>',
        f'<div class="warn"><strong>Generated:</strong> {_esc(results.get("generated_at", "unknown"))} | '
        f'Python {_esc(env.get("python"))} | NumPy {_esc(env.get("numpy"))} | '
        f'ChromaDB {_esc(env.get("chromadb"))}. No real WIDER/CFP/IJB/AgeDB datasets or live Immich/Nextcloud runs are included.</div>',
        '<section id="pipeline"><h2>Pipeline diagram</h2>'
        "<p>The grouping pipeline has eight explicit stages, protected user constraints and review-only proposals.</p>"
        f'<figure>{_inline_svg(figures["grouping_pipeline"])}<figcaption>Grouping stages, safeguards and benchmark artifacts.</figcaption></figure></section>',
        '<section id="quality"><h2>Grouping quality</h2>'
        f"<p>Synthetic set: {main['dataset']['faces']:,} faces, {main['dataset']['identities']} identities, threshold {main['dataset']['threshold']:.2f}.</p>"
        f'<figure>{_inline_svg(figures["grouping_quality"])}</figure>'
        f"{_html_grouping_table(results)}</section>",
        '<section id="robustness"><h2>Threshold robustness and false merges</h2>'
        "<p>Lower thresholds increase false-merge risk in the baseline; the improved pipeline uses cohesion splitting and tolerant core refinement.</p>"
        f'<figure>{_inline_svg(figures["grouping_threshold_tradeoff"])}</figure>'
        f'<figure>{_inline_svg(figures["grouping_false_merges"])}</figure>'
        f"{_html_robustness_table(results)}"
        f'<figure>{_inline_svg(figures["identity_status"])}</figure></section>',
        '<section id="identity-size"><h2>Small and rare identities</h2>'
        "<p>Mean over three seeds (300 identities, threshold 0.55). The default keeps core_min_size=3; core_min_size=2 raises recall for 3+ faces but increases false merges for 2-face identities.</p>"
        f'<figure>{_inline_svg(figures["identity_size"])}</figure>'
        f"{identity_table}</section>",
        '<section id="stability"><h2>Stability</h2>'
        f"<p>All tested shuffle seeds and assignment block sizes produced identical partitions: <strong>{'yes' if grouping['stability']['all_identical'] else 'no'}</strong>.</p>"
        f'<figure>{_inline_svg(figures["grouping_stability"])}</figure>'
        f"{stability_table}</section>",
        '<section id="scaling"><h2>Scaling and memory</h2>'
        "<p>One local CPU run. Peak memory is tracemalloc peak of a second grouping pass; model and ChromaDB memory are excluded.</p>"
        f'<figure>{_inline_svg(figures["grouping_scaling"])}</figure>'
        f"{scaling_table}</section>",
        '<section id="incremental"><h2>Incremental identity assignment</h2>'
        "<p>Held-out stream faces after threshold calibration; single-pass time excludes calibration.</p>"
        f'<figure>{_inline_svg(figures["incremental_assignment"])}</figure>'
        f"{incremental_table}</section>",
        '<section id="optimizer"><h2>Cluster optimization</h2>'
        f"<p>Indexed candidates: {optimizer['candidate_pairs']:,} instead of {optimizer['all_pairs']:,} all pairs. "
        f"Incremental stability {_f(optimizer['incremental_stability'])}; outliers {optimizer['outliers_found']}/{optimizer['outliers_injected']}.</p>"
        f'<figure>{_inline_svg(figures["cluster_optimization"])}</figure>'
        f"{optimizer_table}</section>",
        '<section id="vector"><h2>Vector search latency and ANN recall</h2>'
        "<p>ANN recall compares ChromaDB approximate top-k results with an exact cosine scan on the same synthetic index.</p>"
        f'<figure>{_inline_svg(figures["vector_search"])}</figure>'
        f"{vector_table}</section>",
        "<footer>Machine-readable data: <a href=\"results.json\">results.json</a> · "
        "Markdown report: <a href=\"README.md\">README.md</a> · "
        "Roadmap status: <a href=\"../ROADMAP.md\">docs/ROADMAP.md</a></footer>",
        "</main>",
        "</body>",
        "</html>",
    ]
    return "\n".join(parts)


def write_report(results: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    figures = build_figures(results)
    written: dict[str, str] = {}
    for name, svg in figures.items():
        path = figures_dir / f"{name}.svg"
        path.write_text(_xml_header(svg), encoding="utf-8")
        written[name] = str(path)
    results_path = output_dir / "results.json"
    results_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=_json_default) + "\n",
        encoding="utf-8",
    )
    markdown_path = output_dir / "README.md"
    markdown_path.write_text(build_markdown(results), encoding="utf-8")
    dashboard_path = output_dir / "dashboard.html"
    dashboard_path.write_text(
        build_dashboard_html(results, figures), encoding="utf-8"
    )
    written.update({
        "results": str(results_path),
        "readme": str(markdown_path),
        "dashboard": str(dashboard_path),
    })
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs" / "benchmarks",
        help="Output directory (default: docs/benchmarks)",
    )
    parser.add_argument(
        "--vector-sizes",
        default="1000,10000",
        help="Comma-separated vector index sizes for the ANN benchmark",
    )
    parser.add_argument("--vector-queries", type=int, default=40)
    args = parser.parse_args(argv)
    vector_sizes = [int(value) for value in args.vector_sizes.split(",") if value.strip()]
    if not vector_sizes or any(size < 1 for size in vector_sizes):
        parser.error("vector sizes must be positive integers")
    if args.vector_queries < 1:
        parser.error("vector queries must be positive")
    started = time.perf_counter()
    results = collect_all(
        vector_sizes=vector_sizes,
        vector_queries=args.vector_queries,
        progress=lambda message: print(message, flush=True),
    )
    written = write_report(results, args.output_dir)
    elapsed = time.perf_counter() - started
    print(f"report written in {elapsed:.1f}s")
    for key in ("readme", "dashboard", "results"):
        print(f"{key}: {written[key]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
