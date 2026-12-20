# Benchmark report and dashboard

This directory contains reproducible benchmark artifacts with charts and a diagram.
Open [`dashboard.html`](dashboard.html) in a browser for the standalone visual report, or read the tables and SVG figures below.

- Machine-readable data: [`results.json`](results.json)
- Roadmap status and open items: [`../ROADMAP.md`](../ROADMAP.md)
- Regenerate all artifacts: `.venv/bin/python scripts/benchmark_report.py`

> **Scope:** all values below are diagnostics on synthetic embeddings with fixed seeds.
> They are not accuracy claims for real photos. No real WIDER FACE, CFP-FP, IJB-B/IJB-C or AgeDB datasets are bundled,
> and no live Immich or Nextcloud server was tested. Ranking scores are cosine similarities, not identity probabilities.

## At a glance

| Area | Baseline | Current synthetic measurement |
| --- | --- | --- |
| Grouping quality (200 ids x 8, threshold 0.55) | Pre-split hybrid F1 0.862, recall 0.758, fragmentation 0.386 | F1 0.956, recall 0.916, B-Cubed F1 0.958, fragmentation 0.132, 0 false merges |
| Grouping robustness (400 ids x 8, threshold 0.45) | False merges 44 | False merges 0, F1 0.999 |
| Grouping robustness (1000 ids x 4, threshold 0.45) | False merges 27 | False merges 2, F1 0.958 |
| Incremental identity assignment | Legacy centroid F1 0.965, wrong 31 | Adaptive F1 0.995, wrong 1, order check ok |
| Cluster optimization | Initial fragmented F1 0.600 | Hybrid F1 1.000; optimizer F1 0.977, 0 false merges |
| Vector search | Approximate HNSW index | 1,000 vectors: p50 22.1 ms, recall@10 1.000; 10,000 vectors: p50 50.6 ms, recall@10 0.902 |

## Pipeline diagram

![Face grouping pipeline and benchmark flow](figures/grouping_pipeline.svg)

## Grouping quality

Dataset: 1,520 synthetic faces, 200 identities, 80 noise faces, threshold 0.55.

![Grouping quality by algorithm](figures/grouping_quality.svg)

| Algorithm | Time | Clusters | Singletons | Precision | Recall | F1 | B-Cubed F1 | ARI | Fragmentation | False merges | Fully grouped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| legacy centroid | 0.06 s | 608 | 420 | 1.000 | 0.629 | 0.773 | 0.819 | 0.772 | 0.521 | 0 | 54/200 |
| hybrid baseline (pre-split) | 0.09 s | 503 | 315 | 1.000 | 0.758 | 0.862 | 0.886 | 0.862 | 0.386 | 0 | 92/200 |
| hybrid improved (default) | 0.14 s | 383 | 195 | 1.000 | 0.916 | 0.956 | 0.958 | 0.956 | 0.132 | 0 | 163/200 |
| hybrid improved (core_min_size=2) | 0.13 s | 359 | 171 | 1.000 | 0.933 | 0.965 | 0.968 | 0.965 | 0.111 | 0 | 169/200 |
| Immich-style sequential kNN | 1.99 s | 814 | 630 | 1.000 | 0.401 | 0.573 | 0.679 | 0.572 | 0.657 | 0 | 16/200 |
| agglomerative average (sklearn) | 0.17 s | 862 | 671 | 1.000 | 0.356 | 0.525 | 0.645 | 0.524 | 0.682 | 0 | 9/200 |

## Threshold robustness and false merges

Lower thresholds merge lookalike identities in the baseline. The improved pipeline uses cohesion splitting and tolerant core refinement.

![Grouping threshold trade-off](figures/grouping_threshold_tradeoff.svg)

![False-merge clusters](figures/grouping_false_merges.svg)

| Dataset | Threshold | Baseline P / R / F1 | Baseline false merges | Improved P / R / F1 | Improved B-Cubed F1 | Improved fragmentation | Improved false merges | Improved fully grouped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 200 ids x 8 | 0.45 | 0.877 / 0.982 / 0.927 | 12 | 0.998 / 0.984 / 0.991 | 0.991 | 0.021 | 1 | 192/200 |
| 200 ids x 8 | 0.50 | 0.932 / 0.953 / 0.942 | 6 | 1.000 / 0.975 / 0.987 | 0.987 | 0.032 | 0 | 191/200 |
| 200 ids x 8 | 0.55 | 1.000 / 0.758 / 0.862 | 0 | 1.000 / 0.916 / 0.956 | 0.958 | 0.132 | 0 | 163/200 |
| 400 ids x 8 | 0.45 | 0.804 / 0.998 / 0.890 | 44 | 1.000 / 0.998 / 0.999 | 0.999 | 0.004 | 0 | 398/400 |
| 400 ids x 8 | 0.50 | 0.892 / 0.969 / 0.929 | 23 | 0.996 / 0.984 / 0.990 | 0.990 | 0.022 | 4 | 381/400 |
| 400 ids x 8 | 0.55 | 0.989 / 0.772 / 0.867 | 3 | 0.999 / 0.925 / 0.961 | 0.961 | 0.132 | 1 | 332/400 |
| 1000 ids x 4 | 0.45 | 0.938 / 0.915 / 0.927 | 27 | 0.998 / 0.921 / 0.958 | 0.968 | 0.105 | 2 | 880/1000 |
| 1000 ids x 4 | 0.50 | 0.993 / 0.772 / 0.869 | 4 | 0.996 / 0.799 / 0.887 | 0.920 | 0.228 | 4 | 741/1000 |
| 1000 ids x 4 | 0.55 | 1.000 / 0.535 / 0.697 | 0 | 0.999 / 0.608 / 0.756 | 0.837 | 0.425 | 1 | 531/1000 |

![Identity outcome shares](figures/identity_status.svg)

## Small and rare identities by faces per person

Mean over 3 seeds (300 identities per run, threshold 0.55). The default keeps `core_min_size=3`; `core_min_size=2` improves recall for 3+ faces per identity but increases false merges for 2-face identities.

![Identity size analysis](figures/identity_size.svg)

| Faces per identity | Default recall | Default F1 | Default fragmentation | Default false merges (mean) | Core=2 recall | Core=2 F1 | Core=2 fragmentation | Core=2 false merges (mean) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 0.393 | 0.564 | 0.416 | 0.00 | 0.393 | 0.563 | 0.416 | 0.33 |
| 3 | 0.472 | 0.641 | 0.431 | 0.00 | 0.610 | 0.757 | 0.290 | 0.00 |
| 4 | 0.630 | 0.772 | 0.388 | 0.33 | 0.730 | 0.844 | 0.318 | 0.33 |
| 8 | 0.936 | 0.967 | 0.116 | 0.33 | 0.950 | 0.974 | 0.096 | 0.33 |

## Stability

All order and block-size variants identical: **yes**.

![Import-order and block-size stability](figures/grouping_stability.svg)

| Threshold | Variant | Detail | Clusters | F1 | False merges | Identical |
| --- | --- | --- | --- | --- | --- | --- |
| 0.45 | full recomputation | seed 7 | 503 | 0.999 | 0 | yes |
| 0.45 | shuffled IDs | seed 0 | 503 | 0.999 | 0 | yes |
| 0.45 | shuffled IDs | seed 1 | 503 | 0.999 | 0 | yes |
| 0.45 | shuffled IDs | seed 2 | 503 | 0.999 | 0 | yes |
| 0.55 | full recomputation | seed 7 | 692 | 0.961 | 1 | yes |
| 0.55 | shuffled IDs | seed 0 | 692 | 0.961 | 1 | yes |
| 0.55 | shuffled IDs | seed 1 | 692 | 0.961 | 1 | yes |
| 0.55 | shuffled IDs | seed 2 | 692 | 0.961 | 1 | yes |
| 0.45 | assignment block size | 64 | 503 | 0.999 | 0 | yes |
| 0.45 | assignment block size | 512 | 503 | 0.999 | 0 | yes |
| 0.45 | assignment block size | 4096 | 503 | 0.999 | 0 | yes |
| 0.55 | assignment block size | 64 | 692 | 0.961 | 1 | yes |
| 0.55 | assignment block size | 512 | 692 | 0.961 | 1 | yes |
| 0.55 | assignment block size | 4096 | 692 | 0.961 | 1 | yes |

## Scaling and memory

![Grouping scaling and traced memory](figures/grouping_scaling.svg)

| Faces | Identities | Time | Groups | Peak traced Python memory |
| --- | --- | --- | --- | --- |
| 4,800 | 600 | 0.40 s | 833 | 62.1 MiB |
| 12,000 | 1,500 | 2.71 s | 1,929 | 170.5 MiB |
| 24,000 | 3,000 | 6.52 s | 3,904 | 280.8 MiB |

Peak memory is measured with `tracemalloc` on a second grouping pass and covers Python allocations for the grouping pass and its input/result structures. Model inference and ChromaDB memory are not included.

## Incremental identity assignment

![Incremental identity assignment](figures/incremental_assignment.svg)

| Method | Threshold | Single-pass time | Precision | Recall | F1 | Wrong assignments | False-accept rate | Unassigned true faces | Unassigned ambiguous/noise |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| legacy centroid | 0.46 | 0.01 s | 0.932 | 1.000 | 0.965 | 31 | 0.067 | 0 | 12 |
| multi-prototype fixed | 0.46 | 0.79 s | 0.932 | 1.000 | 0.965 | 31 | 0.067 | 0 | 12 |
| incremental adaptive | 0.46 | 1.76 s | 0.998 | 0.993 | 0.995 | 1 | 0.002 | 3 | 42 |

Single-pass time excludes the threshold grid calibration. The deterministic order check compares the selected policy on the original and a shuffled stream.

## Cluster optimization

![Cluster optimization](figures/cluster_optimization.svg)

| State | Clusters | Pairwise precision | Pairwise recall | Pairwise F1 | B-Cubed F1 | ARI | Fragmentation | False merges |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| initial fragmented (2x) | 300 | 1.000 | 0.429 | 0.600 | 0.667 | 0.599 | 1.000 | 0 |
| existing hybrid grouping | 150 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0 |
| optimized (indexed auto merges) | 162 | 1.000 | 0.954 | 0.977 | 0.980 | 0.976 | 0.080 | 0 |

Indexed candidate pairs: 174 instead of 44,850 all pairs; proposals: 150; auto merges: 138; optimizer time: 0.19 s. Incremental stability: 1.000; outliers detected: 20/20.

## Vector search latency and ANN recall

![Vector search latency and ANN recall](figures/vector_search.svg)

| Indexed vectors | Queries | Build time | Search p50 | Search p95 | ANN recall@10 | ANN recall@50 | Exact top-1 match | Returned score error (abs) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1,000 | 40 | 0.79 s | 22.05 ms | 73.43 ms | 1.0000 | 0.9950 | 1.0000 | 0.00000 |
| 10,000 | 40 | 9.88 s | 50.64 ms | 117.21 ms | 0.9025 | 0.8275 | 1.0000 | 0.00000 |

ANN recall compares ChromaDB's approximate top-k results with an exact cosine scan over the same synthetic index. Returned score error is the absolute difference between Chroma's similarity and the exact cosine for the returned IDs; it does not measure missed neighbors. Random 512-dimensional vectors are a scalability check, not a face retrieval accuracy benchmark.

## Reproducibility metadata

| Field | Value |
| --- | --- |
| Generated at (UTC) | 2026-12-20T09:07:00+00:00 |
| Python | 3.12.14 |
| Platform | Linux-7.3.0-15-generic-aarch64-with-glibc2.44 |
| NumPy | 2.5.4 |
| scikit-learn | 1.9.1 |
| ChromaDB | 1.5.9 |
| Package | not installed |

## Known limits

- Synthetic embeddings isolate algorithm behavior; real photo quality depends on model, face size, blur, occlusion, pose, lighting and threshold calibration.
- Official real-data benchmarks (WIDER FACE, CFP-FP, IJB-B/IJB-C, AgeDB) require local authorized copies and were not run here.
- No live Immich or Nextcloud end-to-end comparison was run.
- Large-scale vector search beyond the shown index sizes and multi-million-face collections were not measured here. ANN recall is measured against an exact cosine scan but is not tuned or validated for multi-million vectors.
- Groups remain review suggestions. Manual corrections, must-link/cannot-link feedback and named identities are never overwritten automatically.
