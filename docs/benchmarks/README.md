# Benchmark report and dashboard

This directory contains reproducible benchmark artifacts with charts and a diagram.
Open [`dashboard.html`](dashboard.html) in a browser for the standalone visual report, or read the tables and SVG figures below.

- **Phase I/II service and metadata scaling:** [`service_scaling.json`](service_scaling.json),
  [`metadata_index.json`](metadata_index.json) (synthetic SQLite metadata index at
  10k / 100k / 250k rows, with legacy full-scan baselines and EXPLAIN plans;
  reproduce with `scripts/benchmark_service_scaling.py` and
  `scripts/benchmark_metadata_index.py`).
- **1.8.0 machine-readable data:** [`nextcloud_grouping_180.json`](nextcloud_grouping_180.json),
  [`scaling_results.json`](scaling_results.json),
  [`ivf_sweep_100k.json`](ivf_sweep_100k.json),
  [`identity_drift_results.json`](identity_drift_results.json),
  [`synthetic_refinement_ablation.json`](synthetic_refinement_ablation.json)
- Pre-1.8 synthetic report data: [`results.json`](results.json)
- Roadmap status and open items: [`../ROADMAP.md`](../ROADMAP.md)
- Reproduce 1.8.0 artifacts: `scripts/evaluate_nextcloud_grouping_cache.py`,
  `scripts/benchmark_scaling.py`, `scripts/benchmark_ivf_sweep.py`,
  `scripts/benchmark_identity_drift.py`,
  and `scripts/benchmark_refinement_ablation.py`
  (see [`../reports/FACE_1.8.0_TECHNICAL_REPORT.md`](../reports/FACE_1.8.0_TECHNICAL_REPORT.md)).
- Regenerate the older synthetic hybrid charts: `.venv/bin/python scripts/benchmark_report.py`.

> **Scope:** values in this directory are diagnostics. Synthetic embeddings test
> graph/refinement mechanics, runtime and safety rules, not real-photo accuracy.
> The Nextcloud grouping cache uses cached 1.7.0 detections/embeddings and raw
> benchmark labels (CASIA label conflicts are not corrected). No real WIDER FACE,
> CFP-FP, IJB-B/IJB-C or AgeDB dataset is bundled, and no live Immich or Nextcloud
> server was tested. Ranking scores are cosine similarities, not identity probabilities.

## 1.8.0 measured benchmarks

### Nextcloud grouping cache (grouping-only, 3,109 images / 3,101 detections)

| Set | 1.7.0 intact | 1.8.0 intact | Split | Ungrouped det. 1.8.0 | P / R / F1 1.8.0 | Mixed clusters |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Original (475 ids) | 475 | 475 | 0 | 0 | 1.000000 / 1.000000 / 1.000000 | 0 |
| Extension (712 ids) | 683 | **684** | 0 | **43** (was 44) | **0.994786 / 0.968216 / 0.981321** | 4 (22 faces) |
| Combined (799 ids) | 770 | **771** | 0 | **43** | **0.980286 / 0.981505 / 0.980895** | 6 (55 faces) |

All-noise identities: 11. Opt-in pair recovery (`pair_recovery_margin=0.04`):
extension 685 intact, combined 772, recall 0.969017 / 0.981971, but one split
identity (clustered recall 0.993428), so disabled by default. Stage D attaches
one face with `attach_tolerance=0.015` plus max-affinity guard.

### Synthetic refinement ablation

`v1.7 (refine off)` -> `v1.8 default` (P / R / F1 / false-merge clusters):

| Dataset / threshold | 1.7.0 | 1.8.0 |
| --- | --- | --- |
| 200 ids x8, 0.45 | 0.8953 / 0.9852 / 0.9381 / 10 | 0.8953 / 0.9852 / 0.9381 / 10 |
| 200 ids x8, 0.50 | 0.9664 / 0.9746 / 0.9705 / 3 | 0.9665 / 0.9773 / 0.9719 / 3 |
| 200 ids x8, 0.55 | 1.0000 / 0.9197 / 0.9582 / 0 | 1.0000 / 0.9280 / 0.9626 / 0 |
| 400 ids x8, 0.45 | 0.8670 / 0.9947 / 0.9265 / 29 | 0.8675 / 0.9984 / 0.9283 / 29 |
| 400 ids x8, 0.50 | 0.9729 / 0.9752 / 0.9741 / 6 | 0.9734 / 0.9914 / 0.9823 / 6 |
| 400 ids x8, 0.55 | 1.0000 / 0.9225 / 0.9597 / 0 | 1.0000 / 0.9342 / 0.9660 / 0 |
| 1000 ids x4, 0.45 | 0.9482 / 0.9376 / 0.9429 / 18 | 0.9482 / 0.9376 / 0.9429 / 18 |
| 1000 ids x4, 0.50 | 0.9990 / 0.8334 / 0.9087 / 1 | 0.9990 / 0.8334 / 0.9087 / 1 |
| 1000 ids x4, 0.55 | 1.0000 / 0.6460 / 0.7849 / 0 | 1.0000 / 0.6466 / 0.7854 / 0 |

### Scaling (CASIA-WebFace, 512-d)

| Faces | Exact time | IVF time | Exact P / R / F1 | IVF P / R / F1 | High-water RSS exact / IVF |
| ---: | ---: | ---: | --- | --- | --- |
| 1,000 | 0.050 s | 0.069 s | 0.989882 / 0.867061 / 0.924409 | 0.989637 / 0.846381 / 0.912420 | 263.2 / 262.2 MB |
| 5,000 | 0.517 s | not run | 0.990779 / 0.884034 / 0.934367 | - | 436.3 MB |
| 10,000 | 1.461 s | 1.039 s | 0.991187 / 0.853423 / 0.917160 | 0.991270 / 0.847629 / 0.913839 | 508.4 / 371.0 MB |
| 20,000 | 5.926 s | 2.211 s | 0.992039 / 0.794900 / 0.882595 | 0.992131 / 0.791051 / 0.880254 | 566.9 / 498.0 MB |
| 100,000 | 117.239 s | **29.870 s** | 0.994444 / 0.681971 / 0.809086 | **0.994614 / 0.681239 / 0.808627** | 1290.4 / 1421.9 MB |

RSS is process high-water and includes archive load/prior sizes. 500k/1M not
measured. Raw labels (noisy CASIA) were not cleaned for the scaling benchmark;
all rows use the final 1.8.0 default `attach_tolerance=0.015`.

**IVF operating-point sweep at 100,000 faces** (`scripts/benchmark_ivf_sweep.py`,
[`ivf_sweep_100k.json`](ivf_sweep_100k.json); same archive/seed/grouping
parameters):

| nlist / nprobe | Time | P / R / F1 | Mixed clusters |
| --- | ---: | --- | ---: |
| 316 / 8 | 10.302 s | 0.994964 / 0.677970 / 0.806434 | 324 |
| 316 / 16 | 14.594 s | 0.994750 / 0.679289 / 0.807296 | 333 |
| 316 / 32 | 21.665 s | 0.994717 / 0.680823 / 0.808368 | 358 |
| **316 / 47 (auto default)** | **32.291 s** | **0.994614 / 0.681239 / 0.808627** | **376** |
| 316 / 94 | 53.430 s | 0.994553 / 0.681672 / 0.808912 | 400 |
| 128 / 19 | 24.343 s | 0.994805 / 0.679745 / 0.807636 | 367 |
| 512 / 77 | 33.816 s | 0.994497 / 0.681579 / 0.808828 | 393 |

The sweep default row reproduces the scaling IVF 100k metrics exactly; timings
vary with host load. Lowering nprobe to 8 is about 3.1x faster than the default
with F1 -0.0022 and fewer mixed clusters (324); nprobe 32 takes 21.7 s at F1
0.808368; raising to nprobe 94 or nlist 512 costs more time for at most +0.0003
F1 on these noisy raw labels. The default 316 / 47 remains the balanced choice.
Peak RSS in the sweep JSON rises from 1418.6 to 1622.9 MB because process
high-water includes earlier configurations in the same run.

### Identity drift (synthetic, 3 arrival orders)

| Metric | Legacy unrestricted | 1.8.0 trust-bounded |
| --- | ---: | ---: |
| Precision | 0.968603 (range 0.962733-0.974522) | **0.972376** |
| Recall | 0.534722 (range 0.53125-0.538194) | **0.611111** |
| Mean wrong assignments | 5.0 (4-6 across orders) | 5.0 (identical orders) |
| Mean centroid similarity to true base | 0.983205 | **0.983756** |
| Mean manual prototype fraction | 0.368055 | **1.000** |

## Pre-1.8 synthetic hybrid report (historical)

The tables, charts and dashboard below were generated before 1.8.0 for the
older hybrid grouping engine. They are retained as history and are not the
current default; current results are in the 1.8.0 tables above. `dashboard.html`
and `results.json` belong to this older report.

| Area | Historical baseline | Historical synthetic measurement |
| --- | --- | --- |
| Grouping quality (200 ids x 8, threshold 0.55) | Pre-split hybrid F1 0.862, recall 0.758, fragmentation 0.386 | Hybrid F1 0.956, recall 0.916, B-Cubed F1 0.958, fragmentation 0.132, 0 false merges |
| Grouping robustness (400 ids x 8, threshold 0.45) | False merges 44 | Hybrid false merges 0, F1 0.999 |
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
