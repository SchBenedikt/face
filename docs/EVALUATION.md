# Evaluation & measurements

This page summarizes the diagnostic measurements recorded in this
repository. All values are **diagnostics on public test datasets or synthetic
embeddings** – no guarantee for another photo collection and no proof of
identity. For **1.8.0**, see the dedicated [technical report](reports/FACE_1.8.0_TECHNICAL_REPORT.md)
and [experiment log](reports/FACE_1.8.0_EXPERIMENT_LOG.md), and the
machine-readable grouping-cache, 100k-scaling and identity-drift results in
[`benchmarks/nextcloud_grouping_180.json`](benchmarks/nextcloud_grouping_180.json),
[`benchmarks/scaling_results.json`](benchmarks/scaling_results.json),
[`benchmarks/ivf_sweep_100k.json`](benchmarks/ivf_sweep_100k.json),
[`benchmarks/identity_drift_results.json`](benchmarks/identity_drift_results.json)
and [`benchmarks/synthetic_refinement_ablation.json`](benchmarks/synthetic_refinement_ablation.json).
The generated [benchmark report](benchmarks/README.md) and
[HTML dashboard](benchmarks/dashboard.html) contain older pre-1.8 synthetic
hybrid charts, the pipeline diagram, small-identity breakdowns and ANN recall
measurements; [ROADMAP.md](ROADMAP.md) lists what remains open.

- **Top-1**: the first result has the correct identity. **Top-5**: the
  correct identity appears among the first five.
- **Recall**: share of same-person pairs accepted at a threshold.
  **False-accept rate**: share of different-person pairs wrongly accepted.
  Neither value is the probability that an individual search result is the
  same person.
- **AUC** summarizes discrimination across all thresholds; **EER** is the
  point where false-accept and false-reject rates are equal.

## Face 1.8.0 measurements

**Nextcloud 2026 grouping cache (3,109 images, 3,101 detections; original
475 ids + extension 712 ids grouped together, evaluated separately with the
reference evaluator).** Raw benchmark labels, ungrouped faces counted as
singletons in pairwise metrics:

| Set | 1.7.0 intact / split / ungrouped / P / R / F1 | 1.8.0 intact / split / ungrouped / P / R / F1 |
| --- | --- | --- |
| Original (475 ids) | 475 / 0 / 0 / 1.000 / 1.000 / 1.000 | 475 / 0 / 0 / 1.000 / 1.000 / 1.000 |
| Extension (712 ids) | 683 / 0 / 44 / 0.994780 / 0.967147 / 0.980769 | **684 / 0 / 43 / 0.994786 / 0.968216 / 0.981321** |
| Combined (799 ids) | 770 / 0 / 44 / 0.980273 / 0.980883 / 0.980578 | **771 / 0 / 43 / 0.980286 / 0.981505 / 0.980895** |

Mixed clusters stay at 4 (22 faces) in the extension / 6 (55 faces)
combined; all-noise identities stay 11. Stage D bounded refinement attaches
one CASIA face in 1.8.0 without splits. Aspirational targets (695/712 intact,
>=0.98 recall, >=0.987 F1, <=5 ungrouped) are **not met** with raw labels;
28 CASIA labels with obvious same-person overlap were audited but not
modified. Optional singleton-pair recovery (off by default) gives 685/772
intact but one split identity (clustered recall 0.993428).

**Synthetic refinement ablation (seed 7, same graph, stage D off in 1.7.0 vs
on in 1.8.0):** across 200x8, 400x8 and 1000x4 at thresholds 0.45/0.50/0.55,
1.8.0 adds **zero** false-merge clusters and non-decreasing pairwise
precision; recall/F1 improve at 200x8 0.50/0.55, 400x8 0.45/0.50/0.55 and
1000x4 0.55, and are unchanged elsewhere. The max-affinity guard rejects a
lookalike singleton when its strongest neighbour beats the candidate core
centroid by the ambiguity margin. Pair recovery remains opt-in.

**Incremental identity holdout (667 held-out detections, 15% per multi-face
cluster of the combined cache):** 652/667 attached (coverage 0.977511), 650
correct, 2 wrong (precision 0.996933), unchanged from 1.7.0 policy. `POST
/faces/assign` dry-runs this pass and records confidence tiers in history.

**Identity drift simulation (synthetic; 24 identities, 5 manual anchors, 4
sessions, 3 arrival orders):** trust-bounded prototypes raise precision
0.9686 -> 0.9724, recall 0.5347 -> 0.6111 at 5 wrong assignments, keep
100% manual prototypes vs 36.8% for legacy, raise mean centroid similarity to
true base 0.9832 -> 0.9838, and make output order-invariant (legacy precision
ranged 0.9627-0.9745 with 4-6 wrong assignments across orders). Synthetic
embeddings only.

**Grouping scaling (100,000 CASIA-WebFace embeddings, 512-d, raw noisy
labels):** exact blocked search 117.239 s, P 0.994444 / R 0.681971 / F1
0.809086; IVF-Flat 29.870 s (3.9x), P 0.994614 / R 0.681239 / F1 0.808627,
process high-water RSS 1,290 / 1,422 MB (includes archive load); mixed
clusters 422 -> 376. All rows use the final 1.8.0 default
`attach_tolerance=0.015`. 1k-100k rows are in
[`benchmarks/scaling_results.json`](benchmarks/scaling_results.json); the
100,000-face operating-point sweep (nprobe 8-94 at nlist 316 plus nlist
128/512; default 316/47) is in
[`benchmarks/ivf_sweep_100k.json`](benchmarks/ivf_sweep_100k.json); nprobe 8 is
about 3.1x faster than the default at F1 -0.0022. 500k/1M were not measured.
`neighbor_backend="auto"` uses exact search below 50,000 faces and IVF
at/above it.

```bash
.venv/bin/python scripts/evaluate_nextcloud_grouping_cache.py
.venv/bin/python scripts/benchmark_scaling.py
.venv/bin/python scripts/benchmark_ivf_sweep.py
.venv/bin/python scripts/benchmark_identity_drift.py
.venv/bin/python scripts/evaluate_face_search.py --lfw-people --max-images 300 --seed 2026
```

## Evaluation at a glance

The tables below are reproducible diagnostic measurements. They show where
the current pipeline improves on simpler baselines under the same test
protocol. They do not prove superiority on every real photo collection and
do not claim a live comparison with Immich. The synthetic grouping rows below
are retained from the pre-1.8 hybrid report (regenerate with
`scripts/benchmark_report.py`); see the 1.8.0 section above for current
grouping-cache, refinement, drift, 100k scaling and IVF sweep results.

### Headline measured improvements

| Area | Baseline / starting point | Current measured result |
| --- | --- | --- |
| Face retrieval (LFW sample, 299 images, 62 identities) | - | Top-1 99.7% (1 error), Top-5 99.7% with Buffalo_L |
| Base verification safety (LFW pairs, threshold 0.40) | - | 87.2% same-person recall; 0 of 43,975 different-person pairs accepted |
| Incremental identity assignment (synthetic stream) | Legacy centroid F1 0.965, 31 wrong assignments | Adaptive multi-prototype F1 0.995, 1 wrong assignment (96.8% fewer); false accepts 6.7% -> 0.2% |
| Incremental assignment speed (synthetic stream, vectorised baselines) | Legacy centroid 0.01 s; fixed multi-prototype 0.79 s | Adaptive single-pass 1.76 s; correctness improved (1 vs 31 wrong assignments), not speed. An earlier unvectorised fixed scan took 4.19 s. Timings vary between runs. |
| Face grouping (pre-1.8 synthetic hybrid report, 1,520 faces) | Legacy centroid F1 0.773; pre-split hybrid F1 0.862; sequential kNN F1 0.573 | Hybrid with cohesion split + tolerant refinement F1 0.956, B-Cubed F1 0.958, 100% pairwise precision, fragmentation 0.386 -> 0.132, 0 false merges (historical; 1.8.0 default is mutual-kNN + bounded refinement, see above) |
| Continuous cluster optimization (synthetic, 1,200 faces) | Initial fragmented F1 0.600; earlier pre-split hybrid F1 0.949 with 7 false-merge clusters | Improved full grouping alone F1 1.000, 0 false merges; optimizer F1 0.977, 0 false merges, fragmentation 1.000 -> 0.080 |
| Indexed candidate search (same 1,200-face benchmark) | 44,850 possible cluster pairs | 174 candidate pairs (99.6% fewer); 0.15 s runtime |
| End-to-end demo collection (128 faces, real store) | Fragmented F1 0.573, recall 0.402, fragmentation 0.952 | F1 1.000, recall 1.000, fragmentation 0.000, 0 false merges |
| Demo optimizer efficiency | 820 possible cluster pairs | 40 candidate pairs (95.1% fewer); 4.967 s; 5.02 MiB peak traced memory |
| Safety checks on the demo run | Manual identity could be merged; rollback unavailable | Manual identity preserved; 0 of 2 noise faces suggested; rollback restored every assignment in 1.35 s |
| Vector search latency and ANN recall (synthetic 512-d vectors, latest report run) | Approximate HNSW index | 1,000 vectors: p50 22.1 ms, recall@10 1.000; 10,000 vectors: p50 50.6 ms, recall@10 0.903, recall@50 0.828, exact top-1 1.000 |
| Grouping scaling (synthetic, improved hybrid) | - | 24,000 faces grouped in 3.05 s, 3,904 groups, 280.8 MiB peak traced Python memory on one local CPU run |

### Quality and safety by design

- **Conservative defaults:** incremental auto-assignment and continuous
  cluster optimization are off by default (`off`). A user must opt in.
- **Manual identities are protected:** automatic optimization does not merge
  groups with manually confirmed faces (`allow_manual_auto_merge=False`).
- **Permanent feedback:** user-confirmed same/different pairs are respected;
  different-person feedback blocks merges.
- **Reversible changes:** every automatic optimizer action is checkpointed
  and can be rolled back while it is still the latest edit.
- **Uncertain cases stay suggestions:** outliers, splits, ambiguous matches
  and noise remain review proposals instead of automatic changes.
- **Quality-aware prototypes:** low-quality faces do not become prototypes
  while a reliable face exists; quality scores are reliability heuristics,
  not identity probabilities.
- **No exhaustive all-pairs work:** candidate searches use indexed vector
  lookups and bounded comparisons; see the 95.1%-99.6% candidate reductions
  above.

### Reproduce the headline numbers

```bash
.venv/bin/python scripts/evaluate_face_search.py --lfw-people --max-images 300 --seed 2026
.venv/bin/python scripts/benchmark_grouping.py
.venv/bin/python scripts/benchmark_incremental_assignment.py
.venv/bin/python scripts/benchmark_cluster_optimization.py
.venv/bin/python scripts/evaluate_demo_cluster_optimization.py
.venv/bin/python scripts/benchmark_vector_search.py
```

Synthetic benchmarks measure relative behavior, runtime and safety rules on
controlled data. Public-dataset diagnostics use local dataset copies and are
not bundled. Always review matches manually; do not use them as identity
proof or for high-stakes decisions.

## Expanded evaluation framework

`face_core/evaluation_metrics.py` provides reusable metrics used by the
evaluation scripts and tests:

- **Verification:** ROC AUC, EER, TAR/FAR at an operating threshold, TAR at
  fixed FAR targets (0.10, 0.01, 0.001), Wilson confidence intervals for
  TAR/FAR, and threshold sweeps. Verification scores use the full cosine
  range [-1, 1]; clipping negative values to zero would lose ROC ordering.
- **Retrieval:** Top-1/Top-5/Top-10, MRR and Mean Average Precision.
- **Clustering:** pairwise precision/recall/F1, B-Cubed precision/recall/F1,
  Adjusted Rand Index, Adjusted Mutual Information (when scikit-learn is
  installed), identity fragmentation, average clusters per identity,
  singleton rate, unassigned rate and false-merge cluster count.

The historical LFW and CFP values below were recorded with clipped 0..1 pair
scores. Re-running with the new raw-cosine evaluators can change AUC/EER
values without changing the app's similarity ranking or threshold decisions.
The external LFW/CFP datasets were not re-downloaded for this change, so no
new external dataset numbers are claimed here.

## Demo collection baseline (measured locally)

Buffalo_L on the bundled 32 synthetic demo portraits (8 identities):

| Quantity | Measured result |
| --- | --- |
| Images embedded / identities | 32 / 8 |
| Retrieval Top-1 / Top-5 | 100% / 100% |
| Same-person recall at 0.30, 0.40 | 100%, 100% |
| Same-person recall at 0.50, 0.60 | 95.8%, 85.4% |
| Different-person false accepts (0.30-0.70) | 0 / 448 |
| Grouping at thresholds 0.35 and 0.55 | 8 clusters, pairwise F1 1.000, B-Cubed F1 1.000, ARI 1.000, 0 false merges |

Repeat with `.venv/bin/python scripts/evaluate_face_search.py data/demo_images
--model Buffalo_L`. These are synthetic demo portraits and do not predict
performance on real photo collections.

SFace on the same synthetic demo set (128-dimensional model, engine/API only):
retrieval Top-1/Top-5 100% / 100%, verification AUC 0.991 and EER 6.3%
(EER threshold 0.509), grouping at 0.60: 8 clusters, pairwise F1 1.000,
B-Cubed F1 1.000, ARI 1.000, 0 false merges. At 0.50 the demo grouping F1 was
0.600 with 2 false-merge clusters, so 0.60 is the measured starting point
for this model on the demo set only. Reproduce with
`--model SFace --max-images 32 --thresholds 0.3,0.4,0.5,0.6,0.7`
`--grouping-thresholds 0.3,0.4,0.5,0.6,0.7`.

## Face-search quality on diagnostic datasets

| Dataset and task | Model / operating point | Measured result |
| --- | --- | --- |
| LFW retrieval sample: 299 embedded images, 62 identities, seed 2026 | Buffalo_L | Top-1 99.7% (1 error); Top-5 99.7% |
| Same LFW retrieval sample | FaceNet512 | Top-1 98.3% (5 errors); Top-5 99.3% |
| LFW pair comparison: 576 same-person + 43,975 different-person pairs | Buffalo_L, threshold 0.40 | Same-person recall 87.2%; 0 different-person accepted |
| Same LFW pair set | Buffalo_L, threshold 0.30 | Recall 95.5%; 10/43,975 different-person accepted (0.023%) |
| Same LFW pair set | FaceNet512, threshold 0.60 | Recall 82.8%; 58/43,975 different-person accepted (0.132%) |
| LFW sample: 299 images, 62 identities, seed 2026 | ArcFace | Top-1 98.0%; Top-5 99.3%. At 0.40: recall 83.2%, false-accept rate 0.273% |
| CFP frontal/profile: 995 valid pairs from 10 folds | ArcFace | AUC 0.861; EER 22.8%. At 0.40: 110/499 same accepted, 1/496 different |
| Same CFP pairs | Buffalo_L | AUC 0.796; EER 28.7%. At 0.40: 1/499 same, 0/496 different accepted |

The CFP sample requested 1,000 pairs (50 same-person and 50 different-person
pairs per fold); embedding succeeded for 1,696 of 1,699 usable images. The
LFW sample favors Buffalo_L for this retrieval task. CFP shows the harder
pose-change case: at the tested 0.40 threshold, both models miss many
genuine pairs. Threshold 0.40 is therefore a starting point supported by
these particular LFW diagnostics, not a universal or individually
calibrated confidence level. Image pairs share source images, so their
errors are correlated; the LFW sample is not the official cross-validated
protocol. These datasets do not establish performance for every age,
demographic, camera, pose, or user collection.

An earlier LFW center-crop sample (299 images, seed 42) gave both models
99.3% Top-1 retrieval. A separate 200-pair full-frame sample gave Buffalo_L
187/200 same-person accepts and 0/200 different-person accepts at 0.30;
FaceNet512 gave 185/200 and 0/200 at 0.50. The crop and pair construction
differ from the table above, so these are supporting diagnostics only.

To repeat the matched retrieval comparison, install optional `scikit-learn`
and run `.venv/bin/python scripts/evaluate_face_search.py --lfw-people --max-images
300 --seed 2026`. Pair evaluation: `.venv/bin/python scripts/evaluate_lfw_pairs.py
--pairs-per-class 200`; specify `--thresholds` to inspect other operating
points. LFW downloads are cached outside the repository.

## Vector-search runtime (benchmark)

See [PERFORMANCE.md](PERFORMANCE.md), the generated
[benchmark report](benchmarks/README.md) and
[CLUSTERING.md](CLUSTERING.md) for the latest local measurements, charts,
ANN recall and the grouping comparison including B-Cubed, ARI and
fragmentation. The latest report run measured p50 22.1 ms / 50.6 ms and
ANN recall@10 1.0000 / 0.9025 at 1,000 / 10,000 vectors (recall@50 0.9950 /
0.8275). The table below keeps the earlier reference run.

Isolated ChromaDB retrieval with synthetic 512-dimensional vectors, per
size 100 queries requesting up to 50 neighbors. It does not include image
loading, face detection, or embedding generation, and random vectors do not
measure identity accuracy.

| Indexed vectors | Query latency p50 | Query latency p95 |
| ---: | ---: | ---: |
| 1,000 | 8.6 ms | 13.1 ms |
| 10,000 | 25.3 ms | 33.7 ms |
| 100,000 | 166.4 ms | 189.3 ms |

These are one-run local measurements and depend on hardware and storage.
Repeat them on the target machine with
`.venv/bin/python scripts/benchmark_vector_search.py`. Search covers only images
indexed in this application's database; it does not search the public web.

## Face-grouping algorithm comparison (synthetic benchmark)

Immich uses an incremental DBSCAN-derived k-nearest-neighbour grouping: each
new face checks its nearest already-seen faces (`minFaces` default 3,
`maxDistance` default 0.6 cosine distance), joins an existing matching person
or becomes a core of a new person; results depend on queue/incremental order.
This project's previous algorithm used a greedy centroid loop with a
300-cluster merge cap, which fragmented large collections and could not merge
beyond 300 groups.

The current algorithm (`face_core/face_grouping.py`) combines both ideas and
adds cohesion splitting and tolerant refinement:

1. **Blocked vectorised centroid assignment** – deterministic, batches of
   512 faces, margin check to avoid ambiguous joins, memory stays bounded.
2. **Bounded-memory union-find centroid merge** – merges close clusters with
   block-wise distance evaluation instead of an O(K²) matrix, raising the
   merge capacity from 300 to 12,000 clusters.
3. **Cohesion split before refinement** – deterministic spherical 2-means
   splits incoherent clusters when the within-cluster cohesion gain reaches
   0.065 (cluster size >= 4, both sides >= 2); clusters with must-link pairs
   are protected. This breaks lookalike chains without relying on thresholds.
4. **DBSCAN-style core refinement** (`core_min_size=3`) with tolerance 0.04
   over 2 rounds – small valid clusters may join a clear core within
   `threshold - tolerance`; small clusters never attract or chain faces. Set
   `core_min_size=1` to disable refinement.
5. **Post-refine cohesion split** – removes false merges formed when a small
   cluster is absorbed across two lookalike identities.
6. **Validation and bounded proposals** – NaN/zero vectors and mixed
   dimensions are skipped and reported; merge proposals use block-wise heap
   selection instead of a full pair matrix.

Synthetic benchmark (`python scripts/benchmark_grouping.py`, seed 7, 1,520
faces from 200 synthetic identities, 15 lookalike pairs, 80 noise faces,
fixed `threshold=0.55`). **The embeddings are synthetic, not photos**; this
shows relative behavior and runtime, not real-world accuracy:

| Algorithm | Time | Clusters | Singletons | Precision | Recall | F1 | B-Cubed F1 | ARI | Fragmentation | False merges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| legacy centroid (300 merge cap) | 0.03 s | 608 | 420 | 1.000 | 0.629 | 0.773 | 0.819 | 0.772 | 0.521 | 0 |
| hybrid baseline (pre-split) | 0.05 s | 503 | 315 | 1.000 | 0.758 | 0.862 | 0.886 | 0.862 | 0.386 | 0 |
| **hybrid improved (default)** | **0.08 s** | **383** | **195** | **1.000** | **0.916** | **0.956** | **0.958** | **0.956** | **0.132** | **0** |
| hybrid (`core_min_size=1`, core refinement off) | 0.08 s | 609 | 421 | 1.000 | 0.628 | 0.772 | 0.818 | 0.771 | 0.521 | 0 |
| Immich-style sequential kNN (`min_faces=3`) | 0.33 s | 814 | 630 | 1.000 | 0.401 | 0.573 | 0.679 | 0.572 | 0.657 | 0 |
| agglomerative average (scikit-learn, optional) | 0.13 s | 862 | 671 | 1.000 | 0.356 | 0.525 | 0.645 | 0.524 | 0.682 | 0 |

The improved default keeps 100% pairwise precision (no identity mixing) and
zero false merges, while raising recall 0.758 -> 0.916 and F1 0.862 -> 0.956
over the pre-split hybrid. B-Cubed F1 rises 0.886 -> 0.958, ARI 0.862 ->
0.956, fragmentation falls 0.386 -> 0.132, and fully grouped identities rise
from 92 to 163 of 200. HDBSCAN is included in the script when the optional
`hdbscan` package is installed; it was not installed for this run. No O(K²)
full matrix was used: the bounded-memory merge is linear in blocks.

Robustness across thresholds (`baseline -> improved`):

| Dataset / threshold | Baseline P / R / F1 / false merges | Improved P / R / F1 / B-Cubed F1 / fragmentation / false merges |
| --- | --- | --- |
| 200 ids x8, 0.45 | 0.877 / 0.982 / 0.927 / 12 | 0.998 / 0.984 / 0.991 / 0.991 / 0.021 / 1 |
| 200 ids x8, 0.50 | 0.932 / 0.953 / 0.942 / 6 | 1.000 / 0.975 / 0.987 / 0.987 / 0.032 / 0 |
| 200 ids x8, 0.55 | 1.000 / 0.758 / 0.862 / 0 | 1.000 / 0.916 / 0.956 / 0.958 / 0.132 / 0 |
| 400 ids x8, 0.45 | 0.804 / 0.998 / 0.890 / 44 | 1.000 / 0.998 / 0.999 / 0.999 / 0.004 / 0 |
| 400 ids x8, 0.50 | 0.892 / 0.969 / 0.929 / 23 | 0.996 / 0.984 / 0.990 / 0.990 / 0.022 / 4 |
| 400 ids x8, 0.55 | 0.989 / 0.772 / 0.867 / 3 | 0.999 / 0.925 / 0.961 / 0.961 / 0.132 / 1 |
| 1000 ids x4, 0.45 | 0.938 / 0.915 / 0.927 / 27 | 0.998 / 0.921 / 0.958 / 0.968 / 0.105 / 2 |
| 1000 ids x4, 0.50 | 0.993 / 0.772 / 0.869 / 4 | 0.996 / 0.799 / 0.887 / 0.920 / 0.228 / 4 |
| 1000 ids x4, 0.55 | 1.000 / 0.535 / 0.697 / 0 | 0.999 / 0.608 / 0.756 / 0.837 / 0.425 / 1 |

At 400 identities and threshold 0.45, mixed identities fall from 88 to 0 and
false-merge clusters from 44 to 0. On 1000 identities with only 4 faces each,
recall remains limited at high thresholds (0.608, fragmentation 0.425, one
false merge at 0.55) because identities with 2-3 faces stay below
`core_min_size` and remain fragmented. This is the main known grouping limit
on synthetic data.

Order and block-size stability (400 ids x8): shuffled IDs with seeds 0, 1 and
2 produce identical results at 0.45 (503 clusters, F1 0.999, 0 false merges)
and 0.55 (692 clusters, F1 0.961, 1 false merge); assignment block sizes 64,
512 and 4096 produce identical groups.

Scaling of the improved hybrid on harsher synthetic sets (8 faces per
identity, `threshold=0.55`, 512 dimensions):

| Faces | Identities | Time | Groups | Peak traced Python memory |
| ---: | ---: | ---: | ---: | ---: |
| 4,800 | 600 | 0.30 s | 833 | 62.1 MiB |
| 12,000 | 1,500 | 1.07 s | 1,929 | 170.5 MiB |
| 24,000 | 3,000 | 3.05 s | 3,904 | 280.8 MiB |

Times and memory are one local CPU run and include grouping only, not face
detection or image loading. Peak memory comes from a second traced pass
(`tracemalloc`) and covers Python allocations of the grouping pass and its
input/result structures, not model inference or ChromaDB. The UI renders
groups in pages (10–100 groups per page) so thousands of groups do not load
thousands of thumbnails. Real accuracy still depends on the face model,
thresholds and image quality; see the LFW/CFP diagnostics above and review
groups manually.

## Incremental identity assignment benchmark (synthetic)

`python scripts/benchmark_incremental_assignment.py` (seed 11, 120 known
identities, 4 enrollment faces each, 930 stream faces: normal, borderline
low-quality, profile, ambiguous lookalike-pair and noise faces; 512
dimensions). The stream is split into half calibration / half held-out test.
For every method one base threshold from the same grid (0.46 to 0.74 in 0.04
steps) is chosen on the calibration half by F1, then evaluated on the test
half:

| Method | Chosen threshold | Precision | Recall | F1 | Wrong assignments | False-accept rate | Unassigned ambiguous/noise |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| legacy centroid | 0.46 | 0.932 | 1.000 | 0.965 | 31 | 0.067 | 12 |
| multi-prototype fixed | 0.46 | 0.932 | 1.000 | 0.965 | 31 | 0.067 | 12 |
| incremental adaptive | 0.46 | 0.998 | 0.993 | 0.995 | 1 | 0.002 | 42 |

The incremental run used margin 0.08, quality penalty max 0.05 and
missing-prototype penalty 0.03. In the latest report run, single-pass time on
this CPU (excluding threshold-grid calibration) was 1.76 s for the adaptive
path versus 0.79 s for the vectorised fixed multi-prototype baseline and
0.01 s for the legacy centroid loop; runtimes vary with host load. The
adaptive path is slower on this refactored baseline; its gain is fewer wrong
assignments (31 -> 1), not speed (an earlier unvectorised fixed scan took
4.19 s). A shuffled stream-order check produced identical decisions. These
are synthetic embeddings and one local run; they show the intended
precision/ambiguity trade-off on this synthetic protocol, not accuracy on
real photos. Auto-assignment stays off by default.

The generated [benchmark report](benchmarks/README.md) also breaks grouping
down by faces per identity (2, 3, 4 and 8 faces, 3 seeds). With the default
`core_min_size=3`, 2-face identities have mean recall 0.393 and F1 0.564 with
0.00 false-merge clusters; `core_min_size=2` gives the same recall with F1
0.563 and 0.33 false merges, while 3-face identities improve from recall
0.472 / F1 0.641 to 0.610 / 0.757 and 4-face identities from 0.630 / 0.772
to 0.730 / 0.844. The default stays at `core_min_size=3` because avoiding
false merges is the higher priority; `core_min_size=2` is an opt-in trade-off.

## Continuous cluster optimization benchmark (synthetic)

`python scripts/benchmark_cluster_optimization.py` (seed 21, 1,200 faces from
150 identities, 15 lookalike pairs, 256 dimensions; each identity starts as
two fragmented clusters, giving 300 initial clusters). Candidate pairs come
from indexed nearest-face lookup with a similarity floor (174 candidate
pairs versus 44,850 all pairs). The benchmark policy uses proposal threshold
0.62 and auto-merge threshold 0.76:

| State | Clusters | Pairwise precision | Pairwise recall | Pairwise F1 | B-Cubed F1 | ARI | Fragmentation | False merges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| initial fragmented (2x) | 300 | 1.000 | 0.429 | 0.600 | 0.667 | 0.599 | 1.000 | 0 |
| existing hybrid grouping (improved) | 150 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0 |
| optimized (indexed auto merges) | 162 | 1.000 | 0.954 | 0.977 | 0.980 | 0.976 | 0.080 | 0 |

The optimizer run took 0.18 s on this CPU for 1,200 faces (138 auto merges
from 150 proposals). The improved full grouping now solves this synthetic
protocol directly (F1 1.000, 0 false merges); the optimizer path still uses
its conservative auto-merge gate for existing profiles (F1 0.977, 0 false
merges). Old-face cluster membership stayed 1.000 unchanged after adding 30
new faces and rerunning; 20 of 20 injected unrelated faces were flagged as
outliers. These are synthetic embeddings and one local run. They show the
intended behavior on this protocol, not real-photo accuracy; the optimizer's
automatic mode remains off by default.

## End-to-end demo collection evaluation

`python scripts/evaluate_demo_cluster_optimization.py` builds a temporary demo
photo collection from drawn synthetic portraits (same style as
`scripts/demo_data.py`), indexes it in a temporary `FaceVectorStore` and runs
the real optimizer. Default run: 20 demo identities (6 faces each) split into
42 fragmented clusters, 4 lookalike pairs, 2 low-quality faces, 1 manually
confirmed protected identity and 6 unassigned faces (4 near known identities,
2 random noise). The same benchmark policy (proposal 0.62, auto-merge 0.76)
is used.

| State | Clusters | Pairwise precision | Pairwise recall | Pairwise F1 | B-Cubed F1 | ARI | Fragmentation | False merges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| initial fragmented demo | 41 | 1.000 | 0.402 | 0.573 | 0.674 | 0.563 | 0.952 | 0 |
| optimized demo | 21 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0 |

Performance and safety statistics from the same run:

| Measurement | Result |
| --- | --- |
| Optimizer runtime for 128 faces | 4.967 s (25.8 faces/s, single local CPU run) |
| Peak traced Python memory | 5.02 MiB |
| Candidate pairs versus all cluster pairs | 40 versus 820 (95.1% fewer) |
| Merge proposals / automatic merges applied | 22 / 20 |
| Outlier proposals / split proposals | 2 / 2 (review only) |
| Protected manual identity preserved | yes; 2 faces unchanged |
| Unassigned suggestions | 3 of 6 examined; 3 near known faces matched, 0 of 2 noise faces suggested |
| Rollback | restored every assignment; 1.35 s |

These numbers are one reproducible synthetic demo run, not real-photo or
Immich accuracy. Use `scripts/evaluate_demo_cluster_optimization.py --output report.json`
to save the full JSON report, or pass smaller `--identities` for a quick run.

## High-recall detection evaluation (no real-data numbers claimed yet)

The detection changes add configurable confidence/size/tile/scale/upscale/
pass-budget pseudo-policies, a selective secondary detector and an optional
SCRFD ONNX backend. **This environment did not contain WIDER FACE, CFP-FP,
AgeDB, CALFW, CPLFW or an authorized real photo collection, so no new
real-data detection or recognition benchmark numbers are claimed here.**

`scripts/evaluate_wider_detection.py` was extended for reproducible local
evaluation:

- Overall detection precision, recall and F1 at an IoU threshold.
- Requested size buckets: `<10`, `10-20`, `20-32`, `32-64`, `>=64 px`, plus
  legacy small/medium/large buckets.
- Blur, occlusion, pose and crowded-image breakdowns using WIDER attributes.
- Policy overrides `--profile`, `--min-confidence`, `--min-face-size` and
  `--tiling` to compare previous and improved pipelines on identical images.
- Average precision is reported as `null` with an explanation instead of a
  fabricated value; confidence-based AP needs calibrated detection scores.

Regression tests (`tests/test_high_recall_detection.py`) cover the critical
failure modes: a large foreground face must not skip tiled search for a tiny
background face, configurable confidence/size filters with rejection counts,
selective upscaling coordinate mapping, secondary-detector recovery and
detected-but-unrecognized/low-quality states. Unit tests
(`tests/test_scrfd_detector.py`) validate SCRFD decoding, letterboxing, NMS
and landmark alignment with an injected session; **no SCRFD accuracy claim
is made without model weights and a real benchmark run**.

Run on authorized local copies:

```bash
.venv/bin/python scripts/evaluate_wider_detection.py \\
  --root /path/to/WIDER_val --annotations /path/to/wider_face_val_bbx_gt.txt \\
  --profile maximum_accuracy --json-out wider.json
.venv/bin/python scripts/evaluate_pair_datasets.py --help   # AgeDB/CALFW/CPLFW/IJB-C pairs
.venv/bin/python scripts/evaluate_cfp_pairs.py --help
```

Live comparisons with Immich or Nextcloud Recognize are not claimed; use
`scripts/compare_clustering_results.py` with exported assignments from the
same images and protocol.

## Local dataset and comparison tools

No external datasets are bundled. These scripts evaluate local files you
provide and keep the dataset paths out of the repository:

- `scripts/evaluate_pair_datasets.py --dataset agedb|calfw|cplfw|ijb|manifest`: AgeDB three-column pair lists, LFW-style CALFW/CPLFW protocols, IJB template CSV pairs, or a generic JSON/CSV manifest. Uses the same raw-cosine verification metrics (AUC, EER, TAR@FAR, confidence intervals).
- `scripts/evaluate_wider_detection.py`: parses WIDER FACE annotation text and reports detection precision/recall at IoU 0.5, with a script-defined size breakdown (not the official easy/medium/hard subsets).
- `scripts/compare_clustering_results.py --truth truth.json --result name=path.json`: scores exported cluster assignments from this app or another tool (for example Immich or Nextcloud Recognize) with identical clustering metrics. A reproducible comparison requires the same face IDs, truth labels and protocol; no live external-app comparison is claimed here.

## Further diagnostics

- Larger CFP diagnostic: 50 same + 50 different pairs from each of the 10
  official folds (1,000 requested pairs); the pipeline scored 995 pairs
  using 1,696 of 1,699 usable images (AUC/EER/0.40 values in the table
  above).
- Controlled ArcFace preprocessing pilot (10 same + 10 different pairs per
  CFP fold, seed 20261123, 199 valid pairs): DeepFace-specific ArcFace
  normalization scored AUC 0.867 / EER 21.6%, while the current `base`
  normalization scored AUC 0.869 / EER 21.1%. At 0.40 they accepted 21/99
  and 26/99 genuine pairs respectively, with 0/100 different-person pairs
  accepted by either. No reason to change ArcFace preprocessing.
- Grouping thresholds are model-dependent: with ArcFace the existing 0.35
  threshold merged 62 identities into 35 groups (6.8% pairwise precision).
  At 0.55: 100% precision, 64.8% recall, but 127 groups. Do not reuse the
  Buffalo_L grouping threshold for ArcFace.
- Repeat/expand the CFP comparison:
  `.venv/bin/python scripts/evaluate_cfp_pairs.py /path/to/cfp --pairs-per-class 50 --seed 20261123 --models Buffalo_L ArcFace --thresholds 0.30,0.35,0.40,0.45,0.50 --embedding-cache /path/to/cache.npz --output /path/to/results.json`.
  `--pairs-per-class 0` uses all 7,000 official pairs. The optional cache
  contains derived face embeddings – keep it local and delete it afterwards.
- These diagnostics do not establish web-scale retrieval performance or a
  comparison with commercial services. Quality depends on source images,
  face size, pose, lighting, and the indexed collection. Review results
  manually; never use them as identity proof or for high-stakes decisions.

## Evaluating your own collection

Put images in one subdirectory per identity and run:

```bash
python scripts/evaluate_face_search.py data/demo_images
```

The report includes face-detection coverage, Top-1/Top-5 retrieval, and
same-identity recall versus different-identity false-accept rate at
selected thresholds. The included 32-image sample returned 100% Top-1 and
Top-5 retrieval. Images with zero or multiple detected faces are excluded
from identity scoring.
