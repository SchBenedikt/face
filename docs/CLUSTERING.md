# Identity clustering and matching

Identity suggestions are derived from unit-length face embeddings. They are
review suggestions and never assign names automatically.

## Current pipeline

The grouping code exposes eight explicit stages through
`group_embeddings_staged` (A input validation, B blocked assignment,
C cluster merge, C2 cohesion split, D density refinement, D2 post-refine
split, E constraint application, F proposal generation). It returns the
same groups as `group_embeddings` plus per-stage counts/timings in `stages`
and skipped-vector counts in `diagnostics`; `get_face_groups` stores this
report under `grouping_diagnostics` and computes proposals separately.

1. **Hybrid clustering** (`face_core/face_grouping.py`):
   - blocked vectorised centroid assignment in deterministic face-id order;
   - bounded-memory union-find merge of close centroids;
   - deterministic spherical 2-means cohesion split before refinement
     (`SPLIT_COHESION_GAIN=0.065`, cluster size >= 4, both sides >= 2) to
     break lookalike chains; clusters with must-link feedback stay together;
   - DBSCAN-style core refinement (`core_min_size=3`) with tolerance 0.04
     over 2 rounds so small valid fragments can join a clear core;
   - a second cohesion split after refinement cleans false merges created by
     absorption;
   - invalid/NaN vectors and rows with a different embedding dimension are
     skipped and counted (`skipped_invalid`, `skipped_dimension`).
2. **Learned constraints** (`face_core/identity_feedback.py`):
   - **same person** feedback is a must-link constraint;
   - **not the same people** feedback is a cannot-link constraint;
   - the latest decision for a face pair wins, and cannot-link wins when a
     must-link merge would violate it;
   - constraints are applied during assignment, cluster merge, density
     refinement and final must-link merging, and they also block or prefer
     named-person suggestions.
3. **Multi-prototype person suggestions** (`face_core/identity_matching.py`):
   - up to five diverse, quality-weighted reference faces per named person;
   - blended score from top-1, top-k mean and centroid similarity;
   - old rows without quality metadata use weight 1.0, so no reindex is
     needed.
4. **Review proposals** (`propose_cluster_merges`, `propose_cluster_splits`):
   - merge proposals list group pairs whose centroids are close but below
     the merge threshold (within 0.08 below it) and that have no
     different-person feedback;
   - split proposals flag the weakest member of a multi-face group when its
     similarity to the group center is at least 0.10 below the threshold;
   - proposals are ranking hints. They change nothing until the user confirms
     them in **Review groups**, which stores normal same-person or
     different-people feedback.

## Pipeline changes and index migration

A changed embedding model or detector requires new embeddings. Use
`face_core.index_migration` to build a shadow collection while the live
index stays searchable, validate it, then promote it with an atomic rename
sequence. Names are preserved by face id or cross-detector box matching, and
the old collection remains as a backup for rollback. See
[RELIABILITY.md](RELIABILITY.md#shadow-index-migration-and-atomic-switching).

## Quality-aware references

Face crops get a local quality profile (`face_core/face_quality.py`):
size, sharpness, exposure, contrast and detector confidence. The score is a
reliability signal, not identity confidence. It is stored as scalar metadata
(`quality_score`, `detection_confidence`, `quality_flags`) and used to pick
reliable prototypes. Poor faces stay in the library and can still be matched
or reviewed. Missing quality metadata on older rows can be backfilled from
source images and stored boxes without re-embedding (`scripts/refine_quality.py`
or **Settings → Recognition model profile and face-quality diagnostics**).

## Measured grouping quality (synthetic)

`python scripts/benchmark_grouping.py` (seed 7, 1,520 synthetic faces from
200 identities, 15 lookalike pairs, 80 noise faces, threshold 0.55; synthetic
embeddings are not photos):

| Algorithm | Time | Clusters | Singletons | Precision | Recall | F1 | B-Cubed F1 | ARI | Fragmentation | False merges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| legacy centroid | 0.03 s | 608 | 420 | 1.000 | 0.629 | 0.773 | 0.819 | 0.772 | 0.521 | 0 |
| hybrid baseline (pre-split) | 0.05 s | 503 | 315 | 1.000 | 0.758 | 0.862 | 0.886 | 0.862 | 0.386 | 0 |
| **hybrid improved (default)** | **0.08 s** | **383** | **195** | **1.000** | **0.916** | **0.956** | **0.958** | **0.956** | **0.132** | **0** |
| hybrid (`core_min_size=1`, core refinement off) | 0.08 s | 609 | 421 | 1.000 | 0.628 | 0.772 | 0.818 | 0.771 | 0.521 | 0 |
| Immich-style sequential kNN (`min_faces=3`) | 0.33 s | 814 | 630 | 1.000 | 0.401 | 0.573 | 0.679 | 0.572 | 0.657 | 0 |
| agglomerative average (scikit-learn, optional) | 0.13 s | 862 | 671 | 1.000 | 0.356 | 0.525 | 0.645 | 0.524 | 0.682 | 0 |

The improved default raises recall from 0.758 to 0.916 and F1 from 0.862 to
0.956 over the pre-split hybrid baseline at the same 100% pairwise precision,
with zero false-merge clusters. B-Cubed F1 rises 0.886 -> 0.958, ARI 0.862 ->
0.956, fragmentation falls 0.386 -> 0.132, and fully grouped identities rise
from 92 to 163 of 200 (the rest are fragmented or noise, none mixed). The
agglomerative baseline needs scikit-learn and is skipped when absent; HDBSCAN
is supported when installed but was not installed for this run. These are one
local CPU run on synthetic data, not photo accuracy.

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

On 400 identities at 0.45, mixed identities fall from 88 to 0 and false-merge
clusters from 44 to 0. The remaining weak spot is collections of small
identities (4 faces each) at a high threshold: identities with 2-3 faces can
stay below `core_min_size` and remain fragmented (recall 0.608, fragmentation
0.425, one false merge at 0.55).

Order and block-size stability on 400 ids x8: shuffling IDs with seeds 0, 1
and 2 gives identical results at both 0.45 (503 clusters, F1 0.999, 0 false
merges) and 0.55 (692 clusters, F1 0.961, 1 false merge), and assignment
block sizes 64, 512 and 4096 give identical groups.

Small and rare identities are broken down by faces per person (2, 3, 4, 8;
mean over 3 seeds, 300 identities per run, threshold 0.55) in the generated
[benchmark report](benchmarks/README.md) with charts in
[figures/identity_size.svg](benchmarks/figures/identity_size.svg). Mean recall
/ F1 with the default `core_min_size=3` versus `core_min_size=2`: 2 faces
0.393 / 0.564 versus 0.393 / 0.563 (false-merge clusters 0.00 -> 0.33);
3 faces 0.472 / 0.641 versus 0.610 / 0.757; 4 faces 0.630 / 0.772 versus
0.730 / 0.844; 8 faces 0.936 / 0.967 versus 0.950 / 0.974. The default stays
at `core_min_size=3` to avoid additional false merges on 2-face identities;
`core_min_size=2` is not enabled by default. Singletons and fully grouped,
fragmented and mixed identities are reported separately in the same report.

Scaling and traced memory (improved hybrid, threshold 0.55, 8 faces per
identity, 512 dimensions):

| Faces | Identities | Time | Groups | Peak traced Python memory |
| ---: | ---: | ---: | ---: | ---: |
| 4,800 | 600 | 0.30 s | 833 | 62.1 MiB |
| 12,000 | 1,500 | 1.07 s | 1,929 | 170.5 MiB |
| 24,000 | 3,000 | 3.05 s | 3,904 | 280.8 MiB |

Time and memory are from one local CPU run; peak memory is a second pass
under `tracemalloc`, covering Python allocations of the grouping pass and
its input/result structures (not model inference or ChromaDB). A fresh
report run measured 0.40 s / 2.71 s / 6.52 s with the same memory values;
timings vary with host load (see [benchmarks/README.md](benchmarks/README.md)).
Real photo accuracy depends on the face model, thresholds and image quality,
and is not established by these synthetic tests. [ROADMAP.md](ROADMAP.md)
lists open grouping and evaluation work.

## Duplicate named-person proposals

`FaceVectorStore.get_person_merge_proposals` compares multi-prototype models of
named people in both directions. A pair is proposed only when the lower of
the two directional best-prototype scores reaches the grouping threshold and
no learned different-person feedback connects the two people. The **People**
page shows these proposals and requires two-step confirmation before calling
`merge_persons`, which moves all faces to the target name and records the
merge, including the old and new person fields, in assignment history. Names
and faces are never deleted. After a merge, **Undo last merge** restores the
source person for faces whose latest history event is still that merge;
faces changed afterwards are skipped.

## Incremental identity assignment

`face_core/incremental_identity.py` adds opt-in incremental assignment for
new unnamed faces to existing named identities. It combines the existing
multi-prototype matcher with conservative decision rules:

1. **Vector-search candidates:** the caller retrieves similar individual
   faces (ChromaDB vector search in `FaceVectorStore`), maps their
   `person_id`s to candidate identities and scores only those candidates.
2. **Multiple references:** each candidate is scored with the existing
   quality-weighted diverse prototypes and the blended top-1 / top-k /
   centroid score. A single centroid is never the only comparison.
3. **Adaptive gate:** the required score rises for low-quality query faces
   (`quality_penalty_max`) and for identities with fewer prototypes than
   `min_prototypes_for_full_support`. The ambiguity margin also grows with
   the quality penalty. Thresholds are ranking heuristics, not calibrated
   probabilities.
4. **Ambiguity:** when the best candidate is below the effective threshold
   or its lead over the runner-up is smaller than the effective margin, the
   face stays unassigned. It never creates a new named identity.
5. **User corrections:** `same` feedback forces the linked person unless a
   `different` correction conflicts (cannot-link wins). Removing a name or
   reassigning a face records permanent different-person feedback against
   the old person's faces; faces with remove/undo history are skipped unless
   a newer same-person link exists. Manually named faces are never changed.
6. **Secondary resolver:** an optional callback can decide only difficult
   cases (near the threshold or margin). Its proposal must still pass the
   configured secondary threshold and margin. It is disabled by default and
   accepts any secondary model supplied by the caller; cross-model embedding
   spaces are never mixed.

`FaceVectorStore.assign_new_faces_incrementally(face_ids=None, policy=...,
apply=True)` runs the pass; `apply=False` returns decisions without writing.
Auto-assignment during batch processing is controlled by the setting
`incremental_assignment` (`off` default, `auto`). The default is **off**
because the thresholds are not externally calibrated. `scripts/benchmark_incremental_assignment.py`
compares the architecture with the centroid and fixed multi-prototype
baselines; see [EVALUATION.md](EVALUATION.md).

## Continuous cluster optimization

`face_core/cluster_optimizer.py`, `FaceVectorStore.optimize_clusters` and
`face_core/cluster_optimization_job.py` add a continuous optimization pass
for existing named-person profiles:

- **Indexed candidate search:** duplicate groups are found through
  vector-search hits on prototype faces plus explicit same-person feedback;
  the optimizer never builds an all-pairs cluster matrix.
- **Multiple references and consistency:** candidate groups are scored in
  both directions with quality-filtered multi-prototype match scores,
  prototype support consistency and centroid similarity.
- **Quality and outlier checks:** low-quality faces are excluded from
  prototype selection while at least one reliable face exists. Weak cluster
  members, low-quality faces and inconsistent members are reported as
  outlier/split proposals for review and are never changed automatically.
- **Automatic merges:** only high-confidence duplicate proposals are merged
  automatically, and only when both groups have no manually confirmed face
  (or when the explicit policy allows it). Manual identities are protected.
- **Permanent constraints:** different-person feedback blocks a merge;
  same-person feedback raises a pair to a must-link proposal; conflicting
  constraints keep the groups apart. Manual removals and reassignments are
  learned as different-person feedback.
- **Reevaluation:** the pass can dry-run incremental assignment for
  previously unassigned faces and report suggestions; applying them is
  opt-in (`apply_unassigned`).
- **Prototype updates:** representative prototypes are rebuilt from the
  quality-filtered faces on every profile build; profile update reports list
  the selected prototypes, exclusions and outliers.
- **Background job, checkpoints, reversibility:**
  `cluster_optimization_jobs` runs one daemon job per store with progress,
  cancellation, status and report persistence
  (`cluster_optimization_job.json`, `cluster_optimization_report.json`).
  Applied actions are appended to `cluster_optimization_checkpoint.json` and
  can be rolled back while still the latest edit; faces changed afterwards
  are skipped. Manual runs are available in **Settings**, `scripts/optimize_clusters.py`
  and the store API. The setting `cluster_optimization` defaults to `off`
  (`review` records proposals in the background, `auto` also merges
  validated unprotected duplicate groups).
- **Periodic runs:** while the app is open, a scheduler checks the setting and
  starts a background pass when `cluster_optimization_interval_hours`
  (default 24, range 1-168) has elapsed since the last finished run. The
  setting is off by default, so no periodic work starts without explicit opt-in.

The synthetic benchmark in `scripts/benchmark_cluster_optimization.py` and
the end-to-end demo collection evaluation in
`scripts/evaluate_demo_cluster_optimization.py` are recorded in
[EVALUATION.md](EVALUATION.md).

## Background refinement and defaults

Quality metadata for older index rows can be filled in the background from
**Settings**: the job reports processed/total, updated, remaining, speed and
ETA, can be cancelled, persists its status to `refinement_job.json` and
resumes by skipping already-scored faces. Identity grouping itself is
recomputed on demand in a vectorised pass; review proposals, learned feedback
and manual naming/undo stay in control. Nothing assigns names automatically.

The default recognition profile is **Maximum Accuracy** (conservative grouping
threshold and ambiguity margin for the validated primary model). **Balanced**,
**Fast** and **Custom** remain available in Settings. Auto detection uses
RetinaFace only (MTCNN/OpenCV are explicit opt-ins), with adaptive tiled retry
for large images that produce no full-frame face.
