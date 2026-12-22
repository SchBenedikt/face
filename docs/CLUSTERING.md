# Identity clustering and matching

Identity suggestions are derived from unit-length face embeddings. They are
review suggestions and never assign names automatically.

## Current pipeline (1.8.0)

The default grouping path is the two-tier mutual-kNN graph in
`face_core/face_grouping.py`. `group_embeddings_staged` returns the same
groups as `group_embeddings` plus per-stage counts/timings in `stages` and
skipped-vector counts in `diagnostics`; `get_face_groups` stores this report
under `grouping_diagnostics` and computes review proposals separately.
Stages: **A** input validation, **B** neighbor graph, **C** graph components,
**E** learned constraints, **D** cluster refinement, **F** proposal generation
(optional).

1. **Two-tier mutual-kNN graph** (`face_core/face_grouping.py`):
   - **A:** unit-normalise valid embeddings, skip NaN/zero/mixed-dimension
     rows and sort deterministically by face ID;
   - **B:** bounded top-`k_neighbors` (default 20) cosine neighbour search and
     mutual edges. Strong mutual edges (`similarity >= threshold`, default
     0.45 for the calibrated Buffalo_L operating point / 0.50 in the active
     Maximum Accuracy profile) form identity cores. Weak mutual edges
     (`weak_threshold`, default `threshold - 0.09` = 0.36) only attach an
     unambiguous singleton to one core with at least `core_min_size` faces
     (default 3) or pair two exclusive singletons; a weak edge never merges
     two multi-face cores. Cannot-link feedback is checked before every
     union. An articulation-point check detaches single faces bridging two
     otherwise unrelated components;
   - neighbour search uses exact row-blocked cosine search below 50,000 valid
     faces and a deterministic IVF-Flat index from 50,000 faces
     (`neighbor_backend="auto"`; `"exact"` and `"ivf"` can be forced;
     `ivf_nlist`/`ivf_nprobe` override the index). Retrieved candidates are
     exact-reranked and all returned scores are exact cosine dots;
   - **C:** connected components (singletons included);
   - **E:** learned must-link/cannot-link constraints. Must-link pairs merge
     components while respecting cannot-link; a conflicting cannot-link
     always wins;
   - **D (default `refine=True`):** bounded core attachment. An unambiguous
     singleton may join a core down to `threshold - attach_tolerance`
     (default **0.015**) using the core centroid, but the core centroid must
     also beat the singleton's strongest single-face neighbour by the
     ambiguity margin (`max_affinity` guard). Only one-face clusters move;
     multi-face clusters are never split, and must-link clusters and
     cannot-link pairs are never violated. This recovers isolated missed
     views without letting lookalike singletons be absorbed by a wrong core;
   - optional singleton-pair recovery (`pair_recovery_margin`, default
     `None`/off) pairs exclusive mutual-best singletons down to
     `weak_threshold - 0.02` with a clear margin. It stays opt-in because on
     the extension benchmark it recovered one additional identity but split
     one noisy identity (clustered pairwise recall 0.9934);
   - invalid/NaN vectors and rows with a different embedding dimension are
     skipped and counted (`skipped_invalid`, `skipped_dimension`).
2. **Learned constraints** (`face_core/identity_feedback.py`):
   - **same person** feedback is a must-link constraint;
   - **not the same people** feedback is a cannot-link constraint;
   - the latest decision for a face pair wins, and cannot-link wins when a
     must-link merge would violate it;
   - constraints are applied during graph union, must-link merging and
     stage D refinement, and they block or prefer named-person suggestions.
3. **Multi-prototype person suggestions** (`face_core/identity_matching.py`):
   - up to five diverse, quality-weighted reference faces per named person;
   - blended score from top-1, top-k mean and centroid similarity;
   - manually trusted faces fill prototype slots first; unreviewed automatic
     assignments add supplemental diversity with bounded trust weight (0.5
     high-tier, 0.15 provisional) and trust-weighted centroid contribution,
     so a mistaken automatic label cannot replace manual anchors;
   - old rows without quality metadata or assignment history use weight 1.0,
     so no reindex is needed.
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

## Measured grouping quality (1.8.0)

### Nextcloud 2026 grouping cache (grouping-only re-evaluation)

`scripts/evaluate_nextcloud_grouping_cache.py` re-groups the cached 1.7.0
SCRFD/Buffalo_L detections of the 1,383-image original and 1,726-image
extension benchmarks together (3,109 images, 3,101 accepted detections with
box dimension >= 0.03) and evaluates original, extension, per-dataset and
combined subsets with the reference evaluator. All labels are raw benchmark
labels; CASIA-WebFace label conflicts were audited separately and **not**
changed (see the technical report). Pairwise metrics treat ungrouped
detections as singletons; clustered metrics use assigned detections only.

| Set | Version | Fully intact | One group + noise | Split | All noise | Ungrouped det. | Pairwise P / R / F1 | Clustered R / F1 | Mixed clusters (faces) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Original (475 ids) | 1.7.0 | 475 | 0 | 0 | 0 | 0 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 | 0 (0) |
| Original (475 ids) | **1.8.0** | 475 | 0 | 0 | 0 | 0 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 | 0 (0) |
| Extension (712 ids) | 1.7.0 | 683 | 18 | 0 | 11 | 44 | 0.994780 / 0.967147 / 0.980769 | 1.000 / 0.997383 | 4 (22) |
| Extension (712 ids) | **1.8.0** | **684** | 17 | 0 | 11 | **43** | **0.994786 / 0.968216 / 0.981321** | 1.000 / 0.997386 | 4 (22) |
| Combined (799 ids) | 1.7.0 | 770 | 18 | 0 | 11 | 44 | 0.980273 / 0.980883 / 0.980578 | 1.000 / 0.990038 | 6 (55) |
| Combined (799 ids) | **1.8.0** | **771** | 17 | 0 | 11 | **43** | **0.980286 / 0.981505 / 0.980895** | 1.000 / 0.990045 | 6 (55) |

1.8.0 attaches one isolated CASIA face to its existing core (stage D); no
existing identity splits, no mixed cluster grows, and original performance
is unchanged. Opt-in pair recovery (`pair_recovery_margin=0.04`) reaches 685
extension / 772 combined intact and recall 0.969017 / 0.981971, but splits
one extension identity (clustered recall 0.993428), so it is **not** default.
The aspirational 695/712 intact target is not reached; the remaining
disagreements are dominated by CASIA label noise (28 audited labels with
obvious mixed identities; the 44->43 ungrouped detections are mostly such
noise faces) and a few genuinely hard profile/low-quality faces. Raw results:
[`benchmarks/nextcloud_grouping_180.json`](benchmarks/nextcloud_grouping_180.json).

### Synthetic refinement ablation

`scripts/benchmark_refinement_ablation.py` reproduces the deterministic
synthetic robustness matrix (seed 7; weak threshold = threshold - 0.09, margin
0.05, core 3, k=20). The table compares the 1.7.0 mutual-kNN output
(`refine=False`) with the 1.8.0 default (`refine=True`, attach tolerance 0.015
and max-affinity margin guard) from
[`benchmarks/synthetic_refinement_ablation.json`](benchmarks/synthetic_refinement_ablation.json):

| Dataset / threshold | 1.7.0 P / R / F1 / false-merge clusters | 1.8.0 P / R / F1 / false-merge clusters |
| --- | --- | --- |
| 200 ids x8, 0.45 | 0.8953 / 0.9852 / 0.9381 / 10 | 0.8953 / 0.9852 / 0.9381 / 10 |
| 200 ids x8, 0.50 | 0.9664 / 0.9746 / 0.9705 / 3 | 0.9665 / 0.9773 / 0.9719 / 3 |
| 200 ids x8, 0.55 | 1.000 / 0.9197 / 0.9582 / 0 | 1.000 / 0.9280 / 0.9626 / 0 |
| 400 ids x8, 0.45 | 0.8670 / 0.9947 / 0.9265 / 29 | 0.8675 / 0.9984 / 0.9283 / 29 |
| 400 ids x8, 0.50 | 0.9729 / 0.9752 / 0.9741 / 6 | 0.9734 / 0.9914 / 0.9823 / 6 |
| 400 ids x8, 0.55 | 1.000 / 0.9225 / 0.9597 / 0 | 1.000 / 0.9342 / 0.9660 / 0 |
| 1000 ids x4, 0.45 | 0.9482 / 0.9376 / 0.9429 / 18 | 0.9482 / 0.9376 / 0.9429 / 18 |
| 1000 ids x4, 0.50 | 0.9990 / 0.8334 / 0.9087 / 1 | 0.9990 / 0.8334 / 0.9087 / 1 |
| 1000 ids x4, 0.55 | 1.000 / 0.6460 / 0.7849 / 0 | 1.000 / 0.6466 / 0.7854 / 0 |

The default refinement never increases false-merge clusters across this
matrix. The max-affinity guard was added after an earlier tolerance 0.02 /
no-guard variant produced one extra small-identity false merge at 1000 ids x4
threshold 0.50; attach tolerance 0.015 and the guard retain the Nextcloud gain
while keeping that synthetic case unchanged. Pair recovery adds recall but
remains opt-in because it split one real benchmark identity (see above).
Synthetic embeddings test graph mechanics and trade-offs, not photo accuracy;
older legacy/Immich/agglomerative baseline rows are still printed by
`scripts/benchmark_grouping.py`.

### Scaling and measured 100k-face run

`scripts/benchmark_scaling.py` samples deterministic subsets of the local
100,000-face CASIA-WebFace archive (512-d, raw noisy identity labels) and
measures grouping with exact blocked cosine search versus the IVF-Flat backend
(default auto switches at 50,000 faces):

| Faces | Backend | Time | Pairwise P / R / F1 | Process peak RSS* | IVF nlist / nprobe |
| ---: | --- | ---: | --- | ---: | --- |
| 1,000 | exact | 0.050 s | 0.989882 / 0.867061 / 0.924409 | 263.2 MB | - |
| 1,000 | IVF | 0.069 s | 0.989637 / 0.846381 / 0.912420 | 262.2 MB | 32 / 8 |
| 5,000 | exact | 0.517 s | 0.990779 / 0.884034 / 0.934367 | 436.3 MB | - |
| 10,000 | exact | 1.461 s | 0.991187 / 0.853423 / 0.917160 | 508.4 MB | - |
| 10,000 | IVF | 1.039 s | 0.991270 / 0.847629 / 0.913839 | 371.0 MB | 100 / 15 |
| 20,000 | exact | 5.926 s | 0.992039 / 0.794900 / 0.882595 | 566.9 MB | - |
| 20,000 | IVF | 2.211 s | 0.992131 / 0.791051 / 0.880254 | 498.0 MB | 141 / 21 |
| **100,000** | **exact** | **117.239 s** | **0.994444 / 0.681971 / 0.809086** | **1290.4 MB** | - |
| **100,000** | **IVF** | **29.870 s** | **0.994614 / 0.681239 / 0.808627** | **1421.9 MB** | **316 / 47** |

\*Process high-water RSS includes loading the full `.npz` archive and, for
rows run after smaller sizes in the same process, prior allocations; it is an
upper bound, not a per-stage heap measurement. At 100k faces IVF is 3.9x
faster with +0.00017 precision and -0.00073 recall (F1 -0.00046) and fewer
mixed clusters (422 -> 376). Exact search stays the default below 50k because
shallow lists there can lose more recall for little time gain (1k IVF recall
-0.0207). All rows use the final 1.8.0 default `attach_tolerance=0.015`. No
500k/1M run was measured; the O(N log N)-style index is expected to help more
as N grows, but that is an extrapolation, not a claim. Details:
[`benchmarks/scaling_results.json`](benchmarks/scaling_results.json).

**100,000-face IVF operating-point sweep** (`scripts/benchmark_ivf_sweep.py`,
[`benchmarks/ivf_sweep_100k.json`](benchmarks/ivf_sweep_100k.json), same
archive/seed/grouping parameters):

| nlist / nprobe | Time | Pairwise P / R / F1 | Mixed clusters |
| --- | ---: | --- | ---: |
| 316 / 8 | 10.302 s | 0.994964 / 0.677970 / 0.806434 | 324 |
| 316 / 16 | 14.594 s | 0.994750 / 0.679289 / 0.807296 | 333 |
| 316 / 32 | 21.665 s | 0.994717 / 0.680823 / 0.808368 | 358 |
| **316 / 47 (auto default)** | **32.291 s** | **0.994614 / 0.681239 / 0.808627** | **376** |
| 316 / 94 | 53.430 s | 0.994553 / 0.681672 / 0.808912 | 400 |
| 128 / 19 | 24.343 s | 0.994805 / 0.679745 / 0.807636 | 367 |
| 512 / 77 | 33.816 s | 0.994497 / 0.681579 / 0.808828 | 393 |

The default row reproduces the scaling IVF metrics exactly. Lowering nprobe
to 8 is about 3.1x faster than the default with F1 -0.0022; raising nprobe to
94 costs about 65% more time for F1 +0.0003, so the default 316 / 47 remains
the balanced choice. Sweep peak RSS rises from 1418.6 to 1622.9 MB because the
process high-water mark includes earlier configurations.

Small identities (e.g. 4 faces each at threshold 0.55) remain the main
fragmentation weakness: recall 0.6466 and 385/1000 fragmented identities in
the synthetic matrix; `core_min_size=3` is retained because lowering it
increases false merges. Synthetic identity-size charts in
[benchmarks/README.md](benchmarks/README.md) remain diagnostic.

Real photo accuracy depends on the face model, thresholds and image quality.
[ROADMAP.md](ROADMAP.md) lists open grouping and evaluation work.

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
7. **Confidence tiers and uncertainty (1.8.0):** decisions include
   `confidence_tier` (`high`, `provisional`, `ambiguous`, `unknown`,
   `unrecognized`, `blocked`) and an `uncertainty` dict with
   `score_minus_threshold`, `margin_minus_requirement` and
   `prototype_support`. These are ranking diagnostics, **not calibrated
   probabilities**. The tier is written to `assignment_history`; batch
   results include `confidence_tier_counts` and `assigned_tier_counts`.
8. **Trust-bounded prototypes (1.8.0):** unreviewed automatic assignments
   contribute bounded evidence (`assignment_trust_weight`: manual/legacy
   1.0, high-tier auto 0.5, provisional auto 0.15). Trusted anchors fill
   prototype slots first; provisional faces only add supplemental diversity
   and cannot pull the centroid towards themselves. In the deterministic
   synthetic drift benchmark (24 identities, 5 anchors, 4 sessions, 3 arrival
   orders; synthetic embeddings) this kept 100% manual prototypes vs 36.8% for
   unrestricted updates, raised precision 0.9686 -> 0.9724 and recall 0.5347
   -> 0.6111 at 5 wrong assignments, and removed order sensitivity. Raw data:
   [`benchmarks/identity_drift_results.json`](benchmarks/identity_drift_results.json).

`FaceVectorStore.assign_new_faces_incrementally(face_ids=None, policy=...,
apply=True)` runs the pass; `apply=False` returns decisions without writing.
`FaceService.assign_unassigned_faces(...)` and `POST /faces/assign` expose a
validated dry-run/apply wrapper (dry run is the default). Auto-assignment
during batch processing is controlled by the setting
`incremental_assignment` (`off` default, `auto`). The default is **off**
because the thresholds are not externally calibrated.
`scripts/benchmark_incremental_assignment.py` compares the architecture with
the centroid and fixed multi-prototype baselines; on the Nextcloud holdout
(667 held-out detections, 15% per multi-face cluster) incremental assignment
attached 652/667 with 650 correct, 2 wrong (precision 0.996933, coverage
0.977511); see [EVALUATION.md](EVALUATION.md) and the technical report.

## Stateless embedding clustering

`FaceService.cluster_embeddings` defaults to the deterministic hybrid engine
(the same two-tier mutual-kNN graph and bounded core refinement as indexed
grouping), preserving singleton output (`min_size=1` default) and returning
clusters sorted by size then first input index. `engine="greedy"` keeps the
legacy input-order centroid algorithm; `threshold`, `margin`,
`core_min_size` and `min_size` are validated. `POST /cluster/embeddings`
accepts the same optional `engine`, `margin`, `core_min_size` and `min_size`
fields. Named identities and learned constraints are available only through
the indexed store API.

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
**Fast** and **Custom** remain available in Settings. Auto detection prefers
SCRFD and falls back to RetinaFace (MTCNN/OpenCV are explicit opt-ins), with
adaptive tiled retry for large images that produce no full-frame face.
