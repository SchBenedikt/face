# Identity clustering and matching

Identity suggestions are derived from unit-length face embeddings. They are
review suggestions and never assign names automatically.

## Current pipeline

1. **Hybrid clustering** (`face_core/face_grouping.py`):
   - blocked vectorised centroid assignment in deterministic face-id order;
   - bounded-memory union-find merge of close centroids;
   - DBSCAN-style core refinement (`core_min_size=3`) so small clusters do
     not chain two identities together.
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

## Quality-aware references

Face crops get a local quality profile (`face_core/face_quality.py`):
size, sharpness, exposure, contrast and detector confidence. The score is a
reliability signal, not identity confidence. It is stored as scalar metadata
(`quality_score`, `detection_confidence`, `quality_flags`) and used to pick
reliable prototypes. Poor faces stay in the library and can still be matched
or reviewed. Missing quality metadata on older rows can be backfilled from
source images and stored boxes without re-embedding (`scripts/refine_quality.py`
or **Settings → Recognition model profile and face-quality diagnostics**).

## Measured grouping baseline (synthetic)

`python scripts/benchmark_grouping.py` (seed 7, 1,520 synthetic faces from
200 identities, 15 lookalike pairs, 80 noise faces, threshold 0.55; synthetic
embeddings are not photos):

| Algorithm | Time | Clusters | Precision | Recall | F1 | B-Cubed F1 | ARI | Fragmentation (split identities) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| legacy centroid | 0.05 s | 608 | 1.000 | 0.621 | 0.766 | 0.819 | 0.772 | 0.521 |
| hybrid (default) | 0.06 s | 503 | 1.000 | 0.752 | 0.859 | 0.886 | 0.862 | 0.386 |
| hybrid (refinement off) | 0.05 s | 609 | 1.000 | 0.621 | 0.766 | 0.818 | 0.771 | 0.521 |
| Immich-style sequential kNN | 0.48 s | 814 | 1.000 | 0.420 | 0.592 | 0.679 | 0.572 | 0.657 |
| agglomerative average (scikit-learn, optional) | 0.62 s | 862 | 1.000 | 0.366 | 0.536 | 0.645 | 0.524 | 0.682 |

All variants had zero false-merge clusters on this set. The agglomerative
baseline needs scikit-learn and is skipped when it is not installed. HDBSCAN
is also supported by the benchmark when the optional `hdbscan` package is
present, but it was not installed for this run. These numbers are one local
run (CPU) and show behavior on synthetic data only.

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
**Fast** and **Custom** remain available in Settings. The default detector
order is RetinaFace, MTCNN, OpenCV, with adaptive tiled retry for large images
that produce no full-frame face.
