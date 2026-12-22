# Face 1.8.0 experiment log

Baseline commit: `16478e5` (Face 1.7.0). All experiments below were run on the
local CPU environment (aarch64 Linux, Python 3.12.14, NumPy 2.5.4) with the
reproducible scripts listed in the technical report. No external service,
model weights or labels were modified. Synthetic embedding benchmarks test
algorithm mechanics, not real-photo accuracy.

## E1 — Reproduce the 1.7.0 Nextcloud grouping baseline

- **Hypothesis:** The reported 1.7.0 grouping snapshot can be reproduced from
  cached detections with the reference evaluator unchanged.
- **Configuration:** `scripts/evaluate_nextcloud_grouping_cache.py`;
  threshold 0.45, weak threshold 0.36, margin 0.05, core size 3, k=20,
  min cluster size 2, min box dimension 0.03; 3,109 combined images.
- **Baseline:** snapshot `snapshot_combined.csv` from the benchmark checkout.
- **Result:** reproduced original 475/475 intact, P/R/F1 1.000, 0 splits;
  extension 683/712 intact, P 0.994780 / R 0.967147 / F1 0.980769, split 0,
  all-noise 11, ungrouped 44, mixed clusters 4 (22 faces); combined 770/799
  intact, P 0.980273 / R 0.980883 / F1 0.980578, mixed clusters 6 (55 faces).
- **Cost:** grouping only on cached embeddings; no inference.
- **Decision:** baseline accepted as reference for refinement experiments.

## E2 — Bounded singleton core attachment (stage D)

- **Hypothesis:** Faces isolated by a slightly too high threshold can safely
  attach to an existing strong core when the core centroid is reliable and
  the attachment is unambiguous, without splitting or merging cores.
- **Change:** `refine=True` in `group_embeddings_staged`; singleton-only
  attachment down to `threshold - attach_tolerance`; ambiguity margin applies;
  multi-face clusters locked; must-link clusters and cannot-link pairs kept.
- **Sweep:**
  - tolerance 0.04/default without guard: additionally merged noisy/synthetic
    small identities; rejected.
  - tolerance 0.01: no official Nextcloud gain; rejected.
  - tolerance 0.02 without guard: one extra synthetic false-merge cluster at
    1000 ids x4 threshold 0.50; rejected.
  - tolerance 0.015: official extension intact 683 -> 684, combined 770 -> 771,
    split 0, mixed unchanged.
- **Result (final):** extension P 0.994786 / R 0.968216 / F1 0.981321,
  ungrouped 44 -> 43; original unchanged at 1.000; combined F1 0.980895.
  Synthetic matrix: zero added false-merge clusters at all nine
  dataset/threshold cells.
- **Cost:** sub-second on the cached benchmark combined set; negligible in
  grouping diagnostics.
- **Decision:** enable by default (`DEFAULT_ATTACH_TOLERANCE = 0.015`).

## E3 — Max-affinity guard for stage D

- **Hypothesis:** A singleton whose strongest single-face neighbour is closer
  than the candidate core centroid (allowing for the ambiguity margin) is a
  lookalike or ambiguous face and must not be attached.
- **Variants tested:**
  - No guard: false merge at 1000 ids x4, threshold 0.50.
  - Strict guard (`core centroid >= strongest neighbour`): fixed 0.50 but a
    small false merge remained at 0.45.
  - Margin-aware guard (`core centroid >= strongest neighbour + margin`):
    eliminated all synthetic additions; retained official 684/771 gain.
- **Result:** final synthetic ablation has 0 added false-merge clusters;
  precision is unchanged or slightly higher, recall/F1 improved at 6 of 9
  cells and unchanged at 3.
- **Cost:** one top-1 similarity lookup per singleton; no measurable benchmark
  cost.
- **Decision:** enable with default refinement; regression tests cover the
  lookalike geometry.

## E4 — Optional singleton-pair recovery

- **Hypothesis:** Two exclusive mutual-best singletons below the core
  threshold may form a reliable two-face identity.
- **Configuration:** `pair_recovery_margin=0.04`, otherwise default 1.8.0
  grouping.
- **Result:** extension intact 685 (from 684), combined 772 (from 771),
  pairwise recall 0.969017 / 0.981971, but **1 split identity** in the
  extension benchmark (clustered pairwise recall 0.993428 vs 1.000 before);
  synthetic recall rises further.
- **Regressions:** identity split acceptable only for an opt-in review mode,
  not for default precision-first grouping.
- **Decision:** keep implemented and documented, default `None` (off).

## E5 — CASIA-WebFace label audit / target check

- **Hypothesis:** Part of the gap to the aspirational 695/712 intact target is
  raw CASIA-WebFace label noise rather than grouping errors.
- **Method:** inspected the extension ungrouped/mixed cases via local contact
  sheets under untracked `work/face180` (no images added to the repository);
  compared source labels and visual identity; inspected mixed extension
  clusters.
- **Finding:** 28 CASIA labels are suspect/conflicting (different source names
  for the same public person or noisy images); the 4 mixed extension clusters
  contain labels that appear to be the same public person under different
  dataset identities. Labels were **not** edited and no benchmark definition
  was changed.
- **Decision:** report raw-label metrics only; do not claim met targets.
  Better label auditing is a limitation/future work, not a 1.8.0 metric fix.

## E6 — Synthetic refinement ablation

- **Hypothesis:** Default refinement improves recall without new false merges
  across datasets/thresholds compared with 1.7.0 mutual-kNN.
- **Configuration:** `scripts/benchmark_refinement_ablation.py` (reproduces
  the committed JSON exactly) using `benchmark_grouping.make_data`; weak
  threshold = threshold - 0.09, margin 0.05, core size 3, k=20;
  `refine=False` (1.7.0), default 1.8.0 (`refine=True`, tolerance 0.015, guard),
  and optional pair recovery; 200x8, 400x8, 1000x4 at 0.45/0.50/0.55.
- **Result:** default is never worse in false-merge count (0 added in 9 cells)
  and improves recall/F1 in 6 cells; pair recovery improves recall further but
  was not adopted due to E4. Detailed table in
  `docs/benchmarks/synthetic_refinement_ablation.json` and `CLUSTERING.md`.
- **Decision:** default accepted; pair recovery opt-in.

## E7 — IVF-Flat grouping neighbor backend and 100k scaling

- **Hypothesis:** Exact blocked cosine search becomes the grouping bottleneck
  at 100k faces; a small deterministic IVF-Flat index with exact reranking can
  cut runtime with negligible quality loss.
- **Change:** new `face_core/neighbor_index.py`; `neighbor_backend="auto"`
  (exact below 50,000 valid faces, IVF at/above), optional `ivf_nlist`,
  `ivf_nprobe`; exact cosine rerank and reported similarities; returned
  index diagnostics.
- **Dataset/config:** 100,000-face CASIA-WebFace archive
  `datasets/cache/large_scale_100k/casia_100k.npz`, 512-d, raw labels,
  deterministic subsample seed 0, threshold 0.45, weak 0.36, margin 0.04,
  core 3, k=20.
- **Results (final default `attach_tolerance=0.015`; regenerated in E14):**
  exact vs IVF: 1,000 faces 0.050 s vs 0.069 s (IVF recall loss 0.0207);
  10,000 1.461 s vs 1.039 s; 20,000 5.926 s vs 2.211 s; 100,000
  **117.239 s vs 29.870 s (3.9x)**, P 0.994444 vs 0.994614, R 0.681971 vs
  0.681239, F1 0.809086 vs 0.808627, mixed clusters 422 vs 376. Process
  high-water RSS 1,290.4 MB exact / 1,421.9 MB IVF (includes archive loading
  and prior sizes in the shared process).
- **Regression/cost:** shallow lists lose recall in IVF (1k -0.0207), and IVF
  setup costs more time below ~10k; auto threshold 50k keeps exact search for
  normal libraries. 500k/1M were not measured.
- **Decision:** enable auto backend at 50k; default exact below; document 1M
  as extrapolation only. Unit test verifies exact equivalence when
  `nprobe=nlist`, determinism and grouping backend parity/valid handling.

## E8 — Confidence tiers, uncertainty and `/faces/assign`

- **Hypothesis:** Exposing why an incremental assignment is high/provisional/
  ambiguous improves review safety and enables trust-bounded updates without
  changing the 1.7.0 acceptance policy.
- **Change:** `confidence_tier` and `uncertainty` on decisions
  (`score_minus_threshold`, `margin_minus_requirement`,
  `prototype_support`); counts in batch result; history stores tier;
  HTTP `POST /faces/assign` with dry run default, policy validation,
  `face_ids`, `limit`, `candidate_results`, `actor`, `apply`; service wrapper.
- **Result:** Nextcloud holdout policy unchanged: 652/667 attached
  (coverage 0.977511), 650 correct / 2 wrong (precision 0.996933). Tiers are
  ranking diagnostics and **not** calibrated probabilities; no reliability
  diagram calibration was performed.
- **Cost:** negligible extra dict fields; dry-run gives review without writes.
- **Decision:** ship; leave `incremental_assignment=off` default.

## E9 — Trust-bounded prototype updates / identity drift

- **Hypothesis:** Allowing unreviewed automatic assignments to become full
  prototypes/centroid evidence causes self-reinforcing drift; down-weighting
  them and preferring manual/legacy anchors prevents contamination.
- **Change:** `assignment_trust_weight` (manual/legacy 1.0, high auto 0.5,
  provisional auto 0.15); shared `build_prototype_model` used by vector-store
  person prototypes and profile; trusted anchors fill slots first, automatic
  faces only add supplemental diversity and weight centroid contributions.
- **Simulation:** `scripts/benchmark_identity_drift.py`, synthetic 128-d,
  24 identities, 6 lookalike pairs, 5 manual anchors, 4 sessions, 3 arrival
  orders, 4 prototypes; tests production `select_identity` and
  `build_prototype_model`.
- **Results:** legacy precision 0.968603 (range 0.962733-0.974522), recall
  0.534722, 5.0 mean wrong (4-6 across orders), mean centroid similarity to
  true base 0.983205, manual prototype fraction 0.368055. Bounded precision
  **0.972376**, recall **0.611111**, 5.0 wrong (all orders identical),
  centroid similarity **0.983756**, manual prototype fraction **1.000**.
- **Caveats:** synthetic cohort; recall gain comes from cleaner prototypes,
  not more aggressive thresholds; wrong count ties at 5, while order
  sensitivity and manual prototype retention improve.
- **Decision:** enable trust weighting by default. No historical-snapshot or
  automatic rollback of automatic assignments was added in 1.8.0.

## E10 — Stateless `cluster_embeddings` hybrid default

- **Hypothesis:** The Python/HTTP stateless clustering API should use the same
  deterministic graph/refinement logic as indexed grouping instead of the
  order-sensitive greedy centroid loop.
- **Change:** `FaceService.cluster_embeddings` defaults to `engine="hybrid"`
  (two-tier mutual-kNN + bounded refinement, singleton output preserved,
  deterministic sorting); `engine="greedy"` retains legacy behavior; validated
  `margin`, `core_min_size`, `min_size`; HTTP accepts same fields.
- **Tests:** backward-compatible default shape, singleton preservation,
  invalid engine/parameter validation; no benchmark claim beyond determinism.
- **Decision:** ship; legacy engine remains selectable.

## E11 — Incremental holdout on combined Nextcloud cache

- **Hypothesis:** The 1.8.0 trust/tier changes should not change the measured
  acceptance policy or lose corrections.
- **Protocol:** deterministic 15% per multi-face cluster holdout from the
  combined cache; 667 held-out detections; existing policy.
- **Result:** 652 attached, 650 correct, 2 wrong (P 0.996933, coverage
  0.977511) — same counts as 1.7.0. No manual corrections were lost; trust
  tiers/history added and API dry run verified by tests.
- **Decision:** keep policy defaults; ship observability/trust changes.

## E12 — Rejected or unverified directions

- **Global threshold changes:** not adopted on raw Nextcloud labels; risk of
  overfitting the final benchmark and hurting lookalike separation.
- **Lower `core_min_size=2`:** retained prior finding that 2-face identities
  get more false merges; not enabled.
- **HNSW/FAISS/Chroma for grouping**: not added because a dependency-free
  IVF-Flat met the measured 100k need with exact reranking; no new mandatory
  dependency. HNSW parameter sweeps for the existing Chroma search remain
  open.
- **New recognition/detection models (ArcFace/AdaFace/MagFace, quality-aware
  secondary ensembles):** not switched because no legally distributable,
  locally benchmarked improvement met the evidence bar; model license review
  and dataset availability remain constraints. Existing Buffalo_L pipeline
  and preprocessing were not changed, so no re-index is required.
- **Temporal/contextual clustering, persistent cannot-link learning from
  co-occurrence, multi-model secondary recognition:** not implemented due to
  missing authorized validation data and risk of new false merges.
- **Imbalanced-size / twins / IJB-C / AgeDB / CFP-FP / WIDER live benchmarks:**
  not measured; no external comparison claims.
- **1M-face test:** not run (resource/time limit); only 100k measured.

## E13 — IVF operating-point sweep at 100,000 faces

- **Hypothesis:** The automatic `nlist=round(sqrt(N))`, `nprobe=15%` operating
  point should be balanced; lower probe counts should trade a little quality
  for large speed gains, and higher probe/list counts should have diminishing
  returns on 100k noisy CASIA labels.
- **Configuration:** `scripts/benchmark_ivf_sweep.py`; 100,000-face
  CASIA-WebFace archive, seed 0, threshold 0.45, weak 0.36, margin 0.04, core
  3, k=20, refine on, final `attach_tolerance=0.015`, backend IVF. Seven
  configurations: auto default (316/47), nlist 316 with nprobe 8/16/32/94,
  nlist 128/nprobe 19 and nlist 512/nprobe 77.
- **Result:** default 316/47 32.291 s P 0.994614 / R 0.681239 / F1 0.808627
  (376 mixed clusters). nprobe 8: 10.302 s, P 0.994964 / R 0.677970 / F1
  0.806434 (324 mixed); nprobe 16: 14.594 s F1 0.807296; nprobe 32:
  21.665 s F1 0.808368; nprobe 94: 53.430 s F1 0.808912 (400 mixed);
  nlist 128/19: 24.343 s F1 0.807636; nlist 512/77: 33.816 s F1 0.808828
  (393 mixed). The default row reproduced the scaling IVF 100k metrics
  exactly. Sweep peak RSS rose 1418.6 -> 1622.9 MB because high-water includes
  earlier configurations.
- **Cost:** 30-55 s per high-probe configuration on this CPU host.
- **Decision:** keep auto default 316/47. nprobe 8 is documented as a speed
  option (~3.1x faster, F1 -0.0022); nprobe 94/list 512 do not justify changing
  defaults on noisy labels. Artifact: `docs/benchmarks/ivf_sweep_100k.json`.

## E14 — Benchmark artifact consistency audit

- **Check:** every committed 1.8.0 artifact must match the final code default
  `attach_tolerance=0.015` and final benchmark configuration.
- **Finding:** during release review, all nine rows in
  `docs/benchmarks/scaling_results.json` were found to record
  `stage_d.attach_tolerance=0.02` from an earlier pre-final experiment (100k
  exact 123.437 s P 0.993534 / R 0.782271 / F1 0.875335; IVF 32.623 s
  P 0.993624 / R 0.781890 / F1 0.875132). The Nextcloud JSON already recorded
  0.015; the synthetic ablation config states default tolerance 0.015; the
  identity-drift artifact does not use stage D.
- **Action:** regenerated all nine exact/IVF rows from a fresh output file
  with current 1.8.0 code and the documented commands. Verified all rows have
  `attach_tolerance=0.015`, and that the IVF 100k metrics match the independent
  E13 default sweep row exactly. Updated all docs, tables and release notes
  with the regenerated numbers. No labels, data or benchmark definitions were
  changed.
- **Decision:** committed artifacts now match the final default; release
  checks include artifact tolerance/consistency before tagging.
