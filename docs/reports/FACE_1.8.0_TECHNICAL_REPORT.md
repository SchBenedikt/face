# Face 1.8.0 technical report

Date: 2026-12-22  
Baseline: Face 1.7.0 (`16478e5`)  
Scope: quality-first identity grouping, incremental identity safety,
scalable neighbor search, API observability, tests and reproducible evidence.
All measurements and evidence were produced locally; no external repository
was modified.

## Executive summary

Face 1.8.0 improves the grouping pipeline and incremental identity safety
without changing the embedding model, preprocessing, pipeline version or
persistent identity schema, so **no re-indexing is required**.

Measured gains on the reproducible Nextcloud 2026 grouping cache (3,109
images, cached 1.7.0 SCRFD/Buffalo_L detections, reference evaluator
unchanged, raw benchmark labels):

- Original benchmark: unchanged **475/475** intact identities, pairwise
  precision/recall/F1 **1.000000**, 0 splits, 0 mixed clusters.
- Extension benchmark: **683 -> 684** intact identities of 712; pairwise
  precision **0.994780 -> 0.994786**, recall **0.967147 -> 0.968216**, F1
  **0.980769 -> 0.981321**; ungrouped detections **44 -> 43**; splits remain
  0; mixed clusters remain 4 (22 faces); all-noise identities remain 11.
- Combined benchmark: **770 -> 771** intact of 799; F1 **0.980578 ->
  0.980895**; precision 0.980273 -> 0.980286; recall 0.980883 -> 0.981505.

The change that produces this gain is bounded singleton-to-core attachment
(stage D) with a max-affinity lookalike guard. Across a nine-cell synthetic
robustness matrix (200x8, 400x8, 1000x4 identities at thresholds
0.45/0.50/0.55), the default refinement adds **zero false-merge clusters**,
never lowers precision, and improves recall/F1 in six cells. Optional
singleton-pair recovery reaches 685 extension / 772 combined intact but
splits one real benchmark identity and remains opt-in/off.

For scale, a dependency-free deterministic IVF-Flat neighbor backend with
exact reranking reduces 100,000-face CASIA-WebFace grouping from **117.2 s to
29.9 s (3.9x)** at nearly identical raw-label quality (precision 0.994444 ->
0.994614, recall 0.681971 -> 0.681239, F1 0.809086 -> 0.808627; mixed
clusters 422 -> 376 on intentionally noisy CASIA labels). A 100,000-face
operating-point sweep is recorded in `docs/benchmarks/ivf_sweep_100k.json`.
`neighbor_backend="auto"` keeps exact search below 50,000 faces because IVF
loses 0.0207 recall at 1,000 faces. 500k/1M faces were **not** measured.

For incremental identities, decisions now expose ranking confidence tiers and
uncertainty diagnostics, `POST /faces/assign` dry-runs or applies assignment,
and unreviewed automatic faces use bounded trust weights in prototypes and
centroids. In a deterministic synthetic drift simulation (24 identities, 5
manual anchors, 4 sessions, 3 arrival orders), trust-bounded updates raise
precision 0.9686 -> 0.9724 and recall 0.5347 -> 0.6111 at the same 5 mean
wrong assignments, keep 100% manual prototypes vs 36.8%, and remove order
sensitivity. The Nextcloud incremental holdout policy is unchanged (652/667
attached, precision 0.996933).

The aspirational targets from the specification (695/712 intact, >=0.98
recall, >=0.987 F1, <=5 ungrouped, ideally 0 mixed clusters) were **not met**
with raw labels. A visual audit found 28 CASIA-WebFace labels with obvious
identity conflicts; labels were not modified to inflate scores. No new
detection or recognition model was adopted because no locally validated,
license-cleared improvement was demonstrated.

## Initial repository findings

- The production default grouping path in 1.7.0 was already the two-tier
  mutual-kNN graph (strong cores, weak unambiguous attachments,
  articulation-point bridge removal, constraints), but isolated faces just
  below threshold were left ungrouped and the stateless
  `FaceService.cluster_embeddings` still defaulted to the order-sensitive
  greedy centroid loop.
- Most grouping work used exact row-blocked cosine search with deterministic
  ordering and bounded memory; above ~100k faces this becomes the dominant
  cost. Chroma HNSW existed for search, but grouping needed exact top-k for
  mutual edges and there was no scalable alternative.
- Incremental assignment had adaptive thresholds, ambiguity margins,
  multi-prototype scoring and manual feedback, but assigned results did not
  expose confidence tiers/uncertainty, there was no HTTP endpoint for
  conservative unassigned-face assignment, and every auto-assigned face
  became a full prototype/centroid contributor. That allowed unreviewed
  automatic labels to displace manual anchors (identity drift risk).
- Documentation was partly stale: `docs/CLUSTERING.md` still described an
  older centroid hybrid pipeline, `docs/SERVICE.md` omitted new grouping/API
  controls, and generated synthetic benchmark charts came from the pre-1.8
  hybrid report.
- Available local data: cached Nextcloud benchmark detections and manifests,
  LFW/CFP embedding caches, a 100,000-face CASIA-WebFace archive, and demo
  fixtures. Live WIDER FACE/CFP-FP/AgeDB/IJB-C/twins/Immich/Nextcloud servers
  were unavailable. Tests and synthetic benchmarks remain the correctness
  net; detection/recognition were not changed.

## Implemented improvements

1. **Stage D bounded singleton core attachment**
   (`face_core/face_grouping.py`): default `refine=True`; a one-face cluster
   can attach to a larger core at `threshold - attach_tolerance`
   (`DEFAULT_ATTACH_TOLERANCE=0.015`), with the ambiguity margin and a
   max-affinity guard requiring the core centroid to beat the singleton's
   strongest single-face neighbour by the margin. Multi-face clusters never
   split, must-link clusters are locked, cannot-link pairs are respected.
   `pair_recovery_margin` remains optional (default off).
2. **Deterministic IVF-Flat neighbor index**
   (`face_core/neighbor_index.py`): NumPy/SciPy-free training by deterministic
   k-means++ style sampling seeded by inputs, inverted lists, exact cosine
   reranking, deterministic outputs, thread-safe read-only search; integrates
   with `group_embeddings_staged` via `neighbor_backend` (`auto`/`exact`/`ivf`),
   `ivf_nlist`, `ivf_nprobe`; reports index diagnostics. Auto uses exact below
   50,000 valid faces and IVF at/above. Existing exact block path unchanged.
3. **Confidence tiers and uncertainty**
   (`face_core/incremental_identity.py`): `confidence_tier` (`high`,
   `provisional`, `ambiguous`, `unknown`, `unrecognized`, `blocked`) and
   `uncertainty` (`score_minus_threshold`, `margin_minus_requirement`,
   `prototype_support`) on decisions; persisted in assignment history; batch
   result exposes tier counts. Explicitly ranking diagnostics, **not**
   calibrated probabilities.
4. **Trust-aware prototype updates / drift prevention**
   (`face_core/identity_matching.py`, `face_core/incremental_identity.py`,
   `face_core/vector_store.py`): `assignment_trust_weight` (manual/legacy
   1.0, high auto 0.5, provisional 0.15); shared `build_prototype_model` with
   trusted anchors first, automatic faces supplemental only, trust-weighted
   centroid; used by person prototypes and profiles. Manual identities,
   names and corrections are preserved.
5. **Production APIs**
   (`face_service/service.py`, `face_service/http_api.py`):
   `FaceService.cluster_embeddings` defaults to deterministic hybrid engine
   with validated parameters and legacy `engine="greedy"`; new
   `FaceService.assign_unassigned_faces` and `POST /faces/assign` (dry run by
   default, optional ids/limit/candidate_results/actor/policy overrides,
   history records actor and tier); `/faces/groups` and `/cluster/embeddings`
   accept new optional parameters without breaking clients.
6. **Tests and documentation**: regression tests for refinement guard,
   locks, pair recovery, IVF parity/determinism, trust weights/tiers, HTTP
   assignment endpoint and API validation; version bumped consistently to
   1.8.0; updated README/CHANGELOG/CLUSTERING/SERVICE/CONFIGURATION/ROADMAP/
   EVALUATION/benchmark docs; added experiment log and release notes.

## Changed files and architectural decisions

- `face_core/face_grouping.py`: refinement helpers/stage D, guard, optional
  pair recovery, backend selection, stage diagnostics.
- `face_core/neighbor_index.py` (new): IVF-Flat index and training.
- `face_core/identity_matching.py`: shared trust-aware prototype model and
  initial prototype anchors.
- `face_core/incremental_identity.py`: tiers, uncertainty, trust weights.
- `face_core/vector_store.py`: trust-aware prototypes/profile, tier
  persistence, grouping/assignment parameters.
- `face_service/service.py`, `face_service/http_api.py`: service/HTTP
  parameters and `/faces/assign`, hybrid stateless default, validation.
- `tests/test_face_grouping.py`, `tests/test_identity_matching.py`,
  `tests/test_incremental_identity.py`, `tests/test_face_service.py`:
  added regression coverage.
- `scripts/evaluate_nextcloud_grouping_cache.py` (new),
  `scripts/benchmark_scaling.py` (new), `scripts/benchmark_ivf_sweep.py`
  (new), `scripts/benchmark_identity_drift.py` (new),
  `scripts/benchmark_refinement_ablation.py` (new);
  `docs/benchmarks/{nextcloud_grouping_180.json,scaling_results.json,ivf_sweep_100k.json,identity_drift_results.json,synthetic_refinement_ablation.json}`.
- `pyproject.toml`, `scripts/bootstrap.py`, `face_service/__init__.py`:
  version 1.8.0.
- Documentation: `CHANGELOG.md`, `README.md`, `docs/CLUSTERING.md`,
  `docs/SERVICE.md`, `docs/CONFIGURATION.md`, `docs/ROADMAP.md`,
  `docs/EVALUATION.md`, `docs/benchmarks/README.md`,
  `docs/reports/FACE_1.8.0_TECHNICAL_REPORT.md`,
  `docs/reports/FACE_1.8.0_EXPERIMENT_LOG.md`, `docs/releases/1.8.0.md`.

Architectural decisions:

- Keep grouping graph semantics and exact similarities for compatibility;
  IVF only proposes candidates and all returned scores are exact dots.
- Keep exact search below 50k; enable IVF only where measurements show a net
  win. No new mandatory dependency.
- Keep `incremental_assignment` off and pair recovery off by default;
  prioritize avoiding wrong merges/assignments over aggregate F1.
- Do not change embedding model/pipeline version; no migration is required.
  Existing person IDs, names, manual assignments and learned constraints are
  untouched. Old clients ignore new response fields.
- Rollback: restore the 1.7.0 code without data migration. Stored extra
  history fields (`confidence_tier`, `uncertainty`) are additive and ignored
  by 1.7.0; embeddings and indexes remain compatible. No database/index
  destructive migration was performed. (The stateless
  `cluster_embeddings` default changes from greedy to hybrid; callers needing
  exact old grouping can pass `engine="greedy"`.)

## Accuracy comparisons against previous versions

### Nextcloud 2026 grouping cache (grouping-only; cached 1.7.0 detections)

Reference evaluator scripts and manifests were used unchanged. Pairwise
metrics count ungrouped detections as singletons; clustered metrics use
assigned detections only. All labels are raw.

| Set | Version | Intact | Split | All noise | Ungrouped | P / R / F1 | Mixed clusters (faces) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Original 475 ids | 1.7.0 | 475 | 0 | 0 | 0 | 1.000000 / 1.000000 / 1.000000 | 0 (0) |
| Original 475 ids | **1.8.0** | 475 | 0 | 0 | 0 | 1.000000 / 1.000000 / 1.000000 | 0 (0) |
| Extension 712 ids | 1.7.0 | 683 | 0 | 11 | 44 | 0.994780 / 0.967147 / 0.980769 | 4 (22) |
| Extension 712 ids | **1.8.0** | **684** | 0 | 11 | **43** | **0.994786 / 0.968216 / 0.981321** | 4 (22) |
| Combined 799 ids | 1.7.0 | 770 | 0 | 11 | 44 | 0.980273 / 0.980883 / 0.980578 | 6 (55) |
| Combined 799 ids | **1.8.0** | **771** | 0 | 11 | **43** | **0.980286 / 0.981505 / 0.980895** | 6 (55) |

Opt-in pair recovery (`pair_recovery_margin=0.04`) recorded in the JSON:
extension 685 intact, combined 772 intact; pairwise recall 0.969017 /
0.981971, but **1 split identity** in the extension (clustered pairwise recall
0.993428), hence not default. These are grouping-only results on cached
embeddings, not end-to-end runtime claims.

### Synthetic refinement ablation

`refine=False` (1.7.0 mutual-kNN output) vs 1.8.0 default:

| Dataset / threshold | 1.7.0 P / R / F1 / false merges | 1.8.0 P / R / F1 / false merges |
| --- | --- | --- |
| 200 x8, 0.45 | 0.8953 / 0.9852 / 0.9381 / 10 | 0.8953 / 0.9852 / 0.9381 / 10 |
| 200 x8, 0.50 | 0.9664 / 0.9746 / 0.9705 / 3 | 0.9665 / 0.9773 / 0.9719 / 3 |
| 200 x8, 0.55 | 1.0000 / 0.9197 / 0.9582 / 0 | 1.0000 / 0.9280 / 0.9626 / 0 |
| 400 x8, 0.45 | 0.8670 / 0.9947 / 0.9265 / 29 | 0.8675 / 0.9984 / 0.9283 / 29 |
| 400 x8, 0.50 | 0.9729 / 0.9752 / 0.9741 / 6 | 0.9734 / 0.9914 / 0.9823 / 6 |
| 400 x8, 0.55 | 1.0000 / 0.9225 / 0.9597 / 0 | 1.0000 / 0.9342 / 0.9660 / 0 |
| 1000 x4, 0.45 | 0.9482 / 0.9376 / 0.9429 / 18 | 0.9482 / 0.9376 / 0.9429 / 18 |
| 1000 x4, 0.50 | 0.9990 / 0.8334 / 0.9087 / 1 | 0.9990 / 0.8334 / 0.9087 / 1 |
| 1000 x4, 0.55 | 1.0000 / 0.6460 / 0.7849 / 0 | 1.0000 / 0.6466 / 0.7854 / 0 |

### Comparisons with Immich and Nextcloud Recognize

No live Immich or Nextcloud server comparison was run; those environments
were unavailable and external repositories were not modified. The Nextcloud
2026 benchmark is evaluated with the benchmark's own reference evaluator on
the same cached detections and manifests, so the 1.7.0 vs 1.8.0 comparison is
comparable and reproducible. Immich/Nextcloud Recognize comparisons require
identical face IDs, labels, hardware and protocol; `scripts/compare_clustering_results.py`
exists for offline scoring of exported assignments, but no such export was
produced here. No superiority claim over either application is made.

## Detection, recognition and clustering improvements

- **Detection:** no code/model/preprocessing changes in 1.8.0. Existing
  SCRFD/RetinaFace pipeline behavior is unchanged; no new detection accuracy
  claim. False-positive suppression, adaptive multi-scale inference and
  model changes remain future work.
- **Recognition:** no embedding model or preprocessing changes; LFW-sample
  retrieval measurements (Top-1 99.7%, 1 error in 299 images) were not
  re-run in 1.8.0 because the path is unchanged. No hard-negative/twins or
  IJB-C accuracy claim is made. Quality/reliability metadata, trust weights
  and prototype selection were improved without changing embedding spaces.
- **Clustering:** bounded core attachment improves the extension benchmark
  without splits or mixed-cluster growth, with zero added false merges in the
  synthetic matrix; optional pair recovery is off. IVF-Flat makes 100k
  grouping practical with exact-reranked scores and near-identical metrics.
- **Incremental identity:** holdout policy unchanged (652/667 attached,
  coverage 0.977511, 650 correct / 2 wrong, precision 0.996933); synthetic
  drift simulation shows higher precision/recall, 100% manual prototype
  retention and order invariance with trust-bounded updates.

## Performance and memory impact

Environment: aarch64 Linux, Python 3.12.14, NumPy 2.5.4, CPU. Grouping-only
measurements; model inference and Chroma search not included.

| Faces | Exact time | IVF time | Exact P / R / F1 | IVF P / R / F1 | Process high-water RSS exact / IVF |
| ---: | ---: | ---: | --- | --- | --- |
| 1,000 | 0.050 s | 0.069 s | 0.989882 / 0.867061 / 0.924409 | 0.989637 / 0.846381 / 0.912420 | 263.2 / 262.2 MB |
| 5,000 | 0.517 s | not run | 0.990779 / 0.884034 / 0.934367 | - | 436.3 MB |
| 10,000 | 1.461 s | 1.039 s | 0.991187 / 0.853423 / 0.917160 | 0.991270 / 0.847629 / 0.913839 | 508.4 / 371.0 MB |
| 20,000 | 5.926 s | 2.211 s | 0.992039 / 0.794900 / 0.882595 | 0.992131 / 0.791051 / 0.880254 | 566.9 / 498.0 MB |
| 100,000 | 117.239 s | **29.870 s** | 0.994444 / 0.681971 / 0.809086 | **0.994614 / 0.681239 / 0.808627** | 1290.4 / 1421.9 MB |

Notes: CASIA-WebFace 512-d archive with raw/noisy labels, deterministic
subsample seed 0, final default `attach_tolerance=0.015` in every row.
High-water RSS is the process peak and includes archive loading and earlier
sizes in the same process, so it is an upper bound, not a clean per-stage
heap. Mixed clusters at 100k: 422 exact vs 376 IVF. IVF setup costs more at
small N and loses 0.0207 recall at 1k, which is why auto mode uses exact below
50k. No 500k/1M measurement exists; any claim beyond 100k would be
extrapolation. The new stage D adds one nearest-singleton check per singleton
and has negligible measured cost.

**100,000-face operating-point sweep** (`scripts/benchmark_ivf_sweep.py`,
`docs/benchmarks/ivf_sweep_100k.json`; same archive, seed 0 and grouping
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

The sweep default row reproduces the scaling IVF 100k metrics exactly;
timings vary with host load. Lowering nprobe to 8 is about 3.1x faster than
the default at F1 -0.0022 and with fewer mixed clusters (324); nprobe 32
takes 21.7 s at F1 0.808368; nprobe 94 or nlist 512 costs more time for at
most +0.0003 F1 on these noisy raw labels. The default 316 / 47 remains the
balanced choice. Sweep peak RSS rises 1418.6 -> 1622.9 MB because process
high-water includes earlier configurations in the same run.

**Artifact consistency:** all committed 1.8.0 benchmark artifacts record the
final `attach_tolerance=0.015`. An earlier scaling snapshot from a pre-final
tolerance-0.02 experiment was detected during release review and replaced by
a fresh exact+IVF run with the final code; see experiment log E14.

## Remaining false-positive and false-negative patterns

- **Grouping false merges / mixed clusters (extension):** 4 mixed clusters
  (22 faces) and 6 combined remain unchanged. Visual audit indicates these
  contain different CASIA-WebFace source labels that appear to be the same
  public person, pointing to label conflicts rather than newly introduced
  merges. No labels were altered.
- **Grouping fragmentation / ungrouped:** 43 ungrouped extension detections
  remain, including noisy/conflicting CASIA labels and hard low-quality or
  profile faces. Aspirational targets (695/712 intact, recall >=0.98, F1
  >=0.987, ungrouped <=5) are not achieved. Small identities (4 faces at
  threshold 0.55) still fragment heavily (synthetic recall 0.6466) because
  `core_min_size=3` protects against lookalike false merges.
- **Incremental identity:** on the holdout, 2 of 652 attached faces are wrong
  (precision 0.996933); ambiguous faces abstain. In synthetic drift, 5 mean
  wrong assignments remain, unchanged from legacy, while precision/recall
  and prototype retention improve. Confidence tiers are not calibrated
  probabilities; no reliability diagram/ECE validation was done.
- **Detection/recognition:** not re-evaluated; known limitations (small faces,
  extreme poses/occlusion, hard-negative lookalikes, long-term age variation)
  remain and are documented in existing evaluation/roadmap docs.
- **Scalability:** 100k measured only; 1M faces unmeasured, and exact search
  remains O(N^2)/blocked for smaller sets by design.

## Failed experiments

- Attach tolerance 0.04/default without guard caused false merges; tolerance
  0.01 gave no official gain.
- Attach tolerance 0.02 without guard caused one extra small-identity false
  merge in synthetic 1000x4 at threshold 0.50.
- Strict guard (centroid merely >= top-1 similarity) fixed the 0.50 case but
  left a false merge at 0.45; the margin-aware guard fixed all synthetic
  additions while retaining the official gain.
- Optional singleton-pair recovery improved intact counts (685/772) but
  split one real extension identity; kept off by default.
- IVF at shallow lists (1k) loses recall; only enabled automatically from
  50k where time savings are large and quality is nearly identical.
- Labels were not tuned/cleaned to chase targets; target gaps remain
  documented.

## Known limitations

- Real WIDER FACE, CFP-FP, AgeDB, IJB-B/IJB-C, twin/sibling datasets,
  near-duplicate/temporal benchmarks and a non-face collection were not
  available locally; no new detection/recognition/twin metrics are claimed.
- Live Immich and Nextcloud Recognize servers were not tested; Nextcloud
  results are grouping-only on cached detections with the reference
  evaluator. External comparison claims are not made.
- 500k/1M grouping, VRAM/GPU execution providers (CUDA/TensorRT/OpenVINO/
  CoreML), P50/P95/P99 latency and incremental index-update latency for
  millions were not measured.
- Incremental acceptance thresholds remain unvalidated defaults; auto
  assignment stays off. Confidence scores are not calibrated probabilities.
- CASIA-WebFace label noise limits raw-label grouping metrics; 28 audited
  conflicting labels were left unchanged.
- No new recognition model or secondary selective model was integrated;
  license/data constraints prevented a validated default change.
- `POST /faces/assign` applies straightforward JSON boolean coercion for
  `apply`; callers should send a JSON boolean. Dry run remains the default.

## Remaining high-value research opportunities

1. Evaluate authorized real datasets (WIDER FACE small-face slices, CFP-FP,
   AgeDB, IJB-C, twins/siblings, non-face images) with confidence intervals
   and fixed calibration/evaluation splits.
2. Scale IVF-Flat to 500k/1M faces; extend the 100k `ivf_nlist`/`ivf_nprobe`
   operating-point sweep to recall-at-latency and memory at larger sizes;
   compare with HNSW/FAISS/Chroma for grouping under identical hardware.
3. Improve small-identity recall without raising false merges (2-4 face
   identities, profile/low-quality faces) using quality-aware edges or
   conservative community detection, validated on the synthetic matrix and
   real caches.
4. Calibrate confidence tiers (reliability diagrams) and evaluate selective
   secondary recognition models only on ambiguous faces, with license review
   and strict abstention.
5. Add live Nextcloud/Immich contract and end-to-end tests without modifying
   external repositories; test concurrent ingestion and crash/rollback.
6. Audit CASIA label conflicts through an authorized, documented dataset
   maintenance process if benchmark labels may be corrected separately from
   raw-label evaluation.

## Exact reproduction commands

Run from the repository root (`Documents/face`); dataset/cache paths are
outside the repository and are not committed.

```bash
# Automated tests (full suite)
.venv/bin/python -m pytest -q

# 1.8.0 Nextcloud grouping-cache re-evaluation (requires local cached
# detections, reference benchmark checkout and extension manifest)
.venv/bin/python scripts/evaluate_nextcloud_grouping_cache.py \
  --detections-cache /tmp/improvements_detections_cache.pkl \
  --benchmark-dir ../../work/recognize_backend/.worktrees/pr25/docs/benchmarks/nextcloud_face_benchmark_2026 \
  --extension-manifest ../../datasets/nextcloud_face_benchmark_2026_ext/manifest.json \
  --out docs/benchmarks/nextcloud_grouping_180.json

# Scaling exact (already contains 1k,5k,10k,20k,100k exact rows)
.venv/bin/python scripts/benchmark_scaling.py \
  --embeddings ../../datasets/cache/large_scale_100k/casia_100k.npz \
  --sizes 1000,5000,10000,20000,100000 --backend exact \
  --out docs/benchmarks/scaling_results.json

# Scaling IVF (already contains 1k,10k,20k,100k IVF rows)
.venv/bin/python scripts/benchmark_scaling.py \
  --embeddings ../../datasets/cache/large_scale_100k/casia_100k.npz \
  --sizes 1000,10000,20000,100000 --backend ivf \
  --out docs/benchmarks/scaling_results.json

# 100,000-face IVF operating-point sweep
.venv/bin/python scripts/benchmark_ivf_sweep.py \
  --embeddings ../../datasets/cache/large_scale_100k/casia_100k.npz \
  --size 100000 \
  --out docs/benchmarks/ivf_sweep_100k.json

# Synthetic identity drift simulation
.venv/bin/python scripts/benchmark_identity_drift.py \
  --out docs/benchmarks/identity_drift_results.json

# Synthetic refinement ablation (reproduces the committed JSON exactly)
.venv/bin/python scripts/benchmark_refinement_ablation.py \
  --out docs/benchmarks/synthetic_refinement_ablation.json

# Existing LFW diagnostic (unchanged pipeline; not rerun for 1.8.0)
.venv/bin/python scripts/evaluate_face_search.py --lfw-people --max-images 300 --seed 2026
```

Note: `benchmark_scaling.py` merges rows by `(backend_requested,
effective_size)` when `--out` exists; the committed JSON was produced from a
fresh output file by the exact and IVF commands above with the final
`attach_tolerance=0.015` default. `benchmark_ivf_sweep.py` reuses that harness
for seven operating points at 100,000 faces. `evaluate_nextcloud_grouping_cache.py`
reads the reference evaluator/manifest files without modifying them. The
refinement ablation uses synthetic embeddings from `benchmark_grouping.make_data`
with weak threshold `threshold - 0.09`, margin 0.05, core size 3 and k=20, and
reproduces the committed JSON exactly.
