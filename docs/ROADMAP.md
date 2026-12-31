# Roadmap status

Status snapshot: 2026-12-22. This page answers which items of the technical
improvement roadmap are implemented in this repository, which are only
partially covered, and which remain open.

**Legend**

- **Implemented** - code and regression coverage exist for the described scope.
- **Partial** - a useful part exists or the tooling exists, but a stated
  requirement (often real-dataset or live-integration validation) is missing.
- **Open** - no implementation or no meaningful coverage yet.

> **Scope:** the repository does not implement the whole roadmap. There are no
> bundled real WIDER FACE, CFP-FP, IJB-B/IJB-C or AgeDB datasets, no live
> Immich or Nextcloud server was tested here, and no collection with millions
> of embeddings was measured. Synthetic benchmark values are in
> [`benchmarks/README.md`](benchmarks/README.md) and
> [`benchmarks/dashboard.html`](benchmarks/dashboard.html). They are
> diagnostics, not real-photo accuracy claims.

## Phase II status (2026-12-31)

Phase II delivered an indexed SQLite metadata layer, cursor pagination,
deletion tombstones, a persistent thumbnail cache, state-token conditional
requests, frontend loading reductions and index diagnostics. Details and
limits are in [DATABASE.md](DATABASE.md), [API.md](API.md) and
[PERFORMANCE.md](PERFORMANCE.md). Items that remain open or partial include a
general persistent job queue with pause/resume/cancel (only the existing
rescan/refinement/optimizer jobs are persistent), webhook delivery, distributed
workers, multi-tenant collections and scoped tokens, new recognition-model
evaluation, FTS5 trigram as the default for very large collections (it is
optional and falls back to normalized `instr()`), and benchmarks beyond
250,000 synthetic metadata rows.

## 1. Face detection

| # | Item | Status | Evidence and remaining gap |
| --- | --- | --- | --- |
| 1.1 | P0 small faces in background/group photos | Partial | Tiled `auto` passes also run when a large foreground face exists; direct RetinaFace threshold, configurable min size, selective upscale and diagnostics are covered by tests (`DETECTION.md`). No real WIDER FACE recall measurement. |
| 1.2 | P0 blurry faces ignored | Partial | Low-quality/unrecognized detections are kept in `detected_faces.db` instead of dropping the image or face; threshold is configurable. No real blur benchmark. |
| 1.3 | P1 multi-scale detection evaluate/optimize | Partial | Configurable `detection_scales`, pass/time budgets and diagnostics exist; only synthetic/unit checks, no real evaluation. |
| 1.4 | P1 tiled detection for high-resolution images | Partial | Implemented with mapped boxes, overlap control, deduplication and selective upscaling; no high-resolution real-image benchmark. |
| 1.5 | P1 side profiles and extreme head rotation | Partial | Profile diagnostics exist on CFP samples and ArcFace is selectable; no pose-specific detector improvement or verified profile benchmark. |
| 1.6 | P1 partially occluded faces | Partial | Secondary detector and non-generative difficult-crop helpers (CLAHE, unsharp mask) exist; enhancement is off by default and occlusion recall is unmeasured on real data. |
| 1.7 | P1 adaptive detection thresholds | Partial | Profiles and validated custom policies exist, plus adaptive pass budgets; thresholds are not learned per image. |
| 1.8 | P1 automatic fallbacks for missed faces | Implemented | Fallback detector chain, selective secondary detector, tiled/upscale retries, structured diagnostics and a preview/apply rescan job with checkpoints; real-data recall is not claimed. |
| 1.9 | P2 low-light detection | Partial | Exposure is measured in the quality profile and optional crop enhancement exists; no low-light benchmark. |
| 1.10 | P2 tight crops and faces at image borders | Partial | Bounds handling, adaptive padding helpers and rejection counters exist; no dedicated real-image test set. |
| 1.11 | P2 duplicate boxes across passes | Implemented | High-IoU/high-containment deduplication with size checks; covered by detection and SCRFD tests. |
| 1.12 | P2 bounding-box quality evaluate | Partial | WIDER evaluation script reports IoU-based precision/recall; no authorized real annotations were available. |
| 1.13 | P2 EXIF rotation and orientations | Partial | Loader and bounded upload decoder apply `ImageOps.exif_transpose`; no systematic orientation regression matrix on real photos. |

## 2. Alignment and preprocessing

| # | Item | Status | Evidence and remaining gap |
| --- | --- | --- | --- |
| 2.1 | P1 landmark accuracy evaluate | Partial | RetinaFace/SCRFD 5-point alignment and diagnostics; no landmark-accuracy dataset run. |
| 2.2 | P1 alignment for profile/occluded faces | Partial | Fallback to box crop when landmarks fail; no validated profile-specific alignment. |
| 2.3 | P1 consistent preprocessing across index/search/API/integrations | Implemented | One shared engine/model-registry path with pipeline metadata and index compatibility checks; covered by service and pipeline tests. |
| 2.4 | P2 compare crop sizes and padding | Open | Adaptive padding helper exists, but crop-size/padding strategies were not systematically compared. |
| 2.5 | P2 adaptive enhancement for dark/low-contrast crops | Partial | LAB CLAHE helper exists but enhancement is off by default; no real benchmark. |
| 2.6 | P2 enhancement must not alter identity features | Partial | No generative restoration; enhancement off by default and never used as proof of identity. Effect on embeddings is not yet measured. |

## 3. Embeddings and recognition

| # | Item | Status | Evidence and remaining gap |
| --- | --- | --- | --- |
| 3.1 | P0 frontal/profile comparison weakness | Partial | CFP diagnostics quantify weakness (for example Buffalo_L EER 28.7% on the recorded sample); ArcFace is selectable. No model or alignment improvement closes this gap. |
| 3.2 | P1 robustness across head poses | Partial | ArcFace option and 5-point alignment; no full pose benchmark. |
| 3.3 | P1 recognition across ages/decades | Open | AgeDB pair script exists, but no AgeDB data or results. |
| 3.4 | P1 lookalike people and identical twins | Partial | Synthetic lookalike identities stress grouping; no real twins benchmark. |
| 3.5 | P1 compare alternative embedding models under identical conditions | Partial | Registry and evaluation scripts support Buffalo_L, ArcFace, FaceNet512 and SFace; only selected LFW/CFP/demo diagnostics were recorded. |
| 3.6 | P1 enforce model-dependent similarity thresholds | Implemented | Model registry, recognition profiles, pipeline identity and routing keep model spaces and thresholds separate; tests cover pipeline metadata. |
| 3.7 | P1 calibrate thresholds on independent validation data | Partial | Evaluation scripts support threshold sweeps and held-out benchmark calibration (incremental assignment), but production thresholds are not calibrated on independent real collections. |
| 3.8 | P2 compare 128/512/1024+ dimensions | Partial | SFace (128-D) and 512-D models exist; no 1024-D model is integrated, and dimensions are never padded to fake a comparison. |
| 3.9 | P2 multi-model ensembles | Open | Only an optional caller-supplied secondary resolver hook for difficult incremental cases exists; no validated ensemble. |
| 3.10 | P2 quality-weighted embeddings | Partial | Quality-weighted prototypes and quality penalties are implemented; the vector itself is not weighted per face. |
| 3.11 | P2 robustness to glasses, hair, expressions, lighting | Open | No systematic real or synthetic benchmark for these factors. |
| 3.12 | P2 compatibility of existing embeddings/pipeline | Implemented | Versioned pipeline metadata, shadow migration, restore checks and cross-detector metadata matching are tested (`RELIABILITY.md`). |

## 4. Grouping and clustering

| # | Item | Status | Evidence and remaining gap |
| --- | --- | --- | --- |
| 4.1 | P0 fragmentation in large collections | Partial | Cohesion split and tolerant core refinement raise synthetic recall 0.758 -> 0.916 and fully grouped identities 92 -> 163 of 200. The 100,000-face CASIA case is now measured in 1.8.0 (exact recall 0.6820, IVF recall 0.6812 on raw noisy labels); 1000 ids x 4 remains fragmented at threshold 0.55 (synthetic default recall 0.6466). |
| 4.2 | P0 false merges at lower thresholds | Partial | On synthetic 400 ids x 8 at 0.45, false-merge clusters fall 44 -> 0; 1000 ids x 4 at 0.45 falls 27 -> 2. Residual false merges remain at some settings and on real photos are unknown. |
| 4.3 | P0 complete grouping vs false-merge trade-off | Partial | Synthetic recall/precision and threshold trade-offs are measured in the report; the tension is reduced but not solved for rare identities. |
| 4.4 | P1 merge fragmented identities across groups | Partial | Review proposals and opt-in cluster optimizer score candidate groups; automatic merging is conservative and synthetic-only validated. |
| 4.5 | P1 prevent false-merge chaining with group consistency | Implemented | Pre- and post-refinement spherical 2-means cohesion splits, tolerant core refinement and block-wise merge protections; covered by grouping tests and synthetic robustness. |
| 4.6 | P1 multiple prototypes instead of one centroid | Partial | Named-person matching, incremental assignment and optimizer use up to five prototypes; unnamed grouping still uses centroid/cohesion clusters. |
| 4.7 | P1 robust centroids and medoids | Partial | Normalized centroids, cohesion split and quality-weighted prototypes exist; medoids were not evaluated. |
| 4.8 | P1 quality-weighted group representations | Partial | Implemented for named-person prototypes and optimizer; unnamed cluster representations are not quality weighted. |
| 4.9 | P1 adaptive grouping thresholds | Partial | Incremental assignment adapts thresholds by quality and prototype support; bulk grouping thresholds remain profile-based. |
| 4.10 | P1 handle uncertain assignments separately | Implemented | Ambiguous incremental faces stay unassigned; merge/split/outlier proposals are review-only and never auto-name faces. |
| 4.11 | P1 rare people and singletons | Partial | Identity-size benchmark separates 2/3/4/8 faces per person and reports singletons; `core_min_size=3` still fragments small identities, while `core_min_size=2` is documented as a trade-off with more 2-face false merges and is not the default. |
| 4.12 | P1 report singleton groups separately | Implemented | Singletons are a column in grouping tables and identity-outcome charts; fully grouped, fragmented and mixed identities are shown separately. |
| 4.13 | P1 group people under varied capture conditions | Partial | Synthetic lookalike/noise/profile changes stress grouping; no real multi-condition dataset evaluation. |
| 4.14 | P1 stability across import orders | Implemented | Shuffled-ID seeds 0-2 give identical partitions at 0.45 and 0.55 on 400 ids x 8; covered by tests and report. |
| 4.15 | P1 stability across batch sizes | Implemented | Assignment block sizes 64/512/4096 produce identical partitions in the benchmark (global-assignment path); covered by grouping tests. |
| 4.16 | P1 incremental grouping vs full recomputation | Partial | Incremental identity assignment is benchmarked against centroid/multi-prototype baselines and order checks; it is not compared with a full re-grouping of the same stream. |
| 4.17 | P2 detect possibly wrongly merged groups | Partial | Cohesion/split proposals and optimizer outlier checks detect suspicious groups; detection is heuristic and splits remain review-only. |
| 4.18 | P2 automatic split proposals | Implemented | `propose_cluster_splits` and review UI flag weak members; nothing changes automatically. |
| 4.19 | P2 optional capture-time context | Open | Not implemented. |
| 4.20 | P2 weight burst photos and duplicates | Partial | Byte-identical duplicate cleanup exists; burst weighting during grouping is not implemented. |

## 5. User feedback and persistent identities

| # | Item | Status | Evidence and remaining gap |
| --- | --- | --- | --- |
| 5.1 | P0 manual corrections never silently lost | Implemented | Persistent feedback, manual-identity protection, metadata carry during migration/reprocessing and rollback safeguards are covered by tests (`RELIABILITY.md`). |
| 5.2 | P1 must-link constraints | Implemented | Same-person feedback is applied in assignment, merge, refinement, final merge and matching; tests cover conflicts and pair precedence. |
| 5.3 | P1 cannot-link constraints | Implemented | Different-person feedback blocks merges/groups and wins against conflicting must-link in tests. |
| 5.4 | P1 rejected assignment suggestions persist | Implemented | Different-person feedback is stored locally and reused by grouping, matching, incremental assignment and optimizer. |
| 5.5 | P1 preserve manually merged groups on recompute | Implemented | Named identities and confirmed merges survive recomputation; optimizer protects manual identities and records merge history. |
| 5.6 | P1 manually split groups do not re-merge | Implemented | Different-person feedback blocks later grouping and merge proposals; covered by tests. |
| 5.7 | P1 keep names and stable person IDs during optimization | Implemented | Optimizer checks manual confirmation/history before automatic merges; merge undo and migration preserve names and IDs. |
| 5.8 | P1 use corrections for future suggestions | Implemented | Constraints feed grouping, incremental assignment, duplicate-person proposals and cluster optimization. |
| 5.9 | P1 regression tests for manual corrections | Implemented | Identity feedback, incremental assignment, optimizer and reliability test suites cover correction retention and conflict handling. |
| 5.10 | P2 change history for groups | Partial | Per-face `assignment_history` records actions, actors, scores and old/new fields; no full group-level timeline UI. |
| 5.11 | P2 undo/redo for manual grouping | Partial | Latest assignment/merge undo and optimizer rollback exist; no general redo stack. |
| 5.12 | P2 explainable suggestions | Partial | Proposals carry scores, quality hints and constraint state; explanations are not complete natural-language reasons. |

## 6. Search and similarity

| # | Item | Status | Evidence and remaining gap |
| --- | --- | --- | --- |
| 6.1 | P1 do not present similarity as identity probability | Implemented | Scores are named ranking signals in UI/docs; features text and evaluation state they are not calibrated probabilities. |
| 6.2 | P1 measure false positives on large search indexes | Partial | ANN recall/latency is measured up to 10,000 synthetic vectors; false positives on large real collections are not measured. |
| 6.3 | P1 evaluate multi-million embedding search | Open | 1.8.0 measured 100,000 faces with exact vs IVF-Flat grouping (29.9 s vs 117.2 s, 3.9x; recall 0.6812 vs 0.6820 on noisy CASIA labels; 100k nlist/nprobe sweep recorded); no 500k/1M run and no multi-million evaluation. |
| 6.4 | P1 unique handling of multi-face queries | Partial | The app supports selecting faces for a query; API behavior for multi-face inputs is not fully benchmarked or specified. |
| 6.5 | P1 measure approximate vs exact vector search | Implemented | `scripts/benchmark_vector_search.py` and the report compare Chroma top-k against an exact cosine scan (recall@10/50, top-1 match, returned score error) at 1,000 and 10,000 vectors. Recall@10 falls to 0.900 at 10,000, so tuning remains open. |
| 6.6 | P2 search with multiple reference images | Partial | Named-person matching uses multiple prototypes; ad-hoc multi-image search by unnamed references is limited. |
| 6.7 | P2 aggregate results by person | Open | Results are single-face hits; person-level aggregation is not implemented. |
| 6.8 | P2 optional result reranking | Open | Not implemented. |
| 6.9 | P2 calibrate high-precision/high-recall search profiles | Partial | Recognition profiles and search presets exist; external calibration is incomplete. |

## 7. Performance and scalability

| # | Item | Status | Evidence and remaining gap |
| --- | --- | --- | --- |
| 7.1 | P1 improve vector search scaling | Partial | Chroma HNSW is used and latency/ANN recall are measured; 1.8.0 adds a deterministic IVF-Flat grouping neighbor backend (auto at >=50,000 faces) with measured 100k timing/quality; Chroma defaults are not tuned. |
| 7.2 | P1 end-to-end benchmarks at 100k/1M/millions | Partial | Grouping-only benchmark at 100,000 CASIA faces (512-d) measured (exact 117.2 s, IVF 29.9 s); no end-to-end detection/recognition or 500k/1M benchmark. |
| 7.3 | P1 measure and bound grouping RAM | Partial | Traced peak memory 280.8 MiB at 24,000 synthetic faces; process high-water RSS 1,290 MB (exact) / 1,422 MB (IVF) at 100,000 archived faces includes archive load and prior sizes; no hard memory cap. |
| 7.4 | P1 remove unnecessary quadratic distance work | Implemented | Blocked assignment, bounded union-find merge, block-wise proposal heap and indexed candidate search; tests and benchmark cover these paths. |
| 7.5 | P1 evaluate ANN methods such as HNSW | Partial | Chroma HNSW recall/latency measured; 1.8.0 evaluated dependency-free IVF-Flat for grouping with exact reranking (100k: 3.9x faster, IVF vs exact P .9946 vs .9944, R .6812 vs .6820; 7-point nlist/nprobe sweep at 100k, mixed clusters 376 vs 422); no HNSW for grouping and no 500k/1M sweep. |
| 7.6 | P1 optimize incremental index updates | Partial | Batch writes and candidate lookup exist; incremental add/update/delete cost is not benchmarked separately. |
| 7.7 | P1 optimize CPU/GPU batches | Partial | Blocked CPU batches and ONNX runtime exist; no GPU benchmark or automatic tuning. |
| 7.8 | P1 concurrent index/search/group consistency | Partial | One process per data directory is documented and some atomic-write/migration tests exist; concurrent load tests are missing. |
| 7.9 | P2 Apple Silicon acceleration | Open | Not evaluated. |
| 7.10 | P2 NVIDIA CUDA and AMD acceleration | Open | SCRFD selects CUDA when available; no measured evaluation on either vendor. |
| 7.11 | P2 compare ONNX Runtime execution providers | Open | Not benchmarked. |
| 7.12 | P2 automatic batch-size tuning | Open | Not implemented. |
| 7.13 | P2 avoid repeated decoding/embedding | Partial | Quality backfill avoids re-embedding and rescan reuses existing rows; repeated decode caching is not systematic. |
| 7.14 | P2 interruptible/resumable background jobs | Implemented | Refinement, optimizer and detection rescan jobs support progress, cancellation and persisted resume/checkpoints; tests cover key paths. |
| 7.15 | P2 performance regression tests in CI | Partial | Reproducible benchmark scripts exist, including `scripts/benchmark_service_scaling.py` (10,000 faces / 2,500 images / 3,000 sidecar rows, service + HTTP latency and peak memory); no CI timing thresholds. |

## 8. Database and index integrity

| # | Item | Status | Evidence and remaining gap |
| --- | --- | --- | --- |
| 8.1 | P1 pipeline switch/reindex handling | Implemented | Pipeline identity checks, reindex guidance, pre-change backups and shadow migration (`RELIABILITY.md`); tested. |
| 8.2 | P1 validate model/embedding/preprocessing versions | Implemented | Collection metadata, pipeline identity, model registry and dimension checks are enforced and tested. |
| 8.3 | P1 migrate between pipeline versions when compatible | Implemented | Shadow collection build/validate/promote/rollback/finalize with partial-result safeguards and metadata carry; incompatible embedding spaces still require re-embedding. |
| 8.4 | P1 atomic index updates | Partial | Shadow promotion uses an atomic rename sequence with rollback; ordinary per-row updates rely on store/database behavior without a full crash-recovery proof. |
| 8.5 | P1 test crash behavior during indexing | Partial | Partial migration finalize rollback and resumable job checkpoints are tested; no systematic fault-injection suite. |
| 8.6 | P1 consistency across images/metadata/persons/vectors | Partial | Metadata pruning, detected-face sidecar consistency and integrity checks exist; no continuous automatic reconciliation. |
| 8.7 | P1 detect orphan embeddings and invalid file references | Partial | Prune missing records, repair metadata tooling and tests exist; detection is manual/diagnostic. |
| 8.8 | P1 full backup and restore tests | Partial | Portable ZIP export/restore and pipeline backup paths are tested; no complete disaster-recovery test on a large index. |
| 8.9 | P2 automatic index integrity check | Partial | Diagnostics/statistics and repair scripts exist; not automatically scheduled. |
| 8.10 | P2 repair corrupted indexes | Partial | Restore, rebuild and repair metadata paths exist; arbitrary Chroma corruption repair is not guaranteed. |
| 8.11 | P2 sync source file changes/deletions | Partial | Moved-file reprocessing and pruning missing records exist; no filesystem watcher or automatic sync. |

## 9. API and external integrations

| # | Item | Status | Evidence and remaining gap |
| --- | --- | --- | --- |
| 9.1 | P1 integration tests for existing REST API | Partial | Service, HTTP and Immich contract tests cover many endpoints; `tests/test_service_api_v1.py` adds real-store tests for person management, media batch, sync, thumbnails, `/v1` parity and ETag; no live server or exhaustive endpoint matrix. |
| 9.2 | P1 API versioning and backward compatibility | Implemented | Every REST route is served under `/v1` with legacy root aliases from the same router, `api_version` is reported by `/health` and `/capabilities`, contract tests assert `/v1` parity, and [API.md](API.md) states the compatibility policy. Immich endpoints keep their own contract. A v2 prefix does not exist yet. |
| 9.3 | P1 prove actual Immich compatibility end to end | Open | Immich `/predict` format has contract tests only; no live Immich server test. |
| 9.4 | P1 document that Immich ML does not use this clustering | Implemented | Stated in `README.md`, `SERVICE.md` and `RELIABILITY.md`: Immich keeps its own database and grouping. |
| 9.5 | P1 Nextcloud integration tests incl. jobs/deletions | Open | PHP example and API docs exist; no live Nextcloud end-to-end test. |
| 9.6 | P1 auth/authorization on relevant endpoints | Implemented | Optional bearer token protects all endpoints except health; OIDC allowlist gates app pages; covered by service tests. |
| 9.7 | P1 concurrent API access and writes | Partial | Error handling and atomic updates are tested in places; no concurrency/load test. |
| 9.8 | P1 idempotent indexing operations | Partial | Deterministic face IDs and duplicate handling exist; idempotency is not verified for every endpoint/job. |
| 9.9 | P2 async batch jobs with progress | Implemented | Detection rescan, optimization and quality refinement run as background jobs with progress/status; upload/index request flow itself is synchronous. |
| 9.10 | P2 unified error codes and structured errors | Partial | Service/HTTP/Immich paths use structured errors; new v1 endpoints return `{"code", "message"}` details; app pages still have broad exception handlers (`RELIABILITY.md`). |
| 9.11 | P2 webhooks for finished jobs | Open | Not implemented; completion is polled via `/v1/processing/status`, `/v1/faces/changes` and the deletion tombstone feed `/v1/faces/deleted`. |
| 9.12 | P2 resource limits, timeouts, rate limiting | Partial | Token rate limiter, upload size limit, detection time budget and bounded jobs exist; no general per-tenant quota model. |
| 9.13 | P2 OpenAPI contract tests | Implemented | `tests/test_openapi_contract.py` checks the generated `/openapi.json` (all REST and Immich paths/methods, grouping/search query and multipart fields, JSON request bodies, `/docs` availability). It is not a full schema snapshot diff. |
| 9.14 | P2 SDKs and integration examples | Partial | Python, HTTP and Nextcloud PHP examples exist; no generated/maintained SDKs. |

## 10. Benchmarking and scientific evaluation

| # | Item | Status | Evidence and remaining gap |
| --- | --- | --- | --- |
| 10.1 | P0 small-search accuracy is not general recognition quality | Implemented | Report, `EVALUATION.md` and `FEATURES.md` separate synthetic/retrieval diagnostics from real-world accuracy and identity proof. |
| 10.2 | P0 include missed faces in end-to-end quality | Partial | Rescan and detected-but-unrecognized states expose misses; demo evaluation covers synthetic portraits through the real store. No real-photo end-to-end benchmark includes misses. |
| 10.3 | P1 use official benchmark protocols | Partial | Scripts exist for WIDER, CFP, LFW, AgeDB, CALFW/CPLFW, IJB template pairs and comparison manifests; no official full runs on local data. |
| 10.4 | P1 full CFP-FP benchmark | Partial | Diagnostic sample of 995 valid pairs from 10 folds is recorded; the full official 7,000-pair protocol was not run. |
| 10.5 | P1 WIDER FACE detection quality | Open | Evaluation script exists; dataset not available here. |
| 10.6 | P1 IJB-B and IJB-C evaluation | Open | Evaluator script exists; datasets not available here. |
| 10.7 | P1 AgeDB evaluation | Open | Evaluator script exists; dataset not available here. |
| 10.8 | P1 separate parameter optimization from final evaluation | Partial | Incremental benchmark splits calibration and held-out halves; other parameters are not systematically tuned with a locked test split. |
| 10.9 | P1 consider train/test overlaps | Open | Model provenance is in the registry; no overlap audit and no training on these datasets. |
| 10.10 | P1 confidence intervals and statistical uncertainty | Partial | `face_core/evaluation_metrics.py` has Wilson intervals for verification; clustering report does not show confidence intervals. |
| 10.11 | P1 account for dependence between face pairs | Partial | Documentation notes correlated pair errors; no cluster-bootstrap inference implemented. |
| 10.12 | P1 direct Immich comparison on identical images | Open | `scripts/compare_clustering_results.py` can score exported assignments, but no live Immich comparison was run. |
| 10.13 | P1 direct Nextcloud Recognize comparison | Open | No live server comparison. |
| 10.14 | P1 identical embeddings for isolated clustering comparison | Partial | The comparison script uses identical metrics/truth format and synthetic benchmarks share inputs; no external-app export was evaluated. |
| 10.15 | P1 additionally compare full pipelines separately | Partial | Demo evaluation exercises the real store pipeline; no real end-to-end comparison with another product. |
| 10.16 | P1 report pairwise precision, recall and F1 | Implemented | All grouping tables and charts include pairwise precision/recall/F1. |
| 10.17 | P1 add B-Cubed precision, recall and F1 | Implemented | B-Cubed P/R/F1 are in `evaluation_metrics.py`, tests and benchmark tables. |
| 10.18 | P1 separate fully grouped, fragmented and mixed identities | Implemented | Identity outcome charts and tables report fully grouped, fragmented and mixed shares separately. |
| 10.19 | P1 evaluate by face size, blur, occlusion, head rotation | Partial | WIDER script supports these breakdowns and quality metadata exists; no real dataset run. |
| 10.20 | P1 differentiate results by photos per person | Implemented | Identity-size benchmark reports 2, 3, 4 and 8 faces per identity across 3 seeds. |
| 10.21 | P2 count necessary manual corrections as a metric | Open | No benchmark metric counts user corrections needed; undo/rollback counts exist for the optimizer demo only. |
| 10.22 | P2 publish reproducible artifacts with configs, seeds and versions | Implemented | `docs/benchmarks/results.json` stores seeds, configurations, environment versions and generated timestamp; report regeneration is one command. |
| 10.23 | P2 benchmark dashboard and automated comparison reports | Implemented | `scripts/benchmark_report.py` generates self-contained `dashboard.html`, `README.md`, SVG figures and `results.json`; tests cover generation. |

## 11. Security and privacy

| # | Item | Status | Evidence and remaining gap |
| --- | --- | --- | --- |
| 11.1 | P1 document stored biometric data and access paths | Implemented | Data layout and privacy/security behavior are documented in `ARCHITECTURE.md`, `FEATURES.md`, `SECURITY.md` and `SERVICE.md`. |
| 11.2 | P1 complete deletion of images/embeddings/thumbnails/metadata | Implemented | Privacy deletion clears vectors, thumbnails, sidecar detections, provenance, derived embeddings and recovery archives; source images only opt-in; tested in reliability suites. |
| 11.3 | P1 protect API, database and backups | Partial | Default loopback binding, optional bearer token, OIDC gate and TLS guidance exist; database/backups are not encrypted by the app and local file permissions are operator-managed. |
| 11.4 | P1 web import SSRF/DNS rebinding/redirect tests | Implemented | Exact-host restriction, public-IP validation, pinned client address, redirect disabling and authorization confirmation are documented and tested. |
| 11.5 | P1 uploads against tampered images/decompression bombs | Partial | Bounded upload decoding, size limit 413 and validation exist; no dedicated decompression-bomb benchmark suite. |
| 11.6 | P1 tenant/user separation for external integrations | Open | Single-user/single-process design with one shared service token; no multi-tenant isolation. |
| 11.7 | P1 model and weight licenses | Partial | Registry notes licenses/sources and docs require review; no automated license compliance gate. |
| 11.8 | P2 automated dependency vulnerability scanning | Open | Not configured in this repository's documented CI. |
| 11.9 | P2 encryption of stored biometric data | Open | Not implemented. |
| 11.10 | P2 audit logs for admin changes and deletions | Partial | Assignment history, provenance and job reports record actions; no centralized append-only audit log. |
| 11.11 | P2 debug logs must not leak biometrics or paths | Partial | Logging avoids embeddings; no automated log-redaction audit. |

## 12. User interface and usability

| # | Item | Status | Evidence and remaining gap |
| --- | --- | --- | --- |
| 12.1 | P1 clearer errors for incompatible indexes | Partial | Structured pipeline/index mismatch errors exist in service; app-page wording is only partly converted. |
| 12.2 | P1 progress, speed and ETA for background tasks | Implemented | Refinement and optimizer jobs expose processed/total, speed, ETA, cancellation and persisted status; tests cover job status. |
| 12.3 | P1 clear display of uncertain and unassigned faces | Partial | Review groups shows quality hints, weak-member split proposals and near-threshold merge proposals; no single dedicated uncertainty dashboard. |
| 12.4 | P1 efficient bulk corrections of person groups | Partial | Group assignment and latest edit undo exist; no multi-group bulk editing workflow. |
| 12.5 | P2 suggest similar person groups for manual merge | Implemented | People page shows duplicate-person proposals with two-step confirmation and undo; constraints are respected. |
| 12.6 | P2 visualize grouping quality per person | Open | No per-person quality visualization; aggregate diagnostics exist. |
| 12.7 | P2 highlight wrongly assigned faces | Partial | Weak members are flagged as split proposals; no learned wrong-assignment highlighting. |
| 12.8 | P2 comparison view for two groups | Open | Not implemented. |
| 12.9 | P2 show face quality and reasons for uncertainty | Partial | Quality hints and scores are visible; explanations are incomplete. |
| 12.10 | P2 large libraries without loading all thumbnails | Implemented | Review groups and library are paginated; thumbnails load per page. |
| 12.11 | P2 improve/test responsive mobile layout | Partial | Basic responsive layout exists; mobile use was not systematically tested here. |

## 13. Experimental face analysis

| # | Item | Status | Evidence and remaining gap |
| --- | --- | --- | --- |
| 13.1 | P1 optional age/emotion/other attribute estimates evaluated separately | Partial | Optional DeepFace attribute estimates are available on request and cached; no systematic evaluation. |
| 13.2 | P1 clearly label estimates as uncertain model predictions | Implemented | Features/docs mark attribute analysis experimental and possibly wrong; UI shows the optional/non-verified framing. |
| 13.3 | P1 critically review or remove ethnicity estimates | Partial | Marked experimental, never used for identity or default workflows; no formal bias/validity audit. |
| 13.4 | P1 never use estimated attributes as identity features | Implemented | Analysis is separate from embeddings, matching, grouping and clustering; no identity path consumes attributes. |
| 13.5 | P2 keep experimental analysis disabled by default | Implemented | Analysis runs only on explicit request and is cached per face; it is not part of indexing/grouping defaults. |

## 14. Software architecture and testing

| # | Item | Status | Evidence and remaining gap |
| --- | --- | --- | --- |
| 14.1 | P1 detection/alignment/embedding/search/clustering independently replaceable | Partial | Configurable detector backend, model registry, vector store and separate clustering modules exist; app-level coupling still limits arbitrary swaps. |
| 14.2 | P1 consistent pipeline across Python package, REST API and UI | Implemented | `FaceService` wraps the same engine/store used by the app; service tests cover shared behavior and pipeline metadata. |
| 14.3 | P1 expand end-to-end tests with real images | Partial | Demo evaluation uses real store with synthetic portrait images; no real photo collection or external benchmark data. |
| 14.4 | P1 regression tests for detection and clustering issues | Implemented | Dedicated suites cover tiled/small-face detection, duplicate boxes, grouping quality, drift, constraints and migration. |
| 14.5 | P1 tests for model changes and index migration | Implemented | Shadow migration, rollback, partial safeguards, metadata carry and cross-detector matching are tested. |
| 14.6 | P1 systematically test error cases and resource limits | Partial | Many error paths, budgets, cancellation and bounded uploads are tested; no comprehensive resource-exhaustion suite. |
| 14.7 | P2 reproducible builds and model versions | Partial | Pinned Python/CI matrix and local weight checksum baseline exist; model weights are downloaded upstream, not fully reproducible. |
| 14.8 | P2 optimize Docker image size and startup time | Partial | Multi-path Docker image exists; no systematic size/startup optimization benchmark recorded. |
| 14.9 | P2 cross-platform tests for Linux, macOS, Windows | Partial | CI covers Linux with Python 3.11/3.12; Windows launchers exist, no macOS/Windows CI matrix. |
| 14.10 | P2 structured logs and optional Prometheus metrics | Open | Standard logging exists; no JSON logging or Prometheus endpoint. |

## Definition of Done check

- Reproducible tests for changes: yes for implemented code paths; new report tests cover
  SVG validity, ANN recall fields and artifact generation.
- Quality improvements compared with unchanged baseline: yes on synthetic benchmarks
  for grouping, incremental assignment, optimization and ANN recall.
- Recall gains without uncontrolled false merges: synthetic improvement is measured
  together with false-merge counts; real-photo behavior is not established and
  `core_min_size=2` is not enabled by default.
- Missed faces not hidden in evaluation: detection coverage, unrecognized detections
  and rescan states are represented; full real-photo end-to-end evaluation remains open.
- Manual corrections preserved: yes, covered by regression tests and optimizer guards.
- Existing integrations not silently broken: Immich/Nextcloud HTTP contract behavior is
  tested; live server end-to-end verification remains open.
- Performance, RAM and quality documented together: synthetic grouping latency, traced
  memory, ANN latency/recall and quality metrics are in
  [`benchmarks/README.md`](benchmarks/README.md) and `PERFORMANCE.md`.
- Existing features checked before rebuilding: this status page maps existing code,
  tests and docs rather than duplicating them.

## Highest-value next work

1. Run real-data evaluations on authorized local copies (WIDER FACE, CFP-FP, AgeDB,
   IJB-C) and publish results with confidence intervals and missed-face accounting.
2. Scale the new IVF-Flat grouping backend to 500k/1M faces and extend the 100k
   `ivf_nlist`/`ivf_nprobe` sweep against recall-at-latency and memory; no multi-million
   measurement exists yet.
3. Improve small-identity grouping without raising 2-face false merges, using the
   identity-size benchmark as a guardrail; 1.8.0 bounded refinement raised recall at
   several thresholds with zero added synthetic false merges, but 4-face identities
   at threshold 0.55 still fragment (recall 0.6466).
4. Add live Immich and Nextcloud integration tests, API concurrency tests and OpenAPI
   contract checks.
5. Add CI performance regression budgets and optional structured/Prometheus metrics.
