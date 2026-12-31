# Changelog

## [0.2.0] - Unreleased (version numbering reset)

- Continue 1.9.2 without reverting features, model or embedding/database schemas.
- Intentionally reset application/package version; existing installations must
  explicitly select the new line. Historical tags and releases remain intact.
- Fix service CLI option preservation for explicit data directories, require
  authentication for non-loopback binds unless explicitly opted in for an
  isolated trusted network, and correct DEEPFACE_HOME weight verification.
- Authenticate before multipart parsing, bound request sizes and concurrency,
  redact public health and prohibit authenticated response caching.
- Persist model cache, guard shared volume ownership and enforce one process
  per container volume; preserve higher stable Docker latest tags.
- Add expiring exact-version audit policy, package checks and measured service
  verification; see the infrastructure report for unfixed advisory details.


All notable changes are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning: [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Indexed SQLite metadata layer (Phase II):** a derived, rebuildable
  `face_metadata.db` next to the vector store now serves sorted face pages,
  person-filtered pages, unassigned-face pages, date-range and change feeds,
  Unicode-aware substring name search, statistics and integrity checks
  without scanning every ChromaDB row. It is synchronized from store writes
  and `detected_faces.db` sidecar callbacks, uses schema version 2 with
  `person_names` plus optional FTS5 trigram search, keeps deletion tombstones
  with a retention window (`FACE_TOMBSTONE_RETENTION_DAYS`), and falls back to
  the existing chunked scan when `FACE_METADATA_INDEX=0` or an index error
  occurs. `POST /index/rebuild` and `GET /index/integrity` (also
  `FaceService.rebuild_metadata_index`, `metadata_integrity`) diagnose and
  repair drift; `POST /index/rebuild` requires the configured shared service
  token when `FACE_SERVICE_TOKEN` is set. Existing data upgrades in place
  with no re-embedding. Documented
  in [docs/DATABASE.md](docs/DATABASE.md) and [docs/MIGRATION.md](docs/MIGRATION.md).
- **Persistent bounded thumbnail cache:** face and person thumbnails are
  stored as JPEG files under the data directory (`data/thumbnails`, size
  limit `FACE_THUMBNAIL_CACHE_MB`, default 128 MiB) keyed by image path,
  modification time, file size, crop box, edge size and kind. Concurrent
  requests for the same thumbnail deduplicate through per-key locks; the
  cache uses atomic writes, least-recently-used pruning and clears with
  privacy deletion. Thumbnail endpoints send a content-derived ETag,
  answer `If-None-Match` with 304 and set `Cache-Control: private, max-age=300`
  so shared caches do not store private face images.
- **Cursor pagination, tombstones and conditional requests in API 1.4.0:**
  `GET /faces` and `GET /persons` accept an opaque `after` cursor (returned
  as `page.next_cursor`) for stable keyset pagination without deep offsets.
  `GET /faces/deleted` lists deletion tombstones for incremental sync.
  Conditional `GET` responses now compare a store state token and request
  target before the handler runs, so unchanged queries return `304` without
  rebuilding JSON; `/v1` and legacy paths share the same ETag. Capability
  discovery reports `cursor_pagination`, `deletion_tombstones`,
  `metadata_index` and `thumbnail_cache`.
- **Metadata benchmark artifact:** `scripts/benchmark_metadata_index.py`
  measures 10,000, 100,000 and 250,000 synthetic faces with median and p95
  latency, query plans (`EXPLAIN QUERY PLAN`), result counts, index build
  time and size. Results are in
  [docs/benchmarks/metadata_index.json](docs/benchmarks/metadata_index.json)
  and summarized in [docs/PERFORMANCE.md](docs/PERFORMANCE.md). At 250,000
  rows the first sorted page is 9.2 ms versus 88.2 ms for an in-memory full
  scan, person-filtered pages are 0.14 ms versus 25.6 ms, and unique ASCII
  and Cyrillic name searches are under 0.8 ms versus about 25 ms. The host
  was shared (load average about 3), so read the artifact for exact runs.
- **Live camera page (real-time stream):** the new **Live camera** section
  uses the browser webcam through a local component and streams small JPEG
  frames over a local WebSocket endpoint on 127.0.0.1 with a random
  per-session token, so a frame no longer triggers a Streamlit rerun. A fast
  live detector (OpenCV YuNet when the local model file is available,
  otherwise the regular engine detector) finds faces in a few milliseconds,
  aligns them with the ArcFace 5-point template and embeds them with the
  configured model, so live names stay compatible with the stored index. The
  page warms the models and vector search in the background, shows boxes and
  stored names directly in the live picture and keeps the stored-name rule
  (similarity threshold plus the active recognition profile's ambiguity
  margin over the next stored person); unmatched, ambiguous and low-quality
  faces show no name. Frames are analyzed in memory for the open page only
  and are never added to the index or saved. Name matching pauses when the
  stored index needs a pipeline update. Includes matching/stream tests and
  user documentation; a physical browser camera was not tested in CI.

- **Versioned HTTP API v1 and person/face/media management:** all REST
  endpoints are served under `/v1` (legacy root paths stay as aliases from
  the same router; `GET /health` reports `api_version`, OpenAPI version
  `1.3.0`). New endpoints: `GET /persons` with search, sort and pagination
  (`q`, `limit`, `offset`, `sort`, `include_hidden`), `PATCH /persons/{id}`
  for rename/profile fields with assignment history, `GET /persons/{id}/stats`,
  `/media`, `/thumbnail`, `POST /persons/{id}/split`, `/hide`, `/restore`,
  `POST /persons/merge`, `POST /persons/merge/undo`; `GET /faces` filters
  (`person_id`, `image_path`, `unnamed`, `include_hidden`) and page metadata,
  `GET /faces/{id}/thumbnail`, `DELETE /faces/{id}/name`,
  `POST /faces/{id}/reprocess`, `GET /faces/changes` incremental sync;
  `GET /media/faces`, `POST /media/batch` (up to 500 paths with per-file
  status/people/optional faces), `GET /media?person_ids=&match=any|all`;
  `GET /capabilities`, `GET /processing/status`, `GET /processing/errors`.
  Successful JSON `GET` responses send a weak `ETag` and answer
  `If-None-Match` with `304 Not Modified`. OpenAPI tags and descriptions
  document the groups; response examples and integration notes are in
  [docs/API.md](docs/API.md). The same operations are available on
  `FaceService` (`list_persons_page`, `update_person`, `merge_persons`,
  `undo_person_merge`, `split_person_faces`, `hide_person`, `restore_person`,
  `person_stats`, `person_with_faces`, `face_thumbnail`,
  `person_thumbnail`, `media_faces`, `media_batch`, `media_for_persons`,
  `faces_changed_since`, `reprocess_face`, `processing_status`,
  `processing_errors`, `capabilities`).
- **Scalable store and service queries with measured before/after results:**
  targeted Chroma `where` lookups for person and media queries, chunked
  metadata scans, cached person directory with write invalidation, bounded
  top-K heap for sorted/paged face listings, prototype-based candidate search
  (at most five vector queries per person), `$in` batch media lookup and
  idempotent SQLite JSON expression indexes in the `detected_faces.db`
  sidecar. On the reproducible synthetic benchmark
  (`scripts/benchmark_service_scaling.py`: 10,000 faces, 2,500 images,
  200 people, 3,000 sidecar rows; median of 3 repeats, local CPU host) median
  latency changed as follows: `list_faces(limit=50)` 829.54 -> 11.01 ms
  (75x, peak traced memory 43.12 -> 0.23 MiB), `get_person` 2,622.18 ->
  7.64 ms (343x), `faces_of_person` 8,143.09 -> 7.61 ms (1,070x),
  `list_persons` 1,280.09 -> 3.16 ms (405x), `candidates_for_person`
  5,818.21 -> 256.38 ms (22.7x, approximate prototype ranking),
  `GET /persons/{id}` 1,076.84 -> 10.86 ms (99x), `GET /persons/{id}/faces`
  2,858.00 -> 16.79 ms (170x), `GET /persons` 1,248.28 -> 8.97 ms (139x),
  `GET /faces?limit=50` 874.16 -> 18.75 ms (47x), sidecar person lookup
  12.07 -> 0.25 ms (48x). Sorted face pages (803.40 -> 734.21 ms) and
  name search (1,159.68 -> 818.01 ms) still scan metadata in bounded chunks
  and remain linear in collection size. One rerun under heavy host load was
  slower and is kept in the benchmark artifact. Results and limits:
  [docs/PERFORMANCE.md](docs/PERFORMANCE.md),
  [docs/benchmarks/service_scaling.json](docs/benchmarks/service_scaling.json).
- **No data migration required:** sidecar indexes use
  `CREATE INDEX IF NOT EXISTS` with a fallback when JSON1 is unavailable;
  ChromaDB schema, pipeline versions, face IDs, names and manual corrections
  are unchanged. Hidden people use a `hidden` face metadata flag. See
  [docs/MIGRATION.md](docs/MIGRATION.md).

### Changed

- **README redesign and realistic demo screenshots:** the README now has a
  shorter overview, a clear quick start, a feature summary, measured results,
  API and library examples and a documentation table. Four new UI screenshots
  (`face-search.png`, `face-library.png`, `people.png`, `review-groups.png`)
  replace the cartoon images as the primary documentation screenshots. They
  show an isolated demo library with fictional, AI-generated StyleGAN
  portraits; no real people or personal photos are used. The earlier drawn
  demo screenshots were removed.
- **Streamlit frontend uses directory and lazy lookups:** the app's person
  directory refresh now calls the cached `get_person_directory` method
  instead of loading every face ID for every person, and the People page
  loads one person's face IDs only when removing a name. Shared thumbnails
  use the persistent disk cache under `st.cache_data`, and cache clearing in
  Settings removes both layers. Privacy deletion also removes cached
  thumbnails and vacuums the metadata index with `secure_delete`.
- **Name search stays consistent across paths:** metadata-index search and
  the legacy scan fallback share the same Unicode folding function, so
  accent, case and Cyrillic handling match when the index is disabled.
- **Scalable data access paths in the store and service:** person faces,
  media lookups, person listings and face pages no longer load every face
  row when a targeted lookup or chunked page is possible. The cached person
  directory is invalidated by face metadata, batch metadata and person
  updates. Hidden people are left out of default person, face and media
  listings (`include_hidden=true` includes them); `get_all_persons()` keeps
  its `face_ids` shape for app pages.
- **Review groups lists only real groups:** the page now counts and shows
  only collections of two or more faces as groups, with a separate **Single
  faces** section for faces without a match. Single faces use **Assign
  face to** / **Assign name** labels. The grouping API still returns single
  faces (`min_size=1` default).

### Fixed

- **Incremental sync drops faces at page boundaries:** `GET /faces/changes`
  now uses a keyset cursor over `(changed_at, face_id)` and the opaque
  `cursor` is passed back as `after`; batch updates or person renames that
  stamp many faces with one timestamp no longer skip the rest of a tie group
  when `limit` splits it. Invalid `since` or `after` values return 422, and
  the store keeps only the page-sized smallest rows in a heap while streaming
  metadata in chunks. Existing `total`/`has_more` fields stay; `offset` is
  replaced by `after` (unreleased endpoint).
- **`GET /faces?descending=true` without `sort_by` was ignored:** the direct
  Chroma fast path now only runs for ascending pages, so descending pages use
  the streaming heap and return the reverse order consistently.
- **`candidates_for_person` returned faces assigned to other people:**
  prototype candidate hits now skip faces with any assigned `person_id` or
  `hidden` flag, so only unassigned visible faces are suggested.
- **Legacy list-string `person_id` rows were invisible to targeted lookups:**
  rows like `person_id="['person-x']"` appeared in the person directory but
  `get_person_by_id`/`get_faces_by_person_id` and `GET /persons/{id}` returned
  404/empty because Chroma's exact `where` filter cannot match them. Both
  lookups now fall back to a chunked normalized scan when the person exists
  in the directory.
- **Person profile fields could not be read back:** `PersonRecord` and its
  JSON now include `first_name`, `middle_names`, `last_name`, `birth_date`,
  `birth_place` and `notes`, so `PATCH /persons/{id}` changes are returned by
  `GET /persons/{id}` and `GET /persons`. The cached person directory is
  guarded by a lock so a concurrent write cannot leave stale data cached.
- **Live camera no longer stays on “Connecting live recognition”:** a stuck
  WebSocket handshake now times out and reconnects. Docker now binds the live
  stream to its dedicated port and publishes it on host loopback, and the
  manual `docker run` instructions include that port.
- **Batch processing saves faces with landmarks again:** since 1.9.0 a
  detection's five-point landmarks were passed to ChromaDB as a list, which
  ChromaDB rejects. `FaceVectorStore.add_face_embeddings_batch()` caught the
  error and wrote 0 faces, so newly processed or reindexed images stayed out
  of search and review groups. `scripts/fast_process.py` now stores landmarks
  as JSON text, and `FaceVectorStore` encodes list, tuple and dict metadata
  values as JSON at every write, so one complex field cannot fail a batch.
- **Byte-identical duplicate images are indexed once:** batch processing now
  skips files whose content already appears in the same run (preferring the
  already indexed path, then the newest copy). Duplicate copies no longer
  create duplicate faces or duplicate photos inside review groups.
- **Doubtful two-face groups are dissolved up to 0.50 cosine:** the precision
  guard now splits isolated two-face clusters below 0.50 cosine (was 0.48)
  into singletons for manual review, so a near-threshold pair of different
  people is not shown as one person.
- **Review grouping keeps legacy faces visible in a mixed index:** after a
  new image was processed, the collection metadata could report the current
  pipeline version while most rows still had the legacy version. The review
  page then showed "All faces are already assigned to a person." even though
  unnamed legacy faces existed. `FaceVectorStore.get_face_groups()` now groups
  each embedding pipeline version separately and never compares vectors from
  different versions. Rows without a stored pipeline version still report the
  reindex error instead of claiming every face is assigned.

### Tests

- Add `tests/test_metadata_index.py` (32 tests: name folding and Unicode,
  FTS5 trigram search and substring fallback, schema upgrade from version 1,
  deletion tombstones and retention, clear vacuum, keyset cursors, store
  synchronization and delete/rebuild paths, orphan detection and repair,
  concurrent writes, thumbnail cache reuse, invalidation, deduplication and
  LRU pruning, HTTP cursor pages, deleted/index admin endpoints, private
  thumbnail headers and 304, state-token ETags that skip the handler, privacy
  deletion and sidecar callbacks, deep integrity with float32-rounded
  metadata). `tests/test_openapi_contract.py` checks API
  version `1.4.0` and the new routes/parameters. Full suite: 483 tests
  passed.
- Add `tests/test_store_scaling.py` (real temporary ChromaDB store and SQLite
  sidecar: sorted face pages against a full sort, filters, direct paging,
  descending order, person directory cache invalidation, hide/restore, media
  grouping, keyset sync with tied timestamps, legacy list-string person ids,
  sidecar SQL lookups and indexes, prototype candidates) and
  `tests/test_service_api_v1.py` (real store via HTTP TestClient: `/v1` and
  legacy parity, ETag/304, person update/read-back, merge/undo/split,
  hide/restore, face filters, unassign, keyset change feed, candidates, media
  batch/file/person queries, thumbnails, capabilities, processing status and
  errors, reprocess hook, bearer guard). `tests/test_openapi_contract.py` now
  checks the API version `1.3.0`, the new routes and `/v1` aliases for every
  REST route. Full suite: 451 tests passed.

## [1.9.2] – 2026-12-24

### Fixed

- **Review grouping works with an index from an older pipeline version:**
  the app no longer stops with "The index must be rebuilt with the current
  face pipeline." when stored face vectors come from an earlier pipeline
  version (for example v7 before tiled detection bumped the pipeline to v8).
  `FaceVectorStore.get_face_groups()` now compares only vectors of the stored
  version, and person name suggestions (`_person_prototypes`) read that same
  stored version. Existing groups stay visible and can be named without a
  reindex. An index without any stored version still reports the rebuild
  error. Newly processed images still need a reindex before they appear in
  search and new groups. No schema or embedding migration is needed.

## [1.9.1] – 2026-12-23

### Added

- **Name a face, name its group:** `assign_person_name_to_group` in
  `FaceVectorStore` and the Assign name dialog now give the person's name to
  every face in the clicked face's automatic group. Already named faces still
  need explicit confirmation before reassignment (only the clicked face is
  changed then).
- After a successful image upload the app opens the face groups directly so
  the user can name each person. The import page also has a
  "Name the grouped faces" button.

### Fixed

- **Precision-first grouping guard:** repeated wrong merges of lookalike
  people (for example three siblings shown as one person) are reduced without
  raising the global 0.45 grouping threshold. Clusters with at least 15 faces
  and mean pairwise cosine below 0.55 are regrouped at the stricter 0.72
  threshold; isolated two-face pairs below 0.48 cosine are split into
  singletons for manual review. User-confirmed must-link clusters are never
  split and cannot-link pairs stay separate.
  On the reproducible Nextcloud 2026 grouping cache (3,101 images, original +
  extension grouped together), the original benchmark changes from 475/475 to
  **474/475** intact identities (pairwise precision **1.000**, recall 1.000 ->
  0.9963, F1 1.000 -> 0.9981, 0 mixed clusters); the extension benchmark
  changes from 684/712 to **669/712** intact identities (pairwise precision
  0.994786 -> 0.994631, recall 0.968216 -> 0.940171, F1 0.981321 -> 0.966635,
  4 mixed clusters remain, 1 split, assigned detections 1672 -> 1632). This
  precision-over-recall trade-off is deliberate. On the production Nextcloud
  cache, the 17-face mixed sibling cluster became one coherent 4-face group
  plus 13 singletons, while the coherent 34-face cluster stayed intact.
- `group_embeddings`, `group_embeddings_staged` and
  `assign_new_faces_incremental` accept `cohesion_guard=False` to disable the
  post-pass. Grouping diagnostics now include stage `G_cohesion_guard` with
  `large_clusters_regrouped` and `weak_pairs_dissolved`. No re-index is needed:
  embeddings, model and pipeline version are unchanged.

## [1.9.0] – 2026-12-22

### Added

- **Learnable identity feedback over the service API:** new
  `FaceService.identity_feedback()`, `record_identity_feedback()` and
  `clear_identity_feedback()` methods plus REST endpoints
  `GET/POST/DELETE /faces/feedback` (OpenAPI schema version 1.2.0). Users and
  integrations can teach the grouping with `same` (must-link) and `different`
  (cannot-link, optionally between two groups) constraints without retraining
  the embedding model. Existing UI feedback and the local JSON store are reused
  unchanged, and unknown face IDs return 404.
- **Five-point face geometry guard:** detected boxes whose eye, nose and mouth
  landmarks cannot form a real face (wrong order, mouth above eyes, landmarks
  far outside the box, implausible eye distance/tilt, extreme box aspect ratio)
  are rejected (`rejected_geometry` diagnostic) in the Face engine and in the
  Nextcloud integration (`implausible_face_geometry`). Detections without five
  landmarks stay compatible; partial faces at the image border are not rejected.
- **Docker data-volume repair:** the image now starts through
  `scripts/docker-entrypoint.sh`. It repairs ownership of `/app/data` when a
  volume from an earlier root-running image contains root-owned SQLite/Chroma
  files, then drops to `appuser` (UID 10001) via `gosu` before starting the app.
  No data is deleted.
- `bootstrap.py doctor` reports a failing **Database permissions** check with a
  concrete ownership hint when existing database/state files are not writable.

### Changed

- **Stricter default detection (precision over recall):** all named profiles
  now require confidence `>= 0.65`; face-size minimums are Fast 30 px, Balanced
  24 px and Maximum Accuracy 20 px (previously Maximum Accuracy 12 px / 0.55
  and Balanced 20 px / 0.55). DeepFace/custom settings remain available.
- Auto detector order is now `scrfd` first with `retinaface` fallback; MTCNN,
  OpenCV Haar and dlib/Haar fallbacks stay opt-in and are never substituted
  automatically. On the WIDER validation cache, threshold 0.65 raised precision
  from 0.9718 to 0.9895–0.9904 while recall dropped (0.4706 -> 0.3964 at
  min_abs=0; 0.2772 at min_abs=24), matching the deliberate
  fewer-faces-over-wrong-faces trade-off. On the 1,383-face Nextcloud
  benchmark, 1,381 main faces keep a score >= 0.65 (0.60 kept 1,382); see
  [DETECTION.md](docs/DETECTION.md) for the threshold precision trade-off.
- The Nextcloud Recognize integration (`nextcloud/recognize_backend` PR #24)
  now rejects low-confidence boxes at `0.65` and also applies the geometry
  guard.

### Tests

- Add OpenAPI contract tests (`tests/test_openapi_contract.py`) covering the
documented REST and Immich-compatible routes, grouping/search query and form
parameters and request-body presence, plus feedback endpoint and geometry
regression tests.
- Full suite: 396 tests passed.

## [1.8.0] – 2026-12-22

### Added

- **Bounded core-attachment refinement (grouping stage D, default on):**
  `group_embeddings_staged(..., refine=True)` now lets unambiguous singleton
  faces attach to a larger strong core cluster down to
  `threshold - attach_tolerance` (default **0.015**), still applying the
  ambiguity margin. A core centroid must beat the singleton's strongest
  single-face neighbour by the ambiguity margin, so a lookalike singleton is
  not absorbed by a wrong core. Multi-face clusters are never split, and
  must-link clusters and cannot-link pairs are respected. On the reproducible
  Nextcloud 2026 grouping cache (3,109 images, original + extension grouped
  together) the original benchmark stays at **475/475** intact identities,
  pairwise precision/recall/F1 **1.000**, 0 splits, 0 mixed clusters; the
  extension benchmark improves from 683 to **684** intact of 712 (pairwise
  precision 0.994780 -> **0.994786**, recall 0.967147 -> **0.968216**, F1
  0.980769 -> **0.981321**, splits 0, all-noise 11, mixed clusters 4/22
  faces); combined 770 -> **771** intact of 799 (F1 0.980578 -> **0.980895**).
  Opt-in singleton-pair recovery (`pair_recovery_margin`, default `None`/off)
  is available for review workflows but stays off because it caused one split
  identity in the extension benchmark (pairwise recall 0.969017 but split 1,
  clustered recall 0.993428).
- **Confidence tiers and uncertainty diagnostics for incremental identity
  assignment:** every decision now carries `confidence_tier` (`high`,
  `provisional`, `ambiguous`, `unknown`, `unrecognized`, `blocked`) and an
  `uncertainty` dict (`score_minus_threshold`, `margin_minus_requirement`,
  `prototype_support`). They are ranking diagnostics, not calibrated
  probabilities. `assignment_history` records the tier, and
  `assign_new_faces_incrementally` returns `confidence_tier_counts` and
  `assigned_tier_counts`.
- **Trust-aware prototype updates / drift prevention:** unreviewed automatic
  assignments are bounded evidence. `assignment_trust_weight` gives manual or
  legacy faces 1.0, high-tier automatic faces 0.5 and provisional faces 0.15.
  Trusted anchors fill prototype slots first; provisional faces can only add
  supplemental diversity and cannot pull the centroid towards themselves.
  `build_prototype_model` is shared by `FaceVectorStore._person_prototypes`
  and `get_person_profile`. In the deterministic synthetic drift benchmark
  (24 identities, 5 manual anchors each, 4 sessions, 3 arrival orders;
  synthetic embeddings only) bounded trust raises precision 0.9686 -> 0.9724
  and recall 0.5347 -> 0.6111 at the same mean 5 wrong assignments, keeps
  100% manual prototypes vs 36.8% for legacy, raises mean centroid similarity
  to the true base 0.9832 -> 0.9838, and removes order sensitivity (range 0
  vs legacy precision range 0.0118 and 4-6 wrong assignments across orders).
- **New HTTP endpoint `POST /faces/assign`** for dry-run or applied
  conservative incremental assignment of unassigned faces, with optional
  `face_ids`, `limit`, `actor`, `candidate_results` and validated `policy`
  overrides. Dry run is the default (`apply=false`). `FaceService` exposes
  the same operation as `assign_unassigned_faces(...)`.
- **Scalable neighbor search backend (`face_core/neighbor_index.py`):** a
  dependency-free, deterministic, memory-bounded IVF-Flat index for large
  grouping runs. `group_embeddings_staged` accepts `neighbor_backend`
  (`"auto"` default: exact below 50,000 valid faces, IVF at/above it;
  `"exact"`; `"ivf"`), `ivf_nlist` and `ivf_nprobe`; candidates are
  exact-reranked, returned similarities are exact cosine dots, and diagnostics
  record the backend/index parameters. On 100,000 CASIA-WebFace embeddings
  (512-d) with the final `attach_tolerance=0.015`, grouping time fell from
  **117.2 s** (exact) to **29.9 s** (IVF, 3.9x) at nearly unchanged quality
  (precision 0.994444 -> 0.994614, recall 0.681971 -> 0.681239, F1 0.809086
  -> 0.808627 on raw noisy labels; mixed clusters 422 -> 376). A 100,000-face
  operating-point sweep (`docs/benchmarks/ivf_sweep_100k.json`; nprobe 8-94 at
  nlist 316 plus nlist 128/512) records the speed/quality trade-off; nprobe 8
  is about 3.1x faster than the default at F1 -0.0022, so default 316/47 stays.
  Measured 1k-100k results are in `docs/benchmarks/scaling_results.json`;
  1M faces were **not** measured. `GET /faces/groups` and
  `FaceService.suggest_face_groups` expose `neighbor_backend`, `ivf_nlist`
  and `ivf_nprobe` in addition to `weak_threshold` and `k_neighbors`.
- **Reproducible 1.8.0 benchmark scripts and artifacts:**
  `scripts/evaluate_nextcloud_grouping_cache.py` (grouping-only re-evaluation
  with the reference evaluator),
  `scripts/benchmark_scaling.py` (exact/IVF scaling and pairwise quality),
  `scripts/benchmark_ivf_sweep.py` (100,000-face IVF list/probe
  operating-point sweep), `scripts/benchmark_identity_drift.py` (incremental
  drift simulation), `scripts/benchmark_refinement_ablation.py` (synthetic
  stage D ablation), and machine-readable results under `docs/benchmarks/`
  (including `ivf_sweep_100k.json`).

### Changed

- **`FaceService.cluster_embeddings` defaults to the deterministic hybrid
  engine:** it uses the same two-tier mutual-kNN graph and bounded core
  refinement as indexed grouping while preserving singleton output
  (`min_size=1` default), sorted deterministically by size then first input
  index. `engine="greedy"` keeps the legacy centroid algorithm; `margin`,
  `core_min_size` and `min_size` are validated. The HTTP
  `POST /cluster/embeddings` endpoint accepts `engine`, `margin`,
  `core_min_size` and `min_size` (backward-compatible defaults).
- **`_refine_small_clusters`** accepts `locked_face_ids`, `max_source_size`
  and `max_affinity`; its older standalone use remains backward compatible.
- No embedding model, preprocessing or pipeline version changed, so no
  re-indexing is required; existing person IDs, names, manual corrections and
  learned constraints are preserved. No new mandatory dependency was added.

### Tests

- Add regression coverage for singleton attachment with lookalike guard,
  must-link lock preservation, opt-in pair recovery, IVF determinism and
  grouping parity, confidence tiers/uncertainty, trust-aware prototypes and
  the `/faces/assign` HTTP endpoint (dry run, apply, policy/history, input
  validation).
- Full 1.8.0 verification, experiment log, technical report and release
  notes: `docs/reports/FACE_1.8.0_TECHNICAL_REPORT.md`,
  `docs/reports/FACE_1.8.0_EXPERIMENT_LOG.md`, `docs/releases/1.8.0.md`.
  All committed benchmark artifacts record the final
  `attach_tolerance=0.015` default.

## [1.7.0] – 2026-12-21

### Changed

- **Immich-inspired core-point / minFaces grouping:** the mutual-kNN grouper
  now treats `threshold` (0.45 for the calibrated Buffalo_L operating point)
  as the strong/core similarity, adds a weak-edge floor `weak_threshold`
  (`threshold - 0.09`, so 0.36 by default; `FACE_GROUPING_WEAK_MARGIN`
  configurable) for singleton-to-core attachments and exclusive 2-photo pairs,
  and uses `core_min_size` (default 3) as a real Immich-style `minFaces`
  requirement: only strong cores with at least this many faces absorb weak
  attachments. Exclusive 2-photo pairs remain valid; weak edges still never
  merge two multi-face cores. `margin` remains the centroid ambiguity margin
  for incremental matching. On the 3,109-image Nextcloud benchmark (original +
  extension) the original set stays at 475/475 intact identities, pairwise
  precision/recall/F1 1.000 and 0 mixed clusters; the extension set improves
  from pairwise F1 0.955 to **0.981** (recall 0.918 → **0.967**, precision
  0.9948), fully intact identities 662 → **683** of 712, splits 1 → **0**,
  all-noise identities 22 → **11**, mixed clusters unchanged (4, 22 faces).
- **Incremental grouping API:** `assign_new_faces_incremental` accepts
  `weak_threshold`, `core_min_size` and `create_groups=False`. The opt-in
  attach-only mode re-matches ungrouped faces against existing clusters with
  the same multi-vote + margin rule and skips new-group creation, enabling an
  Immich-style periodic unassigned-face pass while preserving cluster IDs and
  titles. Existing-cluster votes remain at `threshold` + `margin`.
- **SCRFD model status / docs:** package version 1.7.0; default grouping
  parameters are `threshold=0.45`, `margin=0.04` (active profile 0.05),
  `weak_threshold=0.36`, `core_min_size=3`, `k_neighbors=20`.

### Tests

- Add regression tests for the `core_min_size` weak-attachment gate (3-face
  core vs 2-face pair) and attach-only incremental re-matching.

## [1.6.0] – 2026-12-21

### Added

- **Production-ready SCRFD detector adapter:** grouped and interleaved SCRFD
  output layouts are decoded correctly, preprocessing matches InsightFace
  (aspect-preserving resize into the top-left corner, BGR→RGB, mean 127.5 /
  std 128) and boxes/keypoints/scores match the reference implementation on
  the benchmark problem images. Local `det_10g.onnx`/`scrfd_*.onnx` models are
auto-discovered (including the shared InsightFace `buffalo_l` cache); a
  static ONNX input shape is respected. Small images/views (longest side ≤512
  px) use an adaptive 320 px detector input instead of upscaling to 640 px.
  The Nextcloud integration uses SCRFD as primary detector and falls back to
  calibrated RetinaFace when the optional SCRFD model is not provisioned.
- **Two-tier mutual-kNN face grouping:** strong mutual edges
  (`threshold + margin`) form identity cores; weak mutual edges only attach an
  unambiguous singleton or pair two exclusive singletons, never two
  multi-face cores. An articulation-point check detaches single faces that
  bridge two otherwise unrelated components. Default grouping threshold is
  0.45 (Buffalo_L registry 0.43 plus the Maximum Accuracy +0.02 offset).
  Verified on the 3,145-face Nextcloud benchmark: Original set pairwise
  precision 1.000 / recall 0.9994 / F1 0.9997 with 474 of 475 identities
  intact and 0 mixed clusters; Extension set precision 0.9924 / recall 0.8631
  / F1 0.9232 with 633 of 708 identities intact and 5 mixed clusters that were
  visually confirmed as the same public person from independently anonymised
  datasets. Grouping 3,145 faces takes about 0.2 s on this host; the
  single-linkage chain that produced a 38-face mixed cluster is gone (legacy
  RetinaFace false boxes are now separated and removed by new SCRFD runs).
- **Incremental grouping API** `face_core.face_grouping.
  assign_new_faces_incremental(...)`: attaches new faces to existing clusters
  with a multi-member vote and centroid ambiguity margin, then groups remaining
  new faces with existing ungrouped faces through the same mutual-kNN graph.
  Existing cluster IDs and titles are preserved. Member mappings now accept
  numpy arrays/tensors as well as lists (previously raised an ambiguous truth
  value error).

### Fixed

- SCRFD detector sessions injected in tests are inspected for input name and
  static input size; explicit `input_size` overrides are ignored for static
  exports as documented.
- Regression tests cover grouped/interleaved SCRFD outputs, dynamic input
  sizes, auto-discovery, the bridge face anti-chaining case, two-tier graph
  stages, incremental votes/ungrouped pairing and numpy member mappings.

## [1.5.1] – 2026-12-20

### Fixed

- **False face detections on non-face images:** auto detection now uses
  RetinaFace only. MTCNN and OpenCV Haar are no longer tried automatically
  after RetinaFace finds nothing, and the dlib/Haar last-resort fallbacks are
  opt-in (`DetectionPolicy(fallback_detectors=True)` / custom setting
  `detection_fallback_detectors=on`). On a validation set of maps, charts,
  logos, icons, screenshots and document pages this removes all 9 false boxes
  that were previously reported with 0.94-0.98 confidence on 3 of 45 images.
- DeepFace's OpenCV backend confidence is uncalibrated and false positives on
  maps, charts and logos score higher than real faces. OpenCV detections are
  now accepted only when both eye landmarks were found inside the box.
- An unavailable SCRFD secondary detector no longer silently falls back to
  MTCNN or OpenCV on misses; set `secondary_backend` explicitly to use them.
- Opt-in dlib/Haar fallback detections report confidence 0.0 instead of
  missing confidence (which the service maps to 1.0), so they are filtered
  when `min_score` is set. RetinaFace-only detection with the
  `maximum_accuracy` minimum confidence of 0.55 (`min_score=0.6` in Nextcloud)
  produced no false detections on the validation set.
- Cluster optimization no longer marks a completed run as cancelled when a
  cancel request arrives after the final candidate chunk has finished.

## [1.5.0] – 2026-12-20

### Added

- **Benchmark report, dashboard and roadmap status:** `scripts/benchmark_report.py` regenerates `docs/benchmarks/results.json`, `README.md`, a self-contained `dashboard.html`, SVG charts and a pipeline diagram from the live synthetic grouping, identity-size, stability, scaling, incremental-assignment, cluster-optimization and vector-search benchmarks (about 1-2 minutes locally). `scripts/benchmark_vector_search.py` now compares ChromaDB top-k results against an exact cosine scan and reports ANN recall@10/50, exact top-1 match rate and returned score error (latest run at 1,000/10,000 vectors: recall@10 1.0000/0.9025, recall@50 0.9950/0.8275, top-1 1.0000). The incremental and optimizer benchmark runners were refactored into structured `run_benchmark()` functions without changing their metrics, and the incremental benchmarks were vectorised (latest run: adaptive single-pass 1.76 s vs fixed multi-prototype 0.79 s and legacy 0.01 s; wrong assignments 31 -> 1; timings vary with host load). The identity-size evaluation documents the `core_min_size=3` versus `core_min_size=2` trade-off (default stays 3). Added `docs/ROADMAP.md` with an honest section-by-section implemented/partial/open status for the 14-section roadmap, and `tests/test_benchmark_report.py` for SVG validity, ANN recall fields and artifact generation.
- **Improved deterministic face grouping:** cohesion splits before and after refinement (deterministic spherical 2-means, gain threshold 0.065, must-link protected) plus tolerant two-round core refinement (tolerance 0.04). On the synthetic benchmark, recall rises 0.758 to 0.916, F1 0.862 to 0.956, B-Cubed F1 0.886 to 0.958, fragmentation falls 0.386 to 0.132 and fully grouped identities rise from 92 to 163 of 200 at 100% precision and 0 false merges. On 400 identities at threshold 0.45 false-merge clusters fall from 44 to 0; on 1000 identities x4 they fall from 27 to 2. `scripts/benchmark_grouping.py` now reports pairwise precision/recall/F1, B-Cubed, ARI, singleton counts, fully/fragmented/mixed identities, threshold robustness, order/block-size stability and traced peak memory.
- **Shadow-index migration (`face_core/index_migration.py`):** build, validate, promote, roll back, finalize and discard; names and manual identity metadata survive cross-detector box matching. Partial reprocessing results (`allow_partial=True`) stay `ready_partial` for inspection only and cannot be promoted; collection names are sanitized to Chroma's 63-character rules; rollback cleanup is supported by `finalize_migration`.
- **High-recall face detection (configurable):** validated `DetectionPolicy` profiles extend Fast/Balanced/Maximum Accuracy/Custom with min confidence, min face size, detector input size, multi-scale factors, tiled detection (auto also with large foreground faces), tile size/overlap, selective upscaling, pass/time budgets and selective secondary detection. Structured diagnostics report raw candidates, confidence/size/bounds rejections, duplicates, passes/tiles, timing and embedding outcomes. See `docs/DETECTION.md`.
- **Optional SCRFD ONNX backend:** `face_core/scrfd_detector.py` decodes standard SCRFD ONNX outputs, maps boxes/landmarks, applies NMS and aligns 5-point crops. Weights are not bundled; configure `FACE_SCRFD_MODEL_PATH`. Without weights SCRFD reports unavailable and the normal detector stays active.
- **Detected but unrecognized faces:** detection is separated from recognition quality. Failed or low-quality embeddings no longer discard detected faces; metadata-only detections are stored in `detected_faces.db` and stay visible/nameable in the library, SDK and REST API without inserting invalid vectors. Low-trust embeddings are excluded from prototypes/automatic merges. Privacy deletion clears the sidecar too.
- **Missed-face recovery rescan:** preview/apply background job, CLI `scripts/rescan_detections.py`, SDK and REST endpoints rescan existing images, preserve existing IDs/names/feedback and add only unmatched detections with checkpoints, progress, cancellation and resume.
- **Detection API parity:** `GET /detection/capabilities`, `POST /detection/configure`, `POST /detect`, `POST /detection/refine`, `GET /detection/refine/status`, `POST /detection/refine/cancel` and `POST /images/reprocess`; `scripts/evaluate_wider_detection.py` adds requested size buckets, blur/occlusion/pose/crowded breakdowns and policy overrides. No new real-dataset benchmark values are claimed without local data.
- **Continuous cluster optimization (opt-in):** indexed candidate searches, quality-filtered multi-prototype duplicate scoring, outlier/split proposals, unassigned-face reevaluation, manual-identity protection, permanent constraint handling, background job with progress/cancellation/report, checkpointed and reversible automatic merges, Settings UI and `scripts/optimize_clusters.py`. Setting `cluster_optimization` defaults to `off` (`review`/`auto` opt-in); a periodic scheduler runs due background passes while the app is open (`cluster_optimization_interval_hours`, default 24). Synthetic benchmark: `scripts/benchmark_cluster_optimization.py`; end-to-end demo evaluation with runtime, memory, protection and rollback statistics in `scripts/evaluate_demo_cluster_optimization.py`.
- **Incremental identity assignment (opt-in):** `face_core/incremental_identity.py` combines vector-search candidate faces, quality-weighted multi-prototype scoring, adaptive thresholds and ambiguity margins, permanent user-correction checks and an optional secondary resolver hook. Ambiguous or low-quality faces stay unassigned; named faces are never changed. `FaceVectorStore.assign_new_faces_incrementally` supports dry-run decisions and batch processing can opt in via the `incremental_assignment` setting (`off` default). The synthetic benchmark in `scripts/benchmark_incremental_assignment.py` compares it with centroid and fixed multi-prototype baselines.
- **Permanent manual corrections:** removing a name or reassigning a face records different-person feedback against the old person's faces, and faces with remove/undo history are skipped by incremental assignment.
- **Best-result defaults:** the default recognition profile is now **Maximum Accuracy** (conservative grouping threshold and ambiguity margin) on the validated Buffalo_L model with RetinaFace-first detector order and quality-aware multi-prototype matching. Fast, Balanced and Custom stay selectable.
- **Small-face tiled detection:** large images (longest side >= 1024 px) with no full-frame face are retried on overlapping tiles; duplicates are merged by box overlap. The setting `tiled_detection` (`auto` default, `off`, `always`) is part of the pipeline identity, which is bumped to v8.
- **Person merge undo:** a confirmed merge can be undone from **People** while it is the latest edit on each face; changed faces are skipped. Merge history now stores old and new person fields.
- **Local model-weight checksums:** **Settings** can record and verify a local SHA-256 baseline of downloaded DeepFace weight files and list changed, missing or new files. This is a local integrity baseline, not an upstream signature.
- **Recognition profiles:** Settings offers Fast, Balanced, Maximum Accuracy and Custom profiles. Profiles adjust grouping thresholds and margins conservatively; Maximum Accuracy uses the validated primary model with strict margins and does not claim an unvalidated model ensemble.
- **Duplicate named-person review and merge:** People suggests named people with similar multi-prototype profiles in both directions, honors different-person feedback, and lets the user confirm a reversible merge with assignment-history records and two-step confirmation.
- **Refinement report:** Settings summarizes unnamed faces, group merge/split proposals, duplicate named people and quality gaps on demand.
- **Background refinement job:** **Settings → Recognition model profile and face-quality diagnostics** can start a background quality backfill, show live processed/total, updated, remaining, speed and ETA, and cancel it. Status persists to `refinement_job.json`; a new run resumes by skipping already-scored faces.
- **Broader dataset evaluation scripts:** `scripts/evaluate_pair_datasets.py` supports AgeDB, CALFW/CPLFW (LFW-style protocols), IJB-C template CSV pairs and a generic JSON/CSV manifest. `scripts/evaluate_wider_detection.py` evaluates face-detection recall on local WIDER FACE annotation files. `scripts/compare_clustering_results.py` scores exported cluster results from other tools with the same metrics and truth file.
- **SFace model support and detector backend setting:** SFace (128-dimensional ONNX) is in the registry as engine/API-only with demo measurements. Pipeline identity and metadata now use the model's registry dimension. Settings can choose a primary detector backend (`auto`, RetinaFace, MTCNN, OpenCV, YuNet, CenterFace, SSD, or optional SCRFD with local weights); a fixed backend changes the pipeline identity.
- **Merge and split proposals:** **Review groups** now lists near-threshold
  group pairs that might be the same person and clearly weak members that
  might be a different person. Confirming a proposal stores normal learned
  feedback; nothing changes automatically.
- **Quality and model diagnostics:** **Review groups** shows the stored quality
  hint per face. **Settings** shows the active model profile (dimensions,
  input size, normalization, thresholds, license, source) and can summarize
  stored face quality on request. Low-quality detection in the Face library
  also uses stored quality scores when present. **People** marks the selected
  reference prototypes for a person.
- **Resumable quality backfill (no re-embedding):** old index rows can get
  missing quality metadata from their source images through **Settings**
  (batches of 500 faces) or `python scripts/refine_quality.py [--limit N]`.
  Already-scored rows are skipped, missing images are never deleted.
- **Clustering baselines and benchmarks:** `scripts/benchmark_grouping.py`
  optionally evaluates average-linkage agglomerative clustering (when
  scikit-learn is installed) and HDBSCAN (when the optional `hdbscan` package
  is installed).
- **Model registry and evaluation framework:** central `face_core/model_registry.py`
  for model metadata, normalization and thresholds; reusable
  `face_core/evaluation_metrics.py` with verification (AUC, EER, TAR@FAR,
  Wilson confidence intervals), retrieval (Top-k, MRR, MAP) and clustering
  metrics (pairwise, B-Cubed, ARI/AMI, fragmentation). Evaluation scripts
  now keep the full cosine range for ROC/AUC diagnostics.
- **Per-face quality and multi-prototype identity matching:** new processed
  faces store optional quality metadata (size, sharpness, exposure, contrast,
  detector confidence). Named people use up to five diverse,
  quality-weighted prototypes with blended top-1/top-k/centroid matching.
- **Immich API robustness:** `/predict` returns the real detector confidence
  where available and rejects unsupported or inactive model requests with
  HTTP 422.
- **Learn from identity feedback:** in **Review groups**, mark groups as
  "Same person" or "Not the same people" (or a face as "Not this person").
  Feedback is stored locally in `data/identity_feedback.json` and applied to
  later grouping: confirmed same-person faces stay together even below the
  threshold, confirmed different people never share a group or person
  suggestion. The latest decision for a pair wins; feedback can be reset.

### Fixed

- **Web import no longer uses robots.txt and finishes on real sites:** removed all robots.txt fetching and disallow checks from the crawler, sitemap discovery and UI/API paths while keeping authorization confirmation, public-host checks, request budgets and provenance. The crawler now visits the entered page and a bounded set of same-site links once, stops early when enough images are found, and no longer pre-crawls hundreds of site-wide pages before downloading. Fixed gzip/deflate download headers (no unsupported Brotli advertisement), proper Playwright shutdown, failure results when no images can be downloaded, and longer timeouts from `networkidle` waits.

## [1.4.0] – 2026-12-19

### Added

- **Density-aware hybrid face grouping** (unifies Immich-style core-density
  ideas with deterministic centroid clustering): blocked vectorised centroid
  assignment, bounded-memory union-find merge (capacity 300 → 12,000 clusters,
  no O(K²) matrix) and DBSCAN-style core refinement (`core_min_size=3`,
  optional `core_min_size` parameter in the library and
  `GET /faces/groups`). On the reproducible synthetic benchmark in
  `scripts/benchmark_grouping.py` it keeps 100% precision and improves recall
  from 0.621 to 0.752 (F1 0.766 → 0.859) over the legacy algorithm, and groups
  24,000 synthetic faces in about 2.8 s.
- **Paginated Review groups** in the UI (10–100 groups per page) so large
  collections do not load thousands of thumbnails at once.
- **Vectorised person suggestions** for unnamed groups (one matrix product
  against all named persons instead of per-group Python loops).
- **Web import: download all images** – new "Download all images (no limit)"
  option (and `max_images=0` / `max_images_per_site=0` in the API) crawls every
  discovered page instead of stopping at 50 pages or 500 images. The safety
  request budget is per-host paced and raised to 5,000 requests.
- **Web import robustness:** follows validated redirects for robots.txt and
  image downloads, accepts CDN/subdomain image hosts (public-IP checked),
  accepts extensionless image URLs (Content-Type fallback), discovers direct
  image links on pages, downloads direct image URLs without starting a
  browser, handles 4xx robots.txt as "no restrictions" per RFC 9309 and
  reports temporary robots.txt errors clearly. Page subresources load from
  public hosts so JavaScript galleries work; navigation still stays within
  the approved host/subdomains and robots.txt. Per-URL results now show
  found/downloaded/skipped counts and the exact error reason.
- **README rewrite** for the PyPI package `smart-face-recognition`: what is
  included (library, HTTP service, Immich `/predict`, `face-search` entry
  point), installation, Python/HTTP/Immich/Nextcloud integration examples,
  repository layout and benchmark instructions.
- **Grouping documentation:** algorithm comparison and scaling results in
  `docs/EVALUATION.md`; `docs/SERVICE.md` documents `core_min_size`.

### Changed

- Review groups page, person-grouping store and service API updated for the
  new grouping algorithm; existing default behavior remains compatible.
- `face_core/scraper_safety.py`: request budget exposes `remaining()`.

### Fixed

- **Grouping and matching robustness:** NaN/zero vectors and mixed embedding dimensions are skipped and counted in staged grouping; prototype selection and matching tolerate invalid/short quality metadata, mixed dimensions and non-finite queries; merge proposals use bounded block-wise heap selection instead of a full pair matrix.
- **Manual corrections and cross-detector metadata:** incremental same-link bypass applies only to an already named person; reassignment updates the face-to-person map; box-mismatched rows drop stale identity fields, while matched rows carry `assignment_history`, `manual_confirmed` and `name_removed_at` (empty `"[]"` placeholders do not hide stored history).
- **Immich `/predict` compatibility:** `detection.options.minScore` (default 0.7) filters faces before embedding extraction, `score` returns real detector confidence, detection-only requests skip embedding extraction and return an empty embedding string, recognition without detection returns HTTP 400, mixed CLIP/OCR requests return HTTP 422, invalid `minScore` returns HTTP 422, and oversized uploads return HTTP 413 (`upload_too_large`).
- **Web import failed on many real sites** because robots.txt check failed on
  403/404/redirects, images on subdomains/CDNs were rejected, image redirects
  were not followed, extensionless image URLs were filtered out, and page
  crawling stopped after 50 pages/500 images. Also improved the Playwright
  missing-browser error message.

## [1.3.0] – 2026-12-19

### Added

- **Nextcloud and developer integration:** `docs/SERVICE.md` now describes how
  Nextcloud apps and other products can use the REST service or the Python
  library, with a ready-to-adapt PHP client in
  `examples/nextcloud_face_client.php` (health, indexing, search, face groups,
  persons, name assignment). The Immich-compatible `/predict` and `/ping`
  endpoints remain available for apps that speak the Immich ML contract.
- **Regression tests for the UI and installation:** new tests click through
  every page in the app, run the web-import action with a fake crawler, check
  the setup launchers, `scripts/bootstrap.py` CLI and `face_core` imports.

### Changed

- **Repository layout:** library modules moved from the repository root into
  the `face_core/` package; the platform launchers (`setup.*`, `start.*`,
  `doctor.*`) moved into `scripts/`. The root keeps only the `app.py` entry
  point plus project files. Imports, packaging metadata, docs and tests were
  updated; documented launcher commands are now `./scripts/setup.sh`,
  `./scripts/start.sh` and `./scripts/doctor.sh` (Windows: `scripts\setup.bat`,
  `scripts\start.ps1`, ...).
- Documentation updated for the new layout and integration paths
  (`docs/PROJECT-STRUCTURE.md`, `docs/ARCHITECTURE.md`, `docs/SERVICE.md`,
  `docs/repository-hygiene.md`).

### Fixed

- **Web import "Start Scraping" crashed** with
  `TypeError: scrape_websites() missing 2 required positional arguments:
  'run_coroutine' and 'process_existing_images'`. The page now passes both
  helpers to the action.

### Maintenance

- Closed the long-standing open issues: scoring is cosine-only with ranking
  disclaimers and LFW/CFP evaluation (#19), and the current tree is free of
  generated artifacts with a CI guard plus documented history-rewrite steps
  (#31).

## [1.2.1] – 2026-12-19

### Fixed

- **Multi-arch Docker publish:** the arm64 build failed during the release
  workflow because Playwright's Chromium download crashes under QEMU. Chromium
  is now installed only on amd64 images; the arm64 image still includes the
  app, HTTP service and all non-browser features, but not the optional
  Playwright browser for web import.

## [1.2.0] – 2026-12-19

### Changed

- **PyPI distribution renamed** from `face-search-local` to
  **`smart-face-recognition`** before the first upload (the old name was
  never published). `face-search` and `face-recognition` are already taken
  on PyPI; `smart-face-recognition` is free. Update the pending publisher
  on PyPI to the new name (see `docs/RELEASING.md`). The CLI command
  `face-search` and the service entry point `face-search-service` are
  unchanged.

### Added

- **Immich machine-learning compatibility:** the HTTP service now implements
  Immich's ML contract (`GET /`, `GET /ping`, `POST /predict` for
  `facial-recognition` detection and recognition). An Immich server can use
  it as its ML backend via `IMMICH_MACHINE_LEARNING_URL`; returned embeddings
  use Immich's JSON-array-string format. CLIP and OCR tasks return HTTP 422.
- **Single-face groups:** every unassigned face is now a review group, even
  when no similar face exists (size 1). Applies to the Review groups page,
  `FaceService.suggest_face_groups` and `GET /faces/groups` (pass
  `min_size=2` for repeated faces only).
- **Delete wrong faces:** the face details dialog and every Face library card
  now offer a confirmed per-face delete. Search results offer a "Remove"
  button to drop a result from the current list.
- **Remove name from one face:** the Assign name tab can now remove the name
  from the selected face directly.
- **Documentation and tests:** `docs/SERVICE.md` documents the Immich
  endpoints and the single-face group default, `docs/FEATURES.md` and
  `docs/RELEASING.md` describe the new behavior and the renamed package, and
  `tests/test_face_service.py` covers the Immich `/predict` contract and the
  new group default.

### Fixed

- **Assign name in the face details dialog:** the dialog no longer runs the
  slow facial-attribute analysis on every rerun. That blocking analysis made
  "Assign name" appear unresponsive. Analysis now runs only on the explicit
  **Run face analysis** button and is cached per face for the session; failed
  runs can be retried.
- Face information dialog uses face-specific widget keys so the assignment
  form resets correctly between faces and shows a confirmation after saving.
- Face analysis results are converted to plain Python values before caching so
  reruns and session state handle them reliably.

### Maintenance

- Dependency bumps for GitHub Actions (`actions/checkout` → 7,
  `actions/setup-python` → 7, `docker/setup-buildx-action` → 4,
  `docker/setup-qemu-action` → 4, `docker/metadata-action` → 6,
  `softprops/action-gh-release` → 3).

## [1.1.1] – 2026-12-16

### Fixed

- **PyPI publishing:** the distribution was named `face-search`, which is
  already owned by another PyPI project (`emingenc/face-search`, up to
  0.2.1), so uploads could never succeed. Renamed the distribution to
  **`face-search-local`** (verified free on PyPI) across `pyproject.toml`,
  the publish workflow and all install instructions. The GitHub Actions
  workflow now also verifies that the git tag matches the package version
  and runs `twine check` before uploading. One remaining owner step, by
  PyPI's design: register the pending trusted publisher for
  `face-search-local` (exact values in `docs/RELEASING.md`), then re-run
  the failed job. GHCR image and GitHub release publishing already worked.

### Changed (repository layout)

- Standalone CLI tools moved from the repository root into `scripts/`
  (`evaluate_*`, `benchmark_vector_search`, `clean_duplicates`,
  `clear_caches`, `repair_metadata`, `quick_process`, `fast_process`,
  `debug_persons`, legacy `image.py`). They gain a small `sys.path`
  bootstrap so `python scripts/<tool>.py` works from the root exactly like
  before; `fast_process` is now imported as `scripts.fast_process`.
- Documentation moved into `docs/` (`FEATURES.md`, `TESTING-GUIDE.md`,
  `PROJECT-STRUCTURE.md` formerly `files_docs.md`, and the fuller
  `REPOSITORY_HYGIENE.md` merged into `docs/repository-hygiene.md`).
  The root now only carries `README.md`, `CHANGELOG.md`, `CONTRIBUTING.md`
  and `SECURITY.md` at the top level.
- `docs/repository-hygiene.md` kept as the single hygiene document.

### Added

- `tests/test_docs.py`: link-integrity, English/no-umlaut and folder-layout
  guards so documentation and structure stay honest.
- `.github/dependabot.yml` for weekly pip/Actions/Docker updates.

## [1.1.0] – 2026-12-15

### Added

- **Publishing automation:** `.github/workflows/publish.yml` publishes, on a
  `v*` tag, the Docker image to GHCR
  (`ghcr.io/schbenedikt/face`, tags: `latest`, semver, sha), the Python
  package to PyPI via trusted publishing, and a GitHub release with the
  built wheel/sdist. Process documented in `docs/RELEASING.md`; README and
  installation docs now show `docker pull` usage.
- **Demo mode:** `scripts/demo_data.py` (also `make demo`) seeds clearly
  synthetic demo portraits with demo names so anyone can explore the UI
  without personal photos. New demo screenshots in `docs/screenshots/`
  (`demo-face-library.png`, `demo-people.png`) are referenced from the README.

### Changed

- **Everything user-facing is now English:** README rewritten in English;
  setup/start/doctor CLI and wrapper scripts (`setup.sh|bat|ps1` etc.),
  the service CLI, `.env.example`, Docker/Compose comments and all
  documentation (`docs/USER-GUIDE.md`, `CONFIGURATION.md`,
  `ARCHITECTURE.md`, `EVALUATION.md`, `SERVICE.md`, `INSTALLATION.md`,
  `CONTRIBUTING.md`, `SECURITY.md`, this changelog) were translated and
  proofread. German file names (`BENUTZERANLEITUNG.md`, `KONFIGURATION.md`,
  `ARCHITEKTUR.md`) were renamed to English equivalents.
- Bumped the package version to 1.1.0 (pyproject, bootstrap and
  `face_service` kept in sync by tests).

### Removed (cleanup)

- Legacy root-level test scripts (`test_basic_functionality.py`,
  `test_comprehensive.py`, `test_face_improvements.py`,
  `test_image_quality.py`, `test_person_names.py`) – superseded by the
  `tests/` suite; removed a stale German empty-state assertion from
  `tests/test_data_path.py` and dropped the deleted crawler from
  `tests/test_scraper_safety.py`.
- Obsolete legacy files: `image-download.py` (disabled bulk crawler; use
  the in-app Web import), `create_ui_mockups.py`, the unsupported
  live-camera experiment `live/face.py` (a planned feature, not part of the
  app or service; recoverable from Git history) and the stale German
  `IMAGE_QUALITY_MANAGER.md`. `files_docs.md` updated accordingly.

## [1.0.0] – 2026-12-15

### Added

- **Automated setup & start for all platforms:** `setup.sh`/`start.sh`/
  `doctor.sh` (Linux/macOS), `setup.bat`/`start.bat`/`doctor.bat` and
  `setup.ps1`/`start.ps1`/`doctor.ps1` (Windows), based on the
  cross-platform standard-library module `scripts/bootstrap.py` – checks
  Python 3.11/3.12, creates `.venv`, installs dependencies (optional
  Chromium/`--dev`), creates data folders and `.env`, is idempotent and
  starts the app directly when needed. Also available as the installed
  console `face-search setup|start|doctor`.
- **`doctor` system check** (`./doctor.sh`): plain-language PASS/WARN/FAIL
  messages for Python version, `.venv`, Streamlit, data directory,
  optionally imports (`--imports`) and port (`--check-port`).
- **Docker:** `Dockerfile` (Python 3.12-slim, unprivileged user, health
  check) + `docker-compose.yml` (port only on `127.0.0.1:8501`, volume
  `face-data`) + `.dockerignore`. CI builds the image automatically.
- **Professional documentation:** `docs/INSTALLATION.md` (all installation
  paths + troubleshooting table), `docs/USER-GUIDE.md` (step by step),
  `docs/CONFIGURATION.md`, `docs/ARCHITECTURE.md`, `docs/EVALUATION.md`
  (measurements formerly in the README).
- **Project metadata:** `pyproject.toml` (version, dependencies,
  pytest/Ruff configuration, package lists), `requirements-dev.txt`,
  `CONTRIBUTING.md`, `SECURITY.md` (private reporting process, hardening),
  MIT `LICENSE`, this `CHANGELOG.md`.
- **Makefile targets:** `setup`, `doctor`, `docker-build`, `docker-up`,
  `docker-down` (in addition to `run`, `test`, `check`).
- **Tests:** `tests/test_bootstrap.py` (version/interpreter detection,
  data folders, `.env` protection, pyproject↔bootstrap version sync,
  wrapper/Docker files).
- **CI:** Docker image build workflow.

### Added (embeddable service)

- **Embeddable library + HTTP service for other applications:** new package
  `face_service` (`FaceService` with `index_image(s|_directory|_bytes)`,
  `search_by_image|_embedding`, `similar_to_face`, `detect_faces`,
  `get_face/list_faces`, `assign_name/remove_name/delete_face`,
  `stats/health`; `FaceServiceConfig` with tuned Buffalo_L defaults, stable
  DTOs in `models.py`, an exception hierarchy in `errors.py`). Embeddings
  are never returned. Optional FastAPI service (`face-search-service`,
  `python -m face_service`, OpenAPI at `/docs`, Bearer token via
  `FACE_SERVICE_TOKEN`, endpoints in `docs/SERVICE.md`), Docker Compose
  profile `api`, examples under `examples/` and tests in
  `tests/test_face_service.py`. Package extra `service` in `pyproject.toml`.
  The service also covers operations typical for photo apps: person
  directory (`list_persons/get_person/faces_of_person`), search by name,
  unassigned candidate faces per person (`candidates_for_person`), grouping
  of unnamed faces into clusters with stable IDs
  (`suggest_face_groups/cluster_unnamed_faces`, HTTP `GET /faces/groups`),
  stateless embedding clustering (`cluster_embeddings`, HTTP
  `POST /cluster/embeddings`), multi-image search (`search_by_images`, HTTP
  `POST /search/images`) and sortable face lists
  (`list_faces(sort_by=…)`, HTTP query `sort_by/descending`).

### Changed

- `.env.example` now documents all supported variables (`FACE_DATA_DIR`,
  `FACE_FORCE_CPU`, thresholds, OIDC login variables, service token).
- `.gitignore`: packaging/build artifacts and local tool directories excluded.

### Fixed / clarified

- Roadmap item “Docker containerization” implemented; license status
  clarified from “no license” to MIT (see `LICENSE`).

[1.9.2]: https://github.com/SchBenedikt/face/releases/tag/v1.9.2
[1.8.0]: https://github.com/SchBenedikt/face/releases/tag/v1.8.0
[1.7.0]: https://github.com/SchBenedikt/face/releases/tag/v1.7.0
[1.6.0]: https://github.com/SchBenedikt/face/releases/tag/v1.6.0
[1.5.1]: https://github.com/SchBenedikt/face/releases/tag/v1.5.1
[1.5.0]: https://github.com/SchBenedikt/face/releases/tag/v1.5.0
[1.4.0]: https://github.com/SchBenedikt/face/releases/tag/v1.4.0
[1.3.0]: https://github.com/SchBenedikt/face/releases/tag/v1.3.0
[1.2.1]: https://github.com/SchBenedikt/face/releases/tag/v1.2.1
[1.2.0]: https://github.com/SchBenedikt/face/releases/tag/v1.2.0
[1.1.1]: https://github.com/SchBenedikt/face/releases/tag/v1.1.1
[1.1.0]: https://github.com/SchBenedikt/face/releases/tag/v1.1.0
[1.0.0]: https://github.com/SchBenedikt/face/releases/tag/v1.0.0
