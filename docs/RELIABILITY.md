# Reliability and deletion guarantees

This document describes the reliability changes made after the November 2026
review. It lists only behavior covered by the test suite. Large-dataset
quality and scalability targets still need real benchmarks; see the end of
this file.

## Detected faces are never dropped by later stages

`FaceRecognitionEngine.process_image` processes every detected box
independently. Each stage has its own error boundary:

- detection confidence
- alignment / crop
- quality assessment
- landmarks
- embedding extraction and vector validation

When a stage fails, the face record is still created. It keeps the box,
`face_id`, detection backend/confidence and any successful metadata. Failed
stages are recorded in `processing_errors` (for example
`{"embedding": "RuntimeError", "alignment": "RuntimeError"}`).

Statistics now count detections, not only successfully embedded rows:

- `faces_detected` = number of valid detections
- `faces_embedded` = faces with a finite, non-zero embedding
- `embedding_failures` = detections without a usable embedding
- `partial_embeddings` = true when at least one embedding failed

Faces without an embedding stay in the detected-face sidecar
(`detected_faces.db`) and remain visible and manually nameable. Invalid
vectors are never written to the vector index.

## Deletion is verified, idempotent and explicit

`FaceVectorStore.delete_face` and `delete_faces_by_image_path` no longer
ignore storage errors. They:

1. inspect which rows exist in ChromaDB and the sidecar;
2. delete from both stores without swallowing exceptions;
3. verify that no row remains;
4. clear statistics, pipeline and thumbnail caches and prune feedback pairs
   that mention deleted face IDs;
5. raise `FaceDeletionError` with `remaining_ids` and `errors` when anything
   could not be removed.

A failed call is never reported as success. Retrying the same call completes
a partial deletion. The HTTP `DELETE /faces/{face_id}` endpoint returns
HTTP 503 with `{"code": "deletion_incomplete", ...}` instead of
`{"deleted": true}` when storage fails. Deleted vector rows can no longer be
returned by similarity search.

## Cluster candidate discovery

`find_candidate_pairs_indexed` now uses a deterministic round-robin order over
clusters and prototype ranks. It supports:

- `state`: resumable progress (`next_work_index`, discovered `pairs`,
  `lookups_done`, `total_lookups`, `completed`);
- `max_lookups`: bounded work per call;
- `max_pairs`: optional total pair cap (no fixed 2000 default anymore).

Every cluster is checked with its first prototype before any cluster is
checked with its second prototype. Input dictionary iteration order no longer
changes candidate lookup order. The optimizer still scores each candidate
with multi-prototype, bidirectional and constraint checks.

## Search paging and completeness metadata

`FaceVectorStore.search_similar_faces_page` replaces the old silent
500-candidate cutoff with explicit information:

- `offset` / `limit` page through ranked hits;
- `has_more` says whether another page is available;
- `complete` is true only when the whole compatible index was scanned;
- `candidate_cap_reached` is true when the candidate cap limited the scan;
- `scanned_candidates` and `collection_size` show the scan size;
- `error` and `pipeline_compatible` make blocked/failed searches explicit.

The list API `search_similar_faces` keeps its return shape and accepts
`offset` and `max_candidates` (default 500). `FaceService` exposes
`search_by_embedding_page`, `search_by_image_page` and
`search_by_images_page` returning a `SearchPage` with the same metadata.
HTTP search endpoints return `{"hits": [...], "page": {...}}` and accept
`offset` (and `max_candidates` for `/search/embedding`).

## Resumable optimization job

The background cluster optimization job now saves `candidate_state` in its
checkpoint and runs candidate discovery in bounded chunks
(`candidate_max_lookups=250`). After cancellation or failure a new run with
`resume=True` continues from the saved cursor. Automatic merges and
unassigned reevaluation run only after the candidate scan is complete, so a
partial scan never triggers automatic changes. Status and summary report
`candidate_scan_complete`, `candidate_lookups_done` and
`candidate_lookups_total`.

## API hardening and structured errors

- All service exceptions have a stable `code` and HTTP `status_code`
  (`FaceServiceError.to_dict()`). HTTP responses use
  `{"detail": {"code": ..., "message": ...}}`; validation errors use
  `code: "validation_error"`, unknown routes/endpoints use `not_found`.
- Upload bodies are read with a hard byte limit (`max_image_bytes`, env
  `FACE_SERVICE_MAX_IMAGE_BYTES`). Oversized uploads return HTTP 413 with
  `code: "upload_too_large"` before full loading. Multi-image search accepts
  at most 20 files.
- A concurrency middleware limits parallel API requests
  (`FACE_SERVICE_MAX_CONCURRENT`, default 4). Excess requests get HTTP 503
  with `code: "service_busy"` and `Retry-After`. `/health` and `/ping` are
  always open.
- Local path APIs (`/index/images`, `/images/reprocess`,
  `/detection/refine`) can be restricted with `FACE_SERVICE_ALLOWED_ROOTS`
  (`os.pathsep`-separated). Paths outside the roots return HTTP 403 with
  `code: "path_not_allowed"`. With no roots configured, all local paths are
  accepted (local default).
- `prune_missing_faces` deletes through the verified `delete_face` path and
  raises `FaceDeletionError` on storage failure instead of returning 0.

## Shadow index migration and atomic switching

`face_core/index_migration.py` migrates a pipeline change without deleting the
live index:

1. `build_shadow_index(store, rows, ...)` validates every embedding (finite,
   non-zero, same dimension, unique face ids), sanitizes the shadow collection
   name to Chroma's rules and 63-character limit, writes new rows into a
   shadow collection and carries names/person metadata (including
   `assignment_history`, `manual_confirmed` and `name_removed_at`) over by
   face id or by cross-detector box matching. Pipeline metadata is merged,
   not replaced.
2. `build_shadow_from_engine(store, engine, image_paths, ...)` reprocesses
   source images with the active engine and builds the same shadow index.
   Reprocessing errors abort by default. With `allow_partial=True`, a partial
   shadow is kept with status `ready_partial` and
   `embedding_pipeline_complete=False` for inspection only; promotion is
   blocked, `discard_shadow_index` is allowed.
3. `promote_shadow_index(store)` validates the shadow row count, pipeline
   version and completeness, then renames active -> backup and
   shadow -> active. If the switch fails, the active name is restored.
4. `rollback_promoted_migration(store)` switches back to the backup;
   `finalize_migration(store)` deletes the backup after promotion or the
   rolled-back collection after rollback; `discard_shadow_index` removes an
   unused ready/partial shadow. State is persisted in `index_migration.json`
   next to the vector database.

The live collection stays searchable and unchanged until promotion.

## Stable cross-detector matching

Names and person metadata survive detector changes or reordering through
`_face_box_match_score` (IoU + normalized center distance + area ratio).
One-to-one matching requires a score of at least 0.50 and skips ambiguous
matches (two candidates within 0.10). Reused face ids keep metadata only when
the new box matches the old one; identity fields (`person_id`, names,
`manual_confirmed`, `assignment_history`, `name_removed_at`) are carried
over, while empty placeholders such as `"[]"` do not hide stored history.

## Eight-stage grouping pipeline

`face_core.face_grouping.group_embeddings_staged` exposes the grouping steps
explicitly and returns groups plus per-stage counts, timings and vector
skip diagnostics:

- **A input validation**: normalize vectors, skip invalid/zero/NaN vectors
  and rows with a different embedding dimension, sort by face id.
- **B blocked assignment**: memory-bounded block centroid assignment.
- **C cluster merge**: bounded-memory union-find merge of close centroids.
- **C2 cohesion split**: deterministic spherical 2-means split of incoherent
  clusters (gain >= 0.065, size >= 4, both sides >= 2); must-link pairs are
  never split.
- **D density refinement**: core-cluster refinement (DBSCAN-style) with
  tolerance 0.04 over 2 rounds.
- **D2 post-refine split**: second cohesion split after small-cluster
  absorption.
- **E constraint application**: learned must-link/cannot-link constraints.
- **F proposal generation**: merge and split review proposals (bounded
  block-wise heap; skipped when `include_proposals=False`, as used by
  `get_face_groups`, which computes proposals separately).

`group_embeddings` returns the same groups as the staged pipeline with
proposals enabled. `get_face_groups` includes the stage report under
`grouping_diagnostics`.

## Known limitations and required follow-up

The following review items are **not** implemented or **not** benchmarked:

- No real WIDER FACE, CFP-FP, AgeDB, CASIA-WebFace or similar datasets are
  available in this repository. No real detection, recognition or grouping
  precision/recall claims are made; all quoted grouping metrics use synthetic
  embeddings.
- Small identities (2-3 faces, or 4-face identities at high thresholds in
  larger collections) can remain fragmented because they stay below
  `core_min_size`. On the synthetic 1000 ids x4 set at threshold 0.55,
  recall is 0.608, fragmentation 0.425 and one false-merge cluster remains.
- No 100,000 / 500,000 / 1,000,000 embedding benchmark was run. The largest
  local synthetic grouping run covers 24,000 faces (3.05 s, 3,904 groups,
  280.8 MiB peak traced Python memory); model inference and ChromaDB memory
  are not included. ANN recall for the 500-candidate default cap is not
  measured on large indexes.
- No live Immich or Nextcloud end-to-end test was run. Immich `/predict`
  behavior is covered by contract tests only; Immich performs its own
  grouping and does not use this project's grouping pipeline.
- Grouping thresholds are model-dependent (see `docs/EVALUATION.md`); do not
  reuse Buffalo_L thresholds for another model.
- App-page (Streamlit) exception handling still uses broad handlers in many
  places; only the service/HTTP/optimizer paths were converted to structured
  errors here.
