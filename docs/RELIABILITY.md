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

## Known limitations and required follow-up

The following review items are **not** implemented or **not** benchmarked:

- No real WIDER FACE, CFP-FP, AgeDB, CASIA-WebFace or similar datasets are
  available in this repository. No new precision/recall or identity metrics
  are claimed.
- No 100,000 / 500,000 / 1,000,000 embedding benchmark was run. ANN recall
  for the 500-candidate default cap is not measured on large indexes.
- Index migration with shadow indexes and atomic switching remains open.
- Stable cross-detector face matching and the full Stage A–F grouping
  architecture remain open.
- App-page (Streamlit) exception handling still uses broad handlers in many
  places; only the service/HTTP/optimizer paths were converted to structured
  errors here.
