# Architecture

## Runtime flow

```
Streamlit UI -> image loader & face detector -> aligned face crop
             -> face quality profile -> model-registry normalization
             -> embedding -> ChromaDB (cosine-ranked search)
             -> multi-prototype identity matching / mutual-kNN grouping
             -> learned same/different feedback constraints
```

This is the conceptual view of the data flow, not executable code. The
optional web import is a separate workflow. Search runs only against the
local ChromaDB collection and indexed image paths.

## Core components

- **`app.py`** – Streamlit entry point, shared authentication gate, stable
  navigation and session-wide actions.
- **`app_pages/face_search.py`**, **`app_pages/search_results.py`** – query
  upload, face selection, search controls and ranked results.
- **`app_pages/live_camera.py`**, **`app_pages/live_camera_stream.py`**,
  **`app_pages/live_camera_component/`** and **`face_core/live_pipeline.py`** –
  webcam page: a local browser component captures frames after camera
  permission and streams small JPEG frames over a local WebSocket endpoint on
  127.0.0.1 (random per-session token) to a background server thread, bypassing
  Streamlit reruns. The fast live pipeline detects faces with OpenCV YuNet
  when a local model file exists (fallback: the regular engine detector),
  aligns them with the ArcFace 5-point template and embeds them with the
  configured model; the page matches stored named people with cosine search
  and returns boxes, names and status. Models and vector search warm up in
  the background. Frames stay in memory and are never indexed or saved.
- **`app_pages/face_dialogs.py`**, **`app_pages/facial_analysis.py`**,
  **`app_pages/components.py`** – face details, identity-review dialogs,
  optional attribute estimates, shared UI components.
- **`app_pages/face_library.py`**, **`app_pages/people.py`**,
  **`app_pages/duplicates.py`** – local library, reviewed identity groups,
  duplicate cleanup. The people overview reads the cached, face-id-free person
  directory from the store instead of scanning all faces and copying every face
  id into session state; face ids are fetched only when removing a name.
  Thumbnails are served from the persistent disk cache, and face/group lists
  stay paginated.
- **`app_pages/processing.py`**, **`app_pages/web_import.py`** – local image
  intake, batch indexing, authorized web imports.
- **`app_pages/settings.py`**, **`app_pages/database_statistics.py`** –
  pipeline settings, privacy controls, index diagnostics.
- **`face_core/`** – library package with configuration, engine, vector
  store, grouping, privacy, duplicate and scraper modules.
- **`face_core/face_recognition_engine.py`** – face detection, aligned crops,
  detector confidence, quality profiles and model embeddings.
- **`face_core/scrfd_detector.py`** – optional ONNX Runtime SCRFD detector
  with local model discovery, InsightFace-compatible preprocessing and
  adaptive input size.
- **`face_core/face_grouping.py`** – two-tier mutual-kNN identity grouping,
  articulation-point bridge removal, constraints and incremental multi-vote
  assignment (`assign_new_faces_incremental`).
- **`face_core/model_registry.py`** – model metadata, preprocessing contract
  and model-specific thresholds.
- **`face_core/face_quality.py`** – per-face reliability profile (size,
  sharpness, exposure, contrast, detector confidence).
- **`face_core/identity_matching.py`** – quality-weighted prototype selection
  and multi-prototype matching.
- **`face_core/identity_feedback.py`** – persistent same-person and
  different-people constraints.
- **`face_core/evaluation_metrics.py`** – reusable verification, retrieval
  and clustering metrics.
- **`face_core/recognition_policy.py`** – recognition profiles and conservative threshold/margin policy (Fast, Balanced, Maximum Accuracy default, Custom).
- **`face_core/model_integrity.py`** – local SHA-256 baseline for downloaded model weight files.
- **`face_core/incremental_identity.py`** – opt-in incremental assignment: vector-search candidate identities, quality-weighted multi-prototype scoring, adaptive thresholds/margins, permanent user-correction checks and an optional secondary resolver hook.
- **`face_core/cluster_optimizer.py`** – indexed candidate cluster pairs, multi-prototype duplicate scoring, outlier/split checks, protected manual identities and profile updates.
- **`face_core/cluster_optimization_job.py`** – background optimization job with progress, cancellation, persisted report, checkpointed actions and rollback.
- **`face_core/quality_backfill.py` and `face_core/refinement_job.py`** –
  resumable quality-metadata backfill and its background job manager with
  progress, speed/ETA, cancellation and persisted status.
- **`face_core/vector_store.py`** – ChromaDB management and similarity search.
  - Multi-prototype person suggestions and quality-aware prototypes.
  - Learned feedback applied to grouping and person suggestions.
  - Merge/split review proposals computed from near-threshold groups.
  - Scalable data access: targeted Chroma `where` lookups for a person or
    media file instead of full metadata scans, chunked metadata streaming for
    persons and name search, a cached person directory (face IDs excluded,
    invalidated on every metadata write), bounded top-K heap sorting for face
    pages (direct Chroma offset paging when unfiltered and unsorted), and
    prototype-based candidate search (at most five vector queries per person).
  - `face_core/detected_faces.py` keeps metadata-only detections in SQLite
    and creates idempotent JSON expression indexes (`idx_detected_faces_person`,
    `idx_detected_faces_image_person`) on open, so person and file lookups use
    SQL instead of Python scans on existing databases without a data migration.
- **`face_core/metadata_index.py`** - derived SQLite metadata index
  (`face_metadata.db`) next to the vector store. It stores indexed scalar face
  columns, deletion tombstones, a deduplicated per-person folded name table and
  an optional FTS5 trigram search table. Sorted/filtered face pages, cursor
  pagination, Unicode name search, change feeds and index diagnostics use it;
  write-through hooks from the store and sidecar keep it synchronized, and
  count/quick-check reconciliation rebuilds it from ChromaDB plus the sidecar
  after crashes, schema upgrades or manual deletion. When disabled or broken
  the store falls back to its bounded scans. See [DATABASE.md](DATABASE.md).
- **`face_core/thumbnail_cache.py`** and **`face_core/ui_cache.py`** - a
  persistent, size-bounded JPEG thumbnail cache (`data/thumbnails`) keyed by
  source path, file size, mtime, crop box and size, with per-key locks so
  concurrent requests generate one thumbnail. Streamlit keeps its in-session
  `st.cache_data` layer on top and stores generated JPEGs in the disk cache;
  HTTP thumbnails reuse the same cache and add ETag/304 validation.
- **`face_core/image_quality_manager.py`** – image quality checks used by cleanup
  workflows.
- **`scripts/fast_process.py`** – batch processing as a command-line tool.
- **`scripts/bootstrap.py`** – cross-platform setup/start/doctor (used by
  the `scripts/setup.*`, `scripts/start.*` and `scripts/doctor.*` launchers
  and the `face-search` console from `pyproject.toml`). Standard library only.
- **`scripts/demo_data.py`** – seeds clearly synthetic demo portraits and
  index rows so anybody can explore the UI (see README “demo mode”).
- **`face_service/`** – embeddable library + optional HTTP service for other
  applications: `FaceService` (`service.py`) wraps engine + store behind
  stable DTOs (`models.py`, without embeddings), `http_api.py` offers the
  same operations via REST (FastAPI extra `service`) under the canonical
  `/v1` prefix and the legacy root paths, with OpenAPI tags, weak ETag
  conditional requests for `GET` JSON responses, person/face management,
  media batch lookup, incremental sync and administration endpoints;
  `immich_api.py` adds the Immich-compatible `/predict` and `/ping`
  endpoints, `__main__.py` starts the service. Details:
  [SERVICE.md](SERVICE.md) and [API.md](API.md).

## Models and search

### Detection and embeddings

- DeepFace detection uses RetinaFace in `auto` mode (aligned crops for
  embeddings). MTCNN and OpenCV Haar are available only when explicitly
  selected or configured as secondary detector; they produced false faces on
  non-face images when tried automatically after a miss. Optional dlib/Haar
  last-resort fallbacks are opt-in (`fallback_detectors=True`). In `auto` mode
  (default), large images that produce no full-frame face are retried on
  overlapping tiles; detections are merged by box overlap. The setting
  `tiled_detection` (`auto`, `off`, `always`) is part of the pipeline identity.
- The active pipeline produces one embedding per detected face with the
  model selected in **Settings** (contract: 512 dimensions, L2-normalized).
  Buffalo_L is the default; ArcFace is available for pose-heavy collections.
  Model-specific normalization and thresholds come from
  `face_core/model_registry.py` (see [MODELS.md](MODELS.md)). Vectors from
  different model spaces are never mixed.
  - Detection is configurable per profile and returns structured diagnostics
  (candidates, rejected confidence/size/bounds, deduplicated, passes/tiles,
  elapsed time). A detected face is kept even when embedding fails: invalid
  vectors never enter ChromaDB and metadata-only detections live in the
  `detected_faces.db` sidecar. See [DETECTION.md](DETECTION.md).
  - Each detected face gets a quality profile; named people are represented by
  multiple diverse, quality-weighted prototype faces for matching (see
  [CLUSTERING.md](CLUSTERING.md)). When the opt-in setting
  `incremental_assignment` is `auto`, newly processed unnamed faces are
  matched against vector-search candidate identities with adaptive quality
  and ambiguity margins; ambiguous faces stay unassigned and manual
  corrections are permanent.
- Embeddings live in the local ChromaDB collection; search converts
  ChromaDB distances to cosine similarity and ranks indexed images. Scores
  are ranking signals (shown as percentages), not probabilities.

### Pipeline versioning and index updates

Every index carries model family/name/version, detector settings,
preprocessing version, the 512-dimensional L2 contract and the index
schema version. Changing detection, alignment or preprocessing creates a
new pipeline version (`EMBEDDING_PIPELINE_VERSION` in `face_core/config.py`); older
vectors are excluded from similarity results until their source images are
reprocessed (**Batch Face Processing → Update All Images** per folder).

Before saving a pipeline change, **Settings** creates an embedding-inclusive
backup and asks you to keep it outside the app data folder
(`FACE_DATA_DIR/pipeline_backups`). Recovery works via **Face library →
Restore a portable ZIP** with the matching pipeline. Face IDs derive from
the normalized full image path + face index – identical file names in
different folders/formats do not collide. After moving/renaming images:
reprocess the new location, then run **Prune missing image records**;
person names and manual identity metadata carry over only when the old/new
face boxes match unambiguously (matching score ≥ 0.50 from IoU, center
distance and area ratio).

See [EVALUATION.md](EVALUATION.md) for the full diagnostic measurements on
models, thresholds and vector-search runtime.

## Data layout

Default `data/` in the project folder (movable via `FACE_DATA_DIR`, see
[CONFIGURATION.md](CONFIGURATION.md)):

```
data/
  images/        imported images (managed folders)
  scraped/       images loaded via web import
  embeddings/    derived files
  face_vectors.db  ChromaDB directory
  identity_feedback.json  learned same/different face feedback
  refinement_job.json  last background quality-refinement status
  cluster_optimization_job.json  last background optimization status
  cluster_optimization_report.json  last optimization report
  cluster_optimization_checkpoint.json  reversible automatic optimization actions
  detected_faces.db  metadata-only detections without valid embeddings
  face_metadata.db  derived SQLite metadata index (rebuildable, safe to delete)
  thumbnails/  derived persistent thumbnail cache (bounded, safe to delete)
  detection_rescan_job.json  last missed-face rescan status
  detection_rescan_checkpoint.json  resumable rescan progress
  model_weights_sha256.json  optional local model-weight checksum baseline
  settings.json  app settings
  pipeline_backups/  embedding backups before pipeline changes
  duplicate_backups/ recovery archives of duplicate cleanup
```

In Docker the same folder lives on the `face-data` volume (`/app/data`).
All generated data is local; the app sends nothing to a project cloud
service. Model packages may download model files on first use, and the web
import contacts the URLs you enter.
