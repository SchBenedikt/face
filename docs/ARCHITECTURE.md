# Architecture

## Runtime flow

```
Streamlit UI → image loader & face detector → aligned face crop
             → Buffalo_L embedding → ChromaDB (cosine-ranked search)
```

This is the conceptual view of the data flow, not executable code. The
optional web import is a separate workflow. Search runs only against the
local ChromaDB collection and indexed image paths.

## Core components

- **`app.py`** – Streamlit entry point, shared authentication gate, stable
  navigation and session-wide actions.
- **`app_pages/face_search.py`**, **`app_pages/search_results.py`** – query
  upload, face selection, search controls and ranked results.
- **`app_pages/face_dialogs.py`**, **`app_pages/facial_analysis.py`**,
  **`app_pages/components.py`** – face details, identity-review dialogs,
  optional attribute estimates, shared UI components.
- **`app_pages/face_library.py`**, **`app_pages/people.py`**,
  **`app_pages/duplicates.py`** – local library, reviewed identity groups,
  duplicate cleanup.
- **`app_pages/processing.py`**, **`app_pages/web_import.py`** – local image
  intake, batch indexing, authorized web imports.
- **`app_pages/settings.py`**, **`app_pages/database_statistics.py`** –
  pipeline settings, privacy controls, index diagnostics.
- **`face_core/`** – library package with configuration, engine, vector
  store, grouping, privacy, duplicate and scraper modules.
- **`face_core/face_recognition_engine.py`** – face detection, aligned crops,
  Buffalo_L embeddings.
- **`face_core/vector_store.py`** – ChromaDB management and similarity search.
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
  same operations via REST (FastAPI extra `service`), `immich_api.py` adds the
  Immich-compatible `/predict` and `/ping` endpoints, `__main__.py` starts
  the service. Details: [SERVICE.md](SERVICE.md).

## Models and search

### Detection and embeddings

- DeepFace detection tries RetinaFace, MTCNN and OpenCV first (aligned
  crops for embeddings); optional dlib and Haar detectors are fallbacks.
  This keeps the primary embedding path consistent across machines with
  different optional packages.
- The active pipeline produces one embedding per detected face with the
  model selected in **Settings** (contract: 512 dimensions, L2-normalized).
  Buffalo_L is the default; ArcFace is available for pose-heavy collections.
  Vectors from different model spaces are never mixed.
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
person names carry over only when the old/new face boxes match
unambiguously (IoU ≥ 0.35).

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
  settings.json  app settings
  pipeline_backups/  embedding backups before pipeline changes
  duplicate_backups/ recovery archives of duplicate cleanup
```

In Docker the same folder lives on the `face-data` volume (`/app/data`).
All generated data is local; the app sends nothing to a project cloud
service. Model packages may download model files on first use, and the web
import contacts the URLs you enter.
