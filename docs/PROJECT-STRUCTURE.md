# Project structure and runtime behavior

This file describes the current application source. It is not a security or compliance certification.

## Face search flow

1. `app.py` accepts an uploaded query image and displays detected faces.
2. `face_core/utils.py` loads images and applies EXIF orientation handling.
3. `face_core/face_recognition_engine.py` detects faces, reuses aligned detector crops, and extracts one Buffalo_L embedding per face.
4. `face_core/vector_store.py` stores normalized embeddings and metadata in ChromaDB, then ranks indexed faces by cosine similarity.
5. Search covers the configured local collection. It does not search public websites.

The detector uses RetinaFace in `auto` mode and reuses its aligned crops; other DeepFace backends (MTCNN, OpenCV, YuNet, CenterFace, SSD, ...) are opt-in, and the `face_recognition` (dlib) and OpenCV Haar fallbacks are disabled unless `fallback_detectors=True` is set. The active search score is cosine similarity; it is not a probability of identity.

## Folder layout

- `app.py` — Streamlit entry point and page routing.
- `app_pages/` — Streamlit page modules and page-specific UI components. The
  live-camera browser component lives in `app_pages/live_camera_component/`;
  its WebSocket server is `app_pages/live_camera_stream.py`.
- `face_core/` — application and library logic: face processing, search,
  grouping, storage, configuration, privacy and supporting jobs.
- `face_service/` — embeddable Python service, REST API and Immich-compatible
  ML endpoints.
- `scripts/` — setup/start/doctor launchers, the package bootstrap entry point,
  operational and evaluation tools, and synthetic demo-data generation.
- `examples/` — Python library, HTTP and Nextcloud integration examples.
- `tests/` — regression tests and test support; run with `make test`.
- `docs/` — user and developer documentation. `docs/README.md` is the index;
  `benchmarks/`, `releases/`, `reports/` and `screenshots/` group generated
  results, release notes, technical reports and app images.
- `.github/` — CI, Docker and release workflows plus the repository artifact
  guard in `.github/scripts/`.
- Root configuration and packaging files — `pyproject.toml`, the
  `requirements*.txt` files, `Makefile`, `Dockerfile` and
  `docker-compose.yml`.

Local runtime data belongs under `data/` by default and is excluded from Git.
Build output (`dist/`, `build/`, `*.egg-info/`) and logs are also ignored; they
may appear in a working copy but are not source directories.

## Main modules

- `app.py` — Streamlit entry point and routing to the page modules.
- `face_core/face_recognition_engine.py` — Face detection, crop handling, Buffalo_L embedding extraction, and image batch processing.
- `face_core/vector_store.py` — ChromaDB collections, pipeline-version checks, similarity search, grouping, and person metadata.
- `face_core/similarity.py` — Normalization and distance conversion helpers.
- `face_core/face_grouping.py` — Clustering helpers for reviewed identity groups.
- `scripts/evaluate_face_search.py` — Retrieval and threshold metrics for labeled, identity-folder datasets.
- `face_core/settings_store.py` — Validated JSON settings stored under the configured data directory.
- `scripts/fast_process.py` — CLI batch indexing for `IMAGES_DIR`; `--update` refreshes that directory.
- `face_core/fast_config.py` — Shared data paths, supported image formats, and batch size. It does not select a different model.
- `scripts/clean_duplicates.py` — Reports or removes image-file variants; it does not validate face identities.
- `face_core/image_quality_manager.py` and `face_core/duplicate_detector.py` — Image quality and duplicate utilities.

## Configuration and data

- `face_core/config.py` defines `FACE_DATA_DIR`, image directories, ChromaDB location, detector order, Buffalo_L model, and the default cosine threshold.
- Without `FACE_DATA_DIR`, runtime files live under `data/`.
- Face embeddings are 512-dimensional for the active Buffalo_L pipeline.
- A detector, crop, or embedding-pipeline change increments `EMBEDDING_PIPELINE_VERSION`. Reprocess each image directory before searching its old vectors again.
- The app has no built-in consent manager, encryption layer, authentication system, anonymization workflow, or legal-compliance checker. Protect the data directory with operating-system access controls and process only images you are authorized to use.

## Dependencies and checks

- `requirements.txt` contains the Streamlit app runtime dependencies.
- `requirements-optional.txt` contains optional dlib and MediaPipe packages.
- `pyproject.toml` defines package metadata, installable extras and CLI entry
  points; keep its runtime dependency list in sync with `requirements.txt`.
- `make test` runs the pytest suite, and `make check` verifies tracked files do
  not include generated or sensitive artifacts.
- `README.md` is the project entry point; `docs/README.md` lists the detailed
  user, developer and technical documentation.
