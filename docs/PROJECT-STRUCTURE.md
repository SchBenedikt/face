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

- `app.py` — Streamlit entry point, navigation and page routing.
- `app_pages/` — one module per UI page (search, live camera, library, groups,
  processing, web import, settings, statistics, dialogs). The live camera
  page serves its local browser component from `app_pages/live_camera_component/`
  and streams frames over the local WebSocket server in
  `app_pages/live_camera_stream.py`; `face_core/live_pipeline.py` holds the
  fast YuNet live detector and warmup used by the page.
- `face_core/` — library modules (configuration, engine, vector store,
  grouping, privacy, duplicate and scraper utilities).
- `face_service/` — embeddable Python service, REST API and Immich-compatible
  ML endpoints.
- `scripts/` — setup/start/doctor launchers (`setup.sh|bat|ps1`, `start.*`,
  `doctor.*`), `bootstrap.py`, CLI tools and demo data.
- `examples/` — integration examples (Python embedding, HTTP client, Nextcloud
  PHP client).
- `tests/`, `docs/`, `.github/` — regression tests, documentation and CI.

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
- `tests/` contains the current pytest suite and local stubs.
- `README.md`, `docs/FEATURES.md`, and `docs/TESTING-GUIDE.md` describe setup, features, and validation guidance.
