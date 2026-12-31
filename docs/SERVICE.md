# For other applications: library & HTTP service

Face Search is not only a standalone app (like a photo app with face
search), but also a **reusable building block** – following the same
principle as Immich (central ML service) or Nextcloud Recognize (face
recognition as a service for the surrounding application):

- The **tuned pipeline runs once, centrally**: Buffalo_L embeddings,
  SCRFD-first detection with RetinaFace fallback, aligned crops, preprocessing,
  pipeline versioning and the calibrated starting threshold (0.40) are already
  tuned and evaluated in this project (see [EVALUATION.md](EVALUATION.md)).
- Your application does **not** need to fine-tune its own model, maintain
  weights, or build vector indexing itself. It simply calls a few stable
  functions.
- On top of that, the service provides what photo apps typically need:
  **search by example image(s)/name, person directories, grouping of
  unnamed faces into clusters (review suggestions, like timeline grouping
  in a photo app), per-person candidates, and sortable lists** (by time,
  path, name).
- Two integration paths are available: **Python library** (in-process) or
  **HTTP service** (any language/stack, separate process/container).

## Option 1: Python library (`face_service`)

Install like the app (setup script or `pip install -e .` from the checkout;
runtime dependencies via `requirements.txt`). Example:

```python
from face_service import FaceService

faces = FaceService()                    # tuned defaults, index in ./data
faces.index_directory("holiday-photos")  # once per folder (idempotent)
faces.index_image("single.jpg")          # or a single file

hits = faces.search_by_image("portrait.jpg", limit=5)
for hit in hits:
    print(hit.score, hit.person_name, hit.image_path, hit.face_id)

faces.assign_name(hits[0].face_id, "Ada Lovelace")   # optional, with review
print(faces.health())                    # status, model, index counters

# Grouping / recognition from example images:
for cluster in faces.suggest_face_groups(limit=20):  # cluster unnamed faces
    print(cluster.cluster_id, cluster.size, cluster.suggested_person_name)
more = faces.search_by_images(["portrait1.jpg", "portrait2.jpg"], limit=10)
person_hits = faces.search_by_name("ada")
```

Complete runnable example:
[`examples/embed_in_your_app.py`](../examples/embed_in_your_app.py).

### API overview (stable from 1.0, see `face_service/__init__.py`)

| Call | Purpose |
| --- | --- |
| `FaceService(config=None, engine=None, store=None)` | Create (engine/store injectable for tests) |
| `FaceService.from_env()` | Configured from `$FACE_DATA_DIR` |
| `index_image(path)` / `index_images(paths)` / `index_directory(dir, recursive=True)` | Index images → `IndexResult` per image |
| `index_image_bytes(bytes, filename)` | Index uploaded bytes (content-addressed under `data/images/uploads/`) |
| `search_by_image(source, face_index=0, limit=None, min_similarity=None)` | Search by image (path, bytes or array) → `list[SearchHit]` |
| `search_by_images(sources, ...)` | Several reference images → one merged hit list (max score) |
| `search_by_embedding(embedding, ...)` | Search by a vector of the bundled pipeline |
| `similar_to_face(face_id, ...)` | Faces similar to an already indexed face |
| `detect_faces(source)` | Boxes only (no index/search) |
| `detect_faces_detailed(source, include_embeddings=False)` | Boxes, landmarks, quality/states and structured detection diagnostics; vectors only on explicit opt-in |
| `configure_detection(profile=..., detector_backend=..., ...)` | Per-service detection policy override (does not rewrite settings.json) |
| `detection_capabilities()` | Supported profiles, detectors, models, vector spaces and states |
| `start_detection_rescan(paths=None, preview=True, apply=False, limit=None, resume=False)` | Start missed-face recovery job; `detection_rescan_status()`, `cancel_detection_rescan()`, `wait_detection_rescan()`, `reprocess_images(paths, preview=..., apply=...)` |
| `get_face(face_id)` / `list_faces(limit, offset, sort_by=None, descending=False)` | Read metadata (no embeddings!), optionally sorted (`added_at`/`image_path`/`person_name`/`face_id`); filters `person_id`, `image_path`, `unnamed`, `include_hidden`; `list_faces_page(..., after=None)` returns the `page` metadata and `next_cursor` too |
| `list_persons(query=None, limit=None, offset=0, sort="name", include_hidden=False)` / `list_persons_page(..., after=None)` | Person directory with search, sorting and cursor/offset pagination (`next_cursor`); records include name parts, birth date/place and notes |
| `get_person(person_id)` / `person_with_faces(person_id)` / `faces_of_person(person_id)` | One person, person plus faces, or only their faces |
| `update_person(person_id, updates, actor=...)` | Rename or update name parts, birth date/place and notes on all assigned faces (with assignment history) |
| `merge_persons(source, target)` / `undo_person_merge(source, target, merged_at)` / `split_person_faces(person_id, face_ids)` | Reversible person merge, merge undo and face separation |
| `hide_person(person_id)` / `restore_person(person_id)` / `person_stats(person_id)` | Hide or restore a person in default listings; per-person counters and dates |
| `face_thumbnail(face_id, size=160)` / `person_thumbnail(person_id, size=160)` | JPEG bytes of the face crop or best reference face (size 16 to 1024), served through the persistent bounded thumbnail cache |
| `media_faces(path)` / `media_batch(paths, include_faces=False)` / `media_for_persons(person_ids, match="any", limit=50, offset=0)` | Recognition status, people and faces per media file; batch lookup (up to 500 paths); media per person(s) |
| `faces_changed_since(since, limit=500, after=None)` | Incremental sync feed of faces added or updated after an ISO timestamp; keyset `cursor`/`after` paging survives tied timestamps |
| `deleted_faces_since(since, limit=500, after=None)` | Incremental sync feed of deletion tombstones (`deleted_at`, `face_id`) with keyset `cursor`/`after` |
| `metadata_integrity(deep=False)` / `rebuild_metadata_index()` | Check the derived SQLite metadata index against vector + sidecar stores, or recreate it from them |
| `thumbnail_cache_stats()` | Disk usage, size limit and hit/miss counters of the thumbnail cache |
| `reprocess_face(face_id, apply=True)` | Request recognition/reprocessing for the face's media file |
| `processing_status()` / `processing_errors(limit=50)` / `capabilities()` | Readiness, rescan progress, face counts, recorded processing errors, thumbnail cache stats and capability discovery |
| `search_by_name(query)` | Faces by (partial) assigned person name |
| `candidates_for_person(person_id, ...)` | Still-unassigned, non-hidden faces similar to this person (review candidates); uses up to five person prototypes per search instead of one search per assigned face |
| `suggest_face_groups(threshold=None, min_size=1, limit=None, core_min_size=None)` / `cluster_unnamed_faces(...)` | Group unnamed faces into clusters (`FaceCluster` with stable ID, sizes/similarities, person suggestion) — never auto-assign. A face without a similar unnamed face is a cluster of size one; pass `min_size=2` to return only repeated faces. `core_min_size` controls the DBSCAN-style density refinement (default 3; 1 disables it) |
| `FaceService.cluster_embeddings(embeddings, threshold=0.35)` | Stateless clustering of arbitrary embedding vectors (greedy centroid, pure Python) |
| `assign_name(face_id, full_name, actor=...)` / `remove_name(...)` / `delete_face(face_id)` | Maintenance |
| `stats()` / `health()` | Counters / readiness + pipeline compatibility |

Configuration via `FaceServiceConfig` (short form):

```python
FaceServiceConfig(
    data_dir=Path("/srv/face-data"),   # default: $FACE_DATA_DIR or ./data
    similarity_threshold=0.40,          # calibrated Buffalo_L starting value
    default_limit=10,
    max_image_bytes=25 * 1024 * 1024,
)
```

Important notes for integrators:

- **Embeddings are never returned** (biometric data minimization). Results
  contain face ID, image path, box, optional name and score.
- Scores are **cosine similarities** (ranking), not probabilities and not
  proof of identity – your application decides what a hit means and should
  display/review it.
- Model choice (Buffalo_L default, ArcFace optional) follows the app
  settings (`settings.json` in the data directory). After a change,
  affected folders must be re-indexed (`health().reindex_required` reports
  this; the app guides you through it with a backup).
- The embedded ChromaDB is a local store: **one process per data
  directory**. Do not point the UI and the HTTP service at the same index
  concurrently.

## Option 2: HTTP service (for apps in any language)

```bash
pip install "smart-face-recognition[service]"     # FastAPI + Uvicorn + python-multipart
face-search-service --port 8000        # default bind: 127.0.0.1 (local only!)
# or: python -m face_service serve --port 8000
# or with Docker (published image):
docker pull ghcr.io/schbenedikt/face:latest
docker compose --profile api up face-service
```

Then: OpenAPI docs at `http://127.0.0.1:8000/docs`, example client
[`examples/http_client.py`](../examples/http_client.py) (standard library
only).

### Endpoints

| Method & path | Input | Output |
| --- | --- | --- |
| `GET /health` | – | Public redacted `{ok, api_version}` with token configured; authenticated full readiness and counters |
| `GET /stats` | – | collection statistics |
| `GET /detection/capabilities` | – | detection profiles, detectors, SCRFD status, models/spaces and states |
| `POST /detection/configure` | JSON `{"profile": "custom", "min_confidence": 0.3, ...}` | active policy (service-local override) |
| `POST /detect` | multipart `file`, optional `include_embeddings=true` | boxes, landmarks, quality, detection/embedding states and diagnostics |
| `POST /detection/refine` | JSON `{"paths": [...], "preview": true, "apply": false, "limit": N, "resume": false}` | starts missed-face rescan job |
| `GET /detection/refine/status` | – | rescan progress/checkpoint summary |
| `POST /detection/refine/cancel` | – | cancel running rescan |
| `POST /images/reprocess` | JSON `{"paths": ["..."], "preview": true, "apply": false}` | selective reprocessing job for listed images |
| `POST /index/images` | JSON `{"paths": ["…"]}` | `{"results": [IndexResult, …]}` |
| `POST /index/image` | multipart `file` | `IndexResult` (per-image errors instead of aborting) |
| `POST /search/image` | multipart `file`, fields `face_index`, `limit`, `min_similarity` | `{"hits": [SearchHit, …]}` (422 without a face) |
| `POST /search/images` | multipart multiple `files` (+ fields as above) | merged `{"hits": […]}` |
| `POST /search/embedding` | JSON `{"embedding": [0.1, …], "limit": 5}` | `{"hits": […]}` |
| `GET /search/name?q=ada` | query `q` | `{"faces": […]}` |
| `GET /persons?q=&limit=&offset=&sort=&include_hidden=` | query | `{"persons": [PersonRecord, …], "page": {total, offset, limit, has_more}}` |
| `GET /persons/{person_id}` | – | person record (404 unknown) |
| `PATCH /persons/{person_id}` | JSON `{"full_name": "…", "birth_date": "…", "notes": "…", "actor": "…"}` | rename or update profile fields (422 unknown/empty/invalid, 404 unknown) |
| `GET /persons/{person_id}/faces` | – | `{"person": …, "faces": […]}` |
| `GET /persons/{person_id}/media?limit=&offset=` | query | media files showing the person |
| `GET /persons/{person_id}/stats` | – | face/image counts, first/last seen, average quality, recognition states |
| `GET /persons/{person_id}/thumbnail?size=` | query | JPEG of the best reference face (size 16-1024; 404 unavailable) |
| `GET /persons/{person_id}/candidates?limit=&min_similarity=` | query | `{"hits": […]}` unassigned similar faces |
| `POST /persons/{person_id}/split` | JSON `{"face_ids": […], "actor": "…"}` | remove faces from a person |
| `POST /persons/{person_id}/hide` / `POST /persons/{person_id}/restore` | JSON `{"actor": "…"}` (optional) | hide/restore in default listings |
| `POST /persons/merge` | JSON `{"source_person_id": "…", "target_person_id": "…"}` | merge people; returns `merged_at` for undo |
| `POST /persons/merge/undo` | JSON `{source_person_id, target_person_id, merged_at}` | restore source person and move faces back |
| `GET /faces/groups?threshold=&margin=&min_size=&limit=&core_min_size=&weak_threshold=&k_neighbors=&neighbor_backend=&ivf_nlist=&ivf_nprobe=` | query | `{"clusters": [FaceCluster, …]}` (largest first); defaults: `min_size=1`, `core_min_size=3`, `neighbor_backend=auto` (IVF at >=50,000 faces), bounded singleton refinement on. Invalid combinations return 422. |
| `POST /faces/assign` | JSON `{}` or `{"apply": false, "face_ids": […], "limit": N, "candidate_results": 80, "actor": "…", "policy": {…}}` | dry run by default; returns incremental decision/history/tier reports, identical shape for apply=true after writes |
| `GET /faces/feedback` | – | learned `same`/`different` face pairs, counts and recent events (never embeddings or images) |
| `POST /faces/feedback` | JSON `{"verdict": "same"|"different", "face_ids": ["…"], "other_face_ids": ["…"], "actor": "…"}` | teaches must-link/cannot-link constraints; `different` with `other_face_ids` blocks every pair between both groups; 404 for unknown face IDs, 422 for invalid input |
| `DELETE /faces/feedback` | – | `{"cleared": true|false}` – forget all learned feedback |
| `POST /cluster/embeddings` | JSON `{"embeddings": [[…]], "threshold": 0.35, "engine": "hybrid", "margin": 0.05, "core_min_size": 3, "min_size": 1}` | `{"clusters": [{cluster_id, indices, size}]}`; default deterministic hybrid engine, `engine="greedy"` keeps legacy centroid clustering |
| `GET /faces?limit=&offset=&sort_by=&descending=&person_id=&image_path=&unnamed=&include_hidden=` | query | `{"faces": [FaceRecord, …], "page": {total, offset, limit, has_more}}` |
| `GET /faces/changes?since=&limit=&after=` | query | faces added or updated since an ISO timestamp; keyset `cursor`/`after` paging (incremental sync) |
| `GET /faces/{face_id}` | – | `FaceRecord` (404 unknown) |
| `GET /faces/{face_id}/thumbnail?size=` | query | JPEG face crop (size 16-1024; 404 unavailable) |
| `PUT /faces/{face_id}/name` | JSON `{"name": "…", "actor": "…"}` | `{face_id, person_id, name}` |
| `DELETE /faces/{face_id}/name?actor=` | query | `{face_id, person_id: null, unassigned}` |
| `POST /faces/{face_id}/reprocess` | JSON `{"apply": true}` (optional) | start reprocessing/rescan for the face's media file |
| `DELETE /faces/{face_id}` | – | `{face_id, deleted}` |
| `GET /media/faces?path=` | query | faces, people and counts for one file (422 without path) |
| `POST /media/batch` | JSON `{"paths": […], "include_faces": false}` | per path: status (`indexed`/`unembedded_only`/`not_indexed`), counts, people; max 500 paths |
| `GET /media?person_ids=a,b&match=any\|all&limit=&offset=` | query | media files showing one or more people |
| `GET /capabilities` | – | detection/recognition capabilities plus service version, `api_versions` and feature flags |
| `GET /processing/status` | – | health, pipeline compatibility, face counts, rescan job status |
| `GET /processing/errors?limit=` | query | faces with recorded processing errors |
| `GET /` / `GET /ping` | – | Immich ML identity (`{"message": "Immich ML"}`) / plain `pong` |
| `POST /predict` | Immich multipart form: `entries` JSON + `image` file | Immich facial-recognition response (see below) |

Examples with `curl`:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/index/images \
  -H 'Content-Type: application/json' -d '{"paths": ["/path/photo.jpg"]}'
curl -F file=@portrait.jpg -F limit=5 http://127.0.0.1:8000/search/image
curl 'http://127.0.0.1:8000/faces/groups?threshold=0.5&min_size=2'
curl -X POST http://127.0.0.1:8000/faces/assign \
  -H 'Content-Type: application/json' -d '{"apply": false}'
# Teach the grouping: these two faces are the same person / different people.
curl -X POST http://127.0.0.1:8000/faces/feedback \
  -H 'Content-Type: application/json' \
  -d '{"verdict": "different", "face_ids": ["face-a"], "other_face_ids": ["face-b"]}'
curl http://127.0.0.1:8000/faces/feedback
curl -X POST http://127.0.0.1:8000/cluster/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"embeddings": [[0.9, 0.1], [0.88, 0.12], [0.1, 0.9]], "threshold": 0.35}'
curl http://127.0.0.1:8000/persons
```

### Versioned API, conditional requests and sync

All REST endpoints above are available under the canonical `/v1` prefix
(`/v1/persons`, `/v1/faces`, ...) and remain available at the legacy root
paths. `GET /health` reports `api_version` (currently `1.4.0`). Successful
`GET` JSON responses carry a weak `ETag`; send `If-None-Match` to receive
`304 Not Modified`. `GET /v1/faces/changes?since=<ISO timestamp>` returns
faces changed after a timestamp; pass the returned opaque `cursor` as
`after` for the next page (keyset over change time and face id). See
[API.md](API.md) for request/response examples, status codes and Nextcloud
integration notes.

### Immich machine-learning compatibility

The same HTTP service speaks the Immich machine-learning contract, so an
Immich server can use this project as its ML backend for face detection and
face embeddings (people grouping stays in Immich):

- `GET /` returns `{"message": "Immich ML"}` and `GET /ping` returns `pong`.
- `POST /predict` accepts Immich's multipart form (`entries` JSON field plus
  an `image` file) for `facial-recognition` detection and recognition slots.
  It answers with `{"facial-recognition": [{"boundingBox": {"x1", "y1",
  "x2", "y2"}, "embedding": "[0.1, ...]", "score": 0.92}],
  "imageHeight": h, "imageWidth": w}` where `embedding` is a JSON array
  serialized as a string, matching the upstream Immich ML format. `score` is
  the real detector confidence (clamped to 0..1; 1.0 only when the detector
  provides no confidence). `detection.options.minScore` is applied per face
  before embedding extraction, with default 0.7 as in Immich; invalid values
  return HTTP 422. Detection-only requests skip embedding extraction and
  return an empty `embedding` string; recognition without detection returns
  HTTP 400. Uploads larger than `max_image_bytes` return HTTP 413 with code
  `upload_too_large`.
- Only facial recognition is implemented. Immich's CLIP smart-search and OCR
  tasks, and requests mixing them with facial recognition, return HTTP 422
  with a clear message; do not enable those tasks in Immich when this service
  is the only ML URL. Immich performs its own people grouping; this project's
  grouping algorithm is not used by the Immich ML integration.
- Point Immich at the service, for example
  `IMMICH_MACHINE_LEARNING_URL=http://127.0.0.1:8000`. Immich stores the
  returned embeddings in its own database; this service's index is not used
  by that workflow.
- **Token:** when `FACE_SERVICE_TOKEN` is set, `/predict` requires
  `Authorization: Bearer <token>`. Immich does not send that header, so keep
  the token unset and bind the service to loopback when you connect Immich
  directly. For a trusted isolated container network, explicitly opt in with
  `FACE_SERVICE_ALLOW_UNAUTHENTICATED=1`; never expose it publicly.
- Embeddings are returned by `/predict` when recognition is requested because
  Immich performs its own matching. All other endpoints never return
  embeddings by default;
  `POST /detect` returns vectors only when the caller explicitly sets
  `include_embeddings=true`, and Immich keeps the active supported model's
  embedding space (no arbitrary higher-dimensional vectors are returned).

```bash
curl -F 'entries={"facial-recognition":{"detection":{"modelName":"buffalo_l"},"recognition":{"modelName":"buffalo_l"}}}' \
  -F image=@portrait.jpg http://127.0.0.1:8000/predict
```

### Service security

The service has **no user accounts**: the default bind is loopback
(`127.0.0.1`) – only run it on your own device or in a protected network.
Non-loopback binds require `FACE_SERVICE_TOKEN=<secret>` unless deliberately
using `FACE_SERVICE_ALLOW_UNAUTHENTICATED=1` on an isolated network. With
a token configured, protected endpoints require `Authorization: Bearer <token>`
before request-body parsing; public health only reports status/API version.
Ping and API documentation remain public. Authenticated responses are private
and non-cacheable. Defaults: 25 MiB per image, 100 MiB aggregate batch,
16 MiB JSON, plus bounded multipart framing. Bearer auth is a mitigation, not
a production multi-tenant auth system (
put TLS + an identity proxy in front for internet operation). Index,
uploads and backups are biometric data: restrict access, encrypt `data/`
backups, delete when no longer needed (details: [SECURITY.md](../SECURITY.md)).

## Embedding in Nextcloud apps and other products

A Nextcloud app (PHP, Python or JavaScript backend) can use either the HTTP
service or the Python library. The service is not tied to one product:

- **HTTP service from a Nextcloud app:** run `face-search-service` next to the
  Nextcloud instance (same container network or loopback), then call the REST
  endpoints from a controller or background job. Ready-to-adapt PHP class:
  [`examples/nextcloud_face_client.php`](../examples/nextcloud_face_client.php).
- **Typical mapping:** Nextcloud files or shared folders are passed to
  `POST /index/images` (paths must be readable by the service process) or
  uploaded with `POST /index/image`; a photo picker sends its file to
  `POST /search/image`; the review view lists unnamed clusters with
  `GET /faces/groups?min_size=1` (single faces included) and saves confirmed
  names with `PUT /faces/{face_id}/name`. The directory `/persons` and
  `/search/name?q=` fit contact and tag pickers.
- **Immich-style ML backend:** if the surrounding app speaks the Immich ML
  contract instead of REST, point `IMMICH_MACHINE_LEARNING_URL` at the same
  service; face detection and embeddings are returned through `/predict`
  (see the Immich section above).
- **Nextcloud TaskProcessing provider (example):** Nextcloud 30+ apps can offer
  the `recognize:image:facerecognition` task type used by Recognize. A
  starting-point provider is in
  [`examples/nextcloud_task_provider.php`](../examples/nextcloud_task_provider.php);
  it sends each task file to `/predict` and returns newline-separated
  JSON-encoded embeddings like `nextcloud/recognize_backend`. The example is
  syntax-checked but was not run against a live Nextcloud server here; test
  it before production use and keep the service on a private network.
- **Rewritten `nextcloud/recognize_backend`:** a Python backend can depend on
  the PyPI package `smart-face-recognition[service]` and call
  `FaceService` directly, or call a running `face-search-service` over HTTP.
  For the Recognize task output, `POST /predict` already returns the
  newline-separated JSON embedding list expected by Recognize. Match the
  model/embedding dimension (Buffalo_L = 512) with the embeddings stored in
  Nextcloud; existing 128-d data needs re-embedding. Document the API token,
  data directory and one-writer rule in the backend configuration.
- **Embedding in Python apps:** subclass or wrap `FaceService`; see
  [`examples/embed_in_your_app.py`](../examples/embed_in_your_app.py).

Keep the service on loopback or a private network. Scores are cosine ranking
values, never identity certainty; let your app show them as ranking hints and
require user confirmation for name assignments.

## Which option when?

| Goal | Recommendation |
| --- | --- |
| Python app, same process/machine | Library (`face_service`) |
| Other language, microservice, web app, mobile backend | HTTP service |
| Just search your own photos | Streamlit app (Docker/script) |
| Multiple users with login | Service behind your own auth proxy/TLS – or the app with OIDC (see [CONFIGURATION.md](CONFIGURATION.md)) |

All options share the same index folder (`FACE_DATA_DIR`) as long as only
**one** process writes to it at a time. Public API tests:
`tests/test_face_service.py` (fake engine/store, HTTP TestClient),
`tests/test_service_api_v1.py` and `tests/test_store_scaling.py` (real local
ChromaDB store with synthetic faces, HTTP TestClient, `/v1` parity and ETag
checks), `tests/test_openapi_contract.py` (OpenAPI paths/methods and `/v1`
aliases).
