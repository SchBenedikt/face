# 🔍 Face Search – find people in your own photos, locally

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.49%2B-red.svg)
![Docker](https://img.shields.io/badge/Docker-GHCR-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
[![PyPI](https://img.shields.io/pypi/v/smart-face-recognition.svg)](https://pypi.org/project/smart-face-recognition/)
[![CI](https://github.com/SchBenedikt/face/actions/workflows/ci.yml/badge.svg)](https://github.com/SchBenedikt/face/actions/workflows/ci.yml)

**Private face search for your own photo collection.**<br>
Runs locally on your computer or server. No cloud account. No tracking.

[⚡ Quick start](#-quick-start) •
[📸 Screenshots](#-screenshots) •
[📦 API and SDK](#-use-it-from-code) •
[🔐 Security](#-privacy-and-security) •
[📚 Docs](#-documentation)

</div>

Face Search indexes faces from photos you are allowed to process and answers one
question: *“On which of my photos does this person appear?”* You review every
result yourself. It does not search the public web, and a similarity score is a
ranking signal, not proof of identity.

## Companion project: Visual

[**Visual**](https://github.com/SchBenedikt/visual) is the independent,
local-first visual understanding project for objects, scenes, materials,
attributes, and text in photographs and sampled videos. Use Face for face
search and Visual for general image understanding. Both projects run on their
own; applications using both can associate results through stable media IDs.

## Development line: 0.2.0

This release line retains the complete 1.9.2 code and improves its operational
infrastructure. The lower version number is an intentional numbering reset,
not a rollback. API version **1.4.0**, database and embedding pipeline are
unchanged. Package managers will not automatically select 0.2.0 over 1.9.x;
see [the version transition](docs/releases/0.2.0.md). Existing releases remain
available. See the [measured infrastructure verification](docs/reports/FACE_0.2.0_INFRASTRUCTURE_REPORT.md)
for tests, service benchmark, dependency audit and remaining limitations.

## Why Face Search?

- **Local and private by default.** The app binds to `127.0.0.1`, needs no
  account, and keeps face embeddings on your machine. Regular REST endpoints
  return metadata and scores, not vectors; `/predict` (Immich contract) and
  opt-in `POST /detect?include_embeddings=true` are the documented exceptions.
- **Fast on real libraries.** ChromaDB handles vector similarity. A derived
  SQLite metadata index handles sorted pages, filters, name search, change feeds
  and statistics without scanning every face row.
- **Built for automation.** Versioned REST API `1.4.0` with `/v1` routes,
  cursor pagination, deletion tombstones, batch media lookups, person management
  and incremental sync. Legacy root paths keep working.
- **One pipeline, many entry points.** Use the Streamlit app, the Python library
  `face_service`, the HTTP service, Immich as its ML backend, or a Nextcloud
  app. CPU-only setups are first-class; GPU is optional.
- **Honest about accuracy.** Results show similarity and quality hints. Group
  suggestions are never auto-assigned without review, and manual corrections
  stay under your control.

## 📸 Screenshots

All screenshots show a local demo library with **fictional, AI-generated
portraits** (synthetic StyleGAN faces, no real people). The demo has four named
people and three unnamed faces, indexed with the real face pipeline.

![Face search results for a query photo: two matching photos of Sofia Alvarez, ranked at 100.0% and 90.9%](docs/screenshots/face-search.png)

*Face search: ranked matches for a query face, with names, scores and source metadata.*

**Face library**

![Face library showing realistic demo faces with names and metadata](docs/screenshots/face-library.png)

*Browse, filter and inspect every indexed face.*

**People**

![People page with four named people and the assigned faces of one person](docs/screenshots/people.png)

*Review named people and the faces used as matching references.*

**Review groups**

![Review groups page grouping two unnamed faces with a name form](docs/screenshots/review-groups.png)

*Confirm similar unnamed faces before assigning a name.*

## ⚡ Quick start

### Option A – Docker (no Python required)

```bash
docker pull ghcr.io/schbenedikt/face:latest
docker run --rm \
  -p 127.0.0.1:8501:8501 \
  -p 127.0.0.1:8765:8765 \
  -v face-data:/app/data \
  ghcr.io/schbenedikt/face:latest
```

Or build and run from a clone:

```bash
git clone https://github.com/SchBenedikt/face.git
cd face
docker compose up --build
```

### Option B – Setup script (no Docker)

```bash
# Linux / macOS
# Windows: scripts\setup.bat and scripts\start.bat
./scripts/setup.sh && ./scripts/start.sh
```

Open **http://127.0.0.1:8501**. The first start downloads dependencies and model
weights once; after that, everything runs locally.

1. Open **Import images** and upload photos or select a folder you may process.
2. Review grouped faces and assign names.
3. Open **Face search**, upload a query photo, select the detected face and
   review the ranked results.
4. Manage names and corrections under **People**.

Check your installation at any time with `./scripts/doctor.sh` (Windows:
`scripts\doctor.bat`). All installation paths and troubleshooting:
[docs/INSTALLATION.md](docs/INSTALLATION.md) and
[docs/USER-GUIDE.md](docs/USER-GUIDE.md).

### Try the demo mode

No photos at hand? Seed simple drawn demo portraits and explore the UI:

```bash
python scripts/demo_data.py
./scripts/start.sh
```

The demo writes images to `data/images/demo-portraits/` and indexes them with
demo names. Remove them at any time in **Settings → Privacy and local data**.
The README screenshots use a separate set of fictional, AI-generated portraits
seeded only for documentation, so no personal photos are published.

## ✨ What Face Search can do

- **Face search:** Buffalo_L embeddings, SCRFD when available (RetinaFace
  fallback), aligned crops, tiled retry for small faces, cosine ranking and
  adjustable precision/recall presets.
- **Review groups and people:** two-tier mutual-kNN grouping of unnamed faces,
  quality-aware review groups, manual naming, merges, splits, hide/restore and
  reversible assignment history. An optional incremental mode can assign new
  faces to known people; it is off by default.
- **Live camera:** point a webcam at a face and see stored names live in the
  browser. Frames stream over a local WebSocket connection on port `8765`, stay
  in memory and are never indexed or saved. Needs camera permission and
  localhost or HTTPS.
- **Import:** local upload and folder import, plus authenticated web import with
  provenance records, redirect handling and per-host limits.
- **Library tools:** search, filter, CSV/ZIP export and restore, duplicate
  detection with recovery archives, backups and database statistics.
- **Integration ready:** versioned HTTP API `1.4.0` (`/v1`), OpenAPI docs at
  `/docs`, Python SDK, Immich-compatible ML endpoints and a Nextcloud PHP client
  example.
- **Low-memory scale:** keyset pagination, cursor-based incremental sync,
  deletion tombstones, persistent bounded thumbnail cache and a rebuildable
  metadata index with integrity checks. See [docs/DATABASE.md](docs/DATABASE.md)
  and [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## 📊 Measured results

Results come from the documented protocols. Benchmarks are diagnostics, not
promises for every library or every face.

| Area | Measured result | Details |
| --- | --- | --- |
| LFW-sample retrieval | **99.7% Top-1** (1 error in 299 images) | [docs/EVALUATION.md](docs/EVALUATION.md) |
| Incremental identity assignment | **F1 0.995** vs 0.965 for the centroid baseline; 1 vs 31 wrong assignments | [docs/EVALUATION.md](docs/EVALUATION.md) |
| 100k-face grouping (CASIA-WebFace) | **3.9x faster with IVF** (29.9 s vs 117.2 s), nearly identical precision and recall on raw noisy labels | [docs/benchmarks/README.md](docs/benchmarks/README.md) |
| End-to-end demo collection (128 faces, real store) | **F1 0.573 to 1.000**, recall 0.402 to 1.000, 0 false merges; a separate continuous optimizer run reached F1 0.977 with 0 false merges | [docs/EVALUATION.md](docs/EVALUATION.md) |
| Safety checks on the demo run | Manual identity preserved; 0 of 2 noise faces suggested; rollback restored every assignment in 1.35 s | [docs/EVALUATION.md](docs/EVALUATION.md) |
| Metadata index, 250k synthetic faces | Sorted face page **9.2 ms** vs 88.2 ms in-memory scan; person filter **0.14 ms** vs 25.6 ms; unique name search **0.6 to 0.7 ms** vs about 25 ms | [docs/benchmarks/metadata_index.json](docs/benchmarks/metadata_index.json) |

The metadata benchmark used 10,000, 100,000 and 250,000 synthetic rows on a
shared ARM64 host (load average about 3), median of 5 runs (3 runs for deep
integrity). It isolates the SQLite layer and excludes ChromaDB and HTTP cost.
The legacy baseline is an in-memory scan. Rare-name lookups are fast;
common-name substring searches return many rows and can be slower than the
legacy scan (about 239 ms at 250,000 rows for a common ASCII substring). Read
the assumptions and limits in [docs/DATABASE.md](docs/DATABASE.md) and
[docs/PERFORMANCE.md](docs/PERFORMANCE.md). The full 1.8.0 audit is in
[docs/reports/FACE_1.8.0_TECHNICAL_REPORT.md](docs/reports/FACE_1.8.0_TECHNICAL_REPORT.md).

## 📦 Use it from code

The [PyPI package `smart-face-recognition`](https://pypi.org/project/smart-face-recognition/)
contains the reusable pipeline and HTTP service behind this app. The full
Streamlit UI lives in this repository and in the Docker image.

```bash
# library only
pip install smart-face-recognition

# library + HTTP service (FastAPI / uvicorn)
pip install "smart-face-recognition[service]"
```

### Python library

```python
from face_service import FaceService

faces = FaceService.from_env()               # uses $FACE_DATA_DIR or ./data
faces.index_directory("holiday-photos")      # or index_image / index_image_bytes
hits = faces.search_by_image("portrait.jpg", limit=5)
groups = faces.suggest_face_groups(limit=20)  # reviewed clusters, no auto-assign
persons = faces.list_persons()
matches = faces.search_by_name("Alex")

for hit in hits:
    print(hit.face_id, hit.score, hit.person_name)
```

`FaceServiceConfig(data_dir=..., similarity_threshold=0.40, default_limit=10)`
sets paths and defaults. Full method list and data-safety notes:
[docs/SERVICE.md](docs/SERVICE.md) and runnable example
[`examples/embed_in_your_app.py`](examples/embed_in_your_app.py).

### HTTP REST service

```bash
face-search-service --port 8000
# or with Docker Compose from this repository:
docker compose --profile api up face-service
```

All routes are available under `/v1`; legacy root paths remain as aliases.

```bash
curl http://127.0.0.1:8000/v1/health
curl -F file=@portrait.jpg -F limit=5 http://127.0.0.1:8000/v1/search/image
curl -X POST http://127.0.0.1:8000/v1/index/image -F file=@photo.jpg
curl "http://127.0.0.1:8000/v1/faces/groups?min_size=2&core_min_size=3"
curl -X POST http://127.0.0.1:8000/v1/faces/assign \
  -H 'Content-Type: application/json' -d '{"apply": false}'
curl -X POST http://127.0.0.1:8000/v1/cluster/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"embeddings": [[0.9, 0.1], [0.88, 0.12], [0.1, 0.9]], "threshold": 0.35}'
curl "http://127.0.0.1:8000/v1/search/name?q=Alex"
curl "http://127.0.0.1:8000/v1/faces/changes?since=2026-01-01T00:00:00"
```

The service binds to `127.0.0.1` by default. Non-loopback binds require
a bearer token (or explicit isolated-network opt-in). Set `FACE_SERVICE_TOKEN=<secret>`
to require `Authorization: Bearer <secret>` on every endpoint except `/health`,
`/v1/health`, `/ping`, `/v1/ping` and the OpenAPI pages (`/docs`, `/redoc`,
`/openapi.json`). Put TLS and an identity proxy in front before network
exposure. Endpoint table,
pagination, thumbnails, error codes and webhook status:
[docs/API.md](docs/API.md) and [docs/SERVICE.md](docs/SERVICE.md). Client
example: [`examples/http_client.py`](examples/http_client.py).

### Immich (machine-learning backend)

```bash
IMMICH_MACHINE_LEARNING_URL=http://127.0.0.1:8000
```

`/predict` accepts Immich's facial-recognition form and returns Immich's
expected embeddings and bounding boxes. Immich keeps its own database and
grouping. Only facial recognition is implemented; CLIP and OCR return HTTP 422.
Details: [docs/SERVICE.md](docs/SERVICE.md#immich-machine-learning-compatibility).

### Nextcloud and other applications

A Nextcloud app can call the REST service from a controller or background job:
index files with `POST /v1/index/image` or `/v1/index/images`, search with
`POST /v1/search/image`, read unnamed clusters with `GET /v1/faces/groups`, and
save confirmed names. Use `POST /v1/media/batch` to fetch people for up to 500
paths, and `GET /v1/faces/changes` plus `GET /v1/faces/deleted` for incremental
sync. Ready-to-adapt PHP client:
[`examples/nextcloud_face_client.php`](examples/nextcloud_face_client.php).
Integration notes: [docs/API.md](docs/API.md#nextcloud-integration-notes).

## 🔐 Privacy and security

Faces and face embeddings are **biometric data**. Treat them with care.

- **Local by default.** The app binds only to `127.0.0.1`, with no login on a
  single-user machine. The Docker image also binds to loopback on the host.
- **Shared servers need protection.** Use Streamlit OIDC plus an email allowlist
  (`FACE_AUTH_REQUIRED`, `FACE_ALLOWED_EMAILS`) and TLS. Instructions:
  [docs/CONFIGURATION.md](docs/CONFIGURATION.md) and [SECURITY.md](SECURITY.md).
- **Consent is your responsibility.** Process only images you are authorized to
  use. The app cannot verify consent.
- **Embeddings stay private.** Regular REST endpoints return metadata and scores,
  not vectors. The documented exceptions are `/predict` (Immich contract) and
  the opt-in `POST /detect?include_embeddings=true`. Thumbnail endpoints send
  `Cache-Control: private` and content-based ETags.
- **Clear deletion.** **Settings → Privacy and local data** clears the index,
  sidecar, metadata index and cached thumbnails. Source images are deleted only
  when you explicitly choose that option.
- **Current authorization scope.** The HTTP service has one shared bearer token.
  Scoped tokens, multi-tenant collections and per-user authorization are not
  implemented yet. Do not expose the service as a public multi-user API.
- **Scores are not decisions.** Similarity values are ranking hints. Do not use
  them for high-stakes decisions.

## 🖥️ System requirements

- Python **3.11 or 3.12**, or Docker. Python 3.13+ is not supported yet.
- **8 GB RAM** recommended for small collections. A CPU is sufficient; a GPU
  is optional.
- The first start needs internet access to download model weights. Later runs
  work offline.

More details: [docs/INSTALLATION.md](docs/INSTALLATION.md).

## ⚙️ Configuration

Works without configuration. Common switches in `.env` (template
`.env.example`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `FACE_DATA_DIR` | `./data` | Location of the index, images, thumbnails and backups |
| `FACE_FORCE_CPU` | off | `1` forces CPU inference |
| `FACE_AUTH_REQUIRED` / `FACE_ALLOWED_EMAILS` | off / empty | Login requirement for shared servers |
| `FACE_SERVICE_TOKEN` | empty | Bearer token for the HTTP service |
| `FACE_METADATA_INDEX` | `on` | Set `off` to use only the scan fallback |
| `FACE_THUMBNAIL_CACHE_MB` | `128` | Disk limit for cached face thumbnails |

All variables, thresholds, ports and hardware settings:
[docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## 🧑‍💻 Development

```bash
./scripts/setup.sh --dev          # .venv + runtime and test dependencies
make test                         # full regression suite
make check                        # repository artifact guard
make run                          # start the app locally

# benchmarks and reports
.venv/bin/python scripts/benchmark_metadata_index.py --sizes 10000 100000 250000 --repeats 5
.venv/bin/python scripts/benchmark_grouping.py
.venv/bin/python scripts/benchmark_service_scaling.py
.venv/bin/python scripts/benchmark_report.py
```

Repository layout: `face_core/` (pipeline, vector store, metadata index,
grouping, safety checks), `app.py` and `app_pages/` (Streamlit UI),
`face_service/` (library and HTTP service), `scripts/` (launchers, bootstrap,
benchmarks), `examples/` (library, HTTP and Nextcloud PHP clients), `tests/`.

CI runs on Python 3.11 and 3.12 plus a Docker build. Tagged releases publish a
Docker image to GHCR and a package to PyPI; see [docs/RELEASING.md](docs/RELEASING.md).
Details: [CONTRIBUTING.md](CONTRIBUTING.md),
[docs/TESTING-GUIDE.md](docs/TESTING-GUIDE.md) and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## 📚 Documentation

Browse the [documentation index](docs/README.md) or start with a topic below.

| Document | Contents |
| --- | --- |
| [docs/INSTALLATION.md](docs/INSTALLATION.md) | Docker, setup script, manual install and troubleshooting |
| [docs/USER-GUIDE.md](docs/USER-GUIDE.md) | Import, search, people, backups and deletion step by step |
| [docs/API.md](docs/API.md) | REST API 1.4.0, pagination, sync, thumbnails and integration notes |
| [docs/SERVICE.md](docs/SERVICE.md) | Python library and HTTP service for other applications |
| [docs/DATABASE.md](docs/DATABASE.md) | Derived SQLite metadata index, schema, rebuilds and limits |
| [docs/PERFORMANCE.md](docs/PERFORMANCE.md) | Measured scaling benchmarks, methodology and host notes |
| [docs/CONFIGURATION.md](docs/CONFIGURATION.md) | Environment variables, ports, OIDC login and hardware |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Components, data layout and pipeline versioning |
| [docs/DETECTION.md](docs/DETECTION.md) | Detection policies, SCRFD, metadata-only faces and rescan |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Evaluation results, baselines, runtimes, memory and limits |
| [docs/benchmarks/README.md](docs/benchmarks/README.md) | Benchmark report, charts and ANN recall ([dashboard](docs/benchmarks/dashboard.html)) |
| [docs/FEATURES.md](docs/FEATURES.md) | Feature status and limits in detail |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Implemented, partial and open roadmap items |
| [docs/RELEASING.md](docs/RELEASING.md) | Release process for Docker (GHCR) and PyPI |

## 🗺️ Roadmap

**Done:** local pipeline, Streamlit app, Docker and GHCR releases, embeddable
library, HTTP service, scalable queries, API v1 and the Phase II metadata index,
thumbnail cache, cursor pagination and deletion tombstones.

**Open:** persistent background job queue, signed webhooks and events, scoped
tokens and multi-tenant collections, distributed recognition workers, broader
model evaluation and larger vector benchmarks. The [roadmap status](docs/ROADMAP.md)
lists the exact state. Planned but not included: mobile companion apps and
multi-language UI.

## 📄 License and acknowledgments

MIT license – see [LICENSE](LICENSE). The application license does not replace
the licenses of external models, datasets or websites used for evaluation and
import; check those terms separately.

Thanks to the open-source projects [DeepFace](https://github.com/serengil/deepface),
[Streamlit](https://streamlit.io/), [ChromaDB](https://www.trychroma.com/),
[OpenCV](https://opencv.org/) and all
[contributors](https://github.com/SchBenedikt/face/graphs/contributors).
The demo screenshots use synthetic StyleGAN faces (no real people).

**⭐ If this project helps you, consider giving it a star.**

[🔝 Back to top](#-face-search--find-people-in-your-own-photos-locally)
