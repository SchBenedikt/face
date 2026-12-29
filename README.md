# 🔍 Face Search – find people in your own photos (locally)

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.49%2B-red.svg)
![Docker](https://img.shields.io/badge/Docker-GHCR-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
[![PyPI](https://img.shields.io/pypi/v/smart-face-recognition.svg)](https://pypi.org/project/smart-face-recognition/)
[![CI](https://github.com/SchBenedikt/face/actions/workflows/ci.yml/badge.svg)](https://github.com/SchBenedikt/face/actions/workflows/ci.yml)

**Find people in your own photo collection again – completely local on your
device, no cloud, no account.**

[⚡ Quick start](#-quick-start-in-1-minute) •
[📦 PyPI package & integration](#-pypi-package-smart-face-recognition) •
[📖 User guide](docs/USER-GUIDE.md) •
[🛠️ Installation](docs/INSTALLATION.md) •
[🔐 Security](SECURITY.md) •
[🧑‍💻 Contributing](CONTRIBUTING.md)

</div>

> **What is this?** You import photos you are authorized to process. The app
> detects faces, indexes them locally, and answers: *“On which of my photos
> does this person appear?”* – with a ranked result list that you review
> yourself. It does **not** search the public web and it is **not** proof of
> identity: similar faces can produce false positives. Technical measurements
> are documented in [docs/EVALUATION.md](docs/EVALUATION.md).
>
> **Measured highlights** on the documented test protocols: LFW-sample Top-1
> retrieval 99.7% (1 error in 299 images); incremental identity assignment F1
> 0.995 versus 0.965 for the centroid baseline with 1 vs 31 wrong assignments;
> demo cluster optimization F1 0.573 -> 1.000 with 0 false merges, a protected
> manual identity and full rollback. On the reproducible 3,109-image Nextcloud
> 2026 grouping cache (1.8.0), extension fully intact identities rise 683 ->
> 684 of 712 (pairwise F1 0.9808 -> 0.9813, splits 0, mixed clusters 4) while
> the original benchmark stays 475/475 intact with 1.000 precision/recall/F1;
> 100k CASIA-WebFace grouping is 3.9x faster with IVF (29.9 s vs 117.2 s) at
> nearly identical precision/recall (P 0.9946 vs 0.9944, R 0.6812 vs 0.6820 on
> raw noisy labels). The generated
> [benchmark report](docs/benchmarks/README.md) and
> [HTML dashboard](docs/benchmarks/dashboard.html) add charts, the pipeline
> diagram, small-identity breakdowns and ANN recall measurements; these are
> diagnostics, not real-photo accuracy claims. The full 1.8.0 audit is in
> [the technical report](docs/reports/FACE_1.8.0_TECHNICAL_REPORT.md).

![Face library with seeded demo portraits](docs/screenshots/demo-face-library.png)

![People page with demo names](docs/screenshots/demo-people.png)

![Face Search with an empty local index](docs/screenshots/first-run-empty-library.png)

## ⚡ Quick start (in 1 minute)

**Option A – Docker image (no Python required):**

```bash
docker pull ghcr.io/schbenedikt/face:latest
docker run --rm \
  -p 127.0.0.1:8501:8501 \
  -p 127.0.0.1:8765:8765 \
  -v face-data:/app/data \
  ghcr.io/schbenedikt/face:latest
```

Or from a clone (builds the same image locally):

```bash
git clone https://github.com/SchBenedikt/face.git
cd face
docker compose up --build
```

**Option B – setup script (automatic, no Docker):**

```bash
# Linux / macOS – on Windows use scripts\setup.bat/start.bat or scripts\setup.ps1/start.ps1
./scripts/setup.sh && ./scripts/start.sh
```

Then open **http://127.0.0.1:8501** in your browser.

That is it: the first start downloads dependencies/model weights once
(internet required), afterwards everything runs locally. Import your first
photos via **Import images**, wait for processing, then search them under
**Face search**. Step by step:
[User guide](docs/USER-GUIDE.md) ·
All installation options & troubleshooting: [docs/INSTALLATION.md](docs/INSTALLATION.md).

> System check at any time: `./scripts/doctor.sh` (Windows: `scripts\doctor.bat`) – verifies
> the Python version, environment and data folders and explains problems in
> plain language.

### 🎭 Try the demo mode first

No photos at hand? Seed clearly synthetic demo portraits and explore the UI:

```bash
python scripts/demo_data.py     # Windows: .venv\Scripts\python scripts\demo_data.py
./scripts/start.sh
```

This writes demo images into `data/images/demo-portraits/` and indexes them
with demo names. Remove them any time in **Settings → Privacy and local
data**, or delete the `demo-portraits` folder and re-index. The screenshots
above were taken in this demo mode.

## ✨ What the app can do

- **Face search** with Buffalo_L embeddings (SCRFD when its local ONNX
  model is available, otherwise RetinaFace; aligned crops, tiled retry for
  small faces in large images), cosine ranking and an adjustable threshold
  (presets: Balanced / High Precision / High Recall; default 0.40). Identity
  grouping defaults to the conservative Maximum Accuracy profile
- **Live camera** – open **Live camera**, allow camera access and point the
  webcam at a face. Frames stream over a local WebSocket connection and the
  fast live detector shows boxes and stored names live in the picture
  automatically when a face clearly matches a named person; unmatched or
  ambiguous faces show no name. Models warm up in the background. Frames are
  processed in memory for the open page only and are never added to the index
  or saved. Needs a webcam, browser camera permission and localhost or HTTPS
- **Import & index images** – locally by upload/folder, or via an authorized
  web import (authorization confirmation, no robots.txt check, public-host checks,
  per-image provenance, redirects and CDN images, **all images** or a fixed
  limit per hostname)
- **Manage people** – assign names, and turn similar unnamed faces into
  reviewed group suggestions using a two-tier mutual-kNN grouping algorithm
  (strong identity cores, unambiguous weak attachments, bounded core
  attachment for isolated singleton faces, articulation-point bridge removal)
  that stays fast and memory-bounded on large collections. Grouping switches
  from exact blocked cosine search to a deterministic IVF-Flat index from
  50,000 valid faces (`neighbor_backend="auto"`), with measured 100k-face
  scaling and quality diagnostics. Review groups are paginated so thousands
  of groups load quickly. Never auto-assigned without review; an opt-in
  incremental mode can assign new faces to existing named people using
  vector-search candidates, adaptive thresholds, confidence tiers (ranking
  diagnostics, not probabilities), trust-bounded prototype updates and
  permanent user corrections (off by default). An opt-in background cluster
  optimizer finds duplicate groups with indexed searches, suggests
  splits/outliers, protects manual identities and checkpoints reversible
  merges
- **Library & organization** – search, filter, CSV/ZIP export and restore,
  duplicate detection with preview list and recovery archive
- **Backups & migration** – versioned portable ZIPs (images and embeddings
  are opt-ins; embeddings are required to restore a searchable index)
- **Privacy controls** – permanently delete the local index and derived
  data in Settings (source images only if you explicitly choose so)
- **Optional analysis** – age/gender/emotion/ethnicity *estimates*
  (experimental, can be wrong)

## 🚀 Your first start, step by step

1. **Import images** – upload your own photos or pick a folder you may process.
   Detected faces are grouped per person; after an upload the app opens the
   groups directly.
2. **Name the grouped faces** – give a group a name (new or existing person).
   Every face in that group gets the same name. Naming one face in the Face
   library assigns its whole group too.
3. **Face search** – upload a query image with a face, review the hits.
4. **People** – view, rename or remove named people.

Details, model switching and deletion rights:
[User guide](docs/USER-GUIDE.md).

## 📦 PyPI package `smart-face-recognition`

The package on [PyPI](https://pypi.org/project/smart-face-recognition/) is the
**reusable face pipeline** behind this app. You do not need to train or tune a
model yourself: install it and call it from your own Python code, from any
language over HTTP, from Immich as its ML backend, or from a Nextcloud app.

What is included:

- **Python library** `face_service` – tuned Buffalo_L pipeline (SCRFD when
  configured, RetinaFace fallback, aligned embeddings, cosine ranking,
  versioned pipeline metadata),
  index/search by image/bytes/embedding, person directory, name assignment,
  and unnamed-face grouping (`suggest_face_groups` / `cluster_unnamed_faces`).
  Embeddings never leave the API; results are metadata and scores only.
- **HTTP REST service** `face-search-service` – the same operations for PHP,
  JavaScript, Go and other stacks, including OpenAPI docs at `/docs`.
- **Immich-compatible ML endpoints** – `GET /ping`, `GET /`, and `POST /predict`
  (facial recognition with Immich's multipart format and response schema).
- **Entry point `face-search`** – setup/start/doctor helpers on top of the
  package (`face-search start`, `face-search doctor`).

Install (Python 3.11 or 3.12):

```bash
# library only
pip install smart-face-recognition

# library + HTTP service (FastAPI/uvicorn)
pip install "smart-face-recognition[service]"

# optional Playwright Chromium only needed for the web-import UI
python -m playwright install chromium
```

The full Streamlit user interface is in this repository (`./scripts/setup.sh`
+ `./scripts/start.sh`) and in the Docker image; the PyPI package focuses on
embedding the pipeline and running the service in your own application.

### Use as a Python library

```python
from face_service import FaceService

faces = FaceService.from_env()             # uses $FACE_DATA_DIR or ./data
faces.index_directory("holiday-photos")   # or index_image / index_image_bytes
hits = faces.search_by_image("portrait.jpg", limit=5)
groups = faces.suggest_face_groups(limit=20)   # reviewed clusters, no auto-assign
persons = faces.list_persons()
matches = faces.search_by_name("Alex")
```

`FaceServiceConfig(data_dir=..., similarity_threshold=0.40, default_limit=10)`
configures paths and defaults. Full method list and data-safety notes:
[docs/SERVICE.md](docs/SERVICE.md) · runnable example:
[`examples/embed_in_your_app.py`](examples/embed_in_your_app.py).

### Use as an HTTP service (any language)

```bash
face-search-service --port 8000
# or with Docker Compose from this repository:
docker compose --profile api up face-service
```

Examples:

```bash
curl http://127.0.0.1:8000/health
curl -F file=@portrait.jpg -F limit=5 http://127.0.0.1:8000/search/image
curl -X POST http://127.0.0.1:8000/index/image -F file=@photo.jpg
curl "http://127.0.0.1:8000/faces/groups?min_size=2&core_min_size=3"
curl -X POST http://127.0.0.1:8000/faces/assign \
  -H 'Content-Type: application/json' -d '{"apply": false}'
curl -X POST http://127.0.0.1:8000/cluster/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"embeddings": [[0.9, 0.1], [0.88, 0.12], [0.1, 0.9]], "threshold": 0.35}'
curl "http://127.0.0.1:8000/search/name?q=Alex"
```

The service binds to `127.0.0.1` by default. With `FACE_SERVICE_TOKEN=<secret>`,
every endpoint except `/health` requires `Authorization: Bearer <secret>`. Put
TLS and an identity proxy in front before exposing it to a network. Endpoint
table, request/response shapes and error codes:
[docs/SERVICE.md](docs/SERVICE.md) · client example:
[`examples/http_client.py`](examples/http_client.py).

### Integrate with Immich

Point Immich's machine-learning URL at this service:

```bash
IMMICH_MACHINE_LEARNING_URL=http://127.0.0.1:8000
```

`/predict` accepts Immich's facial-recognition form and returns Immich's
expected embeddings/bounding boxes; Immich keeps its own database and grouping.
Only facial recognition is implemented (CLIP/OCR return HTTP 422). Details and
security notes: [docs/SERVICE.md](docs/SERVICE.md#immich-machine-learning-compatibility).

### Integrate with Nextcloud apps

A Nextcloud app (PHP, Python or JavaScript backend) can call the REST service
from a controller or background job: upload/index files with
`POST /index/image` or `POST /index/images`, search with `POST /search/image`,
show unnamed clusters with `GET /faces/groups?min_size=1` (paginated per
`limit`) and save confirmed names with `PUT /faces/{face_id}/name`. A
ready-to-adapt PHP client is included:
[`examples/nextcloud_face_client.php`](examples/nextcloud_face_client.php).
The mapping and deployment notes are in
[docs/SERVICE.md](docs/SERVICE.md#embedding-in-nextcloud-apps-and-other-products).

## 🔐 Privacy & security (important!)

Faces and the embeddings computed from them count as **biometric data**.
Therefore:

- By default the app runs **only on this computer** (`127.0.0.1`) – locally
  without login; the Docker image likewise binds only to loopback on the host.
- **Never** expose it to the internet without login protection. For shared
  servers: Streamlit OIDC + email allowlist (`FACE_AUTH_REQUIRED`,
  `FACE_ALLOWED_EMAILS`) plus TLS – instructions in
  [docs/CONFIGURATION.md](docs/CONFIGURATION.md) and [SECURITY.md](SECURITY.md).
- Process only images you are authorized to use; the app cannot verify
  consent. Search covers only your locally indexed collection, not the web.
- Settings/backups can contain sensitive embeddings – treat them like
  passwords, do not share them, and delete them when no longer needed.
- Scores are ranking signals, not probabilities and not proof of identity.
  Do not use them for high-stakes decisions.

## 🖥️ System requirements

Python **3.11 or 3.12** (the setup scripts find and verify the right version
automatically; 3.13+ is not supported yet) **or** Docker. 8 GB RAM is
recommended for small collections; a CPU is sufficient, a GPU is optional.
Details and all installation paths: [docs/INSTALLATION.md](docs/INSTALLATION.md).

## ⚙️ Configuration (optional)

Works without any configuration. The most important switches live in `.env`
(template `.env.example`, copied by setup):

| Variable | Default | Purpose |
| --- | --- | --- |
| `FACE_DATA_DIR` | `./data` | Where index, images and backups live |
| `FACE_FORCE_CPU` | off | `1` = CPU only instead of a GPU backend |
| `FACE_ALLOWED_EMAILS` / `FACE_AUTH_REQUIRED` | off/empty | Login requirement for servers (see above) |

All variables, thresholds and port changes (`./scripts/start.sh --port 8502`):
[docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## 🧑‍💻 For developers

```bash
./scripts/setup.sh --dev      # .venv + runtime and test dependencies
make test             # regression suite (tests/)
make check            # artifact guard (no private/generated files in Git)
make demo             # seed synthetic demo data (see above)
make run              # start the app (or ./scripts/start.sh)
.venv/bin/python scripts/benchmark_grouping.py   # grouping algorithm comparison/scaling
.venv/bin/python scripts/benchmark_report.py     # regenerate docs/benchmarks report, charts and dashboard
```

Repository layout: `face_core/` (pipeline, vector store, grouping, scraper,
safety checks), `app_pages/` (Streamlit pages), `face_service/` (library + HTTP
service), `scripts/` (launchers, bootstrap, evaluation/benchmark scripts),
`examples/` (library, HTTP and Nextcloud PHP clients), `tests/`.

Or `pip install -e ".[dev]"` (see `pyproject.toml`). CI runs on Python 3.11
and 3.12 plus a Docker build; tagged releases publish a Docker image to
GHCR and a package to PyPI (see [docs/RELEASING.md](docs/RELEASING.md)).
Details: [CONTRIBUTING.md](CONTRIBUTING.md) · [docs/TESTING-GUIDE.md](docs/TESTING-GUIDE.md) ·
Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) ·
Feature matrix: [docs/FEATURES.md](docs/FEATURES.md).

## 📚 Documentation

Browse the complete documentation by topic in the
[documentation index](docs/README.md), including the
[project structure](docs/PROJECT-STRUCTURE.md).

| Document | Contents |
| --- | --- |
| [docs/INSTALLATION.md](docs/INSTALLATION.md) | All installation paths (Docker/script/manual), troubleshooting |
| [docs/USER-GUIDE.md](docs/USER-GUIDE.md) | Step-by-step for users: import, search, people, backups, deletion |
| [docs/SERVICE.md](docs/SERVICE.md) | Library (`face_service`) & HTTP service for other applications, incl. examples |
| [docs/CONFIGURATION.md](docs/CONFIGURATION.md) | Environment variables, port, OIDC login, hardware |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Structure, models/pipeline versioning, data layout |
| [docs/DETECTION.md](docs/DETECTION.md) | High-recall detection policies, SCRFD, detected-only faces and missed-face rescan |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Evaluation dashboard: headline statistics, baselines, runtimes, memory, safety and limits |
| [docs/benchmarks/README.md](docs/benchmarks/README.md) | Generated benchmark report with SVG charts, pipeline diagram and ANN recall; [dashboard.html](docs/benchmarks/dashboard.html) is the standalone visual version |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Honest status of the 14-section improvement roadmap (implemented, partial, open) |
| [docs/RELEASING.md](docs/RELEASING.md) | How releases publish the Docker image (GHCR) and Python package (PyPI) |
| [docs/FEATURES.md](docs/FEATURES.md) | Feature status & limits in detail |
| [docs/TESTING-GUIDE.md](docs/TESTING-GUIDE.md) | Test scope and CI |

## 🗺️ Roadmap

Done: Docker containerization and GHCR publishing (v1.0.0/v1.1.0), embeddable
library + HTTP service. The [roadmap status](docs/ROADMAP.md) lists implemented,
partial and open items from the 14-section technical roadmap, including the
real-dataset and live-integration work that is still missing. Planned (not
included): mobile companion apps, REST gateway beyond the ML service,
multi-language UI.

## 📄 License & acknowledgments

MIT license – see [LICENSE](LICENSE). The app itself is open source; external
datasets/websites and model terms are subject to their own conditions.
Thanks to the open-source projects
[DeepFace](https://github.com/serengil/deepface),
[Streamlit](https://streamlit.io/), [ChromaDB](https://www.trychroma.com/)
and [OpenCV](https://opencv.org/) – and to all
[contributors](https://github.com/SchBenedikt/face/graphs/contributors).

**⭐ If this project helps you, consider giving it a star!**

[🔝 Back to top](#-face-search--find-people-in-your-own-photos-locally)
