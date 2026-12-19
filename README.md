# 🔍 Face Search – find people in your own photos (locally)

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.49%2B-red.svg)
![Docker](https://img.shields.io/badge/Docker-GHCR-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
[![CI](https://github.com/SchBenedikt/face/actions/workflows/ci.yml/badge.svg)](https://github.com/SchBenedikt/face/actions/workflows/ci.yml)

**Find people in your own photo collection again – completely local on your
device, no cloud, no account.**

[⚡ Quick start](#-quick-start-in-1-minute) •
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

![Face library with seeded demo portraits](docs/screenshots/demo-face-library.png)

![People page with demo names](docs/screenshots/demo-people.png)

![Face Search with an empty local index](docs/screenshots/first-run-empty-library.png)

## ⚡ Quick start (in 1 minute)

**Option A – Docker image (no Python required):**

```bash
docker pull ghcr.io/schbenedikt/face:latest
docker run --rm -p 127.0.0.1:8501:8501 -v face-data:/app/data ghcr.io/schbenedikt/face:latest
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

- **Face search** with Buffalo_L embeddings (RetinaFace-first, aligned
  crops), cosine ranking and an adjustable threshold (presets: Balanced /
  High Precision / High Recall; default 0.40)
- **Import & index images** – locally by upload/folder, or via an authorized
  web import (with authorization confirmation, `robots.txt`, per-host
  limits and a provenance record per image)
- **Manage people** – assign names, and turn similar unnamed faces into
  reviewed group suggestions (never auto-assigned without review)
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
2. **Batch processing** – wait for processing (the app reports images/faces).
3. **Face search** – upload a query image with a face, review the hits.
4. **Review groups → People** – assign names and confirm suggestions.

Details, model switching and deletion rights:
[User guide](docs/USER-GUIDE.md).

## 🔌 For other applications: library & HTTP service

The tuned pipeline (Buffalo_L, threshold 0.40, pipeline versioning) is also
available as a **reusable building block** – other applications do not need
to fine-tune a face model themselves. Like Immich or Nextcloud Recognize,
the “intelligence” runs centrally and your app simply calls it:

```python
from face_service import FaceService

faces = FaceService()
faces.index_directory("holiday-photos")
hits = faces.search_by_image("portrait.jpg", limit=5)  # ranked, no embeddings returned
groups = faces.suggest_face_groups(limit=20)           # cluster unnamed faces
persons = faces.list_persons()                         # person directory + search by name
```

Or as an **HTTP service** for any language:
`face-search-service --port 8000`
(Docker: `docker compose --profile api up face-service`).
Examples, endpoints & security: [docs/SERVICE.md](docs/SERVICE.md) ·
[`examples/embed_in_your_app.py`](examples/embed_in_your_app.py) ·
[`examples/http_client.py`](examples/http_client.py).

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
```

Or `pip install -e ".[dev]"` (see `pyproject.toml`). CI runs on Python 3.11
and 3.12 plus a Docker build; tagged releases publish a Docker image to
GHCR and a package to PyPI (see [docs/RELEASING.md](docs/RELEASING.md)).
Details: [CONTRIBUTING.md](CONTRIBUTING.md) · [docs/TESTING-GUIDE.md](docs/TESTING-GUIDE.md) ·
Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) ·
Feature matrix: [docs/FEATURES.md](docs/FEATURES.md).

## 📚 Documentation

| Document | Contents |
| --- | --- |
| [docs/INSTALLATION.md](docs/INSTALLATION.md) | All installation paths (Docker/script/manual), troubleshooting |
| [docs/USER-GUIDE.md](docs/USER-GUIDE.md) | Step-by-step for users: import, search, people, backups, deletion |
| [docs/SERVICE.md](docs/SERVICE.md) | Library (`face_service`) & HTTP service for other applications, incl. examples |
| [docs/CONFIGURATION.md](docs/CONFIGURATION.md) | Environment variables, port, OIDC login, hardware |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Structure, models/pipeline versioning, data layout |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Measurements for models, thresholds and vector search |
| [docs/RELEASING.md](docs/RELEASING.md) | How releases publish the Docker image (GHCR) and Python package (PyPI) |
| [docs/FEATURES.md](docs/FEATURES.md) | Feature status & limits in detail |
| [docs/TESTING-GUIDE.md](docs/TESTING-GUIDE.md) | Test scope and CI |

## 🗺️ Roadmap

Done: Docker containerization and GHCR publishing (v1.0.0/v1.1.0), embeddable
library + HTTP service. Planned (not included): live-camera mode, mobile
companion apps, REST gateway beyond the ML service, multi-language UI.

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
