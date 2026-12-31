# Installation – all options

Face Search runs completely locally. Three paths lead to the goal; for most
people **Option A (Docker)** or **Option B (setup script)** is the right one.
All options produce the same app with the same data-folder concept.

## Requirements

| | Needed |
| --- | --- |
| **Option A: Docker** | Docker Desktop (Windows/macOS) or Docker Engine + Compose plugin (Linux); about 2–4 GB of free disk space for the image and model files on first start |
| **Option B: setup script** | Python **3.11 or 3.12** (the script finds and checks it automatically); internet only for the one-time installation |
| **Option C: manual** | Python 3.11/3.12, command-line knowledge (for developers) |

Hardware: 8 GB RAM is recommended for small collections; larger collections
and model loading need more memory. A CPU is supported. A GPU backend is
optional and requires separately installed DeepFace extras (see
[CONFIGURATION.md](CONFIGURATION.md)).

> **Important:** Python 3.13/3.14 is currently **not** supported (tested
> versions: 3.11 and 3.12). If your system only has a newer version: install
> Python 3.12 additionally – the setup scripts automatically detect the
> right version (`python3.12`, `py -3.12`).

---

## Option A: Docker (recommended for beginners)

No Python needed, one command – either pull the published image:

```bash
docker pull ghcr.io/schbenedikt/face:latest
docker run --rm \
  -p 127.0.0.1:8501:8501 \
  -p 127.0.0.1:8765:8765 \
  -v face-data:/app/data \
  ghcr.io/schbenedikt/face:latest
```

…or build locally from a clone:

```bash
git clone https://github.com/SchBenedikt/face.git   # or GitHub "Code → Download ZIP", unzip
cd face
docker compose up --build
```

Then open **http://127.0.0.1:8501** in your browser.

- Stop: `Ctrl+C`, then `docker compose down` (data stays in the `face-data`
  Docker volume).
- Update: `docker pull ghcr.io/schbenedikt/face:latest` (or `git pull` for a
  local build) and run the same command again.
- Upgrading from an older image: the container entrypoint repairs ownership of
  an existing `/app/data` volume (created when older images ran as root) before
  it starts the app as `appuser` (UID 10001). No data is deleted. If the volume
  is mounted read-only or sits on a filesystem that ignores `chown`, the
  entrypoint fails closed if safe ownership cannot be ensured. It repairs
  ownership once per volume, with `FACE_REPAIR_OWNERSHIP=always` available for
  explicit repair. Existing model weights persist in `/app/data/model-cache`;
  a lock prevents simultaneous processes using the volume.
- The HTTP **service** instead of the UI:
  `FACE_SERVICE_TOKEN=<strong-secret> docker compose --profile api up face-service`
  (port 127.0.0.1:8000, same
  data volume) – see [SERVICE.md](SERVICE.md) including the warning not to
  run UI and service simultaneously against the same index.
- The app and Live camera stream host-port mappings are bound to
  **127.0.0.1**, so they are not exposed directly. A reverse proxy can still
  serve them on a domain as described below. Details:
  [SECURITY.md](../SECURITY.md).

### HTTPS domain / reverse proxy

When the app is opened through an HTTPS domain, the browser connects to the
same-domain WebSocket path `wss://<domain>/live/<session-token>` on the HTTPS
port. The reverse proxy must send `/live/` to the live-stream listener and
preserve the path.

#### Coolify

Keep the app's existing HTTPS domain route on port `8501`, then add a second
route for the same domain in the Coolify resource's **Domains** settings:
select the Compose service `face-search`, set port `8765`, and set path `/live`.
In **Advanced → Proxy**, enable **Keep paths as-is** for path prefixes; Coolify
strips prefixes by default, but the live-stream server expects the full
`/live/<session-token>` path. Coolify handles the WebSocket upgrade over the
HTTPS domain, so do not enter a `wss://` scheme in the Domains settings. The
stream port does not need to be exposed publicly; Coolify routes to the
container's internal port.

#### Other reverse proxies

For a host-level Nginx proxy with the default Docker port binding, add this
inside the app's `server` block:

```nginx
location /live/ {
    proxy_pass http://127.0.0.1:8765;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_read_timeout 60s;
    proxy_buffering off;
}
```

If another reverse proxy runs in a container, route `/live/` to the app
container's reachable address (for example `face-search:8765`) and preserve the
path. Keep the stream listener private and preserve the app's existing
authentication/access controls; do not expose port `8765` directly to the
internet.

The first start takes longer (building the image, installing dependencies
and Chromium, possibly downloading model weights). Later starts are fast.

## Option B: setup script (automated, without Docker)

The script checks the Python version, creates a virtual environment
(`.venv/`), installs all dependencies, creates the data folders and an
`.env` from the template. It can be run any number of times – nothing is
overwritten or deleted.

### Linux / macOS

```bash
./scripts/setup.sh            # setup
./scripts/start.sh            # start (sets everything up automatically on first run)
./scripts/doctor.sh           # optional: system check with plain-language messages
```

Variants: `./scripts/setup.sh --dev` (additionally pytest for developers),
`./scripts/setup.sh --no-browser` (do not install Chromium for the web import –
faster/smaller; some websites then cannot use the browser).

### Windows

Double-click `scripts\setup.bat`, then double-click `scripts\start.bat` – or in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\start.ps1
.\scripts\doctor.ps1          # optional: system check
```

Tick “Add python.exe to PATH” during the Python installation.
PowerShell alternative without the execution-policy workaround: `scripts\setup.bat`.

### What the setup does (and does not do)

- ✅ Only creates/updates `.venv/`, `data/images|embeddings|scraped/` and,
  if missing, `.env` (never overwrites an existing `.env`).
- ✅ Installs `requirements.txt` (+ Chromium via Playwright, unless
  `--no-browser`).
- ❌ Deletes nothing, installs no system packages, needs no `sudo` (except
  possibly for Playwright system libraries on Linux – the app then points
  this out understandably; the app itself also runs without a browser).
- ❌ An existing `.venv` with an unsupported Python version is **not**
  deleted automatically: the script reports the error and explains how to
  rename/delete it manually (`data/` stays untouched).

## Option C: manual (developers)

See [CONTRIBUTING.md](../CONTRIBUTING.md): `python3.12 -m venv .venv`,
`pip install -r requirements.txt` (or `pip install -e ".[dev]"` thanks to
`pyproject.toml`), optionally `python -m playwright install chromium`,
`streamlit run app.py`.

## After installation: first start

1. Open the app (http://127.0.0.1:8501) – the empty state leads straight to
   **Import images**. No photos at hand? Seed demo data (see README).
2. Import your own photos, wait for processing (the app reports the number
   of images and faces), then open **Face search**.
3. On first face detection the app loads model weights once (internet
   required) – that can take a moment.
4. Step by step: [USER-GUIDE.md](USER-GUIDE.md).

## Troubleshooting

| Message / problem | Solution |
| --- | --- |
| “No supported Python found” | Install Python **3.11 or 3.12** from python.org (3.13/3.14 are not supported yet) and run setup again. |
| “Existing .venv uses Python X” | Rename or delete `.venv` and run setup again. `data/` (your images/index) is untouched. |
| Port 8501 already in use | Is the app already running? Then open http://127.0.0.1:8501 in the browser. Otherwise: `./scripts/start.sh --port 8502` (Windows: `scripts\start.bat --port 8502`). |
| `doctor.sh` shows FAIL / missing packages | Run setup again (`./scripts/setup.sh`); afterwards check with `./scripts/doctor.sh --imports`. |
| Web import does not work / Chromium error | Run `./scripts/setup.sh` without `--no-browser`, or manually: `.venv/bin/python -m playwright install chromium` (Windows: `.venv\Scripts\python -m playwright install chromium`). The app runs without Chromium too; some websites need it. |
| Docker does not build / no network | Start Docker Desktop or check the internet connection; run `docker compose up --build` again. |
| “Database unavailable” / index errors | Run `./scripts/doctor.sh`, check write permissions of the data folder; rebuild the index if needed via **Batch processing** in the app (see user guide). |
| App starts, search is empty | No images indexed yet: **Import images** → processing → **Face search**. Or seed demo data: `python scripts/demo_data.py`. |

Still stuck? [Open an issue](https://github.com/SchBenedikt/face/issues) –
please attach the output of `./scripts/doctor.sh` (without private data).
