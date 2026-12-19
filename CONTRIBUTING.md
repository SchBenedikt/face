# Contributing

Thanks for your interest! This guide sets up the development environment in
a few minutes and describes the standards for contributions. **Please write
all code, comments, UI text and documentation in English.**

## Requirements

- Python **3.11 or 3.12** (tested versions; 3.13+ is not supported yet)
- Git; optionally Docker (for the container build test)
- For optional web-import development: Chromium via Playwright (see below)

## Development setup (automated)

```bash
git clone https://github.com/SchBenedikt/face.git
cd face
./scripts/setup.sh --dev        # .venv + runtime and test dependencies (Windows: scripts\setup.bat --dev)
./scripts/start.sh              # start the app
```

Manual equivalent:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt   # Windows: .venv\Scripts\pip …
.venv/bin/python -m playwright install chromium # web-import development only
```

Alternatively as an installable package with extras: `pip install -e ".[dev]"`
(`pyproject.toml`; keep runtime dependencies there in sync with
`requirements.txt`).

## Check before every commit

```bash
make test        # regression suite (tests/) – synthetic data, no real photos
make check       # repository artifact guard (no DBs/logs/.env in Git)
./scripts/doctor.sh --imports   # optional: verify the installation completely
```

GitHub Actions runs on push/pull-request against `main`: artifact guard +
tests on Python 3.11 and 3.12 (Ubuntu), a Docker image build with a health
smoke test, and – on a `v*` tag – publishing to GHCR/PyPI (see
[docs/RELEASING.md](docs/RELEASING.md)).

## Style & conventions

- PEP-8 oriented, clear functions; `line-length = 120` is configured in
  `pyproject.toml` (Ruff) – no strict CI gate.
- Respect the existing module/page structure (`app.py` is thin wiring,
  logic lives in `app_pages/` and core modules). Please submit large
  restructurings as separate refactoring PRs, not mixed with features.
- **Never** commit real photos, embeddings, `.env`/secrets or generated
  artifacts (the artifact guard and `.gitignore`/`.dockerignore` protect
  this; if they block you, fix the cause instead of working around them).
- Tests live in `tests/` only. Root-level legacy `test_*.py` scripts were
  removed in 1.1.0; do not add new ones.
- New user-facing flows need tests in `tests/` and a short documentation
  update (README / `docs/` / `docs/FEATURES.md` / `CHANGELOG.md`).
- Pipeline-relevant changes (detector, alignment, preprocessing, model
  contract) must bump `EMBEDDING_PIPELINE_VERSION` and respect the
  backup/re-index notes in `docs/ARCHITECTURE.md`.
- The `face_service` public API (see `face_service/__init__.py`) is stable
  from 1.0; extend it additively and cover new endpoints in
  `tests/test_face_service.py` plus `docs/SERVICE.md`.

## Pull requests

1. Branch from `main` (e.g. `feature/...`, `fix/...`).
2. Keep changes small and focused; include tests + docs/CHANGELOG.
3. `make test && make check` green locally.
4. PR description: what/why, how verified, privacy/pipeline impact.
5. After merge, `main` is published directly (maintainer).

## License of contributions

Contributions are made under the [MIT license](LICENSE). By submitting you
agree that your contributions may be published under this license.

## Reporting security issues

Please do **not** report them as public issues – see [SECURITY.md](SECURITY.md).
