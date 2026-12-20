# Testing guide

The regression suite uses synthetic images and temporary ChromaDB collections.
It does not include personal photographs or evaluate identity accuracy on a
representative population.
Streamlit `AppTest` exercises the `app.py` entry point and its `app_pages/`
modules together, including local upload, search, settings, privacy, and
identity-review flows.

## Requirements

- Python 3.11 or 3.12
- Dependencies from `requirements.txt`
- `pytest`

## Run checks

```bash
python -m pip install -r requirements.txt pytest
python -m pytest -q tests
python .github/scripts/check_repository_artifacts.py
```

GitHub Actions runs these checks on pushes to `main` and pull requests targeting
`main`, on Ubuntu with Python 3.11 and 3.12. A separate workflow
(`.github/workflows/docker.yml`) builds the Docker image and smoke-tests its
health endpoint, and `publish.yml` publishes releases on `v*` tags (see
`docs/RELEASING.md`). The shared setup/start/doctor bootstrap
(`scripts/bootstrap.py`) is covered by `tests/test_bootstrap.py` and the
embeddable `face_service` library/HTTP API by `tests/test_face_service.py`,
both without network or installation side effects.

All tests live in `tests/`. The legacy root-level `test_*.py` scripts were
removed in 1.1.0 (they duplicated this suite and had drifted from the current
pipeline); run `python -m pytest -q tests` instead of individual files.

See [Repository hygiene](repository-hygiene.md) for the artifact guard's scope
and a coordinated history-cleanup procedure.

## Coverage

The suite covers local upload and search flows, embedding pipeline compatibility,
search ranking and thresholds, stable navigation, gallery filtering and
pagination, person-group suggestions, duplicate deletion and reconciliation,
portable archive integrity/restore, and batch updates.

The suite validates crawler authorization, URL/host policy (robots.txt rules
are ignored), DNS pinning, bounded page crawling, redirect validation,
per-host budgets, retry/backoff behavior, cancellation cleanup, and saved
source provenance, plus the OIDC/email-allowlist decision logic. A live smoke
test can be run manually against a public site. The
privacy deletion tests exercise index, source-image, derived-data, and archive removal against
temporary local stores. Large-scale face accuracy is not currently validated.
Similarity scores are ranking signals, not identity probabilities.
