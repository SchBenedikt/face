# Releasing – publishing the Docker image and the Python package

Releases are published automatically by GitHub Actions
(`.github/workflows/publish.yml`) when a `v*` tag is pushed – e.g. `v1.2.0`.
The workflow also verifies that the tag matches the package version and
runs `twine check` on the built distributions before uploading.

> **Why `smart-face-recognition`?** The plain names `face-search` and
> `face-recognition` on PyPI already belong to other projects
> (`emingenc/face-search` and `ageitgey/face-recognition`), so this
> distribution cannot be published under them. The earlier name
> `face-search-local` was also never published to PyPI (the owner had no
> PyPI account at the time), so it was renamed before the first upload.
> `smart-face-recognition` was verified free on PyPI.

1. **Docker → GHCR:** builds the image (linux/amd64 + linux/arm64) and
   pushes it to `ghcr.io/schbenedikt/face` with the semver and commit SHA tags. Only the highest stable numeric release
   receives `latest`; a lower 0.2.0 tag must not replace the existing 1.9.x
   image. The workflow validates matching package/tag version, tests and audits,
   and configures build provenance and SBOM. No release has been created merely
   by editing the workflow. Users can then run:
   ```bash
   docker pull ghcr.io/schbenedikt/face:latest
   docker run --rm -p 127.0.0.1:8501:8501 -v face-data:/app/data ghcr.io/schbenedikt/face:latest
   ```
   Authentication uses the workflow's `GITHUB_TOKEN` (`packages: write`);
   the package appears under the repository's packages. After the first
   publish, set the package visibility/access as desired in the package
   settings (link it to this repository if prompted).
2. **Python package → PyPI:** builds wheel + sdist (`python -m build`) and
   uploads them via PyPI **trusted publishing** (OIDC, no stored token).
3. **GitHub Release:** creates a release for the tag with the changelog
   notes and attaches the wheel/sdist as assets.

## One-time PyPI setup (owner, a few minutes)

Trusted publishing must be configured once on PyPI, otherwise step 2 fails
(steps 1 and 3 still succeed):

1. On <https://pypi.org>, register a **pending publisher** for the new
   project name (PyPI: *Your projects → Add a pending publisher*) – the
   first successful upload then creates the project `smart-face-recognition`
   automatically. (These are exactly the OIDC claim values the workflow
   presents: `repo:SchBenedikt/face:environment:pypi`.)
2. Under *Publishing* → *Add a trusted publisher*, enter:
   - PyPI project name: `smart-face-recognition`
   - Owner: `SchBenedikt`
   - Repository name: `face`
   - Workflow name: `publish.yml`
   - Environment name: `pypi` (the workflow uses the `pypi` GitHub
     Environment; configure it under repo *Settings → Environments* if the
     project wants protection rules)
3. Until this is configured, users can install the exact same code from the
   GitHub release assets or directly from Git:
   `pip install "smart-face-recognition @ git+https://github.com/SchBenedikt/face@v1.2.0"`.

## Cutting a release (checklist)

1. Bump the version in **all three** places (tests enforce they match):
   `pyproject.toml` (`[project] version`), `scripts/bootstrap.py`
   (`APP_VERSION`), `face_service/__init__.py` (`__version__`).
2. Add a `CHANGELOG.md` section for the new version.
3. Run `make test && make check` locally; `docker build -t face-search:local .`
   if the Dockerfile changed.
4. Commit, push to `main`, then tag and push the tag:
   ```bash
   git tag v1.1.1
   git push origin v1.1.1
   ```
5. Watch the *Publish* workflow run; verify the GHCR image tags, the PyPI
   project and the GitHub release afterwards. If the PyPI trusted publisher
   is not configured yet, complete the one-time setup above and re-run the
   failed job (*Re-run jobs* in the Actions UI).
