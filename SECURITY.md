# Security policy & privacy

## Reporting vulnerabilities

Please report security problems **privately**, not as a public issue:

- GitHub Private Vulnerability Reporting:
  <https://github.com/SchBenedikt/face/security/advisories/new>
- Alternatively, open a GitHub issue **without details** and ask for a
  private contact channel.

Please do not attach real photos, embeddings, backups or secrets to reports.
We aim to reply within a few days; fixes ship as commits on `main` and are
recorded in [CHANGELOG.md](CHANGELOG.md).

Security updates are provided for the current version on `main` (no
maintained old releases).

## Threat model & hardening (please read)

This app processes **biometric data** (face embeddings, photos, names) –
treat installation, backups and exports as sensitive accordingly.

- **Default: local only.** Streamlit binds to `127.0.0.1`; Docker Compose
  publishes the port exclusively as `127.0.0.1:8501`, and the published
  GHCR image is meant to be run the same way. Local mode has **no login**.
  Never bind the app to network/internet addresses without equivalent
  login/authorization protection.
- **Shared operation:** only with Streamlit OIDC (`[auth]` in the ignored
  `.streamlit/secrets.toml`, never commit or share it) plus
  `FACE_AUTH_REQUIRED=1` and an exact `FACE_ALLOWED_EMAILS` allowlist
  (fail-closed when empty) **and** TLS/a reverse proxy in front. Details:
  [docs/CONFIGURATION.md](docs/CONFIGURATION.md).
- **HTTP service:** loopback by default; non-loopback binds require a nonempty
  `FACE_SERVICE_TOKEN` (Bearer), unless explicitly opting into a trusted
  isolated network with `FACE_SERVICE_ALLOW_UNAUTHENTICATED=1`. Authentication
  precedes body parsing; public health with a token configured is redacted.
  Bounded upload sizes/concurrency and private cache controls limit exposure.
  There is no multi-tenant authorization. See [docs/SERVICE.md](docs/SERVICE.md).
- **Secrets:** `.env` and `.streamlit/secrets.toml` are excluded via
  `.gitignore`/`.dockerignore` and belong only on the server. The
  repository artifact guard blocks accidentally tracked environment files,
  DBs, logs and keys.
- **Data minimization:** only import images you are authorized to process.
  Export ZIPs can contain embeddings and original images – protect them
  like the data itself and delete when no longer needed; the app has no
  retention/expiry automation.
- **Container:** the published image runs as an unprivileged user
  (`appuser`), data lives in a named volume. Only publish ports on loopback
  as in `docker-compose.yml` / the README examples.
- **No project cloud service:** indexed images/embeddings are not sent to a
  project-operated server. Model packages/web import can cause network
  traffic on first use or at your request – check third-party terms.

## Known limitations

- The app contains no consent verification, legal-compliance checks or
  fairness/bias evaluation; responsibility lies with the users.
- Scores are ranking signals, not identity proofs – no use for high-stakes
  decisions.
- The app searches only the locally indexed collection, not the web.

## Dependency security

The 0.2.0 dependency audit has nine unfixed, narrowly reviewed advisories;
see the [verification report](docs/reports/FACE_0.2.0_INFRASTRUCTURE_REPORT.md)
for exact versions, identifiers, exposure limits and expiry. A passing
exception-aware audit is not proof of vulnerability-free operation.
