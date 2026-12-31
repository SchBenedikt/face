# Documentation index

Start here to find user, developer and technical documentation. The main
project overview is in [`README.md`](../README.md).

## Using the app

- [User guide](USER-GUIDE.md) — import, search, people, backups and deletion.
- [Installation](INSTALLATION.md) — Docker, setup scripts, manual setup and
  troubleshooting.
- [Configuration](CONFIGURATION.md) — environment variables, ports, login and
  hardware options.
- [Features and limits](FEATURES.md) — feature status and known limitations.
- [Security](../SECURITY.md) — reporting vulnerabilities and security policy.

## Integrating and operating the service

- [Service API](SERVICE.md) — Python library, HTTP endpoints and integrations.
- [HTTP API v1](API.md) — versioned REST reference, ETag/conditional requests,
  media sync and Nextcloud integration notes.
- [Architecture](ARCHITECTURE.md) — runtime flow, data layout and pipeline
  versioning.
- [Database architecture](DATABASE.md) — derived SQLite metadata index,
  FTS5 name search, consistency, rebuild and privacy deletion.
- [Project structure](PROJECT-STRUCTURE.md) — repository layout and component
  responsibilities.
- [Migration notes](MIGRATION.md) — compatibility and data migration guidance.
- [Reliability](RELIABILITY.md) — operational safeguards and recovery behavior.

## Development and maintenance

- [Contributing](../CONTRIBUTING.md) — development setup, checks and
  contribution conventions.
- [Testing guide](TESTING-GUIDE.md) — test scope and validation workflow.
- [Releasing](RELEASING.md) — publishing Docker and Python package releases.
- [Repository hygiene](repository-hygiene.md) — generated-artifact checks and
  repository maintenance cautions.
- [Roadmap](ROADMAP.md) — project status and planned work.

## Technical references and evaluation

- [Detection](DETECTION.md) — face detection policies and supported behavior.
- [Clustering](CLUSTERING.md) — identity grouping and clustering behavior.
- [Models](MODELS.md) — model selection and local model files.
- [Performance](PERFORMANCE.md) — performance considerations and measurements.
- [Evaluation](EVALUATION.md) — evaluation methods, results and limitations.
- [Benchmark reports](benchmarks/README.md) — benchmark results, charts and
  reproducibility details.
- [Release notes](releases/) — version-specific release summaries.
- [Technical reports](reports/) — detailed experiment logs and reports.