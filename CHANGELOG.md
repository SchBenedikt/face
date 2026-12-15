# Changelog

Alle nennenswerten Änderungen werden hier dokumentiert.
Format: [Keep a Changelog](https://keepachangelog.com/de/1.1.0/);
Versionierung: [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] – 2026-12-15

### Hinzugefügt (Added)

- **Automatisiertes Setup & Start für alle Plattformen:** `setup.sh`/
  `start.sh`/`doctor.sh` (Linux/macOS), `setup.bat`/`start.bat`/`doctor.bat`
  und `setup.ps1`/`start.ps1`/`doctor.ps1` (Windows) auf Basis des
  plattformübergreifenden, nur-Standardbibliothek-Moduls
  `scripts/bootstrap.py` – prüft Python 3.11/3.12, erstellt `.venv`,
  installiert Abhängigkeiten (optional Chromium/`--dev`), legt Datenordner
  und `.env` an, ist idempotent und startet die App bei Bedarf direkt.
  Erreichbar auch als installierte Konsole `face-search setup|start|doctor`.
- **`doctor`-Systemprüfung** (`./doctor.sh`): verständliche
  PASS/WARN/FAIL-Meldungen zu Python-Version, `.venv`, Streamlit,
  Datenverzeichnis, optional Importen (`--imports`) und Port (`--check-port`).
- **Docker:** `Dockerfile` (Python 3.12-slim, unprivilegierter Nutzer,
  Healthcheck) + `docker-compose.yml` (Port nur auf `127.0.0.1:8501`, Volume
  `face-data`) + `.dockerignore`. CI baut das Image automatisch.
- **Professionelle Dokumentation (Deutsch):** neues `README.md` mit
  1-Befehl-Schnellstart, `docs/INSTALLATION.md` (alle Installationswege +
  Fehlerbehebungstabelle), `docs/BENUTZERANLEITUNG.md` (Schritt für
  Schritt), `docs/KONFIGURATION.md`, `docs/ARCHITEKTUR.md`,
  `docs/EVALUATION.md` (Messwerte aus dem früheren README).
- **Projekt-Metadaten:** `pyproject.toml` (Version 1.0.0, Abhängigkeiten,
  pytest-/Ruff-Konfiguration, Paketlisten), `requirements-dev.txt`,
  `CONTRIBUTING.md`, `SECURITY.md` (privates Meldeverfahren, Härtung),
  `MIT-Lizenz` (`LICENSE`), diese `CHANGELOG.md`.
- **Makefile-Ziele:** `setup`, `doctor`, `docker-build`, `docker-up`,
  `docker-down` (neben `run`, `test`, `check`).
- **Tests:** `tests/test_bootstrap.py` (Versions-/Interpretererkennung,
  Datenordner, `.env`-Schutz, Versionsgleichstand pyproject↔Bootstrap,
  Wrapper-/Docker-Dateien).
- **CI:** Docker-Image-Build-Workflow; Bootstrap des Artefaktwächters bleibt.

- **Einbettbare Bibliothek + HTTP-Service für andere Anwendungen:**
  Neues Paket `face_service` (`FaceService` mit `index_image(s|_directory|_bytes)`,
  `search_by_image|_embedding`, `similar_to_face`, `detect_faces`,
  `get_face/list_faces`, `assign_name/remove_name/delete_face`, `stats/health`;
  `FaceServiceConfig` mit getunten Buffalo_L-Defaults, stabile DTOs in
  `models.py`, Fehlerhierarchie in `errors.py`). Embeddings werden nie
  zurückgegeben. Optionaler FastAPI-Service (`face-search-service`,
  `python -m face_service`, OpenAPI unter `/docs`, Bearer-Token via
  `FACE_SERVICE_TOKEN`, Endpunkte unter `docs/SERVICE.md`), Docker-Compose-
  Profil `api`, Beispiele unter `examples/` und Tests in
  `tests/test_face_service.py`. Paket-Extra `service` in `pyproject.toml`.
  Der Service umfasst auch für Foto-Apps typische Operationen: Personen-
  verzeichnis (`list_persons/get_person/faces_of_person`), Suche per Name,
  kandidatenähnliche unzugeordnete Gesichter pro Person
  (`candidates_for_person`), Gruppierung unbenannter Gesichter zu Clustern
  mit stabiler ID (`suggest_face_groups/cluster_unnamed_faces`, HTTP
  `GET /faces/groups`), zustandsloses Embedding-Clustering
  (`cluster_embeddings`, HTTP `POST /cluster/embeddings`), Mehrbild-Suche
  (`search_by_images`, HTTP `POST /search/images`) und sortierbare
  Gesichtslisten (`list_faces(sort_by=…)`, HTTP-Query `sort_by/descending`).

### Geändert (Changed)

- `README.md` komplett neu strukturiert (deutsch, für die breite Masse):
  Schnellstart zuerst, technische Details in `docs/` ausgelagert.
- `.env.example` dokumentiert jetzt alle unterstützten Variablen
  (`FACE_DATA_DIR`, `FACE_FORCE_CPU`, Schwellen, OIDC-Login-Variablen).
- `.gitignore`: Paket-/Build-Artefakte und lokale Tool-Verzeichnisse
  ausgeschlossen.

### Behoben / geklärt (Fixed)

- Roadmap-Punkt „Docker containerization“ ist umgesetzt; Lizenzstatus von
  „keine Lizenz“ auf MIT geklärt (siehe `LICENSE`).

[1.0.0]: https://github.com/SchBenedikt/face/releases/tag/v1.0.0
