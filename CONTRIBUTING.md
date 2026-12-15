# Mitwirken (Contributing)

Danke für dein Interesse! Diese Anleitung richtet die Entwicklungsumgebung in
wenigen Minuten ein und beschreibt die Standards für Beiträge.

## Voraussetzungen

- Python **3.11 oder 3.12** (getestete Versionen; 3.13+ wird noch nicht unterstützt)
- Git; optional Docker (für den Container-Build-Test)
- Für den optionalen Web-Import: Chromium via Playwright (siehe unten)

## Entwicklungs-Setup (automatisiert)

```bash
git clone https://github.com/SchBenedikt/face.git
cd face
./setup.sh --dev        # .venv + Runtime- + Test-Abhängigkeiten (Windows: setup.bat --dev)
./start.sh              # App starten
```

Manuell äquivalent:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt   # Windows: .venv\Scripts\pip …
.venv/bin/python -m playwright install chromium # nur für Web-Import-Entwicklung
```

Alternativ als installierbares Paket mit Extras: `pip install -e ".[dev]"`
(`pyproject.toml`; Runtime-Abhängigkeiten dort bitte mit `requirements.txt`
synchron halten).

## Prüfen vor jedem Commit

```bash
make test        # Regressionssuite (tests/) – synthetische Daten, keine echten Fotos
make check       # Repository-Artefaktwächter (keine DBs/Logs/.env im Git)
./doctor.sh --imports   # optional: Installation vollständig prüfen
```

GitHub Actions führt auf Push/Pull-Request gegen `main` aus: Artefaktwächter +
Tests auf Python 3.11 und 3.12 (Ubuntu) sowie einen Docker-Image-Build.

## Stil & Konventionen

- PEP-8-orientiert, klare Funktionen; `line-length = 120` ist in
  `pyproject.toml` (Ruff) konfiguriert – kein striktes CI-Gate.
- Bestehende Modul-/Seitenstruktur respektieren (`app.py` ist dünne
  Verdrahtung, Logik liegt in `app_pages/` bzw. Kernmodulen). Große Umbrüche
  bitte als Refactoring-PR getrennt von Features einreichen.
- **Nie** echte Fotos, Embeddings, `.env`/Secrets oder generierte Artefakte
  einchecken (der Artefaktwächter und `.gitignore`/`.dockerignore` schützen
  das; bei Sperrung durch sie bitte nicht umgehen, sondern Ursache beheben).
- Neue Nutzer-facing-Abläufe brauchen Tests in `tests/` und eine kurze
  Doku-Aktualisierung (README / `docs/` / `FEATURES.md` / `CHANGELOG.md`).
- Pipeline-relevante Änderungen (Detektor, Ausrichtung, Preprocessing,
  Modellvertrag) müssen `EMBEDDING_PIPELINE_VERSION` erhöhen und die
  Backup-/Reindex-Hinweise in `docs/ARCHITEKTUR.md` berücksichtigen.
- Benutzertexte der Oberfläche sind derzeit Englisch; Setup-/Installations-
  und Doku-Texte für Endnutzer:innen sind Deutsch mit englischen UI-Begriffen
  in Klammern – diese Konvention beibehalten, bis eine i18n-Schicht existiert.

## Pull Requests

1. Branch von `main` (z. B. `feature/...`, `fix/...`).
2. Änderungen klein und zielgerichtet halten; Tests + Doku/CHANGELOG mitliefern.
3. `make test && make check` lokal grün.
4. PR-Beschreibung: Was/Warum, wie geprüft, Datenschutz-/Pipeline-Auswirkungen.
5. Nach Merge wird `main` direkt per Push veröffentlicht (Maintainer).

## Lizenz der Beiträge

Beiträge stehen unter der [MIT-Lizenz](LICENSE). Mit dem Einreichen stimmst du
zu, dass deine Beiträge unter dieser Lizenz veröffentlicht werden dürfen.

## Sicherheitshinweise melden

Bitte **nicht** öffentlich als Issue melden – siehe [SECURITY.md](SECURITY.md).
