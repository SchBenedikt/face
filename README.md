# 🔍 Face Search – Gesichtersuche in deinen eigenen Fotos (lokal)

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.49%2B-red.svg)
![Lizenz](https://img.shields.io/badge/Lizenz-MIT-green.svg)
[![CI](https://github.com/SchBenedikt/face/actions/workflows/ci.yml/badge.svg)](https://github.com/SchBenedikt/face/actions/workflows/ci.yml)

**Finde Personen in deiner eigenen Fotosammlung wieder – komplett lokal auf
deinem Gerät, ohne Cloud und ohne ein Konto.**

[⚡ Schnellstart](#-schnellstart-in-1-minute) •
[📖 Benutzeranleitung](docs/BENUTZERANLEITUNG.md) •
[🛠️ Installation](docs/INSTALLATION.md) •
[🔐 Sicherheit](SECURITY.md) •
[🧑‍💻 Mitwirken](CONTRIBUTING.md)

</div>

> **Was ist das?** Du importierst Fotos, die du verarbeiten darfst. Die App
> erkennt Gesichter, indexiert sie lokal und beantwortet: *„Auf welchen
> meiner Fotos kommt diese Person vor?“* – mit einer gerankten Trefferliste,
> die du selbst prüfst. Sie durchsucht **nicht** das Internet und sie liefert
> **keinen Identitätsbeweis**: ähnliche Gesichter können falsch positiv sein.
> Technische Messwerte stehen in [docs/EVALUATION.md](docs/EVALUATION.md).

![Face Search mit leerer lokaler Datenbank](docs/screenshots/first-run-empty-library.png)

![Setup- und Laufzeitdiagnose](docs/screenshots/settings-diagnostics.png)

## ⚡ Schnellstart (in 1 Minute)

**Weg A – Docker (kein Python nötig):**

```bash
git clone https://github.com/SchBenedikt/face.git
cd face
docker compose up --build
```

**Weg B – Setup-Skript (automatisch, ohne Docker):**

```bash
# Linux / macOS oder PowerShell (Windows):
./setup.sh && ./start.sh          # Windows sonst: setup.bat, dann start.bat
```

Dann im Browser öffnen: **http://127.0.0.1:8501**

Das war's: Verarbeitung lädt einmalig Abhängigkeiten/Modellgewichte (Internet
nötig), danach läuft alles lokal. Importiere erste Bilder über
**Import images**, warte die Verarbeitung ab und durchsuche sie unter
**Face search**. Schritt für Schritt:
[Benutzeranleitung](docs/BENUTZERANLEITUNG.md) ·
Alle Installationswege & Fehlerbehebung: [docs/INSTALLATION.md](docs/INSTALLATION.md).

> Systemprüfung jederzeit: `./doctor.sh` (Windows: `doctor.bat`) – prüft
> Python-Version, Umgebung und Datenordner und erklärt Probleme verständlich.

## ✨ Was die App kann

- **Gesichtersuche** mit Buffalo_L-Embeddings (RetinaFace-first, ausgerichtete
  Zuschnitte), Cosine-Ranking und einstellbarer Schwelle
  (Presets: Balanced / High Precision / High Recall; Standard 0,40)
- **Bilder importieren & indizieren** – lokal per Upload/Ordner oder per
  autorisiertem Web-Import (mit Berechtigungsbestätigung, `robots.txt`,
  Host-Limits und Herkunftsnachweis pro Bild)
- **Personen verwalten** – Namen vergeben, ähnliche unbenannte Gesichter als
  geprüfte Gruppen-Vorschläge übernehmen (nie automatische Zuordnung ohne Review)
- **Bibliothek & Organisation** – durchsuchen, filtern, CSV/ZIP-Export und
  -wiederherstellung, Duplikat-Erkennung mit Vorschauliste und
  Wiederherstellungs-Archiv
- **Backups & Migration** – versionierte portable ZIPs (Bilder und Embeddings
  sind Opt-ins; Embeddings sind für eine durchsuchbare Wiederherstellung nötig)
- **Datenschutz-Steuerung** – lokalen Index und abgeleitete Daten in den
  Einstellungen dauerhaft löschen (Quellbilder nur auf ausdrückliche Wahl)
- **Optionale Analyse** – Alters-/Geschlechts-/Emotions-/Ethnizitäts-**Schätzungen**
  (experimentell, können falsch sein)

## 🚀 So läuft dein erster Start

1. **Import images** – eigene Bilder hochladen oder Ordner wählen.
2. **Batch processing** – Verarbeitung abwarten (die App meldet Bilder/Gesichter).
3. **Face search** – ein Anfrage-Bild mit Gesicht hochladen, Treffer prüfen.
4. **Review groups → People** – Namen vergeben und Vorschläge bestätigen.

Ausführlich mit allen Funktionen, Modellwechsel und Löschrechten:
[docs/BENUTZERANLEITUNG.md](docs/BENUTZERANLEITUNG.md).

## 🔌 Für andere Apps: Bibliothek & HTTP-Service

Die getunte Pipeline (Buffalo_L, Schwelle 0,40, Pipeline-Versionierung) steckt
auch als **wiederverwendbarer Baustein** in diesem Projekt – andere Apps
müssen kein Gesichtserkennungs-Modell selbst feintunen. Wie bei
Immich/Nextcloud Recognize läuft die „Intelligenz“ zentral, deine Anwendung
ruft sie nur auf:

```python
from face_service import FaceService

faces = FaceService()
faces.index_directory("urlaubsfotos")
hits = faces.search_by_image("portrait.jpg", limit=5)  # ranked, ohne Embeddings
groups = faces.suggest_face_groups(limit=20)           # unbenannte Gesichter clustern
persons = faces.list_persons()                         # Personenverzeichnis + Suche per Name
```

Oder als **HTTP-Service** für beliebige Sprachen:
`face-search-service --port 8000` (Docker: `docker compose --profile api up face-service`).
Beispiele, Endpunkte & Sicherheit: [docs/SERVICE.md](docs/SERVICE.md) ·
[`examples/embed_in_your_app.py`](examples/embed_in_your_app.py) ·
[`examples/http_client.py`](examples/http_client.py).

## 🔐 Datenschutz & Sicherheit (wichtig!)

Gesichter und die daraus berechneten Embeddings gelten als **biometrische
Daten**. Deshalb:

- Die App läuft standardmäßig **nur auf diesem Computer**
  (`127.0.0.1`) – lokal ohne Login, per Docker ebenfalls nur an Loopback gebunden.
- **Niemals** ohne Login-Schutz ins Internet stellen. Für gemeinsam genutzte
  Server: Streamlit-OIDC + E-Mail-Allowlist (`FACE_AUTH_REQUIRED`,
  `FACE_ALLOWED_EMAILS`) plus TLS – Anleitung in
  [docs/KONFIGURATION.md](docs/KONFIGURATION.md) und [SECURITY.md](SECURITY.md).
- Verarbeite nur Bilder, zu deren Nutzung du berechtigt bist; die App kann
  Einwilligungen nicht prüfen. Suche nur in deiner lokal indexierten
  Sammlung, nicht im Web.
- Einstellungen/Backups können sensible Embeddings enthalten – wie Passwörter
  behandeln, nicht teilen und bei Nichtgebrauch löschen.
- Scores sind Rangsignale, keine Wahrscheinlichkeiten und kein Identitätsnachweis.
  Keine Verwendung für Entscheidungen mit hoher Tragweite.

## 🖥️ Systemvoraussetzungen

Python **3.11 oder 3.12** (Setup-Skripte prüfen und finden die passende
Version automatisch; 3.13+ wird derzeit nicht unterstützt) **oder** Docker.
8 GB RAM für kleine Sammlungen empfohlen; CPU genügt, GPU ist optional.
Details und alle Installationswege: [docs/INSTALLATION.md](docs/INSTALLATION.md).

## ⚙️ Konfiguration (optional)

Funktioniert ohne Konfiguration. Wichtigste Schalter in `.env`
(Vorlage `.env.example`, wird vom Setup kopiert):

| Variable | Standard | Zweck |
| --- | --- | --- |
| `FACE_DATA_DIR` | `./data` | Wo Index, Bilder, Backups liegen |
| `FACE_FORCE_CPU` | aus | `1` = nur CPU statt GPU-Backend |
| `FACE_AUTH_REQUIRED` / `FACE_ALLOWED_EMAILS` | aus/leer | Login-Zwang für Server (siehe oben) |

Alle Variablen, Schwellen sowie Port-Änderung (`./start.sh --port 8502`):
[docs/KONFIGURATION.md](docs/KONFIGURATION.md).

## 🧑‍💻 Für Entwickler:innen

```bash
./setup.sh --dev      # .venv + Runtime- und Test-Abhängigkeiten
make test             # Regressionssuite (tests/)
make check            # Artefaktwächter (keine privaten/generierten Dateien im Git)
make run              # App starten (bzw. ./start.sh)
```

Oder `pip install -e ".[dev]"` (siehe `pyproject.toml`). CI läuft auf
Python 3.11/3.12 plus Docker-Build. Details:
[CONTRIBUTING.md](CONTRIBUTING.md) · [TESTING_GUIDE.md](TESTING_GUIDE.md) ·
Architektur: [docs/ARCHITEKTUR.md](docs/ARCHITEKTUR.md) ·
Funktionsmatrix: [FEATURES.md](FEATURES.md).

## 📚 Dokumentation

| Dokument | Inhalt |
| --- | --- |
| [docs/INSTALLATION.md](docs/INSTALLATION.md) | Alle Installationswege (Docker/Skript/manuell), Fehlerbehebung |
| [docs/BENUTZERANLEITUNG.md](docs/BENUTZERANLEITUNG.md) | Schritt-für-Schritt für Anwender:innen: Import, Suche, Personen, Backups, Löschen |
| [docs/KONFIGURATION.md](docs/KONFIGURATION.md) | Umgebungsvariablen, Port, OIDC-Login, Hardware |
| [docs/SERVICE.md](docs/SERVICE.md) | Bibliothek (`face_service`) & HTTP-service für andere Anwendungen, inkl. Beispiele |
| [docs/ARCHITEKTUR.md](docs/ARCHITEKTUR.md) | Aufbau, Modelle/Pipeline-Versionierung, Datenablage |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Messwerte zu Modellen, Schwellen und Vektorsuche |
| [FEATURES.md](FEATURES.md) | Funktionsstatus & Grenzen im Detail |
| [TESTING_GUIDE.md](TESTING_GUIDE.md) | Testumfang und CI |
| [CONTRIBUTING.md](CONTRIBUTING.md) / [SECURITY.md](SECURITY.md) | Mitwirken / Schwachstellen melden |
| [CHANGELOG.md](CHANGELOG.md) | Was sich in welcher Version geändert hat |

## 🗺️ Roadmap

Erledigt: Docker-Containerisierung (v1.0.0). Offen (geplant, nicht enthalten):
Live-Kamera-Modus, mobile Begleit-Apps, REST-API, mehrsprachige Oberfläche.

## 📄 Lizenz & Danksagung

MIT-Lizenz – Details in [LICENSE](LICENSE). Die App selbst ist Open Source;
fremde Datensätze/Webseiten und Modellbedingungen unterliegen ihren eigenen
Bedingungen. Dank an die Open-Source-Projekte
[DeepFace](https://github.com/serengil/deepface),
[Streamlit](https://streamlit.io/), [ChromaDB](https://www.trychroma.com/)
und [OpenCV](https://opencv.org/) – sowie an alle
[Beitragenden](https://github.com/SchBenedikt/face/graphs/contributors).

**⭐ Wenn dir das Projekt hilft, gib ihm gern einen Stern!**

[🔝 Nach oben](#-face-search--gesichtersuche-in-deinen-eigenen-fotos-lokal)
