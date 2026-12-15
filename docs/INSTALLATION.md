# Installation – alle Wege

Face Search läuft vollständig lokal. Drei Wege führen zum Ziel; für die
meisten Menschen ist **Weg A (Docker)** oder **Weg B (Setup-Skript)** der
richtige. Alle Wege erzeugen dieselbe App mit demselben Datenordner-Konzept.

## Voraussetzungen

| | Benötigt wird |
| --- | --- |
| **Weg A: Docker** | Docker Desktop (Windows/macOS) bzw. Docker Engine + Compose-Plugin (Linux), ca. 2–3 GB freien Speicherplatz für Image und Modelldateien beim ersten Start |
| **Weg B: Setup-Skript** | Python **3.11 oder 3.12** (das Skript findet und prüft es automatisch), Internetverbindung nur für die einmalige Installation |
| **Weg C: Manuell** | Python 3.11/3.12, Kommandozeilen-Kenntnisse (für Entwickler:innen) |

Hardware: 8 GB RAM werden für kleine Sammlungen empfohlen; größere
Sammlungen und das Laden der Modelle brauchen mehr. CPU wird unterstützt.
Ein GPU-Backend ist optional und erfordert separat installierte
DeepFace-Extras (siehe [KONFIGURATION.md](KONFIGURATION.md)).

> **Wichtig:** Python 3.13/3.14 wird derzeit **nicht** unterstützt (getestete
> Versionen: 3.11 und 3.12). Falls dein System nur eine neuere Version hat:
> Python 3.12 zusätzlich installieren – die Setup-Skripte erkennen automatisch
> die passende Version (`python3.12`, `py -3.12`).

---

## Weg A: Docker (empfohlen für Einsteiger:innen)

Kein Python nötig, ein Befehl:

```bash
# Repository herunterladen (GitHub: "Code → Download ZIP", entzippen)
cd face

docker compose up --build
```

Danach im Browser öffnen: **http://127.0.0.1:8501**

- Beenden: `Ctrl+C`, dann `docker compose down` (Daten bleiben im
  Docker-Volume `face-data` erhalten).
- Aktualisieren: `git pull` (bzw. neue ZIP-Version) und erneut
  `docker compose up --build`.
- Ohne Compose: `docker build -t face-search:local .` und danach
  `docker run --rm -p 127.0.0.1:8501:8501 -v face-data:/app/data face-search:local`.
- Der Port wird absichtlich **nur an 127.0.0.1** gebunden – nur dieser
  Computer kann auf die App zugreifen. Details: [SECURITY.md](../SECURITY.md).

Der erste Start dauert länger (Image bauen, Abhängigkeiten und Chromium,
ggf. Modellgewichte). Spätere Starts sind schnell.

**HTTP-Service statt UI?** Mit `docker compose --profile api up face-service`
startet statt der Oberfläche die REST-API für andere Anwendungen (Port
127.0.0.1:8000, gleiches Daten-Volume) – Anmeldung, Endpunkte und der
Hinweis „UI und Service nicht gleichzeitig auf denselben Index“ stehen in
[SERVICE.md](SERVICE.md).

## Weg B: Setup-Skript (automatisiert, ohne Docker)

Das Skript prüft die Python-Version, erstellt eine virtuelle Umgebung
(`.venv/`), installiert alle Abhängigkeiten, erstellt die Datenordner und
eine `.env` aus der Vorlage. Es kann beliebig oft ausgeführt werden –
nichts wird überschrieben oder gelöscht.

### Linux / macOS

```bash
./setup.sh            # Einrichtung
./start.sh            # Starten (richtet beim ersten Mal automatisch alles ein)
./doctor.sh           # optional: Systemprüfung mit verständlichen Meldungen
```

Varianten: `./setup.sh --dev` (zusätzlich pytest für Entwickler:innen),
`./setup.sh --no-browser` (Chromium für den Web-Import nicht installieren –
schneller/platzsparender, manche Seiten brauchen dann den Browser nicht).

### Windows

Doppelklick auf `setup.bat`, danach Doppelklick auf `start.bat` – oder in
PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
powershell -ExecutionPolicy Bypass -File .\start.ps1
.\doctor.ps1          # optional: Systemprüfung
```

Bei der Python-Installation „Add python.exe to PATH“ ankreuzen.
PowerShell-Alternative ohne Skript-Ausführungsrichtlinie: `setup.bat`.

### Was das Setup tut (und nicht tut)

- ✅ Erstellt/aktualisiert nur `.venv/`, `data/images|embeddings|scraped/`
  und ggf. `.env` (nie eine vorhandene `.env` überschreiben).
- ✅ Installiert `requirements.txt` (+ Chromium via Playwright, außer
  `--no-browser`).
- ❌ Löscht nichts, installiert keine Systempakete, braucht kein `sudo`
  (außer evtl. für Playwright-Systembibliotheken auf Linux – dann weist die
  App verständlich darauf hin; die App selbst läuft auch ohne Browser).
- ❌ Eine vorhandene `.venv` mit falscher Python-Version wird **nicht**
  automatisch gelöscht: Das Skript meldet den Fehler und erklärt, ihn manuell
  umzubenennen/löschen (`data/` bleibt dabei erhalten).

## Weg C: Manuell (Entwickler:innen)

Siehe [CONTRIBUTING.md](../CONTRIBUTING.md): `python3.12 -m venv .venv`,
`pip install -r requirements.txt` (oder `pip install -e ".[dev]"` dank
`pyproject.toml`), optional `python -m playwright install chromium`,
`streamlit run app.py`.

## Nach der Installation: erster Start

1. App öffnen (http://127.0.0.1:8501) – leerer Zustand führt direkt zu
   **Import images**.
2. Eigene Fotos importieren, Verarbeitung abwarten (Bild- und Gesichterzahl
   werden gemeldet), dann **Face search** öffnen.
3. Beim ersten Nutzen einer Gesichtserkennung werden Modellgewichte geladen
   (einmalig, Internet nötig) – das kann einen Moment dauern.
4. Schritt-für-Schritt: [BENUTZERANLEITUNG.md](BENUTZERANLEITUNG.md).

## Fehlerbehebung

| Meldung / Problem | Lösung |
| --- | --- |
| „Kein unterstütztes Python gefunden“ | Python **3.11 oder 3.12** von python.org installieren (3.13/3.14 werden noch nicht unterstützt) und Setup erneut ausführen. |
| „Bestehende .venv nutzt Python X“ | `.venv` umbenennen oder löschen und Setup erneut ausführen. `data/` (deine Bilder/Index) bleibt unberührt. |
| Port 8501 belegt | Läuft die App schon? Dann Browser auf http://127.0.0.1:8501 öffnen. Sonst: `./start.sh --port 8502` (analog `start.bat --port 8502`). |
| `doctor.sh` zeigt FAIL/ fehlende Pakete | Setup erneut ausführen (`./setup.sh`); danach `./doctor.sh --imports` zur Kontrolle. |
| Web-Import funktioniert nicht / Chromium-Fehler | `./setup.sh` ohne `--no-browser` ausführen oder manuell: `.venv/bin/python -m playwright install chromium` (Windows: `.venv\Scripts\python -m playwright install chromium`). Die App läuft auch ohne Chromium; manche Seiten brauchen ihn. |
| Docker baut Image nicht / kein Netz | Docker Desktop starten bzw. Internetverbindung prüfen; erneut `docker compose up --build`. |
| „Database unavailable“ / Index-Fehler | `./doctor.sh` ausführen, Datenordner-Schreibrechte prüfen; Index ggf. in der App unter **Batch processing** neu aufbauen (siehe Benutzeranleitung). |
| App startet, Suche leer | Noch keine Bilder indiziert: **Import images** → Verarbeitung → **Face search**. |

Kein Erfolg? [Issue erstellen](https://github.com/SchBenedikt/face/issues) –
bitte die Ausgabe von `./doctor.sh` (ohne private Daten) anhängen.
