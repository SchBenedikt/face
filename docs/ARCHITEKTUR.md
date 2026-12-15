# Architektur

## Laufzeit-Ablauf

```
Streamlit-Oberfläche → Bildlade- & Gesichtserkennungsmodul → ausgerichteter
Gesichtszuschnitt → Buffalo_L-Embedding → ChromaDB (Cosine-Ranking)
```

Das ist die konzeptionelle Sicht auf den Datenfluss, kein ausführbarer Code.
Der optionale Web-Import ist ein getrennter Arbeitsablauf. Die Suche läuft
ausschließlich gegen die lokale ChromaDB-Sammlung und indizierte Bildpfade.

## Kernkomponenten

- **`app.py`** – Streamlit-Einstiegspunkt, gemeinsame Authentifizierungs-
  Sperre, stabile Navigation und sitzungsweite Aktionen.
- **`app_pages/face_search.py`**, **`app_pages/search_results.py`** –
  Anfrage-Upload, Gesichtsauswahl, Suchsteuerelemente und gerankte Ergebnisse.
- **`app_pages/face_dialogs.py`**, **`app_pages/facial_analysis.py`**,
  **`app_pages/components.py`** – Gesichtsdetails, Dialoge zur
  Identitätsprüfung, optionale Attributschätzungen, gemeinsame UI-Bausteine.
- **`app_pages/face_library.py`**, **`app_pages/people.py`**,
  **`app_pages/duplicates.py`** – lokale Bibliothek, geprüfte
  Identitätengruppen, Duplikat-Bereinigung.
- **`app_pages/processing.py`**, **`app_pages/web_import.py`** – lokaler
  Bildimport, Batch-Indexierung, autorisierte Web-Importe.
- **`app_pages/settings.py`**, **`app_pages/database_statistics.py`** –
  Pipeline-Einstellungen, Datenschutz-Steuerelemente, Index-Diagnostik.
- **`face_recognition_engine.py`** – Gesichtserkennung, ausgerichtete
  Zuschnitte, Buffalo_L-Embeddings.
- **`vector_store.py`** – ChromaDB-Verwaltung und Ähnlichkeitssuche.
- **`image_quality_manager.py`** – Bildqualitätsprüfungen für Cleanup-
  Arbeitsabläufe.
- **`fast_process.py`** – Batch-Verarbeitung als Kommandozeile.
- **`scripts/bootstrap.py`** – plattformübergreifendes Setup/Start/Doctor
  (genutzt von `setup.sh|bat|ps1`, `start.*`, `doctor.*` und der
  `face-search`-Konsole aus `pyproject.toml`). Nur Standardbibliothek.
- **`face_service/`** – einbettbare Bibliothek + optionaler HTTP-Service für
  andere Anwendungen: `FaceService` (`service.py`) kapselt Engine + Store
  hinter stabilen DTOs (`models.py`, ohne Embeddings), `http_api.py` bietet
  dieselben Operationen per REST (FastAPI-Extra `service`), `__main__.py`
  startet den Service. Details: [SERVICE.md](SERVICE.md).

## Modelle und Suche

### Erkennung und Embeddings

- DeepFace-Erkennung versucht RetinaFace, MTCNN und OpenCV zuerst
  (ausgerichtete Zuschnitte für Embeddings); optionale dlib- und
  Haar-Detektoren sind Fallbacks. So bleibt der primäre Embedding-Pfad
  zwischen Maschinen mit unterschiedlichen optionalen Paketen konsistent.
- Die aktive Pipeline erzeugt pro erkanntem Gesicht ein Embedding mit dem in
  **Einstellungen** gewählten Modell (Vertrag: 512 Dimensionen,
  L2-normiert). Standard ist Buffalo_L; ArcFace ist für posenlastige
  Sammlungen verfügbar. Vektoren verschiedener Modellräume werden nie gemischt.
- Embeddings liegen in der lokalen ChromaDB-Sammlung; die Suche wandelt
  ChromaDB-Distanzen in Cosine-Ähnlichkeit um und rankt indexierte Bilder.
  Scores sind Rangsignale (als Prozent dargestellt), keine Wahrscheinlichkeiten.

### Pipeline-Versionierung und Index-Updates

Jeder Index trägt Modellfamilie/-name/-version, Detektor-Einstellungen,
Preprocessing-Version, den 512-dimensionalen L2-Vertrag und die Index-
Schema-Version. Ändert sich Erkennung, Ausrichtung oder Preprocessing,
erzeugt das eine neue Pipeline-Version (`EMBEDDING_PIPELINE_VERSION` in
`config.py`); ältere Vektoren werden aus Ähnlichkeitsergebnissen
ausgeschlossen, bis ihre Quellbilder neu verarbeitet sind (**Batch Face
Processing → Update All Images** pro Ordner).

Vor dem Speichern einer Pipeline-Änderung erstellt **Einstellungen** ein
Embedding-inhaltiges Backup und verlangt, es außerhalb des App-Datenordners
zu sichern (`FACE_DATA_DIR/pipeline_backups`). Wiederherstellung über
**Face library → Restore a portable ZIP** mit passender Pipeline. Face-IDs
leiten sich aus dem normalisierten vollen Bildpfad + Gesichtsindex ab –
Namensgleichheit in verschiedenen Ordnern/Formaten kollidiert nicht. Beim
Umzug/Umbenennen von Bildern: neuen Ort neu verarbeiten, dann
**Prune missing image records** ausführen; Personennamen werden nur bei
eindeutig passender alter/neuer Face-Box (IoU ≥ 0,35) übernommen.

Siehe [EVALUATION.md](EVALUATION.md) für die vollständigen diagnostischen
Messwerte zu Modellen, Schwellen und Vektorsuche-Laufzeit.

## Datenablage

Standard: `data/` im Projektordner (per `FACE_DATA_DIR` verschiebbar,
siehe [KONFIGURATION.md](KONFIGURATION.md)):

```
data/
  images/        importierte Bilder (managed folders)
  scraped/       per Web-Import geladene Bilder
  embeddings/    abgeleitete Dateien
  face_vectors.db  ChromaDB-Verzeichnis
  settings.json  App-Einstellungen
  pipeline_backups/  Embedding-Backups vor Pipeline-Wechsel
  duplicate_backups/ Wiederherstellungsarchive der Duplikat-Bereinigung
```

In Docker liegt derselbe Ordner auf dem Volume `face-data` (`/app/data`).
Alle erzeugten Daten sind lokal; die App sendet nichts an einen Cloud-Dienst
des Projekts. Modellpakete können beim ersten Nutzen Modelldateien laden,
der Web-Import kontaktiert die eingegebenen URLs.
