# Für andere Anwendungen: Bibliothek & HTTP-Service

Face Search ist nicht nur eine eigenständige App (wie z. B. eine Foto-App mit
Gesichtersuche), sondern auch ein **wiederverwendbarer Baustein** – ähnlich
dem Prinzip hinter Immich (zentraler ML-Service) oder Nextcloud Recognize
(Gesichtserkennung als Dienst für die umgebende Anwendung):

- Die **getunte Pipeline läuft einmal zentral**: Buffalo_L-Embeddings,
  RetinaFace-first-Erkennung, ausgerichtete Zuschnitte, Preprocessing,
  Pipeline-Versionierung und der kalibrierte Start-Schwellwert (0,40) sind
  im Projekt bereits abgestimmt und evaluiert (siehe
  [EVALUATION.md](EVALUATION.md)).
- Darauf aufbauend liefert der Service, was Foto-Apps typischerweise
  brauchen: **Suche per Beispielbild(er)/Name, Personen-Verzeichnisse,
  Gruppierung unbenannter Gesichter zu Clustern (Vorschläge zur Prüfung,
  wie die Timeline-Gruppierung einer Foto-App), Kandidaten für eine Person
  und sortierbare Listen** (nach Zeit/Pfad/Name).
- Deine Anwendung muss **kein eigenes Modell feintunen**, keine Gewichte
  pflegen und keine Vektorindexierung selbst bauen. Sie ruft nur wenige
  stabile Funktionen auf.
- Zwei Integrationswege stehen zur Wahl: **Python-Bibliothek** (in-process)
  oder **HTTP-Service** (jede Sprache/Stack, separater Prozess/Container).

## Weg 1: Python-Bibliothek (`face_service`)

Installation wie die App (Setup-Skript bzw. `pip install -e .` aus dem
Checkout; Runtime-Abhängigkeiten über `requirements.txt`). Beispiel:

```python
from face_service import FaceService

faces = FaceService()                    # getunte Defaults, Index in ./data
faces.index_directory("urlaubsfotos")    # einmalig pro Ordner (idempotent)
faces.index_image("einzelnes.jpg")       # oder einzelne Datei

hits = faces.search_by_image("portrait.jpg", limit=5)
for hit in hits:
    print(hit.score, hit.person_name, hit.image_path, hit.face_id)

faces.assign_name(hits[0].face_id, "Ada Lovelace")   # optional, mit Review
print(faces.health())                    # Status, Modell, Index-Zähler

# Gruppierung / Erkennung über Beispielbilder:
for cluster in faces.suggest_face_groups(limit=20):  # unbenannte Gesichter clustern
    print(cluster.cluster_id, cluster.size, cluster.suggested_person_name)
more = faces.search_by_images(["portrait1.jpg", "portrait2.jpg"], limit=10)
person_hits = faces.search_by_name("ada")
```

Vollständiges, lauffähiges Beispiel:
[`examples/embed_in_your_app.py`](../examples/embed_in_your_app.py).

### API-Übersicht (stabil ab 1.0, siehe `face_service/__init__.py`)

| Aufruf | Zweck |
| --- | --- |
| `FaceService(config=None, engine=None, store=None)` | Erstellen (Engine/Store sind injizierbar/testbar) |
| `FaceService.from_env()` | Aus `$FACE_DATA_DIR` konfiguriert |
| `index_image(path)` / `index_images(paths)` / `index_directory(dir, recursive=True)` | Bilder indizieren → `IndexResult` pro Bild |
| `index_image_bytes(bytes, filename)` | Upload-bytes indizieren (inhaltsadressiert unter `data/images/uploads/`) |
| `search_by_image(source, face_index=0, limit=None, min_similarity=None)` | Suche per Bild (Pfad, Bytes oder Array) → `list[SearchHit]` |
| `search_by_images(sources, ...)` | Mehrere Referenzbilder → eine gemergte Trefferliste (max. Score) |
| `search_by_embedding(embedding, ...)` | Suche per Vektor der gebündelten Pipeline |
| `similar_to_face(face_id, ...)` | Ähnliche Gesichter zu einem indexierten Gesicht |
| `detect_faces(source)` | Nur Boxen erkennen (ohne Index/Suche) |
| `get_face(face_id)` / `list_faces(limit, offset, sort_by=None, descending=False)` | Metadaten lesen (ohne Embeddings!), optional sortiert (`added_at`/`image_path`/`person_name`/`face_id`) |
| `list_persons()` / `get_person(person_id)` / `faces_of_person(person_id)` | Personenverzeichnis und ihre Gesichter |
| `search_by_name(query)` | Gesichter per (Teil-)Name der zugewiesenen Person |
| `candidates_for_person(person_id, ...)` | Noch unzugeordnete Gesichter, die dieser Person ähneln (Review-Kandidaten) |
| `suggest_face_groups(threshold=None, min_size=2, limit=None)` / `cluster_unnamed_faces(...)` | Unbenannte Gesichter zu Clustern gruppieren (`FaceCluster` mit stabiler ID, Größen/Similaritäten, Personen-Vorschlag) — nie automatisch zuweisen |
| `FaceService.cluster_embeddings(embeddings, threshold=0.35)` | Zustandsloses Clustering beliebiger Embedding-Vektoren (greedy Centroid, pure Python) |
| `assign_name(face_id, full_name, actor=...)` / `remove_name(...)` / `delete_face(face_id)` | Pflege |
| `stats()` / `health()` | Zähler bzw. Bereitschaft + Pipeline-Kompatibilität |

Konfiguration über `FaceServiceConfig` (Kurzform):

```python
FaceServiceConfig(
    data_dir=Path("/srv/face-data"),   # Standard: $FACE_DATA_DIR oder ./data
    similarity_threshold=0.40,          # kalibrierter Buffalo_L-Startwert
    default_limit=10,
    max_image_bytes=25 * 1024 * 1024,
)
```

Wichtig für Integratoren:

- **Embeddings werden nie zurückgegeben** (biometrische Daten, Minimierung).
  Ergebnisse enthalten Face-ID, Bildpfad, Box, optionalen Namen und Score.
- Scores sind **Cosine-Ähnlichkeiten** (Ranking), keine Wahrscheinlichkeiten
  und kein Identitätsbeweis – deine Anwendung entscheidet, was ein Treffer
  bedeutet, und sollte ihn anzeigen/prüfen lassen.
- Modellwahl (Buffalo_L Standard, ArcFace optional) folgt den App-
  Einstellungen (`settings.json` im Datenverzeichnis). Nach einem Wechsel
  müssen betroffene Ordner neu indiziert werden (`health().reindex_required`
  meldet das; die App führt mit Backup durchs Verfahren).
- Die eingebettete ChromaDB ist ein lokaler Store: **ein Prozess pro
  Datenverzeichnis**. UI und HTTP-Service nicht gleichzeitig auf denselben
  Index zeigen lassen.

## Weg 2: HTTP-Service (für Apps in beliebigen Sprachen)

```bash
pip install "face-search[service]"     # FastAPI + Uvicorn + python-multipart
face-search-service --port 8000        # Standard-Bind: 127.0.0.1 (nur lokal!)
# oder: python -m face_service serve --port 8000
# oder per Docker:
docker compose --profile api up face-service
```

Danach: OpenAPI-Doku unter `http://127.0.0.1:8000/docs`, Beispiel-Client
[`examples/http_client.py`](../examples/http_client.py) (nur Standardbibliothek).

### Endpunkte

| Methode & Pfad | Eingabe | Ausgabe |
| --- | --- | --- |
| `GET /health` | – | `{ok, faces, images, model, pipeline_version, reindex_required}` |
| `GET /stats` | – | Sammlungsstatistik |
| `POST /index/images` | JSON `{"paths": ["…"]}` | `{"results": [IndexResult, …]}` |
| `POST /index/image` | multipart `file` | `IndexResult` (fehler pro Bild statt Abbruch) |
| `POST /search/image` | multipart `file`, Felder `face_index`, `limit`, `min_similarity` | `{"hits": [SearchHit, …]}` (422 ohne Gesicht) |
| `POST /search/images` | multipart mehrere `files` (+ Felder wie oben) | gemergte `{"hits": […]}` |
| `POST /search/embedding` | JSON `{"embedding": [0.1, …], "limit": 5}` | `{"hits": […]}` |
| `GET /search/name?q=ada` | Query `q` | `{"faces": […]}` |
| `GET /persons` / `GET /persons/{person_id}` | – | Personenverzeichnis (404 unbekannt) |
| `GET /persons/{person_id}/faces` | – | `{"person": …, "faces": […]}` |
| `GET /persons/{person_id}/candidates?limit=&min_similarity=` | Query | `{"hits": […]}` unzugeordnete ähnliche Gesichter |
| `GET /faces/groups?threshold=&min_size=&limit=` | Query | `{"clusters": [FaceCluster, …]}` (größte zuerst) |
| `POST /cluster/embeddings` | JSON `{"embeddings": [[…]], "threshold": 0.35}` | `{"clusters": [{cluster_id, indices, size}]}` |
| `GET /faces?limit=&offset=&sort_by=&descending=` | Query | `{"faces": [FaceRecord, …]}` |
| `GET /faces/{face_id}` | – | `FaceRecord` (404 unbekannt) |
| `PUT /faces/{face_id}/name` | JSON `{"name": "…", "actor": "…"}` | `{face_id, person_id, name}` |
| `DELETE /faces/{face_id}` | – | `{face_id, deleted}` |

Beispiele mit `curl`:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/index/images \
  -H 'Content-Type: application/json' -d '{"paths": ["/pfad/foto.jpg"]}'
curl -F file=@portrait.jpg -F limit=5 http://127.0.0.1:8000/search/image
curl http://127.0.0.1:8000/faces
```

### Sicherheit des Service

Der Service hat **keine Benutzerkonten**: Standard-Bind ist Loopback
(`127.0.0.1`) – nur auf dem eigenen Gerät oder in einem geschützten Netz
betreiben. Mit `FACE_SERVICE_TOKEN=<geheim>` wird für alle Endpunkte außer
`/health` ein `Authorization: Bearer <token>` verlangt (Mitigation, kein
Produktiv-Auth-System – für Internet-Betrieb TLS + Identitäts-Proxy davor
setzen). Index, Uploads und Backups sind biometrische Daten:
Zugriff beschränken, `data/` sichern-verschlüsseln, bei Nichtgebrauch
löschen (Details: [SECURITY.md](../SECURITY.md)).

## Wann welcher Weg?

| Ziel | Empfehlung |
| --- | --- |
| Python-App, gleicher Prozess/Rechner | Bibliothek (`face_service`) |
| Andere Sprache, Mikroservice, Web-App, Handy-Backend | HTTP-Service |
| Nur eigene Fotos durchsuchen | Streamlit-App (Docker/Skript) |
| Mehrere Nutzer:innen mit Login | Service hinter eigenem Auth-Proxy/TLS – oder die App mit OIDC (siehe [KONFIGURATION.md](KONFIGURATION.md)) |

Alle Wege teilen sich denselben Index-Ordner (`FACE_DATA_DIR`), solange nur
**ein** Prozess gleichzeitig darauf schreibt. Tests der öffentlichen API:
`tests/test_face_service.py` (Fake-Engine/Store, HTTP-TestClient).
