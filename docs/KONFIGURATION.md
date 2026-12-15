# Konfiguration

Die App funktioniert ohne jede Konfiguration. Optional lässt sich alles über
Umgebungsvariablen steuern – am einfachsten in der Datei `.env` im
Projektordner (Vorlage: `.env.example`, wird vom Setup einmalig kopiert).
Echte Umgebungsvariablen haben Vorrang vor `.env`. **Die `.env` niemals
einchecken oder weitergeben** – sie ist per `.gitignore` ausgeschlossen.

## Umgebungsvariablen

| Variable | Standard | Wirkung |
| --- | --- | --- |
| `FACE_DATA_DIR` | `./data` | Ablageort für Index (ChromaDB), Bilder, Backups und `settings.json`. Relative Pfade werden vom Projektordner aus aufgelöst. In Docker fest `/app/data` (Volume). |
| `FACE_PYTHON` | – | (Nur Setup-Skripte) Pfad/Befehl zu einem bestimmten Python 3.11/3.12, z. B. `FACE_PYTHON=/usr/bin/python3.12 ./setup.sh`. |
| `FACE_FORCE_CPU` | aus | `1` erzwingt CPU-Modus (`CUDA_VISIBLE_DEVICES=-1`). Ohne die Variable nutzt ein kompatibles GPU-Backend die Grafikkarte. CPU-Thread-Limits stehen separat über `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `OPENBLAS_NUM_THREADS` (Standard je `1`, siehe `setup_env.py`). |
| `FACE_GROUPING_THRESHOLD` | `0.35` | Start-Schwelle für **Vorschläge** zur Identitätengruppierung (Buffalo_L). Vorschläge werden immer erst von dir geprüft und nie automatisch übernommen. |
| `FACE_GROUPING_MARGIN` | `0.04` | Zusätzlicher Sicherheitsabstand für Gruppierungs-Vorschläge. |
| `FACE_AUTO_ASSIGN_THRESHOLD` | `0.68` | Konservative Schwelle der Legacy-API; die Oberfläche erfordert immer eine Prüfung. |
| `FACE_AUTH_REQUIRED` | aus | `1` aktiviert den Login-Zwang für geteilte Deployments (siehe unten). |
| `FACE_ALLOWED_EMAILS` | leer | Kommagetrennte, exakte E-Mail-Allowlist für den Login-Modus (Wildcards werden ignoriert; leer = alle abgewiesen). |

Weitere Einstellungen (Modell, Schwellen, Detektor-Reihenfolge) stehen in
`config.py` und lassen sich in der App unter **Settings** ändern. Der aktive
Such-Schwellenwert ist standardmäßig `0.40` (Buffalo_L); Presets
*Balanced / High Precision / High Recall* passen ihn an. Modellwechsel
(Buffalo_L ↔ ArcFace) erfordert ein Neu-Indexieren aller Ordner – die App
führt dich mit Backup und Warnhinweisen (siehe Abschnitt 6 in
[BENUTZERANLEITUNG.md](BENUTZERANLEITUNG.md)).

## Port und Adresse ändern

```bash
./start.sh --port 8502                       # Linux/macOS
start.bat --port 8502                        # Windows
python scripts/bootstrap.py start --port 8502
```

Standard ist `127.0.0.1:8501` – ausschließlich lokal. **Nicht** ohne
Login-Schutz auf `0.0.0.0` oder eine LAN-/Internet-Adresse binden:
Gesichter und Embeddings sind biometrische Daten (Details:
[SECURITY.md](../SECURITY.md)).

## Geteilter Zugriff mit Login (OIDC) – nur für Server

Nur nötig, wenn die App **anderen Personen im Netz** bereitstehen soll.
Lokaler Modus bleibt login-frei und ausschließlich lokal erreichbar.

1. In der ignorierten Datei `.streamlit/secrets.toml` (niemals einchecken):
   ```toml
   [auth]
   redirect_uri = "https://face.example.com/oauth2callback"
   cookie_secret = "replace-with-a-long-random-secret"
   client_id = "your-oidc-client-id"
   client_secret = "your-oidc-client-secret"
   server_metadata_url = "https://identity.example.com/.well-known/openid-configuration"
   ```
2. Server-Umgebung: `FACE_AUTH_REQUIRED=1` und
   `FACE_ALLOWED_EMAILS=alice@example.com,bob@example.com`.
3. Verhalten: Ohne (verifizierte, exakt erlaubte) E-Mail wird der Zugriff
   verweigert („fail-closed“); leere Allowlist sperrt alle. Die E-Mail wird
   in Audit-Ereignissen zu Identitätszuordnungen protokolliert.
4. Zusätzlich TLS/Reverse-Proxy vor die App stellen und nur vertrauenswürdigen
   Nutzer:innen Zugang geben.

## Hardware-Hinweise

- Die App erhält die CUDA-Sichtbarkeit der Maschine, sodass ein kompatibles
  GPU-fähiges DeepFace-Backend die GPU nutzen kann. Das Standard-Install
  nutzt ONNX Runtime; TensorFlow-/PyTorch-Backends brauchen deren DeepFace-
  Extras und passende GPU-Bibliotheken.
- `FACE_FORCE_CPU=1` vor dem Start setzen, um CPU-only reproduzierbar zu
  debuggen.
- Modelle laden Gewichte beim ersten Nutzen aus dem Netz (einmalig);
  danach lokal. Der Index-Konverter schließt inkompatible alte Vektoren aus –
  nach Pipeline-Wechsel Ordner über **Batch processing** neu verarbeiten.
