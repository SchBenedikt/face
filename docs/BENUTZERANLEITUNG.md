# Benutzeranleitung – Face Search Schritt für Schritt

Face Search findet Gesichter **in deiner eigenen, lokal indizierten
Fotosammlung wieder** – zum Beispiel: „Auf welchen meiner Fotos kommt diese
Person vor?“ Alles bleibt auf deinem Computer; die App sucht nicht im
öffentlichen Web und ist kein Identitätsbeweis (Treffer können falsch oder
fehlend sein – bitte immer selbst prüfen).

> **Rechtlicher Hinweis:** Verarbeite nur Bilder, zu deren Nutzung du
> berechtigt bist. Gesichtsdaten (Embeddings) gelten als biometrische Daten –
> behandle sie wie sensible persönliche Daten. Siehe auch
> [SECURITY.md](../SECURITY.md).

## 1. Starten

- Docker: `docker compose up --build`, dann http://127.0.0.1:8501 öffnen.
- Setup-Skript: `./start.sh` (Linux/macOS) bzw. `start.bat` / `.\start.ps1`
  (Windows). Beim allerersten Mal richtet das Skript automatisch alles ein.
- Die App läuft standardmäßig **nur auf diesem Computer** (localhost).
  Beenden mit `Ctrl+C` im Terminal/Fenster.

## 2. Bilder hinzufügen (einmalig pro Ordner)

Der typische Ablauf in der App lautet:
**Import images → Batch processing → Face search → Review groups → People.**

1. **Import images**: Lokale Bilder hochladen (oder einen Ordner wählen) –
   nur Bilder, die du verarbeiten darfst. Die App erkennt Gesichter und
   meldet am Ende, wie viele Bilder und Gesichter verarbeitet wurden.
2. **Batch processing**: Für bereits vorhandene Ordner (z. B. `data/images`)
   *Process New Images Only* für neue Bilder oder *Update All Images* nach
   einem Modellwechsel (siehe Abschnitt „Modell wechseln“).
3. Alternativ **Web import**: Nur für Webseiten, zu deren Import du
   ausdrücklich berechtigt bist. Die App fragt die Berechtigung ab, beachtet
   `robots.txt`, begrenzt Anfragen pro Host und speichert zur Herkunft
   (Quelle, Zeitpunkt, deine Bestätigung) einen Nachweis an jedem Bild.
   Nur der von dir eingegebene, exakte Hostname wird abgerufen.

Beim ersten Erkennen eines Gesichts lädt die App einmalig Modellgewichte
(Internet nötig); danach läuft alles lokal.

## 3. Person suchen

1. In **Face search** ein Bild mit einem Gesicht hochladen und das Gesicht
   auswählen.
2. Mit Schwelle und Filtern (Ähnlichkeit, Gesichtsgröße, Name) sowie den
   Presets *Balanced / High Precision / High Recall* feinjustieren
   (Standard-Schwelle 0,40).
3. Ergebnisse sind nach Ähnlichkeit **gerankt** – der Score ist ein
   Rangsignal, keine Wahrscheinlichkeit dafür, dass es dieselbe Person ist.
   Die Trefferliste lässt sich als CSV exportieren (ohne Embeddings).
   Null Treffer heißt oft nur: Die Person ist in der indexierten Sammlung
   (noch) nicht vorhanden oder das Gesicht ist zu klein/unscharf.

## 4. Namen vergeben und Gruppen prüfen

1. Einer erkannten Person kannst du in der Ergebnis- oder Bibliotheksansicht
   einen **Namen** geben (betrifft zunächst nur das gewählte Gesicht).
2. Die App schlägt darüber hinaus ähnliche, noch unbenannte Gesichter als
   **Gruppen** vor (**Review groups**). Übernimm Vorschläge erst nach
   Sichtprüfung – falsche Zuordnungen lassen sich in der Sitzung rückgängig
   machen und werden mit Verlauf (wer/wann/von-bis) protokolliert.
3. Unter **People** verwaltest du Namen; doppelte Namen mit gleichen
   weiteren Details werden verhindert, Namensvetter mit anderen Details
   bleiben getrennt.

## 5. Bibliothek, Duplikate, Backups

- **Face library**: Suche nach Dateiname, Face-ID oder Name; filtern,
  sortieren, einzelne Gesichter löschen; CSV- oder ZIP-Export
  (Bilder/Embeddings sind opt-in; ZIPs sind auf 128 MiB begrenzt).
  Wiederherstellen geht nur mit mitgesicherten Embeddings und passender
  Modell-Pipeline und verweigert bereits vorhandene Face-IDs.
- **Duplicates**: Findet byte-identische Bilddateien. Vor jedem Löschen
  werden Vorschauliste geprüft und ein Wiederherstellungs-Archiv
  (Gesichter + Quellbilder, biometrische Daten!) unter
  `data/duplicate_backups` gespeichert – dort aufbewahren oder bewusst
  löschen. Wiederherstellung über **Recovery archives → Restore**.
- Kommandozeile (optional): `python clean_duplicates.py --dir data/images --report`
  listet Duplikate; erst mit `--clean` (Bestätigung `DELETE` oder `--yes`)
  wird nach der Bereinigung gelöscht.

## 6. Modell wechseln (Buffalo_L ↔ ArcFace)

Der Wechsel ändert den Embedding-Raum: Alte Vektoren sind inkompatibel und
werden von der Suche ausgeschlossen, bis du neu indiziert hast.

1. **Settings** erstellt vorher automatisch ein Backup des Index; lade es
   herunter und bewahre es außerhalb des App-Datenordners auf (enthält
   sensible Embeddings, keine Originalbilder).
2. Modell in den Einstellungen ändern und speichern.
3. **Batch processing → Update All Images** für *jeden* verwendeten Ordner
   (Bilder und Unterordner, Scraped Images) ausführen. Während des Updates
   zählen für die Suche nur schon neu verarbeitete Bilder.
4. Umzug/Umbenennung von Bilddateien: neuen Ort neu verarbeiten, danach
   *Prune missing image records* ausführen. Namen werden nur übernommen,
   wenn alte und neue Face-Box eindeutig übereinstimmen (IoU ≥ 0,35).

## 7. Daten löschen (Datenschutz)

In **Settings → Privacy and local data** kannst du dauerhaft löschen:

- den indizierten Gesichts-Index, Zwischengespeicherte Vorschaubilder,
  Duplikat-Metadaten, Web-Herkunftsnachweise, abgeleitete Embedding-Dateien
  und lokale Wiederherstellungsarchive;
- optional zusätzlich die verwiesenen Quellbilder und Bilder in den von der
  App verwalteten Ordnern. Bilder in **fremden** Ordnern werden nur mit
  dieser Option über die Index-Verweise entfernt.

Vorher ggf. ein separates Backup außerhalb der App sichern – Löschen ist
endgültig. Manuell exportierte Kopien liegen außerhalb der Kontrolle der App
und müssen dort separat gelöscht werden. Es gibt keine automatische
Aufbewahrungs-/Ablauffrist.

## Häufige Fragen

**Die App warnt „gesuchter Index nutzt eine andere Pipeline“.**
Modell/Pipeline wurde gewechselt: Schritt 6 oben ausführen
(**Batch processing → Update All Images** für alle Ordner).

**Warum findet die Suche nichts?**
Prüfe: Sind Bilder überhaupt importiert/indiziert? Schwelle senken
(z. B. Preset *High Recall*)? Gesichtsgröße/Qualität des Anfrage-Bilds
ausreichend? Die Suche deckt nur deine indizierte Sammlung ab.

**Kann ich die App im Netz mit anderen teilen?**
Nur mit Login-Schutz (OIDC + `FACE_ALLOWED_EMAILS`) und verschlüsseltem
Zugang – Anweisungen in [KONFIGURATION.md](KONFIGURATION.md) und
[SECURITY.md](../SECURITY.md). Der lokale Standardmodus ist ohne Login und
nur für diesen Computer gedacht.

**Wo liegen meine Daten?**
Standard `data/` im Projektordner (Docker: Volume `face-data`), Layout in
[ARCHITEKTUR.md](ARCHITEKTUR.md#datenablage).
