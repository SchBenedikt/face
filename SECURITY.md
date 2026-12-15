# Sicherheitshinweise & Datenschutz

## Meldung von Schwachstellen

Bitte melde Sicherheitsprobleme **privat**, nicht als öffentliches Issue:

- GitHub Private Vulnerability Reporting:
  <https://github.com/SchBenedikt/face/security/advisories/new>
- Alternativ ein GitHub-Issue **ohne** Details öffnen und um einen privaten
  Kontaktweg bitten.

Bitte keine echten Fotos, Embeddings, Backups oder Secrets in Meldungen
anhängen. Wir bemühen uns um eine Rückmeldung innerhalb weniger Tage;
korrigierende Updates erscheinen als Commits auf `main` und in der
[CHANGELOG.md](CHANGELOG.md).

Unterstützt werden Sicherheitsupdates für die jeweils aktuelle Version auf
`main` (keine gepflegten alten Releases).

## Bedrohungsmodell & Härtung (bitte lesen)

Diese App verarbeitet **biometrische Daten** (Gesichts-Embeddings, Fotos,
Namen) – behandle Installation, Backups und Exporte entsprechend sensibel.

- **Standard: nur lokal.** Streamlit bindet an `127.0.0.1`; Docker Compose
  veröffentlicht den Port ausschließlich als `127.0.0.1:8501`. Der lokale
  Modus hat **keine** Anmeldung. Binde die App niemals ohne gleichwertigen
  Login-/Autorisierungsschutz an Netz-/Internetadressen.
- **Geteilter Betrieb:** Nur mit Streamlit-OIDC (`[auth]` in der ignorierten
  `.streamlit/secrets.toml`, niemals einchecken oder teilen) plus
  `FACE_AUTH_REQUIRED=1` und exakter `FACE_ALLOWED_EMAILS`-Allowlist
  (fail-closed bei leerer Liste) **und** TLS/Reverse-Proxy davor.
  Details: [docs/KONFIGURATION.md](docs/KONFIGURATION.md).
- **Secrets:** `.env` und `.streamlit/secrets.toml` sind per `.gitignore`/
  `.dockerignore` ausgeschlossen und gehören nur auf den Server. Der
  Repository-Artefaktwächter blockiert versehentlich getrackte
  Umgebungsdateien, DBs, Logs und Schlüssel.
- **Datenminimierung:** Nur Bilder importieren, zu deren Verarbeitung du
  berechtigt bist. Export-ZIPs können Embeddings und Originalbilder
  enthalten – wie die Daten selbst schützen und bei Bedarf löschen;
  die App besitzt keine Ablauf-/Retention-Automatik.
- **Container:** Das Image läuft als unprivilegierter Nutzer (`appuser`),
  die Daten liegen in einem benannten Volume. Ports nur wie in
  `docker-compose.yml` auf Loopback veröffentlichen.
- **Kein Cloud-Dienst des Projekts:** Indexierte Bilder/Embeddings werden
  nicht an einen Projekt-Server gesendet. Modellpakete/Web-Import können
  beim ersten Nutzen bzw. auf deinen Wunsch Netzzugriffe auslösen –
  Drittbedingungen prüfen.

## Bekannte Grenzen

- Die App enthält keine Einwilligungsprüfung, Rechtskonformitäts-Checks oder
  Fairness-/Bias-Evaluierung; Verantwortung liegt bei den Nutzenden.
- Scores sind Rangsignale, keine Identitätsnachweise – keine Verwendung für
  Entscheidungen mit hoher Tragweite.
- Die App durchsucht nur die lokal indexierte Sammlung, nicht das Web.
