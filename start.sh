#!/usr/bin/env bash
# Face Search – starten für Linux und macOS.
# Richtet die App bei Bedarf automatisch ein (wie ./setup.sh) und startet sie.
# Nutzung: ./start.sh [--port 8501]   – Beenden mit Ctrl+C
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=""
for candidate in python3.12 python3.11 python3 python; do
  if command -v "$candidate" >/dev/null 2>&1; then
    PYTHON="$candidate"
    break
  fi
done

if [ -z "$PYTHON" ]; then
  echo "FEHLER: Python wurde nicht gefunden." >&2
  echo "Bitte zuerst ./setup.sh ausführen (Python 3.11/3.12 ist nötig)." >&2
  exit 1
fi

exec "$PYTHON" scripts/bootstrap.py start "$@"
