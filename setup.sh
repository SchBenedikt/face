#!/usr/bin/env bash
# Face Search – automatische Einrichtung für Linux und macOS.
# Nutzung: ./setup.sh [--dev] [--no-browser]   (idempotent, kann wiederholt werden)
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
  echo "Bitte Python 3.11 oder 3.12 installieren: https://www.python.org/downloads/" >&2
  echo "Danach dieses Skript erneut ausführen: ./setup.sh" >&2
  exit 1
fi

# bootstrap.py selbst sucht danach eine unterstützte Python-Version (3.11/3.12)
# für die virtuelle Umgebung und meldet Fehler verständlich auf Deutsch.
exec "$PYTHON" scripts/bootstrap.py setup "$@"
