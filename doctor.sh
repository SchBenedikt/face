#!/usr/bin/env bash
# Face Search – Systemprüfung für Linux und macOS (nutzbar vor/nach Setup).
# Nutzung: ./doctor.sh [--imports] [--check-port 8501]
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
  echo "FEHLER: Python wurde nicht gefunden (nötig: 3.11 oder 3.12)." >&2
  exit 1
fi
exec "$PYTHON" scripts/bootstrap.py doctor "$@"
