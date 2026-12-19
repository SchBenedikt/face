#!/usr/bin/env bash
# Face Search – system check for Linux and macOS (usable before/after setup).
# Usage: ./doctor.sh [--imports] [--check-port 8501]
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=""
for candidate in python3.12 python3.11 python3 python; do
  if command -v "$candidate" >/dev/null 2>&1; then
    PYTHON="$candidate"
    break
  fi
done
if [ -z "$PYTHON" ]; then
  echo "ERROR: Python was not found (required: 3.11 or 3.12)." >&2
  exit 1
fi
exec "$PYTHON" scripts/bootstrap.py doctor "$@"
