#!/usr/bin/env bash
# Face Search – automatic setup for Linux and macOS.
# Usage: ./setup.sh [--dev] [--no-browser]   (idempotent, safe to re-run)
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
  echo "ERROR: Python was not found." >&2
  echo "Please install Python 3.11 or 3.12: https://www.python.org/downloads/" >&2
  echo "Then run this script again: ./setup.sh" >&2
  exit 1
fi

# bootstrap.py itself searches for a supported Python version (3.11/3.12)
# for the virtual environment and reports errors in plain language.
exec "$PYTHON" scripts/bootstrap.py setup "$@"
