#!/usr/bin/env bash
# Face Search – start on Linux and macOS.
# Sets everything up automatically on first run (like ./setup.sh), then starts.
# Usage: ./start.sh [--port 8501]   – stop with Ctrl+C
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
  echo "Please run ./setup.sh first (Python 3.11/3.12 is required)." >&2
  exit 1
fi

exec "$PYTHON" scripts/bootstrap.py start "$@"
