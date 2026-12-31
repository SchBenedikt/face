# Face Search – Docker image (easiest installation, no local Python needed)
# Build:  docker build -t face-search:local .
# Run:    docker run --rm -p 127.0.0.1:8501:8501 -p 127.0.0.1:8765:8765 -v face-data:/app/data face-search:local
#         (or with docker-compose.yml: docker compose up --build)
# Published releases: docker pull ghcr.io/schbenedikt/face:latest
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FACE_DATA_DIR=/app/data \
    FACE_LIVE_CAMERA_HOST=0.0.0.0 \
    FACE_LIVE_CAMERA_PORT=8765 \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
    XDG_CACHE_HOME=/tmp/face-cache

WORKDIR /app

# Target platform provided by BuildKit (e.g. amd64, arm64).
ARG TARGETARCH

# System libraries needed by OpenCV / Chromium (Playwright) at runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        gosu \
        util-linux \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Dependencies first (better layer caching).
# Playwright's Chromium download crashes under QEMU on arm64 builds, so the
# optional browser for web import is installed on amd64 only. The arm64 image
# still runs the app, API and all non-browser features.
COPY requirements.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install --upgrade "setuptools>=84.1" \
    && python -m pip install -r requirements.txt \
        "fastapi>=0.115" "uvicorn>=0.30" "python-multipart>=0.0.9" \
    && if [ "$TARGETARCH" = "amd64" ] || [ -z "$TARGETARCH" ]; then \
        python -m playwright install --with-deps chromium && chmod -R a+rX /ms-playwright; \
    else \
        echo "Skipping Playwright Chromium on $TARGETARCH"; \
    fi

# Application code (see .dockerignore for local/venv/data exclusions).
COPY . .

# Run as an unprivileged user; /app/data is the volume mount point.  The
# entrypoint keeps root only long enough to repair ownership of volumes created
# by older root-running images, then drops to appuser (UID 10001).
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p data/images data/embeddings data/scraped \
    && chown -R appuser:appuser /app \
    && chmod +x /app/scripts/docker-entrypoint.sh

ENTRYPOINT ["/app/scripts/docker-entrypoint.sh"]

EXPOSE 8501 8765

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://127.0.0.1:8501/_stcore/health || exit 1

# The container binds 0.0.0.0 inside the container network only; the compose
# file publishes the port exclusively on the host's loopback (127.0.0.1).
CMD ["streamlit", "run", "app.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--browser.gatherUsageStats=false"]
