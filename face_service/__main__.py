"""Command-line entry point for the HTTP service (``python -m face_service``).

Examples:
    python -m face_service serve
    python -m face_service serve --host 127.0.0.1 --port 8000
    face-search-service --port 8000        (installed console script)

The service binds to loopback by default. Set ``FACE_SERVICE_TOKEN`` to
require ``Authorization: Bearer <token>`` on all endpoints except /health.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(argv) if argv is not None else sys.argv[1:]
    if raw and raw[0] == "serve":  # documented form: python -m face_service serve ...
        raw = raw[1:]
    parser = argparse.ArgumentParser(
        prog="face-search-service",
        description="Run the Face Search HTTP service (local face indexing/search).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1 = only this computer)")
    parser.add_argument("--port", type=int, default=8000, help="port (default: 8000)")
    parser.add_argument("--data-dir", default=None, help="data directory (default: $FACE_DATA_DIR or ./data)")
    args = parser.parse_args(raw)

    try:
        import uvicorn
    except ImportError:
        print(
            "FEHLER: uvicorn fehlt. Bitte installieren: pip install \"face-search[service]\"",
            file=sys.stderr,
        )
        return 2

    from .config import FaceServiceConfig
    from .http_api import create_app
    from .service import FaceService

    config = FaceServiceConfig.from_env()
    if args.data_dir:
        from pathlib import Path

        config = FaceServiceConfig(data_dir=Path(args.data_dir), similarity_threshold=config.similarity_threshold)
    if args.host not in {"127.0.0.1", "localhost", "::1"} and not os.environ.get("FACE_SERVICE_TOKEN"):
        print(
            "WARNUNG: Bindung an eine nicht-lokale Adresse ohne FACE_SERVICE_TOKEN. "
            "Gesichts-/Embedding-Daten sind biometrische Daten — nur in einem "
            "geschützten Netz betreiben (siehe SECURITY.md).",
            file=sys.stderr,
        )
    app = create_app(FaceService(config))
    print(f"Face Search Service auf http://{args.host}:{args.port} (OpenAPI: /docs, Beenden mit Ctrl+C)")
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
