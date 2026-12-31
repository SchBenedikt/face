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
from dataclasses import replace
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
            "ERROR: uvicorn is missing. Please install: pip install \"smart-face-recognition[service]\"",
            file=sys.stderr,
        )
        return 2

    from .config import FaceServiceConfig

    config = FaceServiceConfig.from_env()
    if args.data_dir:
        from pathlib import Path

        config = replace(config, data_dir=Path(args.data_dir))
        os.environ["FACE_DATA_DIR"] = str(config.resolve_data_dir())
    token = (os.environ.get("FACE_SERVICE_TOKEN") or "").strip()
    if args.host not in {"127.0.0.1", "localhost", "::1"} and not token:
        if os.environ.get("FACE_SERVICE_ALLOW_UNAUTHENTICATED") != "1":
            print(
                "ERROR: a non-loopback bind requires FACE_SERVICE_TOKEN. For a trusted, "
                "isolated Immich network only, explicitly set FACE_SERVICE_ALLOW_UNAUTHENTICATED=1.",
                file=sys.stderr,
            )
            return 2
        print(
            "WARNING: explicit unauthenticated non-loopback bind. Keep this single-library service "
            "on a trusted isolated network; biometric data is exposed to its peers.",
            file=sys.stderr,
        )
    from .http_api import create_app
    from .service import FaceService

    app = create_app(FaceService(config))
    print(f"Face Search Service at http://{args.host}:{args.port} (OpenAPI: /docs, stop with Ctrl+C)")
    uvicorn.run(app, host=args.host, port=args.port, access_log=False, workers=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
