#!/usr/bin/env python3
"""Minimal HTTP client for the Face Search service (standard library only).

Start the service first::

    face-search-service --port 8000      # or: python -m face_service serve
    # Docker: docker compose --profile api up face-service

Usage::

    .venv/bin/python examples/http_client.py ~/Pictures/portrait.jpg

Shows: health check, indexing one uploaded image, searching by an uploaded
query photo. Set FACE_SERVICE_TOKEN in your environment if the service
requires a bearer token.
"""

from __future__ import annotations

import json
import mimetypes
import os
import sys
import uuid
import urllib.request
from pathlib import Path

BASE = os.environ.get("FACE_SERVICE_URL", "http://127.0.0.1:8000").rstrip("/")


def _headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = dict(extra or {})
    token = os.environ.get("FACE_SERVICE_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _multipart(field: str, path: Path, extra_fields: dict[str, str]) -> tuple[bytes, str]:
    boundary = f"face-search-{uuid.uuid4().hex}"
    body = bytearray()
    for name, value in extra_fields.items():
        body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode()
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    body += (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; "
        f"filename=\"{path.name}\"\r\nContent-Type: {mime}\r\n\r\n"
    ).encode()
    body += path.read_bytes()
    body += f"\r\n--{boundary}--\r\n".encode()
    return bytes(body), f"multipart/form-data; boundary={boundary}"


def _request(method: str, url_path: str, data: bytes | None = None, content_type: str | None = None) -> dict:
    headers = _headers({"Content-Type": content_type} if content_type else None)
    request = urllib.request.Request(f"{BASE}{url_path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read().decode("utf-8"))


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    query = Path(argv[1])

    print("health:", _request("GET", "/health"))

    body, ctype = _multipart("file", query, {})
    print("indexed:", _request("POST", "/index/image", body, ctype))

    body, ctype = _multipart("file", query, {"limit": "5"})
    hits = _request("POST", "/search/image", body, ctype)["hits"]
    for hit in hits:
        print(f"{hit['score']:.2f}  {hit['person_name'] or '(unnamed)'}  {hit['image_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
