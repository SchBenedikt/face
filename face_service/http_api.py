"""Optional HTTP API (Immich-style ML service) on top of :class:`FaceService`.

Other applications in any language can use this service instead of bundling
their own face model: index images, search by a query photo, manage names.

Install the extra with ``pip install "smart-face-recognition[service]"`` (or
``pip install fastapi uvicorn python-multipart``), then run::

    face-search-service --host 127.0.0.1 --port 8000
    # or: python -m face_service serve --port 8000

Endpoints (JSON; OpenAPI docs at ``/docs`` when enabled by FastAPI defaults):

=========================  =====================================================
``GET  /health``           readiness + index/model status (never authenticated)
``GET  /stats``            raw collection statistics
``GET  /detection/capabilities`` detection profiles, detectors, models/states
``POST /detection/configure`` set per-service detection profile/options
``POST /detect``           multipart upload -> boxes, landmarks, quality/states
``POST /detection/refine`` start missed-face rescan (preview/apply/limit)
``GET  /detection/refine/status`` rescan progress and summary
``POST /detection/refine/cancel`` cancel a running rescan
``POST /images/reprocess`` selective reprocessing job for listed paths
``POST /index/images``     ``{"paths": [...]}`` -> per-image results
``POST /index/image``      multipart upload (``file``) -> index result
``POST /search/image``     multipart upload + ``face_index``/``limit``/
                           ``min_similarity`` -> ranked hits
``POST /search/embedding`` ``{"embedding": [...], ...}`` -> ranked hits
``POST /search/images``    multipart multiple ``files`` -> merged ranked hits
``GET  /search/name?q=``   faces by assigned person name (substring)
``GET  /persons``          all named persons, sorted by name
``GET  /persons/{id}``     one person (404 if unknown)
``GET  /persons/{id}/faces``       faces of a person
``GET  /persons/{id}/candidates``  similar *unassigned* faces (review hints)
``GET  /faces/groups``     unnamed-face clusters (suggestions, largest first)
``POST /faces/assign``     dry-run/apply incremental identity assignment to
                           named people (decisions carry confidence tiers)
``GET  /faces/feedback``   learned same-person / different-people constraints
``POST /faces/feedback``   teach identity: ``{"verdict": "same"|"different",
                           ``face_ids``: [...], ``other_face_ids``: [...]}``
``DELETE /faces/feedback`` forget all learned identity feedback
``POST /cluster/embeddings`` ``{"embeddings": [[...]], "threshold": 0.35}``
``GET  /faces``            list faces (``?limit=&offset=&sort_by=&descending=``)
``GET  /faces/{face_id}``  one face (404 if unknown)
``PUT  /faces/{face_id}/name``  ``{"name": ..., "actor": ...}``
``DELETE /faces/{face_id}``     delete one indexed face
``GET  /ping``             Immich health check (plain ``pong``)
``POST /predict``          Immich facial-recognition ML contract (embeddings)
=========================  =====================================================

Security: the service has **no accounts**. By default bind it to loopback
only (``127.0.0.1``) on a trusted host/network. Setting the environment
variable ``FACE_SERVICE_TOKEN`` (or passing ``api_token=`` to
:func:`create_app`) additionally requires ``Authorization: Bearer <token>``
for every endpoint except ``/health``. This is a shared-secret lab guard,
not a substitute for TLS + a real identity proxy in production. Face
embeddings are biometric data — treat the data directory and any backups
accordingly (see SECURITY.md).
"""

from __future__ import annotations

import hashlib
import os
import threading
from typing import Any

try:  # Optional extra ("smart-face-recognition[service]"); resolved at module level so
    # FastAPI can evaluate the endpoint annotations defined in create_app().
    from fastapi import APIRouter, Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse, Response
    from starlette.exceptions import HTTPException as StarletteHTTPException
    from starlette.concurrency import run_in_threadpool
except ImportError:  # pragma: no cover - exercised only without the extra
    APIRouter = Depends = FastAPI = File = Form = Header = HTTPException = Request = UploadFile = None  # type: ignore[assignment]
    RequestValidationError = StarletteHTTPException = None  # type: ignore[assignment]
    JSONResponse = Response = None  # type: ignore[assignment]

from .config import FaceServiceConfig
from .errors import (
    FaceDeletionError as ServiceDeletionError,
    FaceNotFoundError,
    FaceServiceError,
    InvalidImageError,
    NoFaceDetectedError,
    PathNotAllowedError,
    UploadTooLargeError,
)
from .immich_api import register_immich_routes
from .service import FaceService

__all__ = ["API_VERSION", "create_app"]

#: Version of the public HTTP API (OpenAPI ``info.version``).
API_VERSION = "1.4.0"


def create_app(
    service: FaceService | None = None,
    *,
    config: FaceServiceConfig | None = None,
    api_token: str | None = None,
) -> Any:
    """Build the FastAPI application around a FaceService (FastAPI required)."""
    if FastAPI is None:  # pragma: no cover - exercised only without the extra
        raise RuntimeError(
            "The HTTP service needs FastAPI. Install it with: "
            'pip install "smart-face-recognition[service]"  (or: pip install fastapi uvicorn python-multipart)'
        )

    from .request_guard import RequestGuard, token_matches

    faces = service or FaceService(config or FaceServiceConfig.from_env())
    token = (api_token if api_token is not None else os.environ.get("FACE_SERVICE_TOKEN", "")).strip()

    app = FastAPI(
        title="Face Search Service",
        description=(
            "Local face indexing/search service for Face and integrating Nextcloud "
            "applications. Scores are cosine similarities (ranking signals), not "
            "identity probabilities. Every REST endpoint is available at the root "
            "path (backward compatible) and under the versioned `/v1` prefix. "
            "Embeddings are never returned by the regular endpoints."
        ),
        version=API_VERSION,
        openapi_tags=[
            {"name": "system", "description": "Health, capabilities and processing status."},
            {"name": "indexing", "description": "Index media files and query detection policies."},
            {"name": "search", "description": "Search by image, embedding or name."},
            {"name": "persons", "description": "Person directory, metadata and merge/split."},
            {"name": "faces", "description": "Face records, thumbnails and name corrections."},
            {"name": "media", "description": "People and recognition status per media file."},
            {"name": "feedback", "description": "Learned same/different identity constraints."},
            {"name": "immich", "description": "Immich-compatible machine-learning endpoints."},
        ],
    )
    app.state.face_service = faces
    router = APIRouter()

    def require_token(authorization: str | None = Header(default=None)) -> None:
        if not token:
            return
        if not token_matches(authorization, token):
            raise HTTPException(status_code=401, detail="invalid or missing bearer token")

    def error_detail(code: str, message: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": code, "message": message}
        if details:
            payload["details"] = details
        return payload

    def guard_http_error(exc: Exception) -> Any:
        if isinstance(exc, FaceServiceError):
            raise HTTPException(
                status_code=int(getattr(exc, "status_code", 400)),
                detail=error_detail(
                    str(getattr(exc, "code", "face_service_error")),
                    str(exc),
                    dict(getattr(exc, "details", {}) or {}),
                ),
            ) from exc
        if isinstance(exc, ValueError):
            raise HTTPException(
                status_code=422,
                detail=error_detail("invalid_request", str(exc)),
            ) from exc
        raise exc

    max_upload_bytes = int(getattr(faces.config, "max_image_bytes", 25 * 1024 * 1024))
    max_concurrent = int(getattr(faces.config, "max_concurrent_requests", 4) or 4)
    max_batch_bytes = int(getattr(faces.config, "max_batch_upload_bytes", 100 * 1024 * 1024))
    max_json_bytes = int(getattr(faces.config, "max_json_bytes", 16 * 1024 * 1024))
    # Upload-based inference formerly blocked the event loop. Dispatch it to
    # a worker and serialize model-heavy upload calls, including Immich.
    upload_inference_lock = threading.Lock()

    async def infer(function, *args, **kwargs):
        def locked():
            with upload_inference_lock:
                return function(*args, **kwargs)
        return await run_in_threadpool(locked)

    async def read_upload(upload: UploadFile, limit: int | None = None) -> bytes:
        """Read an upload with a hard byte cap instead of loading everything."""
        cap = max_upload_bytes if limit is None else int(limit)
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > cap:
                raise UploadTooLargeError(
                    f"upload exceeds {cap} bytes limit",
                    details={"max_image_bytes": cap},
                )
            chunks.append(chunk)
        return b"".join(chunks)

    status_codes = {
        400: "invalid_request",
        401: "unauthorized",
        403: "forbidden",
        404: "not_found",
        405: "method_not_allowed",
        409: "conflict",
        413: "upload_too_large",
        415: "unsupported_media_type",
        422: "invalid_request",
        429: "rate_limited",
        503: "service_unavailable",
    }

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Any, exc: Any) -> Any:
        detail = getattr(exc, "detail", None)
        if isinstance(detail, dict) and "code" in detail:
            payload = detail
        else:
            payload = error_detail(
                status_codes.get(int(getattr(exc, "status_code", 500)), "http_error"),
                str(detail if detail is not None else "request failed"),
            )
        return JSONResponse(
            status_code=int(getattr(exc, "status_code", 500)),
            content={"detail": payload},
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Any, exc: Any) -> Any:
        errors = [
            {
                "location": list(error.get("loc") or []),
                "message": str(error.get("msg") or ""),
                "type": str(error.get("type") or "value_error"),
            }
            for error in (getattr(exc, "errors", lambda: [])() or [])[:20]
        ]
        return JSONResponse(
            status_code=422,
            content={
                "detail": error_detail(
                    "validation_error",
                    "request validation failed",
                    {"errors": errors},
                )
            },
        )

    def _json_etag(request: Any, state: str) -> str:
        """Weak ETag from the store state token and the request target.

        The versioned ``/v1`` prefix is ignored so legacy and versioned URLs
        share one validator. The state token is read before the handler runs,
        so a matching ``If-None-Match`` returns 304 without any store work.
        """
        path = str(getattr(request.url, "path", ""))
        if path == "/v1":
            path = "/"
        elif path.startswith("/v1/"):
            path = path[3:]
        query = str(getattr(request.url, "query", ""))
        material = f"{path}?{query}|{state}".encode("utf-8")
        return f'W/"{hashlib.sha1(material).hexdigest()}"'

    @app.middleware("http")
    async def json_etag_middleware(request: Any, call_next: Any) -> Any:
        """Conditional requests for JSON GET responses.

        Store-backed listings use a state token before the handler runs, so
        an unchanged query returns 304 without any store work. Dynamic
        endpoints (processing status, health, cache statistics, diagnostics)
        can change without a store write; their validator is a hash of the
        generated body, so a 304 is only returned for exactly the same body.
        """
        if request.method not in {"GET", "HEAD"}:
            return await call_next(request)
        path = str(getattr(request.url, "path", ""))
        norm_path = "/" if path == "/v1" else (path[3:] if path.startswith("/v1/") else path)
        if norm_path.startswith("/openapi"):
            return await call_next(request)
        token_fn = getattr(faces, "state_token", None)
        if_none_match = str(request.headers.get("if-none-match", "") or "")
        candidates = {part.strip() for part in if_none_match.split(",") if part.strip()}
        pre_allowed = (
            any(
                norm_path == prefix or norm_path.startswith(prefix + "/")
                for prefix in ("/faces", "/persons", "/media", "/search")
            )
            and not norm_path.endswith("/thumbnail")
        )
        pre_etag = _json_etag(
            request, str(await run_in_threadpool(token_fn)) if pre_allowed and callable(token_fn) else "static"
        )
        if pre_allowed and pre_etag in candidates:
            # The middleware runs before route dependencies, so enforce the
            # service token before returning a pre-handler 304. Without this
            # an unauthenticated caller with an old validator would get 304
            # instead of 401.
            if token and norm_path not in {"/health", "/ping", "/v1/health", "/v1/ping"}:
                authorization = str(request.headers.get("authorization", "") or "")
                if not token_matches(authorization, token):
                    return await call_next(request)
            return Response(
                status_code=304,
                headers={"ETag": pre_etag, "Cache-Control": "no-cache"},
            )
        response = await call_next(request)
        if response.status_code != 200:
            return response
        content_type = str(response.headers.get("content-type", ""))
        if not content_type.startswith("application/json"):
            return response
        body = b""
        async for chunk in response.body_iterator:
            body += chunk
        if pre_allowed:
            state_after = str(await run_in_threadpool(token_fn)) if callable(token_fn) else "static"
            etag = _json_etag(request, state_after)
        else:
            etag = f'W/"{hashlib.sha1(body).hexdigest()}"'
        headers = {
            key: value
            for key, value in response.headers.items()
            if key.lower() not in {"content-length", "etag"}
        }
        headers["ETag"] = etag
        headers["Cache-Control"] = "no-cache"
        if "*" in candidates or etag in candidates:
            return Response(status_code=304, headers={"ETag": etag, "Cache-Control": "no-cache"})
        return Response(content=body, status_code=200, headers=headers)

    @router.get(
        "/health",
        tags=["system"],
        summary="Readiness and index/model status",
        description="Public coarse readiness. Detailed counts and model status require the configured token.",
    )
    def health(request: Request) -> dict[str, Any]:
        payload = faces.health().to_dict()
        if token and not token_matches(request.headers.get("authorization"), token):
            return {"ok": bool(payload["ok"]), "api_version": API_VERSION}
        payload["api_version"] = API_VERSION
        return payload

    @router.get(
        "/capabilities",
        dependencies=[Depends(require_token)],
        tags=["system"],
        summary="Detection, recognition and service capabilities",
    )
    def capabilities() -> dict[str, Any]:
        return faces.capabilities()

    @router.get(
        "/processing/status",
        dependencies=[Depends(require_token)],
        tags=["system"],
        summary="Processing progress, queue state and pipeline compatibility",
    )
    def processing_status() -> dict[str, Any]:
        try:
            return faces.processing_status()
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)

    @router.get(
        "/processing/errors",
        dependencies=[Depends(require_token)],
        tags=["system"],
        summary="Recorded per-face processing errors",
    )
    def processing_errors(limit: int = 50) -> dict[str, Any]:
        if limit < 1 or limit > 1000:
            raise HTTPException(
                status_code=422,
                detail=error_detail("invalid_request", "limit must be between 1 and 1000"),
            )
        try:
            return faces.processing_errors(limit=limit)
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)

    @router.get("/stats", dependencies=[Depends(require_token)])
    def stats() -> dict[str, Any]:
        return faces.stats()

    @router.get("/detection/capabilities", dependencies=[Depends(require_token)])
    def detection_capabilities() -> dict[str, Any]:
        return faces.detection_capabilities()

    @router.post("/detection/configure", dependencies=[Depends(require_token)])
    def configure_detection(payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise HTTPException(status_code=422, detail="expected a JSON object")
        options = dict(payload)
        profile = options.pop("profile", None)
        detector_backend = options.pop("detector_backend", None)
        try:
            policy = faces.configure_detection(
                profile=profile,
                detector_backend=detector_backend,
                **options,
            )
        except (ValueError, FaceServiceError) as exc:
            guard_http_error(exc)
        return {"policy": policy}

    @router.post("/detect", dependencies=[Depends(require_token)])
    async def detect(
        file: UploadFile = File(...),  # noqa: B008 - FastAPI upload idiom
        include_embeddings: bool = Form(default=False),
    ) -> dict[str, Any]:
        try:
            data = await read_upload(file)
            return await infer(
                faces.detect_faces_detailed, data, include_embeddings=include_embeddings
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)

    def _start_rescan(payload: dict[str, Any], *, require_paths: bool = False) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise HTTPException(status_code=422, detail="expected a JSON object")
        paths = payload.get("paths")
        if require_paths and (
            not isinstance(paths, list) or not all(isinstance(path, str) for path in paths)
        ):
            raise HTTPException(status_code=422, detail='expected {"paths": ["..."]}')
        if paths is not None and (
            not isinstance(paths, list) or not all(isinstance(path, str) for path in paths)
        ):
            raise HTTPException(status_code=422, detail='paths must be a list of strings')
        preview = bool(payload.get("preview", True))
        apply = bool(payload.get("apply", False))
        limit = payload.get("limit")
        if limit is not None:
            try:
                limit = int(limit)
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=422, detail="limit must be an integer") from exc
            if limit < 0:
                raise HTTPException(status_code=422, detail="limit must be >= 0")
        try:
            return faces.start_detection_rescan(
                paths=paths,
                preview=preview,
                apply=apply,
                limit=limit,
                resume=bool(payload.get("resume", False)),
            )
        except PathNotAllowedError as exc:
            guard_http_error(exc)
        except FaceServiceError as exc:
            raise HTTPException(
                status_code=409,
                detail=error_detail("rescan_conflict", str(exc)),
            ) from exc
        except ValueError as exc:
            guard_http_error(exc)

    @router.post("/detection/refine", dependencies=[Depends(require_token)])
    def detection_refine(payload: dict[str, Any]) -> dict[str, Any]:
        return _start_rescan(payload)

    @router.get("/detection/refine/status", dependencies=[Depends(require_token)])
    def detection_refine_status() -> dict[str, Any]:
        return faces.detection_rescan_status()

    @router.post("/detection/refine/cancel", dependencies=[Depends(require_token)])
    def detection_refine_cancel() -> dict[str, Any]:
        return {"cancelled": faces.cancel_detection_rescan()}

    @router.post("/images/reprocess", dependencies=[Depends(require_token)])
    def images_reprocess(payload: dict[str, Any]) -> dict[str, Any]:
        return _start_rescan(payload, require_paths=True)

    @router.post("/index/images", dependencies=[Depends(require_token)])
    def index_images(payload: dict[str, Any]) -> dict[str, Any]:
        paths = payload.get("paths") if isinstance(payload, dict) else None
        if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
            raise HTTPException(status_code=422, detail='expected {"paths": ["...", ...]}')
        try:
            results = faces.index_images(paths)
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return {"results": [result.to_dict() for result in results]}

    @router.post("/index/image", dependencies=[Depends(require_token)])
    async def index_image(file: UploadFile = File(...)) -> dict[str, Any]:  # noqa: B008 - FastAPI upload idiom
        try:
            data = await read_upload(file)
            result = await infer(faces.index_image_bytes, data, filename=file.filename or "upload.jpg")
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return result.to_dict()

    @router.post("/search/image", dependencies=[Depends(require_token)])
    async def search_image(
        file: UploadFile = File(...),  # noqa: B008 - FastAPI upload idiom
        face_index: int = Form(default=0),
        limit: int | None = Form(default=None),
        min_similarity: float | None = Form(default=None),
        offset: int = Form(default=0),
    ) -> dict[str, Any]:
        try:
            data = await read_upload(file)
            page = await infer(
                faces.search_by_image_page, data,
                face_index=face_index,
                limit=limit,
                min_similarity=min_similarity,
                offset=offset,
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return page.to_dict()

    @router.post("/search/embedding", dependencies=[Depends(require_token)])
    def search_embedding(payload: dict[str, Any]) -> dict[str, Any]:
        embedding = payload.get("embedding") if isinstance(payload, dict) else None
        if not isinstance(embedding, list) or not embedding or not all(
            isinstance(v, (int, float)) for v in embedding
        ):
            raise HTTPException(
                status_code=422,
                detail=error_detail("invalid_request", 'expected {"embedding": [0.1, ...]}'),
            )
        try:
            page = faces.search_by_embedding_page(
                embedding,
                limit=payload.get("limit"),
                min_similarity=payload.get("min_similarity"),
                offset=payload.get("offset", 0),
                max_candidates=int(payload.get("max_candidates", 500)),
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return page.to_dict()

    @router.post("/search/images", dependencies=[Depends(require_token)])
    async def search_images(
        files: list[UploadFile] = File(...),  # noqa: B008 - FastAPI upload idiom
        face_index: int = Form(default=0),
        limit: int | None = Form(default=None),
        min_similarity: float | None = Form(default=None),
        offset: int = Form(default=0),
    ) -> dict[str, Any]:
        if len(files) > 20:
            raise HTTPException(
                status_code=422,
                detail=error_detail("too_many_files", "at most 20 reference images are allowed"),
            )
        try:
            blobs = []
            remaining = max_batch_bytes
            for upload in files:
                blob = await read_upload(upload, min(max_upload_bytes, remaining))
                remaining -= len(blob)
                blobs.append(blob)
            page = await infer(
                faces.search_by_images_page, blobs,
                face_index=face_index,
                limit=limit,
                min_similarity=min_similarity,
                offset=offset,
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return page.to_dict()

    @router.get("/search/name", dependencies=[Depends(require_token)])
    def search_by_name(q: str = "") -> dict[str, Any]:
        if not q.strip():
            raise HTTPException(status_code=422, detail="query parameter q must not be empty")
        return {"faces": [face.to_dict() for face in faces.search_by_name(q)]}

    @router.get(
        "/persons",
        dependencies=[Depends(require_token)],
        tags=["persons"],
        summary="List or search named people (paginated)",
    )
    def list_persons(
        q: str | None = None,
        limit: int | None = None,
        offset: int = 0,
        sort: str = "name",
        include_hidden: bool = False,
        after: str | None = None,
    ) -> dict[str, Any]:
        if limit is not None and (limit < 1 or limit > 1000):
            raise HTTPException(
                status_code=422,
                detail=error_detail("invalid_request", "limit must be between 1 and 1000"),
            )
        if offset < 0:
            raise HTTPException(
                status_code=422,
                detail=error_detail("invalid_request", "offset must be >= 0"),
            )
        try:
            page = faces.list_persons_page(
                query=q,
                limit=limit,
                offset=offset,
                sort=sort,
                include_hidden=include_hidden,
                after=after,
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return {
            "persons": [person.to_dict() for person in page["persons"]],
            "page": {
                "total": page["total"],
                "offset": page["offset"],
                "limit": page["limit"],
                "has_more": page["has_more"],
                "next_cursor": page.get("next_cursor"),
            },
        }

    @router.get(
        "/persons/{person_id}",
        dependencies=[Depends(require_token)],
        tags=["persons"],
        summary="Retrieve one person",
    )
    def get_person(person_id: str) -> dict[str, Any]:
        person = faces.get_person(person_id)
        if person is None:
            raise HTTPException(status_code=404, detail=f"unknown person_id: {person_id}")
        return person.to_dict()

    person_metadata_fields = {
        "full_name", "first_name", "middle_names", "last_name",
        "birth_date", "birth_place", "notes",
    }

    @router.patch(
        "/persons/{person_id}",
        dependencies=[Depends(require_token)],
        tags=["persons"],
        summary="Rename a person or update profile fields",
        description=(
            "Accepted fields: full_name (split into first/middle/last), first_name, "
            "middle_names, last_name, birth_date, birth_place, notes and actor. "
            "Changes are written to every face and recorded in assignment history."
        ),
    )
    def update_person(person_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise HTTPException(
                status_code=422,
                detail=error_detail("invalid_request", "expected a JSON object"),
            )
        unknown = sorted(set(payload) - person_metadata_fields - {"actor"})
        if unknown:
            raise HTTPException(
                status_code=422,
                detail=error_detail(
                    "invalid_request", f"unknown field(s): {', '.join(unknown)}"
                ),
            )
        updates = {
            key: value for key, value in payload.items() if key in person_metadata_fields
        }
        if not updates:
            raise HTTPException(
                status_code=422,
                detail=error_detail("invalid_request", "no supported metadata fields supplied"),
            )
        for key, value in updates.items():
            if value is not None and not isinstance(value, (str, int, float)):
                raise HTTPException(
                    status_code=422,
                    detail=error_detail("invalid_request", f"{key} must be a string"),
                )
        try:
            person = faces.update_person(
                person_id, updates, actor=str(payload.get("actor") or "local-user")
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return person.to_dict()

    @router.get(
        "/persons/{person_id}/faces",
        dependencies=[Depends(require_token)],
        tags=["persons"],
        summary="Faces assigned to a person",
    )
    def person_faces(person_id: str) -> dict[str, Any]:
        try:
            person, records = faces.person_with_faces(person_id)
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return {
            "person": person.to_dict() if person else None,
            "faces": [face.to_dict() for face in records],
        }

    @router.get(
        "/persons/{person_id}/media",
        dependencies=[Depends(require_token)],
        tags=["persons"],
        summary="Media files showing a person",
    )
    def person_media(person_id: str, limit: int = 50, offset: int = 0) -> dict[str, Any]:
        if faces.get_person(person_id) is None:
            raise HTTPException(status_code=404, detail=f"unknown person_id: {person_id}")
        try:
            return faces.media_for_persons(
                [person_id], match="any", limit=limit, offset=offset
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)

    @router.get(
        "/persons/{person_id}/stats",
        dependencies=[Depends(require_token)],
        tags=["persons"],
        summary="Counters and dates for one person",
    )
    def person_stats(person_id: str) -> dict[str, Any]:
        try:
            return faces.person_stats(person_id)
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)

    def _thumbnail_response(request: Request, data: bytes) -> Response:
        etag = f'W/"{hashlib.sha1(data).hexdigest()}"'
        if_none_match = str(request.headers.get("if-none-match", "") or "")
        candidates = {part.strip() for part in if_none_match.split(",") if part.strip()}
        headers = {"ETag": etag, "Cache-Control": "private, max-age=300"}
        if etag in candidates or "*" in candidates:
            return Response(status_code=304, headers=headers)
        return Response(content=data, media_type="image/jpeg", headers=headers)

    @router.get(
        "/persons/{person_id}/thumbnail",
        dependencies=[Depends(require_token)],
        tags=["persons"],
        summary="JPEG thumbnail of the person's best reference face",
        responses={
            200: {"content": {"image/jpeg": {}}},
            404: {"description": "Unknown person or image unavailable"},
        },
    )
    def person_thumbnail(person_id: str, request: Request, size: int = 160) -> Any:
        if faces.get_person(person_id) is None:
            raise HTTPException(status_code=404, detail=f"unknown person_id: {person_id}")
        try:
            data = faces.person_thumbnail(person_id, size=size)
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        if not data:
            raise HTTPException(
                status_code=404,
                detail=error_detail("thumbnail_unavailable", "no readable image for this person"),
            )
        return _thumbnail_response(request, data)

    @router.post(
        "/persons/{person_id}/split",
        dependencies=[Depends(require_token)],
        tags=["persons"],
        summary="Separate incorrectly assigned faces from a person",
    )
    def split_person(person_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = payload if isinstance(payload, dict) else {}
        face_ids = body.get("face_ids")
        if not isinstance(face_ids, list) or not all(
            isinstance(item, str) and item.strip() for item in face_ids
        ):
            raise HTTPException(
                status_code=422,
                detail=error_detail("invalid_request", "face_ids must be a list of face ids"),
            )
        try:
            return faces.split_person_faces(
                person_id, face_ids, actor=str(body.get("actor") or "local-user")
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)

    @router.post(
        "/persons/{person_id}/hide",
        dependencies=[Depends(require_token)],
        tags=["persons"],
        summary="Hide a person in default listings",
    )
    def hide_person(person_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload if isinstance(payload, dict) else {}
        try:
            person = faces.hide_person(
                person_id, actor=str(body.get("actor") or "local-user")
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return person.to_dict()

    @router.post(
        "/persons/{person_id}/restore",
        dependencies=[Depends(require_token)],
        tags=["persons"],
        summary="Restore a hidden person",
    )
    def restore_person(person_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload if isinstance(payload, dict) else {}
        try:
            person = faces.restore_person(
                person_id, actor=str(body.get("actor") or "local-user")
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return person.to_dict()

    @router.post(
        "/persons/merge",
        dependencies=[Depends(require_token)],
        tags=["persons"],
        summary="Merge one named person into another",
    )
    def merge_persons(payload: dict[str, Any]) -> dict[str, Any]:
        body = payload if isinstance(payload, dict) else {}
        source = str(body.get("source_person_id") or "").strip()
        target = str(body.get("target_person_id") or "").strip()
        if not source or not target:
            raise HTTPException(
                status_code=422,
                detail=error_detail(
                    "invalid_request", "source_person_id and target_person_id are required"
                ),
            )
        try:
            return faces.merge_persons(
                source, target, actor=str(body.get("actor") or "local-user")
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)

    @router.post(
        "/persons/merge/undo",
        dependencies=[Depends(require_token)],
        tags=["persons"],
        summary="Undo a person merge",
    )
    def undo_merge_persons(payload: dict[str, Any]) -> dict[str, Any]:
        body = payload if isinstance(payload, dict) else {}
        source = str(body.get("source_person_id") or "").strip()
        target = str(body.get("target_person_id") or "").strip()
        merged_at = str(body.get("merged_at") or "").strip()
        if not source or not target or not merged_at:
            raise HTTPException(
                status_code=422,
                detail=error_detail(
                    "invalid_request",
                    "source_person_id, target_person_id and merged_at are required",
                ),
            )
        try:
            return faces.undo_person_merge(
                source, target, merged_at, actor=str(body.get("actor") or "local-user")
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)

    @router.get("/persons/{person_id}/candidates", dependencies=[Depends(require_token)])
    def person_candidates(
        person_id: str, limit: int | None = None, min_similarity: float | None = None
    ) -> dict[str, Any]:
        try:
            hits = faces.candidates_for_person(
                person_id, limit=limit, min_similarity=min_similarity
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return {"hits": [hit.to_dict() for hit in hits]}

    @router.get("/faces/groups", dependencies=[Depends(require_token)])
    def face_groups(
        threshold: float | None = None,
        margin: float | None = None,
        min_size: int = 1,
        limit: int | None = None,
        core_min_size: int | None = None,
        weak_threshold: float | None = None,
        k_neighbors: int | None = None,
        neighbor_backend: str | None = None,
        ivf_nlist: int | None = None,
        ivf_nprobe: int | None = None,
    ) -> dict[str, Any]:
        try:
            clusters = faces.suggest_face_groups(
                threshold=threshold,
                min_size=min_size,
                limit=limit,
                core_min_size=core_min_size,
                margin=margin,
                weak_threshold=weak_threshold,
                k_neighbors=k_neighbors,
                neighbor_backend=neighbor_backend,
                ivf_nlist=ivf_nlist,
                ivf_nprobe=ivf_nprobe,
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return {"clusters": [cluster.to_dict() for cluster in clusters]}

    @router.post("/faces/assign", dependencies=[Depends(require_token)])
    def faces_assign(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        from face_core.incremental_identity import IncrementalPolicy

        body = payload if isinstance(payload, dict) else {}
        face_ids = body.get("face_ids")
        if face_ids is not None and (
            not isinstance(face_ids, list)
            or not all(isinstance(item, str) and item for item in face_ids)
        ):
            raise HTTPException(
                status_code=422,
                detail=error_detail("invalid_request", "face_ids must be a list of strings"),
            )
        raw_limit = body.get("limit")
        try:
            limit = int(raw_limit) if raw_limit is not None else None
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=422,
                detail=error_detail("invalid_request", "limit must be an integer"),
            ) from exc
        if limit is not None and limit < 0:
            raise HTTPException(
                status_code=422,
                detail=error_detail("invalid_request", "limit must be >= 0"),
            )
        raw_candidates = body.get("candidate_results", 80)
        try:
            candidate_results = int(raw_candidates)
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=422,
                detail=error_detail("invalid_request", "candidate_results must be an integer"),
            ) from exc
        if candidate_results < 1:
            raise HTTPException(
                status_code=422,
                detail=error_detail("invalid_request", "candidate_results must be >= 1"),
            )
        policy = None
        raw_policy = body.get("policy")
        if raw_policy is not None:
            if not isinstance(raw_policy, dict):
                raise HTTPException(
                    status_code=422,
                    detail=error_detail("invalid_request", "policy must be an object"),
                )
            allowed = set(IncrementalPolicy.__dataclass_fields__)
            unknown = sorted(set(raw_policy) - allowed)
            if unknown:
                raise HTTPException(
                    status_code=422,
                    detail=error_detail(
                        "invalid_request",
                        f"unknown policy field(s): {', '.join(unknown)}",
                    ),
                )
            overrides: dict[str, Any] = {}
            for key, value in raw_policy.items():
                if key in {"secondary_threshold", "secondary_margin"} and value is None:
                    overrides[key] = None
                    continue
                try:
                    number = float(value)
                except (TypeError, ValueError) as exc:
                    raise HTTPException(
                        status_code=422,
                        detail=error_detail("invalid_request", f"policy.{key} must be numeric"),
                    ) from exc
                if not 0.0 <= number <= 1.0:
                    raise HTTPException(
                        status_code=422,
                        detail=error_detail("invalid_request", f"policy.{key} must be between 0 and 1"),
                    )
                if key in {
                    "min_prototypes_for_full_support",
                }:
                    if not float(number).is_integer():
                        raise HTTPException(
                            status_code=422,
                            detail=error_detail("invalid_request", f"policy.{key} must be an integer"),
                        )
                    overrides[key] = int(number)
                else:
                    overrides[key] = number
            policy = IncrementalPolicy(**overrides)
        try:
            return faces.assign_unassigned_faces(
                face_ids=face_ids,
                apply=bool(body.get("apply", False)),
                limit=limit,
                policy=policy,
                actor=str(body.get("actor") or "incremental"),
                candidate_results=candidate_results,
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)

    @router.get("/faces/feedback", dependencies=[Depends(require_token)])
    def get_identity_feedback() -> dict[str, Any]:
        try:
            return faces.identity_feedback()
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)

    @router.post("/faces/feedback", dependencies=[Depends(require_token)])
    def post_identity_feedback(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload if isinstance(payload, dict) else {}

        def face_id_list(value: Any, name: str) -> list[str] | None:
            if value is None:
                return None
            if not isinstance(value, list) or not all(
                isinstance(item, str) and item.strip() for item in value
            ):
                raise HTTPException(
                    status_code=422,
                    detail=error_detail(
                        "invalid_request", f"{name} must be a list of non-empty strings"
                    ),
                )
            return [item.strip() for item in value]

        face_ids = face_id_list(body.get("face_ids"), "face_ids")
        other_face_ids = face_id_list(body.get("other_face_ids"), "other_face_ids")
        if face_ids is None:
            raise HTTPException(
                status_code=422,
                detail=error_detail("invalid_request", "face_ids is required"),
            )
        try:
            return faces.record_identity_feedback(
                str(body.get("verdict") or ""),
                face_ids,
                other_face_ids=other_face_ids,
                actor=str(body.get("actor") or "local-user"),
                source=str(body.get("source") or "service_api"),
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)

    @router.delete("/faces/feedback", dependencies=[Depends(require_token)])
    def delete_identity_feedback() -> dict[str, Any]:
        try:
            return {"cleared": faces.clear_identity_feedback()}
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)

    @router.post("/cluster/embeddings", dependencies=[Depends(require_token)])
    def cluster_embeddings(payload: dict[str, Any]) -> dict[str, Any]:
        embeddings = payload.get("embeddings") if isinstance(payload, dict) else None
        if not isinstance(embeddings, list) or not all(
            isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v)
            for v in embeddings
        ):
            raise HTTPException(
                status_code=422, detail='expected {"embeddings": [[0.1, ...], ...], "threshold": 0.35}'
            )
        try:
            clusters = faces.cluster_embeddings(
                embeddings,
                threshold=float(payload.get("threshold", 0.35)),
                engine=str(payload.get("engine", "hybrid")),
                margin=float(payload.get("margin", 0.05)),
                core_min_size=int(payload.get("core_min_size", 3)),
                min_size=int(payload.get("min_size", 1)),
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return {"clusters": [cluster.to_dict() for cluster in clusters]}

    @router.get(
        "/faces",
        dependencies=[Depends(require_token)],
        tags=["faces"],
        summary="List faces (filtered and paginated)",
    )
    def list_faces(
        limit: int = 50,
        offset: int = 0,
        sort_by: str | None = None,
        descending: bool = False,
        person_id: str | None = None,
        image_path: str | None = None,
        unnamed: bool | None = None,
        include_hidden: bool = False,
        after: str | None = None,
    ) -> dict[str, Any]:
        if limit < 1 or limit > 1000 or offset < 0:
            raise HTTPException(
                status_code=422,
                detail=error_detail(
                    "invalid_request", "limit must be between 1 and 1000 and offset >= 0"
                ),
            )
        try:
            page = faces.list_faces_page(
                limit=limit,
                offset=offset,
                sort_by=sort_by,
                descending=descending,
                person_id=person_id,
                image_path=image_path,
                unnamed=unnamed,
                include_hidden=include_hidden,
                after=after,
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return {
            "faces": [face.to_dict() for face in page["faces"]],
            "page": {
                "total": page["total"],
                "offset": page["offset"],
                "limit": page["limit"],
                "has_more": page["has_more"],
                "next_cursor": page.get("next_cursor"),
            },
        }

    @router.get(
        "/faces/changes",
        dependencies=[Depends(require_token)],
        tags=["faces"],
        summary="Incremental sync: faces added or updated since a timestamp",
        description=(
            "Returns faces whose added_at or updated_at is newer than `since` "
            "(ISO 8601), ordered by change time and face id. Pass the opaque "
            "`cursor` from the previous response as `after` to fetch the next "
            "page without losing faces that share a timestamp. `total` counts "
            "matching faces from the current cursor onward. Deletions are "
            "reported separately by the /faces/deleted feed (tombstones)."
        ),
    )
    def faces_changes(
        since: str = "", limit: int = 500, after: str | None = None
    ) -> dict[str, Any]:
        if not since.strip():
            raise HTTPException(
                status_code=422,
                detail=error_detail("invalid_request", "since (ISO timestamp) is required"),
            )
        try:
            return faces.faces_changed_since(since, limit=limit, after=after)
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)

    @router.get(
        "/faces/deleted",
        dependencies=[Depends(require_token)],
        tags=["faces"],
        summary="Incremental sync: deleted face tombstones since a timestamp",
        description=(
            "Returns deletion tombstones (face id, deletion time) newer than `since`"
            "(ISO 8601), ordered by deletion time and face id. Pass the opaque `cursor`"
            "from the previous response as `after` to fetch the next page without"
            "losing tombstones that share a timestamp. Tombstones expire after"
            "FACE_TOMBSTONE_RETENTION_DAYS (default 30)."
        ),
    )
    def faces_deleted(
        since: str = "", limit: int = 500, after: str | None = None
    ) -> dict[str, Any]:
        if not since.strip():
            raise HTTPException(
                status_code=422,
                detail=error_detail("invalid_request", "since (ISO timestamp) is required"),
            )
        if limit < 1 or limit > 1000:
            raise HTTPException(
                status_code=422,
                detail=error_detail("invalid_request", "limit must be between 1 and 1000"),
            )
        try:
            return faces.deleted_faces_since(since, limit=limit, after=after)
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)

    @router.get(
        "/index/integrity",
        dependencies=[Depends(require_token)],
        tags=["system"],
        summary="Check the derived SQLite metadata index against vector + sidecar stores",
        description=(
            "Reports schema version, source/index counts, missing, orphaned and"
            "stale entries. Set deep=true to compare every face id and indexed"
            "column value (slow on large libraries; count comparisons are always"
            "exact)."
        ),
    )
    def index_integrity(deep: bool = False) -> dict[str, Any]:
        try:
            return faces.metadata_integrity(deep=bool(deep))
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)

    @router.post(
        "/index/rebuild",
        dependencies=[Depends(require_token)],
        tags=["system"],
        summary="Rebuild the derived SQLite metadata index from vector + sidecar stores",
        description=(
            "Recreates face_metadata.db from ChromaDB and the detected-face sidecar."
            "Safe to run at any time; the source stores are not modified."
        ),
    )
    def index_rebuild() -> dict[str, Any]:
        try:
            return faces.rebuild_metadata_index()
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)

    @router.get(
        "/media/faces",
        dependencies=[Depends(require_token)],
        tags=["media"],
        summary="Faces and people of one media file",
    )
    def media_faces(path: str = "") -> dict[str, Any]:
        if not path.strip():
            raise HTTPException(
                status_code=422,
                detail=error_detail("invalid_request", "path query parameter is required"),
            )
        try:
            return faces.media_faces(path)
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)

    @router.post(
        "/media/batch",
        dependencies=[Depends(require_token)],
        tags=["media"],
        summary="Recognition status and people for many media files",
        description=(
            "Accepts up to 500 paths. Returns per path: indexed flag, face counts, "
            "status (indexed / unembedded_only / not_indexed) and named people. "
            "Set include_faces=true to include face records (bounding boxes)."
        ),
    )
    def media_batch(payload: dict[str, Any]) -> dict[str, Any]:
        body = payload if isinstance(payload, dict) else {}
        paths = body.get("paths")
        if not isinstance(paths, list) or not paths or not all(
            isinstance(path, str) and path.strip() for path in paths
        ):
            raise HTTPException(
                status_code=422,
                detail=error_detail("invalid_request", "paths must be a non-empty list of strings"),
            )
        try:
            return faces.media_batch(paths, include_faces=bool(body.get("include_faces", False)))
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)

    @router.get(
        "/media",
        dependencies=[Depends(require_token)],
        tags=["media"],
        summary="Media files showing one or more people",
    )
    def media_for_persons(
        person_ids: str = "",
        match: str = "any",
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        ids = [part.strip() for part in person_ids.split(",") if part.strip()]
        if not ids:
            raise HTTPException(
                status_code=422,
                detail=error_detail(
                    "invalid_request", "person_ids must be a comma-separated list of person ids"
                ),
            )
        if match not in {"any", "all"}:
            raise HTTPException(
                status_code=422,
                detail=error_detail("invalid_request", "match must be 'any' or 'all'"),
            )
        try:
            return faces.media_for_persons(ids, match=match, limit=limit, offset=offset)
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)

    @router.get(
        "/faces/{face_id}",
        dependencies=[Depends(require_token)],
        tags=["faces"],
        summary="Face metadata (no embedding)",
    )
    def get_face(face_id: str) -> dict[str, Any]:
        face = faces.get_face(face_id)
        if face is None:
            raise HTTPException(status_code=404, detail=f"unknown face_id: {face_id}")
        return face.to_dict()

    @router.get(
        "/faces/{face_id}/thumbnail",
        dependencies=[Depends(require_token)],
        tags=["faces"],
        summary="JPEG thumbnail of the face crop",
        responses={
            200: {"content": {"image/jpeg": {}}},
            404: {"description": "Unknown face or image unavailable"},
        },
    )
    def face_thumbnail(face_id: str, request: Request, size: int = 160) -> Any:
        try:
            data = faces.face_thumbnail(face_id, size=size)
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        if not data:
            raise HTTPException(
                status_code=404,
                detail=error_detail("thumbnail_unavailable", "no readable image for this face"),
            )
        return _thumbnail_response(request, data)

    @router.put(
        "/faces/{face_id}/name",
        dependencies=[Depends(require_token)],
        tags=["faces"],
        summary="Assign a person name to a face",
        description='Body: {"name": "Ada Lovelace", "actor": "optional"}.',
    )
    def assign_name(face_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        name = str(payload.get("name", "")).strip() if isinstance(payload, dict) else ""
        if not name:
            raise HTTPException(status_code=422, detail='expected {"name": "Ada Lovelace"}')
        actor = str(payload.get("actor") or "local-user")
        try:
            person_id = faces.assign_name(face_id, name, actor=actor)
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return {"face_id": face_id, "person_id": person_id, "name": name}

    @router.delete(
        "/faces/{face_id}/name",
        dependencies=[Depends(require_token)],
        tags=["faces"],
        summary="Remove the person name from a face (correct a wrong assignment)",
    )
    def unassign_name(face_id: str, actor: str = "local-user") -> dict[str, Any]:
        if faces.get_face(face_id) is None:
            raise HTTPException(status_code=404, detail=f"unknown face_id: {face_id}")
        try:
            removed = faces.remove_name(face_id, actor=actor)
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return {"face_id": face_id, "person_id": None, "unassigned": bool(removed)}

    @router.post(
        "/faces/{face_id}/reprocess",
        dependencies=[Depends(require_token)],
        tags=["faces"],
        summary="Request recognition (reprocessing) of the face's media file",
    )
    def reprocess_face(face_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload if isinstance(payload, dict) else {}
        try:
            return faces.reprocess_face(face_id, apply=bool(body.get("apply", True)))
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)

    @router.delete(
        "/faces/{face_id}",
        dependencies=[Depends(require_token)],
        tags=["faces"],
        summary="Delete one indexed face",
    )
    def delete_face(face_id: str) -> Any:
        if faces.get_face(face_id) is None:
            raise HTTPException(status_code=404, detail=f"unknown face_id: {face_id}")
        try:
            deleted = faces.delete_face(face_id)
        except FaceServiceError as exc:
            guard_http_error(exc)
        if not deleted:
            raise HTTPException(
                status_code=409,
                detail={"code": "face_not_deleted", "message": "Face was not deleted"},
            )
        return JSONResponse({"face_id": face_id, "deleted": True})

    # REST endpoints: canonical versioned prefix plus legacy root paths.
    app.include_router(router, tags=[])
    app.include_router(router, prefix="/v1")
    # Immich-compatible machine-learning endpoints (/ping, /predict).
    register_immich_routes(app, faces, dependencies=[Depends(require_token)], infer=infer)
    # Added last: ASGI order is outermost first; no multipart parser or ETag
    # state lookup is reached by an unauthorized request.
    app.add_middleware(
        RequestGuard, token=token, max_image_bytes=max_upload_bytes,
        max_batch_bytes=max_batch_bytes, max_json_bytes=max_json_bytes, max_concurrent=max_concurrent,
    )

    return app
