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

import asyncio
import os
import threading
from typing import Any

try:  # Optional extra ("smart-face-recognition[service]"); resolved at module level so
    # FastAPI can evaluate the endpoint annotations defined in create_app().
    from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse
    from starlette.exceptions import HTTPException as StarletteHTTPException
except ImportError:  # pragma: no cover - exercised only without the extra
    Depends = FastAPI = File = Form = Header = HTTPException = UploadFile = None  # type: ignore[assignment]
    RequestValidationError = StarletteHTTPException = None  # type: ignore[assignment]
    JSONResponse = None  # type: ignore[assignment]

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

__all__ = ["create_app"]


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

    faces = service or FaceService(config or FaceServiceConfig.from_env())
    token = (api_token if api_token is not None else os.environ.get("FACE_SERVICE_TOKEN", "")).strip()

    app = FastAPI(
        title="Face Search Service",
        description=(
            "Local face indexing/search service. Scores are cosine similarities "
            "(ranking signals), not identity probabilities."
        ),
        version="1.2.0",
    )
    app.state.face_service = faces

    def require_token(authorization: str | None = Header(default=None)) -> None:
        if not token:
            return
        expected = f"Bearer {token}"
        if authorization != expected:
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
    request_slots = threading.BoundedSemaphore(max_concurrent)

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

    @app.middleware("http")
    async def limit_concurrent_requests(request: Any, call_next: Any) -> Any:
        path = str(getattr(request.url, "path", "/"))
        if path in {"/health", "/ping"} or path.startswith("/docs") or path.startswith("/openapi"):
            return await call_next(request)
        acquired = await asyncio.to_thread(request_slots.acquire, True, 1.0)
        if not acquired:
            return JSONResponse(
                status_code=503,
                content={
                    "detail": error_detail(
                        "service_busy",
                        "too many concurrent requests; retry shortly",
                    )
                },
                headers={"Retry-After": "1"},
            )
        try:
            return await call_next(request)
        finally:
            request_slots.release()

    @app.get("/health")
    def health() -> dict[str, Any]:
        return faces.health().to_dict()

    @app.get("/stats", dependencies=[Depends(require_token)])
    def stats() -> dict[str, Any]:
        return faces.stats()

    @app.get("/detection/capabilities", dependencies=[Depends(require_token)])
    def detection_capabilities() -> dict[str, Any]:
        return faces.detection_capabilities()

    @app.post("/detection/configure", dependencies=[Depends(require_token)])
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

    @app.post("/detect", dependencies=[Depends(require_token)])
    async def detect(
        file: UploadFile = File(...),  # noqa: B008 - FastAPI upload idiom
        include_embeddings: bool = Form(default=False),
    ) -> dict[str, Any]:
        try:
            data = await read_upload(file)
            return faces.detect_faces_detailed(
                data, include_embeddings=include_embeddings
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

    @app.post("/detection/refine", dependencies=[Depends(require_token)])
    def detection_refine(payload: dict[str, Any]) -> dict[str, Any]:
        return _start_rescan(payload)

    @app.get("/detection/refine/status", dependencies=[Depends(require_token)])
    def detection_refine_status() -> dict[str, Any]:
        return faces.detection_rescan_status()

    @app.post("/detection/refine/cancel", dependencies=[Depends(require_token)])
    def detection_refine_cancel() -> dict[str, Any]:
        return {"cancelled": faces.cancel_detection_rescan()}

    @app.post("/images/reprocess", dependencies=[Depends(require_token)])
    def images_reprocess(payload: dict[str, Any]) -> dict[str, Any]:
        return _start_rescan(payload, require_paths=True)

    @app.post("/index/images", dependencies=[Depends(require_token)])
    def index_images(payload: dict[str, Any]) -> dict[str, Any]:
        paths = payload.get("paths") if isinstance(payload, dict) else None
        if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
            raise HTTPException(status_code=422, detail='expected {"paths": ["...", ...]}')
        try:
            results = faces.index_images(paths)
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return {"results": [result.to_dict() for result in results]}

    @app.post("/index/image", dependencies=[Depends(require_token)])
    async def index_image(file: UploadFile = File(...)) -> dict[str, Any]:  # noqa: B008 - FastAPI upload idiom
        try:
            data = await read_upload(file)
            result = faces.index_image_bytes(data, filename=file.filename or "upload.jpg")
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return result.to_dict()

    @app.post("/search/image", dependencies=[Depends(require_token)])
    async def search_image(
        file: UploadFile = File(...),  # noqa: B008 - FastAPI upload idiom
        face_index: int = Form(default=0),
        limit: int | None = Form(default=None),
        min_similarity: float | None = Form(default=None),
        offset: int = Form(default=0),
    ) -> dict[str, Any]:
        try:
            data = await read_upload(file)
            page = faces.search_by_image_page(
                data,
                face_index=face_index,
                limit=limit,
                min_similarity=min_similarity,
                offset=offset,
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return page.to_dict()

    @app.post("/search/embedding", dependencies=[Depends(require_token)])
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

    @app.post("/search/images", dependencies=[Depends(require_token)])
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
            blobs = [await read_upload(upload) for upload in files]
            page = faces.search_by_images_page(
                blobs,
                face_index=face_index,
                limit=limit,
                min_similarity=min_similarity,
                offset=offset,
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return page.to_dict()

    @app.get("/search/name", dependencies=[Depends(require_token)])
    def search_by_name(q: str = "") -> dict[str, Any]:
        if not q.strip():
            raise HTTPException(status_code=422, detail="query parameter q must not be empty")
        return {"faces": [face.to_dict() for face in faces.search_by_name(q)]}

    @app.get("/persons", dependencies=[Depends(require_token)])
    def list_persons() -> dict[str, Any]:
        return {"persons": [person.to_dict() for person in faces.list_persons()]}

    @app.get("/persons/{person_id}", dependencies=[Depends(require_token)])
    def get_person(person_id: str) -> dict[str, Any]:
        person = faces.get_person(person_id)
        if person is None:
            raise HTTPException(status_code=404, detail=f"unknown person_id: {person_id}")
        return person.to_dict()

    @app.get("/persons/{person_id}/faces", dependencies=[Depends(require_token)])
    def person_faces(person_id: str) -> dict[str, Any]:
        try:
            records = faces.faces_of_person(person_id)
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        person = faces.get_person(person_id)
        return {
            "person": person.to_dict() if person else None,
            "faces": [face.to_dict() for face in records],
        }

    @app.get("/persons/{person_id}/candidates", dependencies=[Depends(require_token)])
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

    @app.get("/faces/groups", dependencies=[Depends(require_token)])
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

    @app.post("/faces/assign", dependencies=[Depends(require_token)])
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

    @app.get("/faces/feedback", dependencies=[Depends(require_token)])
    def get_identity_feedback() -> dict[str, Any]:
        try:
            return faces.identity_feedback()
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)

    @app.post("/faces/feedback", dependencies=[Depends(require_token)])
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

    @app.delete("/faces/feedback", dependencies=[Depends(require_token)])
    def delete_identity_feedback() -> dict[str, Any]:
        try:
            return {"cleared": faces.clear_identity_feedback()}
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)

    @app.post("/cluster/embeddings", dependencies=[Depends(require_token)])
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

    @app.get("/faces", dependencies=[Depends(require_token)])
    def list_faces(
        limit: int = 50,
        offset: int = 0,
        sort_by: str | None = None,
        descending: bool = False,
    ) -> dict[str, Any]:
        if limit < 1 or offset < 0:
            raise HTTPException(status_code=422, detail="limit must be >= 1 and offset >= 0")
        try:
            records = faces.list_faces(
                limit=limit, offset=offset, sort_by=sort_by, descending=descending
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"faces": [face.to_dict() for face in records]}

    @app.get("/faces/{face_id}", dependencies=[Depends(require_token)])
    def get_face(face_id: str) -> dict[str, Any]:
        face = faces.get_face(face_id)
        if face is None:
            raise HTTPException(status_code=404, detail=f"unknown face_id: {face_id}")
        return face.to_dict()

    @app.put("/faces/{face_id}/name", dependencies=[Depends(require_token)])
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

    @app.delete("/faces/{face_id}", dependencies=[Depends(require_token)])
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

    # Immich-compatible machine-learning endpoints (/ping, /predict).
    register_immich_routes(app, faces, dependencies=[Depends(require_token)])

    return app
