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

import os
from typing import Any

try:  # Optional extra ("smart-face-recognition[service]"); resolved at module level so
    # FastAPI can evaluate the endpoint annotations defined in create_app().
    from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
    from fastapi.responses import JSONResponse
except ImportError:  # pragma: no cover - exercised only without the extra
    Depends = FastAPI = File = Form = Header = HTTPException = UploadFile = None  # type: ignore[assignment]
    JSONResponse = None  # type: ignore[assignment]

from .config import FaceServiceConfig
from .errors import FaceNotFoundError, FaceServiceError, InvalidImageError, NoFaceDetectedError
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
        version="1.1.1",
    )
    app.state.face_service = faces

    def require_token(authorization: str | None = Header(default=None)) -> None:
        if not token:
            return
        expected = f"Bearer {token}"
        if authorization != expected:
            raise HTTPException(status_code=401, detail="invalid or missing bearer token")

    def guard_http_error(exc: Exception) -> Any:
        if isinstance(exc, NoFaceDetectedError):
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if isinstance(exc, InvalidImageError):
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if isinstance(exc, FaceNotFoundError):
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if isinstance(exc, ValueError):
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if isinstance(exc, FaceServiceError):
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        raise exc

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
        data = await file.read()
        try:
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
        except FaceServiceError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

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
        results = faces.index_images(paths)
        return {"results": [result.to_dict() for result in results]}

    @app.post("/index/image", dependencies=[Depends(require_token)])
    async def index_image(file: UploadFile = File(...)) -> dict[str, Any]:  # noqa: B008 - FastAPI upload idiom
        data = await file.read()
        result = faces.index_image_bytes(data, filename=file.filename or "upload.jpg")
        return result.to_dict()

    @app.post("/search/image", dependencies=[Depends(require_token)])
    async def search_image(
        file: UploadFile = File(...),  # noqa: B008 - FastAPI upload idiom
        face_index: int = Form(default=0),
        limit: int | None = Form(default=None),
        min_similarity: float | None = Form(default=None),
    ) -> dict[str, Any]:
        data = await file.read()
        try:
            hits = faces.search_by_image(
                data, face_index=face_index, limit=limit, min_similarity=min_similarity
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return {"hits": [hit.to_dict() for hit in hits]}

    @app.post("/search/embedding", dependencies=[Depends(require_token)])
    def search_embedding(payload: dict[str, Any]) -> dict[str, Any]:
        embedding = payload.get("embedding") if isinstance(payload, dict) else None
        if not isinstance(embedding, list) or not embedding or not all(
            isinstance(v, (int, float)) for v in embedding
        ):
            raise HTTPException(status_code=422, detail='expected {"embedding": [0.1, ...]}')
        try:
            hits = faces.search_by_embedding(
                embedding,
                limit=payload.get("limit"),
                min_similarity=payload.get("min_similarity"),
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return {"hits": [hit.to_dict() for hit in hits]}

    @app.post("/search/images", dependencies=[Depends(require_token)])
    async def search_images(
        files: list[UploadFile] = File(...),  # noqa: B008 - FastAPI upload idiom
        face_index: int = Form(default=0),
        limit: int | None = Form(default=None),
        min_similarity: float | None = Form(default=None),
    ) -> dict[str, Any]:
        blobs = [await upload.read() for upload in files]
        try:
            hits = faces.search_by_images(
                blobs, face_index=face_index, limit=limit, min_similarity=min_similarity
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return {"hits": [hit.to_dict() for hit in hits]}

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
        min_size: int = 1,
        limit: int | None = None,
        core_min_size: int | None = None,
    ) -> dict[str, Any]:
        try:
            clusters = faces.suggest_face_groups(
                threshold=threshold,
                min_size=min_size,
                limit=limit,
                core_min_size=core_min_size,
            )
        except (FaceServiceError, ValueError) as exc:
            guard_http_error(exc)
        return {"clusters": [cluster.to_dict() for cluster in clusters]}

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
                embeddings, threshold=float(payload.get("threshold", 0.35))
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
        return JSONResponse({"face_id": face_id, "deleted": faces.delete_face(face_id)})

    # Immich-compatible machine-learning endpoints (/ping, /predict).
    register_immich_routes(app, faces, dependencies=[Depends(require_token)])

    return app
