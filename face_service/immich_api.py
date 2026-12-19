"""Immich-compatible machine-learning endpoints for :class:`FaceService`.

Immich talks to its machine-learning container through a small HTTP contract:
``GET /ping`` for readiness and ``POST /predict`` (multipart form with an
``entries`` JSON field plus an ``image`` or ``text`` field) for inference.
For face tasks Immich sends a ``facial-recognition`` request with detection
and recognition slots and expects one JSON object back::

    {
      "facial-recognition": [
        {
          "boundingBox": {"x1": 10, "y1": 20, "x2": 110, "y2": 140},
          "embedding": "[0.1, 0.2, ...]",
          "score": 1.0
        }
      ],
      "imageHeight": 800,
      "imageWidth": 1200
    }

The embedding is a JSON array serialized as a string, exactly like the
upstream Immich ML service. The server matches these embeddings against its
own database, so this adapter returns vectors (normal ``FaceService`` APIs
never do). Other Immich tasks (CLIP smart search, OCR) are not implemented
and get a clear 422 response.

Point Immich at this service with
``IMMICH_MACHINE_LEARNING_URL=http://127.0.0.1:8000``. Leave
``FACE_SERVICE_TOKEN`` unset for a direct Immich connection on loopback,
because Immich does not send a bearer token.
"""

from __future__ import annotations

import json
from typing import Any

try:  # Optional extra ("smart-face-recognition[service]")
    from fastapi import File, Form, HTTPException, UploadFile
    from fastapi.responses import PlainTextResponse
except ImportError:  # pragma: no cover - only without the service extra
    File = Form = HTTPException = UploadFile = None  # type: ignore[assignment]
    PlainTextResponse = None  # type: ignore[assignment]

from .errors import FaceServiceError, InvalidImageError
from face_core.model_registry import is_supported_model, normalise_model_id


def _parse_entries(raw: str) -> list[dict[str, Any]]:
    """Accept both Immich request shapes: one request object or a list."""
    if not isinstance(raw, str) or not raw.strip():
        raise HTTPException(status_code=422, detail="Invalid request format: entries is empty")
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid request format: {exc}") from exc
    if isinstance(parsed, dict):
        return [parsed]
    if isinstance(parsed, list) and all(isinstance(item, dict) for item in parsed):
        return parsed
    raise HTTPException(status_code=422, detail="Invalid request format: entries must be a JSON object or list")


def _face_task(entries: list[dict[str, Any]]) -> tuple[bool, bool]:
    """Return ``(wants_detection, wants_recognition)`` for face requests."""
    detection = False
    recognition = False
    for request in entries:
        face_request = request.get("facial-recognition")
        if face_request is None:
            face_request = request.get("facial_recognition")
        if not isinstance(face_request, dict):
            continue
        if isinstance(face_request.get("detection"), dict):
            detection = True
        if isinstance(face_request.get("recognition"), dict):
            recognition = True
    return detection, recognition


def _requested_face_models(entries: list[dict[str, Any]]) -> list[str]:
    """Collect explicit model selections from facial-recognition requests."""
    names: list[str] = []
    for request in entries:
        face_request = request.get("facial-recognition")
        if face_request is None:
            face_request = request.get("facial_recognition")
        if not isinstance(face_request, dict):
            continue
        for task in ("detection", "recognition"):
            slot = face_request.get(task)
            if isinstance(slot, dict):
                model_name = str(slot.get("modelName") or "").strip()
                if model_name:
                    names.append(model_name)
    return names


def register_immich_routes(app: Any, faces: Any, *, dependencies: list[Any] | None = None) -> None:
    """Add the Immich ML endpoints (``/``, ``/ping``, ``/predict``) to ``app``.

    ``dependencies`` (e.g. a bearer-token guard) applies to ``/predict`` only;
    Immich checks ``/`` and ``/ping`` before it sends any configured header.
    """

    @app.get("/")
    def immich_root() -> dict[str, str]:
        return {"message": "Immich ML"}

    @app.get("/ping")
    def immich_ping() -> Any:
        return PlainTextResponse("pong")

    @app.post("/predict", dependencies=dependencies or [])
    async def immich_predict(
        entries: str = Form(default=""),
        image: UploadFile | None = File(default=None),  # noqa: B008 - FastAPI upload idiom
        text: str | None = Form(default=None),
    ) -> dict[str, Any]:
        parsed = _parse_entries(entries)
        wants_detection, wants_recognition = _face_task(parsed)
        if not (wants_detection or wants_recognition):
            raise HTTPException(
                status_code=422,
                detail=(
                    "No supported model task requested. This service implements "
                    "Immich facial-recognition tasks only."
                ),
            )
        active_model = getattr(faces, "model_name", None)
        for requested_model in _requested_face_models(parsed):
            if not is_supported_model(requested_model):
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Unsupported facial recognition model: {requested_model}. "
                        "Configure Immich to use a model supported by this service."
                    ),
                )
            if active_model and (
                normalise_model_id(requested_model)
                != normalise_model_id(active_model)
            ):
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Requested model {requested_model} is not active; "
                        f"this service is configured with {active_model}."
                    ),
                )
        if image is None:
            if text is not None:
                raise HTTPException(
                    status_code=422,
                    detail="Text tasks are not supported; send an image for facial recognition.",
                )
            raise HTTPException(status_code=400, detail="Either image or text must be provided")

        data = await image.read()
        try:
            result = faces.detect_faces_with_embeddings(data)
        except InvalidImageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FaceServiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        # The engine may be created lazily during the first request; check the
        # active model again so a mismatched request is never silently served.
        active_model = getattr(faces, "model_name", None)
        if active_model:
            for requested_model in _requested_face_models(parsed):
                if normalise_model_id(requested_model) != normalise_model_id(
                    active_model
                ):
                    raise HTTPException(
                        status_code=422,
                        detail=(
                            f"Requested model {requested_model} is not active; "
                            f"this service is configured with {active_model}."
                        ),
                    )

        faces_out = []
        for face in result["faces"]:
            box = face["box"]
            faces_out.append({
                "boundingBox": {
                    "x1": box.left,
                    "y1": box.top,
                    "x2": box.right,
                    "y2": box.bottom,
                },
                "embedding": json.dumps(face["embedding"]) if wants_recognition else "",
                "score": float(face.get("score", 1.0)),
            })
        return {
            "facial-recognition": faces_out,
            "imageHeight": result["height"],
            "imageWidth": result["width"],
        }
