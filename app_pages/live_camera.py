"""Live camera page: detect faces in webcam frames and show stored names.

The browser component captures single frames after the user allows camera
access. Python detects faces, searches the stored index for the closest
named people and returns boxes plus names. Frames stay in memory for the
open page; nothing is written to the index or to disk.
"""
from __future__ import annotations

import base64
import binascii
import io
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from face_core.settings_store import active_recognition_policy, load_settings
from face_core.utils import load_uploaded_image

logger = logging.getLogger(__name__)

LIVE_CAMERA_COMPONENT_NAME = "live_camera"
LIVE_CAMERA_COMPONENT_PATH = Path(__file__).with_name("live_camera_component")
MAX_LIVE_FRAME_BYTES = 2 * 1024 * 1024
MAX_LIVE_FRAME_DATA_URL_CHARS = 4 * 1024 * 1024
MAX_LIVE_MATCH_CANDIDATES = 12
DEFAULT_AMBIGUITY_MARGIN = 0.05


def _person_display_name(metadata: Dict[str, Any]) -> str:
    """Return the stored display name, falling back to its name parts."""
    full_name = str(metadata.get("full_name") or "").strip()
    if full_name:
        return full_name
    parts = [
        str(metadata.get(key) or "").strip()
        for key in ("first_name", "middle_names", "last_name")
    ]
    return " ".join(part for part in parts if part)


def _clamp_location(
    location: Any, width: int, height: int
) -> Optional[tuple[int, int, int, int]]:
    """Return a valid ``(top, right, bottom, left)`` box inside the frame."""
    if isinstance(location, dict):
        try:
            top, right, bottom, left = (
                location["top"],
                location["right"],
                location["bottom"],
                location["left"],
            )
        except (KeyError, TypeError):
            return None
    elif isinstance(location, (tuple, list)) and len(location) == 4:
        top, right, bottom, left = location
    else:
        return None
    try:
        top = max(0, min(height, int(round(float(top)))))
        right = max(0, min(width, int(round(float(right)))))
        bottom = max(0, min(height, int(round(float(bottom)))))
        left = max(0, min(width, int(round(float(left)))))
    except (TypeError, ValueError):
        return None
    if right <= left or bottom <= top:
        return None
    return top, right, bottom, left


def decode_camera_frame(value: Any) -> Optional[np.ndarray]:
    """Decode a browser camera frame into an RGB ``uint8`` array.

    Accepts the component's ``{"frame_id": ..., "image": "data:image/..."}``
    dictionary (or the data URL directly). Size and format limits are checked
    before decoding so a malformed frame cannot exhaust memory.
    """
    data_url = value.get("image") if isinstance(value, dict) else value
    if not isinstance(data_url, str):
        return None
    header, separator, payload = data_url.partition(",")
    if (
        not separator
        or not header.lower().startswith("data:image/")
        or "base64" not in header.lower()
    ):
        return None
    if len(payload) > MAX_LIVE_FRAME_DATA_URL_CHARS:
        return None
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        return None
    if not raw or len(raw) > MAX_LIVE_FRAME_BYTES:
        return None
    image = load_uploaded_image(io.BytesIO(raw))
    if image is None:
        return None
    array = np.asarray(image, dtype=np.uint8)
    if array.ndim != 3 or array.shape[2] != 3 or array.shape[0] < 1 or array.shape[1] < 1:
        return None
    return array


def analyze_live_frame(
    frame_rgb: np.ndarray,
    engine: Any,
    store: Any,
    *,
    threshold: float,
    ambiguity_margin: float = DEFAULT_AMBIGUITY_MARGIN,
    max_candidates: int = MAX_LIVE_MATCH_CANDIDATES,
) -> Dict[str, Any]:
    """Detect faces in one live frame and match them to stored names.

    A name is returned only when a face clearly matches a named person:
    the best similarity must reach ``threshold`` and lead the next stored
    person by more than ``ambiguity_margin``. Unmatched, ambiguous and
    unreadable faces keep ``name`` empty. This function never writes.
    """
    threshold = max(0.0, min(1.0, float(threshold)))
    ambiguity_margin = max(0.0, float(ambiguity_margin))
    result: Dict[str, Any] = {
        "pipeline_compatible": True,
        "detected": 0,
        "faces": [],
        "error": None,
    }
    names_available = True
    try:
        pipeline_status = store.get_embedding_pipeline_status()
    except Exception as exc:  # noqa: BLE001 - detection can still run
        logger.warning("Could not read pipeline status for live camera: %s", exc)
        names_available = False
        result["pipeline_compatible"] = False
        result["error"] = "pipeline_status_failed"
    else:
        if not pipeline_status.get("compatible"):
            names_available = False
            result["pipeline_compatible"] = False
            result["error"] = "pipeline_mismatch"
    if (
        not isinstance(frame_rgb, np.ndarray)
        or frame_rgb.ndim < 2
        or frame_rgb.size == 0
    ):
        result["error"] = "invalid_frame"
        return result
    height, width = int(frame_rgb.shape[0]), int(frame_rgb.shape[1])
    if width < 1 or height < 1:
        result["error"] = "invalid_frame"
        return result

    try:
        locations = list(engine.detect_faces(frame_rgb) or [])
    except Exception as exc:  # noqa: BLE001 - report detection errors as data
        logger.warning("Live camera face detection failed: %s", exc)
        result["error"] = "detection_failed"
        return result
    result["detected"] = len(locations)

    for location in locations:
        box = _clamp_location(location, width, height)
        if box is None:
            continue
        top, right, bottom, left = box
        face: Dict[str, Any] = {
            "box": [
                round(left / width, 6),
                round(top / height, 6),
                round(right / width, 6),
                round(bottom / height, 6),
            ],
            "location": [top, right, bottom, left],
            "name": None,
            "person_id": None,
            "similarity": None,
            "status": "unknown",
            "label": "No stored name",
            "candidates": [],
        }
        if not names_available:
            face["status"] = "names_paused"
            face["label"] = "Names paused"
            result["faces"].append(face)
            continue
        try:
            embedding = engine.extract_face_embedding(frame_rgb, box)
        except Exception as exc:  # noqa: BLE001 - one unreadable face stays visible
            logger.debug("Live camera embedding failed: %s", exc)
            embedding = None
        if embedding is None:
            face["status"] = "no_embedding"
            face["label"] = "Face detected"
            result["faces"].append(face)
            continue

        similar: List[Dict[str, Any]] = []
        try:
            similar = list(
                store.search_similar_faces(
                    embedding,
                    n_results=max(1, int(max_candidates)),
                    min_similarity=threshold,
                )
                or []
            )
        except Exception as exc:  # noqa: BLE001 - keep the frame usable
            logger.warning("Live camera name lookup failed: %s", exc)
            face["status"] = "search_failed"
            face["label"] = "Match failed"
            result["faces"].append(face)
            continue

        best_by_person: Dict[str, Dict[str, Any]] = {}
        for hit in similar:
            metadata = hit.get("metadata") or {}
            person_id = str(metadata.get("person_id") or "").strip()
            if not person_id:
                continue
            name = _person_display_name(metadata)
            if not name:
                continue
            try:
                score = float(hit.get("similarity") or 0.0)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(score):
                continue
            existing = best_by_person.get(person_id)
            if existing is None or score > existing["similarity"]:
                best_by_person[person_id] = {
                    "person_id": person_id,
                    "name": name,
                    "similarity": score,
                }

        candidates = sorted(
            best_by_person.values(),
            key=lambda candidate: candidate["similarity"],
            reverse=True,
        )
        if not candidates:
            result["faces"].append(face)
            continue

        best = candidates[0]
        face["similarity"] = round(float(best["similarity"]), 4)
        face["candidates"] = [
            {
                "person_id": candidate["person_id"],
                "name": candidate["name"],
                "similarity": round(float(candidate["similarity"]), 4),
            }
            for candidate in candidates[:3]
        ]
        runner_up = candidates[1] if len(candidates) > 1 else None
        if (
            runner_up is not None
            and best["similarity"] - runner_up["similarity"] <= ambiguity_margin
        ):
            face["status"] = "ambiguous"
            face["label"] = "Unclear match"
        else:
            face["status"] = "named"
            face["name"] = best["name"]
            face["person_id"] = best["person_id"]
            face["label"] = best["name"]
        result["faces"].append(face)

    return result


def _frame_id_from_value(value: Any) -> Optional[int]:
    """Return the positive integer frame id sent by the camera component."""
    if not isinstance(value, dict):
        return None
    raw = value.get("frame_id")
    if isinstance(raw, bool):
        return None
    try:
        frame_id = int(raw)
    except (TypeError, ValueError):
        return None
    return frame_id if frame_id > 0 else None


def _build_frame_result(
    frame_id: int,
    analysis: Dict[str, Any],
    width: int,
    height: int,
) -> Dict[str, Any]:
    """Build the small JSON payload sent back to the browser component."""
    faces = []
    for face in analysis.get("faces") or []:
        faces.append({
            "box": face.get("box", []),
            "status": face.get("status", "unknown"),
            "label": face.get("label", "No stored name"),
            "name": face.get("name"),
            "similarity": face.get("similarity"),
        })
    return {
        "frame_id": int(frame_id),
        "width": int(width),
        "height": int(height),
        "pipeline_compatible": bool(analysis.get("pipeline_compatible", True)),
        "detected": int(analysis.get("detected", len(faces)) or 0),
        "faces": faces,
        "error": analysis.get("error"),
    }


def _render_face_summary(index: int, face: Dict[str, Any]) -> None:
    """Show one detected face as readable text below the camera preview."""
    status = face.get("status")
    if status == "named":
        name = face.get("name") or "Person"
        similarity = face.get("similarity")
        score_text = (
            f" (similarity {float(similarity):.2f})"
            if isinstance(similarity, (int, float))
            else ""
        )
        st.success(f"Face {index}: **{name}**{score_text}")
    elif status == "ambiguous":
        options = ", ".join(
            f"{candidate.get('name')} ({float(candidate.get('similarity', 0.0)):.2f})"
            for candidate in face.get("candidates") or []
            if candidate.get("name")
        )
        detail = f" Close stored people: {options}." if options else ""
        st.warning(f"Face {index}: unclear match - no name shown.{detail}")
    elif status == "no_embedding":
        st.caption(
            f"Face {index}: detected, but no reliable face features could be extracted."
        )
    elif status == "search_failed":
        st.warning(f"Face {index}: name lookup failed for this frame.")
    elif status == "names_paused":
        st.caption(
            f"Face {index}: detected. Name matching is paused until the face index "
            "is updated."
        )
    elif status == "unknown":
        st.info(f"Face {index}: no stored name matches clearly.")
    else:
        st.caption(f"Face {index}: {face.get('label', 'Face detected')}.")


def render_live_camera_page(show_embedding_pipeline_status) -> None:
    """Render the live webcam page with automatic stored-name display."""
    st.header("Live camera", icon=":material/photo_camera:")
    st.caption(
        "Point your webcam at a face. The page finds faces in the live picture "
        "and shows the stored name automatically when a face clearly matches a "
        "named person. Frames are processed in memory for this open page only; "
        "they are not added to the library and not saved. One frame is checked at "
        "a time, so the refresh rate depends on the device. Scores are ranking "
        "signals, not proof of identity."
    )
    show_embedding_pipeline_status()

    store = st.session_state.vector_store
    settings = load_settings()
    try:
        ambiguity_margin = max(
            0.0, float(active_recognition_policy().grouping_margin)
        )
    except Exception:  # noqa: BLE001 - keep the page usable with defaults
        ambiguity_margin = DEFAULT_AMBIGUITY_MARGIN
    try:
        pipeline_compatible = bool(
            store.get_embedding_pipeline_status().get("compatible")
        )
    except Exception:  # noqa: BLE001 - the warning below explains the pause
        pipeline_compatible = False
    try:
        stats = store.get_collection_stats()
        named_faces = int(stats.get("named_faces", 0) or 0)
    except Exception:  # noqa: BLE001 - audience hint only
        named_faces = 0

    controls_left, controls_right = st.columns([2, 1])
    default_threshold = float(settings.get("similarity_threshold", 0.40))
    default_threshold = min(0.90, max(0.30, default_threshold))
    with controls_left:
        threshold = st.slider(
            "Minimum cosine similarity",
            min_value=0.30,
            max_value=0.90,
            value=default_threshold,
            step=0.05,
            key="live_camera_threshold",
            help=(
                "Higher values make name matches stricter. A face needs a lead "
                f"of at least {ambiguity_margin:.2f} over the next stored person; "
                "otherwise no name is shown. Similarity is a ranking signal, not "
                "a probability."
            ),
        )
    with controls_right:
        live_enabled = st.toggle(
            "Live name recognition",
            value=True,
            key="live_camera_enabled",
            help="Turn off to pause frame checks while the camera stays on.",
        )

    if not pipeline_compatible:
        st.warning(
            "Name matching is paused: the saved face index uses a different face "
            "pipeline. Open **Batch processing**, choose **Update All Images**, and "
            "update all folders."
        )
    elif named_faces == 0:
        st.info(
            "No stored face has a name yet. The camera still shows detected faces, "
            "but it can show names only after you name faces in **Review groups** "
            "or **Face library**."
        )

    component_key = "live_camera_widget"
    widget_value = st.session_state.get(component_key)
    frame_id = _frame_id_from_value(widget_value)
    threshold_key = round(float(threshold), 4)
    result_payload: Optional[Dict[str, Any]] = None

    if frame_id is not None:
        cache = st.session_state.get("live_camera_last_result")
        if (
            isinstance(cache, dict)
            and cache.get("frame_id") == frame_id
            and cache.get("threshold") == threshold_key
            and cache.get("pipeline_compatible") == pipeline_compatible
            and isinstance(cache.get("payload"), dict)
        ):
            result_payload = cache["payload"]
        else:
            frame = decode_camera_frame(widget_value)
            if frame is None:
                analysis: Dict[str, Any] = {
                    "pipeline_compatible": pipeline_compatible,
                    "detected": 0,
                    "faces": [],
                    "error": "invalid_frame",
                }
                width = height = 0
            else:
                height, width = int(frame.shape[0]), int(frame.shape[1])
                analysis = analyze_live_frame(
                    frame,
                    st.session_state.face_engine,
                    store,
                    threshold=threshold,
                    ambiguity_margin=ambiguity_margin,
                )
            result_payload = _build_frame_result(frame_id, analysis, width, height)
            st.session_state["live_camera_last_result"] = {
                "frame_id": frame_id,
                "threshold": threshold_key,
                "pipeline_compatible": pipeline_compatible,
                "payload": result_payload,
            }

    component = components.declare_component(
        LIVE_CAMERA_COMPONENT_NAME, path=str(LIVE_CAMERA_COMPONENT_PATH)
    )
    component(
        enabled=bool(live_enabled),
        result=result_payload,
        height=560,
        key=component_key,
        default=None,
    )

    st.subheader("Faces in the current frame", icon=":material/face:")
    if not live_enabled:
        st.caption(
            "Live name recognition is turned off. Turn it on to check new frames."
        )
    elif result_payload is None:
        st.caption(
            "Click **Start camera** in the player above and allow camera access. "
            "Stored names appear in the picture and in this list."
        )
    elif result_payload.get("error") == "invalid_frame":
        st.warning(
            "The camera frame could not be read. Wait for the next frame or start "
            "the camera again."
        )
    else:
        faces = result_payload.get("faces") or []
        if not faces:
            if not pipeline_compatible:
                st.caption(
                    "Name matching is paused until the face index is updated."
                )
            else:
                st.info(
                    "No face is visible in the current frame. Face the camera in good "
                    "light and keep the face large enough in the picture."
                )
        else:
            if not pipeline_compatible:
                st.caption(
                    f"{len(faces)} face(s) detected - name matching is paused until "
                    "the face index is updated"
                )
            else:
                named_count = sum(
                    1 for face in faces if face.get("status") == "named"
                )
                st.caption(
                    f"{len(faces)} face(s) detected - {named_count} matched to a stored name"
                )
            for index, face in enumerate(faces, start=1):
                _render_face_summary(index, face)
