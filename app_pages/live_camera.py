"""Live camera page: detect faces in webcam frames and show stored names.

The browser component streams small JPEG frames over a local WebSocket
connection to a background server thread. Python detects faces with the
fast live pipeline, searches the stored index for the closest named people
and returns boxes plus names. Frames stay in memory for the open page only;
nothing is written to the index or to disk.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from app_pages.live_camera_stream import (
    get_live_camera_server,
    new_live_session_token,
    register_live_session,
    unregister_live_session,
)
from face_core.live_pipeline import FastLiveEngine
from face_core.settings_store import active_recognition_policy, load_settings

logger = logging.getLogger(__name__)

LIVE_CAMERA_COMPONENT_NAME = "live_camera"
LIVE_CAMERA_COMPONENT_PATH = Path(__file__).with_name("live_camera_component")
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


def release_live_camera_session(state: Any) -> None:
    """Stop the local live stream session for one Streamlit session."""
    token = state.pop("live_camera_session_token", None)
    state.pop("live_camera_engine", None)
    if token:
        unregister_live_session(str(token))


def render_live_camera_page(show_embedding_pipeline_status) -> None:
    """Render the live webcam page with automatic stored-name display."""
    st.header("Live camera", icon=":material/photo_camera:")
    st.caption(
        "Point your webcam at a face. The page detects faces live in the video "
        "and shows the stored name automatically when a face clearly matches a "
        "named person. Frames are processed in memory for this open page only; "
        "they are not added to the library and not saved. Scores are ranking "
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

    server = get_live_camera_server()
    stream_port = server.ensure_started()
    component_args: Dict[str, Any] = {"enabled": bool(live_enabled)}
    if stream_port:
        token = st.session_state.get("live_camera_session_token")
        if not isinstance(token, str) or not token:
            token = new_live_session_token()
            st.session_state["live_camera_session_token"] = token
        current_engine = st.session_state.get("face_engine")
        fast_engine = st.session_state.get("live_camera_engine")
        if (
            not isinstance(fast_engine, FastLiveEngine)
            or fast_engine.engine is not current_engine
        ):
            fast_engine = FastLiveEngine(current_engine)
            st.session_state["live_camera_engine"] = fast_engine
        register_live_session(
            token=token,
            engine=fast_engine,
            store=store,
            threshold=threshold,
            ambiguity_margin=ambiguity_margin,
            enabled=bool(live_enabled),
        )
        component_args["stream_port"] = int(stream_port)
        component_args["stream_token"] = token
    else:
        st.error(
            "The live stream service could not start on this device. "
            "Restart the app and reload this page."
        )

    component = components.declare_component(
        LIVE_CAMERA_COMPONENT_NAME, path=str(LIVE_CAMERA_COMPONENT_PATH)
    )
    component(
        **component_args,
        height=560,
        key="live_camera_widget",
        default=None,
    )

    if not live_enabled:
        st.caption(
            "Live name recognition is turned off. Turn it on to check new frames."
        )
    else:
        st.caption(
            "Green boxes show a clear stored-name match, orange boxes an unclear "
            "match, and amber boxes a detected face without a stored name. Faces "
            "and names update live in the picture above; frames stay in memory."
        )
