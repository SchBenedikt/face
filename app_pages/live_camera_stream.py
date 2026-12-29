"""Local WebSocket stream for the Live camera page.

Streamlit custom components send values back through a full app rerun, which
adds about a second per frame. For a live webcam that is too slow. This module
runs a small asyncio WebSocket server on 127.0.0.1 in a daemon thread. The
browser component connects directly with a random per-session token, sends
small JPEG frames as binary messages and receives face boxes and names as
JSON. Frames stay in memory and are never stored.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

LIVE_SESSION_TTL_SECONDS = 12 * 3600
MAX_LIVE_JPEG_BYTES = 2 * 1024 * 1024
MAX_STREAM_MESSAGE_BYTES = MAX_LIVE_JPEG_BYTES + 64
FRAME_ID_HEADER_BYTES = 4


def new_live_session_token() -> str:
    """Return a random token that protects one live stream session."""
    return secrets.token_urlsafe(24)


def encode_frame_message(frame_id: int, jpeg_bytes: bytes) -> bytes:
    """Encode a frame id and JPEG payload for the binary stream protocol."""
    return struct.pack(">I", int(frame_id)) + bytes(jpeg_bytes)


def decode_frame_message(message: bytes) -> Tuple[Optional[int], Optional[np.ndarray]]:
    """Return ``(frame_id, rgb_image)`` for one binary frame message.

    The first four bytes are the big-endian frame id, followed by a JPEG
    image. Invalid or oversized payloads return ``None`` for the image.
    """
    if not isinstance(message, (bytes, bytearray, memoryview)):
        return None, None
    raw = bytes(message)
    if len(raw) < FRAME_ID_HEADER_BYTES + 1:
        return None, None
    frame_id = struct.unpack(">I", raw[:FRAME_ID_HEADER_BYTES])[0]
    payload = raw[FRAME_ID_HEADER_BYTES:]
    if not payload or len(payload) > MAX_LIVE_JPEG_BYTES:
        return frame_id, None
    try:
        buffer = np.frombuffer(payload, dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except Exception:  # noqa: BLE001 - bad frame data is reported as invalid
        image = None
    if (
        image is None
        or image.ndim != 3
        or image.shape[2] != 3
        or image.shape[0] < 1
        or image.shape[1] < 1
    ):
        return frame_id, None
    return frame_id, cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


@dataclass
class LiveCameraSession:
    """Settings and shared objects for one open Live camera page."""

    token: str
    engine: Any
    store: Any
    threshold: float = 0.45
    ambiguity_margin: float = 0.05
    enabled: bool = True
    created_at: float = field(default_factory=time.monotonic)
    touched_at: float = field(default_factory=time.monotonic)

    def touch(self) -> None:
        self.touched_at = time.monotonic()

    def snapshot(self) -> Dict[str, Any]:
        return {
            "token": self.token,
            "engine": self.engine,
            "store": self.store,
            "threshold": float(self.threshold),
            "ambiguity_margin": float(self.ambiguity_margin),
            "enabled": bool(self.enabled),
        }


def analyze_stream_frame(session: LiveCameraSession, message: bytes) -> Dict[str, Any]:
    """Analyze one binary frame message and return the JSON reply payload."""
    from app_pages.live_camera import _build_frame_result, analyze_live_frame

    frame_id, frame = decode_frame_message(message)
    snapshot = session.snapshot()
    if frame is None:
        analysis: Dict[str, Any] = {
            "pipeline_compatible": True,
            "detected": 0,
            "faces": [],
            "error": "invalid_frame",
        }
        return _build_frame_result(int(frame_id or 0), analysis, 0, 0)
    height, width = int(frame.shape[0]), int(frame.shape[1])
    analysis = analyze_live_frame(
        frame,
        snapshot["engine"],
        snapshot["store"],
        threshold=snapshot["threshold"],
        ambiguity_margin=snapshot["ambiguity_margin"],
    )
    return _build_frame_result(int(frame_id or 0), analysis, width, height)


class LiveCameraServer:
    """One local WebSocket endpoint shared by all live camera sessions."""

    def __init__(self, host: Optional[str] = None, port: Optional[int] = None) -> None:
        configured_host = host or os.environ.get("FACE_LIVE_CAMERA_HOST", "127.0.0.1")
        configured_port = port
        if configured_port is None:
            configured_port = int(os.environ.get("FACE_LIVE_CAMERA_PORT", "0"))
        if not 0 <= int(configured_port) <= 65535:
            raise ValueError("FACE_LIVE_CAMERA_PORT must be between 0 and 65535")
        self.host = configured_host
        self.bind_port = int(configured_port)
        self._sessions: Dict[str, LiveCameraSession] = {}
        self._sessions_lock = threading.Lock()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop_future: Optional[asyncio.Future] = None
        self._started = threading.Event()
        self._port: Optional[int] = None
        self._start_error: Optional[str] = None

    @property
    def port(self) -> Optional[int]:
        return self._port

    @property
    def start_error(self) -> Optional[str]:
        return self._start_error

    def ensure_started(self, timeout: float = 5.0) -> Optional[int]:
        """Start the daemon server thread and return the bound port."""
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._started.clear()
                self._start_error = None
                self._thread = threading.Thread(
                    target=self._run,
                    name="live-camera-stream",
                    daemon=True,
                )
                self._thread.start()
        if not self._started.wait(timeout):
            self._start_error = "timeout"
            return None
        return self._port

    def stop(self, timeout: float = 5.0) -> None:
        with self._lock:
            loop = self._loop
            stop_future = self._stop_future
            thread = self._thread
        if (
            loop is not None
            and stop_future is not None
            and not stop_future.done()
        ):
            try:
                loop.call_soon_threadsafe(stop_future.set_result, None)
            except RuntimeError:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout)
        with self._lock:
            self._thread = None
            self._loop = None
            self._stop_future = None
        self._started.clear()

    def _run(self) -> None:
        try:
            asyncio.run(self._serve())
        except Exception as exc:  # noqa: BLE001 - reported to the UI
            logger.warning("Live camera stream server stopped with an error: %s", exc)
            self._start_error = str(exc)
            self._started.set()

    async def _serve(self) -> None:
        try:
            from websockets.asyncio.server import serve  # noqa: PLC0415
        except Exception as exc:  # noqa: BLE001 - optional runtime piece
            self._start_error = f"websockets unavailable: {exc}"
            self._started.set()
            return
        loop = asyncio.get_running_loop()
        self._loop = loop
        self._stop_future = loop.create_future()
        try:
            async with serve(
                self._handle_connection,
                self.host,
                self.bind_port,
                max_size=MAX_STREAM_MESSAGE_BYTES,
                compression=None,
                ping_interval=20,
                ping_timeout=20,
            ) as server:
                sockets = getattr(server, "sockets", None) or []
                if sockets:
                    self._port = int(sockets[0].getsockname()[1])
                self._started.set()
                await self._stop_future
        except Exception as exc:  # noqa: BLE001 - reported to the UI
            self._start_error = str(exc)
            logger.warning("Live camera stream server could not start: %s", exc)
            self._started.set()
        finally:
            self._port = None

    @staticmethod
    def _token_from_path(path: str) -> Optional[str]:
        if not path:
            return None
        clean = str(path).split("?", 1)[0].rstrip("/")
        prefix = "/live/"
        if not clean.startswith(prefix):
            return None
        token = clean[len(prefix):].strip()
        return token or None

    def _prune_sessions_locked(self, now: float) -> None:
        stale = [
            token
            for token, session in self._sessions.items()
            if now - session.touched_at > LIVE_SESSION_TTL_SECONDS
        ]
        for token in stale:
            self._sessions.pop(token, None)

    def register_session(
        self,
        token: str,
        *,
        engine: Any,
        store: Any,
        threshold: float,
        ambiguity_margin: float,
        enabled: bool = True,
    ) -> Tuple[LiveCameraSession, bool]:
        """Create or update one session. Returns ``(session, engine_changed)``."""
        token = str(token or "").strip()
        if not token:
            raise ValueError("token is required")
        now = time.monotonic()
        with self._sessions_lock:
            session = self._sessions.get(token)
            if session is None:
                session = LiveCameraSession(
                    token=token,
                    engine=engine,
                    store=store,
                    threshold=float(threshold),
                    ambiguity_margin=float(ambiguity_margin),
                    enabled=bool(enabled),
                    created_at=now,
                    touched_at=now,
                )
                self._sessions[token] = session
                changed_engine = True
            else:
                changed_engine = session.engine is not engine
                session.engine = engine
                session.store = store
                session.threshold = float(threshold)
                session.ambiguity_margin = float(ambiguity_margin)
                session.enabled = bool(enabled)
                session.touched_at = now
            self._prune_sessions_locked(now)
        return session, changed_engine

    def get_session(self, token: Optional[str]) -> Optional[LiveCameraSession]:
        if not token:
            return None
        with self._sessions_lock:
            return self._sessions.get(str(token))

    def unregister_session(self, token: Optional[str]) -> None:
        if not token:
            return
        with self._sessions_lock:
            self._sessions.pop(str(token), None)

    async def _handle_connection(self, websocket: Any) -> None:
        request = getattr(websocket, "request", None)
        path = (
            getattr(request, "path", None)
            if request is not None
            else getattr(websocket, "path", "")
        )
        token = self._token_from_path(path or "")
        session = self.get_session(token) if token else None
        if session is None:
            try:
                await websocket.close(code=4404, reason="Unknown live camera session")
            except Exception:  # noqa: BLE001 - closing a rejected socket is best effort
                pass
            return
        session.touch()
        try:
            async for message in websocket:
                if isinstance(message, (bytes, bytearray, memoryview)):
                    session.touch()
                    payload = await asyncio.to_thread(
                        analyze_stream_frame, session, bytes(message)
                    )
                    await websocket.send(
                        json.dumps(payload, separators=(",", ":"))
                    )
                else:
                    try:
                        control = json.loads(message)
                    except Exception:  # noqa: BLE001 - ignore malformed control input
                        continue
                    if isinstance(control, dict) and control.get("type") == "ping":
                        await websocket.send(json.dumps({"type": "pong"}))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - closed browser tab or network end
            logger.debug("Live camera stream connection ended: %s", exc)


_server_lock = threading.Lock()
_shared_server: Optional[LiveCameraServer] = None


def get_live_camera_server() -> LiveCameraServer:
    """Return the process-wide live camera stream server (not yet started)."""
    global _shared_server
    with _server_lock:
        if _shared_server is None:
            _shared_server = LiveCameraServer()
        return _shared_server


def _start_warmup(engine: Any, store: Any) -> None:
    warmup = getattr(engine, "warmup", None)
    warmup_search = getattr(engine, "warmup_search", None)
    if not callable(warmup) and not callable(warmup_search):
        return

    def run() -> None:
        try:
            if callable(warmup):
                warmup()
            if callable(warmup_search):
                warmup_search(store)
        except Exception as exc:  # noqa: BLE001 - warmup is best effort
            logger.debug("Live camera warmup failed: %s", exc)

    threading.Thread(
        target=run,
        name="live-camera-warmup",
        daemon=True,
    ).start()


def register_live_session(
    *,
    token: str,
    engine: Any,
    store: Any,
    threshold: float,
    ambiguity_margin: float,
    enabled: bool = True,
) -> LiveCameraSession:
    """Register or update a session and warm a new engine in the background."""
    server = get_live_camera_server()
    session, changed_engine = server.register_session(
        token,
        engine=engine,
        store=store,
        threshold=threshold,
        ambiguity_margin=ambiguity_margin,
        enabled=enabled,
    )
    if changed_engine:
        _start_warmup(engine, store)
    return session


def unregister_live_session(token: Optional[str]) -> None:
    with _server_lock:
        server = _shared_server
    if server is not None and token:
        server.unregister_session(token)
