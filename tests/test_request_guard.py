"""Early auth, wire caps and privacy regression tests; no model/photo download."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from fastapi.testclient import TestClient

from face_service.http_api import create_app
from face_service.models import HealthStatus
from face_service.request_guard import RequestGuard


def test_unauthorized_asgi_request_does_not_read_body_or_call_app():
    events = []

    async def inner(scope, receive, send):
        raise AssertionError("unauthorized request reached the application")

    async def receive():
        raise AssertionError("unauthorized body was consumed")

    async def send(message):
        events.append(message)

    guard = RequestGuard(
        inner, token="secret", max_image_bytes=16, max_batch_bytes=64,
        max_json_bytes=64, max_concurrent=1,
    )
    asyncio.run(guard({
        "type": "http", "method": "POST", "path": "/v1/detect",
        "headers": [(b"content-length", b"1000000000")],
    }, receive, send))
    assert events[0]["status"] == 401
    assert (b"www-authenticate", b"Bearer") in events[0]["headers"]


def test_wire_length_and_chunked_json_rejected_before_service_work():
    svc = SimpleNamespace(
        config=SimpleNamespace(max_image_bytes=64, max_batch_upload_bytes=128,
                               max_json_bytes=64, max_concurrent_requests=1),
        health=lambda: HealthStatus(ok=True, faces=123, images=55, model="private"),
    )
    client=TestClient(create_app(svc,api_token="secret"))
    auth={"Authorization":"Bearer secret"}
    rejected=client.post("/v1/search/embedding",content=b"x"*100,headers=auth)
    assert rejected.status_code==413
    assert rejected.json()["detail"]["code"]=="upload_too_large"
    chunked=client.post("/v1/search/embedding",content=iter([b'{"embedding":[',b"1,"*80,b"0]}"]),
                        headers={**auth,"Content-Type":"application/json"})
    assert chunked.status_code==413, chunked.text
    assert chunked.json()["detail"]["code"]=="upload_too_large"
    assert client.get("/health").json()=={"ok":True,"api_version":"1.4.0"}
    detailed=client.get("/health",headers=auth)
    assert detailed.json()["faces"]==123
    assert "private" in detailed.headers["cache-control"] and "no-store" in detailed.headers["cache-control"]
    assert client.get("/ping").status_code==200


def test_concurrency_slot_is_released_and_response_is_private():
    events=[]
    loop_entered=asyncio.Event()
    release=asyncio.Event()

    async def inner(scope,receive,send):
        loop_entered.set()
        await release.wait()
        await send({"type":"http.response.start","status":200,"headers":[]})
        await send({"type":"http.response.body","body":b"ok"})

    async def receive():
        return {"type":"http.request","body":b"","more_body":False}

    async def send(message):
        events.append(message)

    async def run():
        guard=RequestGuard(inner,token="secret",max_image_bytes=16,max_batch_bytes=64,max_json_bytes=64,max_concurrent=1)
        scope={"type":"http","method":"GET","path":"/v1/faces","headers":[(b"authorization",b"Bearer secret")]}
        first=asyncio.create_task(guard(scope,receive,send))
        await loop_entered.wait()
        await guard(scope,receive,send)
        assert events[0]["status"]==503
        release.set()
        await first
        await guard(scope,receive,send)
    asyncio.run(run())
    starts=[event for event in events if event["type"]=="http.response.start"]
    assert [v["status"] for v in starts]==[503,200,200]
    assert (b"cache-control",b"private, no-store") in starts[1]["headers"]


def test_cli_preserves_limits_and_requires_explicit_remote_access(monkeypatch,tmp_path):
    import uvicorn
    from face_service import __main__, http_api, service

    monkeypatch.delenv("FACE_SERVICE_TOKEN",raising=False)
    monkeypatch.delenv("FACE_SERVICE_ALLOW_UNAUTHENTICATED",raising=False)
    assert __main__.main(["--host","0.0.0.0"])==2
    monkeypatch.setenv("FACE_SERVICE_TOKEN","secret")
    monkeypatch.setenv("FACE_SERVICE_MAX_IMAGE_BYTES","12345")
    monkeypatch.setenv("FACE_SERVICE_MAX_BATCH_BYTES","76543")
    monkeypatch.setenv("FACE_SERVICE_MAX_CONCURRENT","2")
    monkeypatch.setenv("FACE_SERVICE_ALLOWED_ROOTS",str(tmp_path))
    seen={}
    def factory(config):
        seen["config"]=config
        return object()
    monkeypatch.setattr(service,"FaceService",factory)
    monkeypatch.setattr(http_api,"create_app",lambda svc: object())
    monkeypatch.setattr(uvicorn,"run",lambda app,**kwargs: seen.update(kwargs))
    assert __main__.main(["--host","0.0.0.0","--data-dir",str(tmp_path/"data")])==0
    config=seen["config"]
    assert config.max_image_bytes==12345 and config.max_batch_upload_bytes==76543
    assert config.max_concurrent_requests==2 and config.allowed_roots==(tmp_path,)
    assert config.resolve_data_dir()==tmp_path/"data"
    assert seen["access_log"] is False and seen["workers"]==1
