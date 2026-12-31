"""OpenAPI contract tests for the REST and Immich-compatible routes.

These tests protect the documented HTTP surface against accidental route
removal, renamed query/form parameters or lost request bodies. They do not
start a network server; FastAPI's generated ``/openapi.json`` is read through
the in-process test client.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi", reason="service extra not installed")
pytest.importorskip("httpx", reason="TestClient needs httpx")

EXPECTED_ROUTES = {
    ("/health", "get"),
    ("/stats", "get"),
    ("/detection/capabilities", "get"),
    ("/detection/configure", "post"),
    ("/detect", "post"),
    ("/detection/refine", "post"),
    ("/detection/refine/status", "get"),
    ("/detection/refine/cancel", "post"),
    ("/images/reprocess", "post"),
    ("/index/images", "post"),
    ("/index/image", "post"),
    ("/search/image", "post"),
    ("/search/embedding", "post"),
    ("/search/images", "post"),
    ("/search/name", "get"),
    ("/persons", "get"),
    ("/persons/{person_id}", "get"),
    ("/persons/{person_id}/faces", "get"),
    ("/persons/{person_id}/candidates", "get"),
    ("/faces/groups", "get"),
    ("/faces/assign", "post"),
    ("/faces/feedback", "get"),
    ("/faces/feedback", "post"),
    ("/faces/feedback", "delete"),
    ("/cluster/embeddings", "post"),
    ("/faces", "get"),
    ("/faces/{face_id}", "get"),
    ("/faces/{face_id}/name", "put"),
    ("/faces/{face_id}", "delete"),
    ("/capabilities", "get"),
    ("/processing/status", "get"),
    ("/processing/errors", "get"),
    ("/persons/{person_id}", "patch"),
    ("/persons/{person_id}/split", "post"),
    ("/persons/{person_id}/hide", "post"),
    ("/persons/{person_id}/restore", "post"),
    ("/persons/{person_id}/media", "get"),
    ("/persons/{person_id}/stats", "get"),
    ("/persons/{person_id}/thumbnail", "get"),
    ("/persons/merge", "post"),
    ("/persons/merge/undo", "post"),
    ("/faces/changes", "get"),
    ("/faces/deleted", "get"),
    ("/index/integrity", "get"),
    ("/index/rebuild", "post"),
    ("/faces/{face_id}/thumbnail", "get"),
    ("/faces/{face_id}/name", "delete"),
    ("/faces/{face_id}/reprocess", "post"),
    ("/media", "get"),
    ("/media/faces", "get"),
    ("/media/batch", "post"),
    ("/", "get"),
    ("/ping", "get"),
    ("/predict", "post"),
}


def _client():
    from fastapi.testclient import TestClient

    from face_service.http_api import create_app

    service = SimpleNamespace(
        config=SimpleNamespace(max_image_bytes=1024 * 1024, max_concurrent_requests=4)
    )
    return TestClient(create_app(service))


def _openapi() -> dict:
    response = _client().get("/openapi.json")
    assert response.status_code == 200, response.text
    return response.json()


def _operation(schema: dict, path: str, method: str) -> dict:
    return schema["paths"][path][method]


def _query_parameters(operation: dict) -> set[str]:
    return {
        parameter["name"]
        for parameter in operation.get("parameters", [])
        if parameter.get("in") == "query"
    }


def _request_body_properties(schema: dict, operation: dict, content_type: str) -> set[str]:
    content = operation["requestBody"]["content"]
    assert content_type in content, f"missing request content type {content_type}"
    body_schema = content[content_type]["schema"]
    if "$ref" in body_schema:
        name = body_schema["$ref"].rsplit("/", 1)[-1]
        body_schema = schema["components"]["schemas"][name]
    return set(body_schema.get("properties", {}))


def test_openapi_document_and_documented_routes():
    schema = _openapi()
    assert schema["openapi"].startswith("3.")
    assert schema["info"]["title"] == "Face Search Service"
    assert schema["info"]["version"] == "1.4.0"
    assert schema["info"]["description"].startswith("Local face indexing/search service")
    # Every REST endpoint is also exposed under the versioned /v1 prefix.
    for path, method in sorted(EXPECTED_ROUTES):
        if path in {"/", "/ping", "/predict"}:
            continue
        versioned = f"/v1{path}"
        assert versioned in schema["paths"], f"missing versioned path {versioned}"
        assert method in schema["paths"][versioned], f"missing {method.upper()} {versioned}"
    for path, method in sorted(EXPECTED_ROUTES):
        assert path in schema["paths"], f"missing OpenAPI path {path}"
        assert method in schema["paths"][path], f"missing {method.upper()} {path}"

    http = _client()
    assert http.get("/docs").status_code == 200


def test_openapi_grouping_and_search_contract():
    schema = _openapi()

    groups = _operation(schema, "/faces/groups", "get")
    assert {
        "threshold",
        "margin",
        "min_size",
        "limit",
        "core_min_size",
        "weak_threshold",
        "k_neighbors",
        "neighbor_backend",
        "ivf_nlist",
        "ivf_nprobe",
    } <= _query_parameters(groups)

    faces = _operation(schema, "/faces", "get")
    assert {"limit", "offset", "sort_by", "descending", "after"} <= _query_parameters(faces)

    # JSON body endpoints accept a documented application/json object even
    # when field validation is intentionally manual in the handler.
    for path in (
        "/faces/assign",
        "/faces/feedback",
        "/cluster/embeddings",
        "/search/embedding",
    ):
        operation = _operation(schema, path, "post")
        content = operation["requestBody"]["content"]
        assert "application/json" in content, f"missing JSON body for {path}"
        body_schema = content["application/json"]["schema"]
        schema_types = {body_schema.get("type")}
        schema_types.update(
            item.get("type") for item in body_schema.get("anyOf", []) if isinstance(item, dict)
        )
        assert "object" in schema_types, f"{path} body must allow an object"

    search_image = _operation(schema, "/search/image", "post")
    assert {
        "file",
        "face_index",
        "limit",
        "min_similarity",
        "offset",
    } <= _request_body_properties(schema, search_image, "multipart/form-data")

    detect = _operation(schema, "/detect", "post")
    assert {"file", "include_embeddings"} <= _request_body_properties(
        schema, detect, "multipart/form-data"
    )


def test_openapi_immich_and_assignment_contract():
    schema = _openapi()

    predict = _operation(schema, "/predict", "post")
    assert {"entries", "image", "text"} <= _request_body_properties(
        schema, predict, "multipart/form-data"
    )

    changes = _operation(schema, "/faces/changes", "get")
    assert {"since", "limit", "after"} <= _query_parameters(changes)
    media = _operation(schema, "/media", "get")
    assert {"person_ids", "match", "limit", "offset"} <= _query_parameters(media)

    assign = _operation(schema, "/faces/assign", "post")
    assert "requestBody" in assign
    # Optional body: dry run by default is documented in the endpoint summary.
    assert assign.get("summary") or assign.get("description")

    name = _operation(schema, "/faces/{face_id}/name", "put")
    path_parameters = {
        parameter["name"]
        for parameter in name.get("parameters", [])
        if parameter.get("in") == "path"
    }
    assert path_parameters == {"face_id"}
    assert "application/json" in name["requestBody"]["content"]
