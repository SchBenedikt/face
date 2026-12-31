"""Service and HTTP API tests for learnable identity feedback."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from face_core.vector_store import FaceVectorStore
from face_service.service import FaceService, FaceServiceConfig


def _basis(size: int = 512, count: int = 4) -> np.ndarray:
    rng = np.random.default_rng(20261222)
    matrix, _ = np.linalg.qr(rng.normal(size=(size, count)))
    return matrix.T.astype(np.float32)


def _store_with_faces(tmp_path) -> FaceVectorStore:
    store = FaceVectorStore(
        db_path=str(tmp_path / "face-vectors"),
        collection_name="feedback-api-test",
    )
    basis = _basis()
    for face_id, embedding in {
        "A0": basis[0],
        "A1": basis[0],
        "B0": basis[1],
    }.items():
        store.add_face_embedding(
            face_id,
            embedding,
            {
                "face_id": face_id,
                "image_path": f"/synthetic/{face_id}.jpg",
                "location": "10,210,210,10",
            },
        )
    return store


def test_service_identity_feedback_round_trip(tmp_path):
    store = _store_with_faces(tmp_path)
    service = FaceService(
        FaceServiceConfig(data_dir=tmp_path), engine=object(), store=store
    )

    assert service.identity_feedback()["counts"] == {"same": 0, "different": 0}
    result = service.record_identity_feedback("same", ["A0", "A1"], actor="tester")
    assert result["verdict"] == "same"
    assert result["pairs_added"] == 1
    assert service.identity_feedback()["same"] == [("A0", "A1")]

    result = service.record_identity_feedback(
        "different", ["A0"], other_face_ids=["B0"], actor="tester"
    )
    assert result["verdict"] == "different"
    assert service.identity_feedback()["different"] == [("A0", "B0")]

    with pytest.raises(ValueError):
        service.record_identity_feedback("same", ["A0"])
    with pytest.raises(ValueError):
        service.record_identity_feedback("maybe", ["A0", "A1"])
    with pytest.raises(ValueError):
        service.record_identity_feedback("different", ["A0"])
    assert service.clear_identity_feedback() is True
    assert service.identity_feedback()["counts"] == {"same": 0, "different": 0}


def test_http_identity_feedback_endpoints(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from face_service.http_api import create_app

    service = FaceService(
        FaceServiceConfig(data_dir=tmp_path),
        engine=object(),
        store=_store_with_faces(tmp_path),
    )
    client = TestClient(create_app(service))

    response = client.get("/faces/feedback")
    assert response.status_code == 200
    assert response.json()["counts"] == {"same": 0, "different": 0}

    response = client.post(
        "/faces/feedback",
        json={"verdict": "same", "face_ids": ["A0", "A1"], "actor": "tester"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["verdict"] == "same"

    response = client.post(
        "/faces/feedback",
        json={
            "verdict": "different",
            "face_ids": ["A0"],
            "other_face_ids": ["B0"],
            "actor": "tester",
        },
    )
    assert response.status_code == 200, response.text
    response = client.get("/faces/feedback")
    assert response.json()["counts"] == {"same": 1, "different": 1}

    assert client.post(
        "/faces/feedback",
        json={"verdict": "same", "face_ids": ["A0"]},
    ).status_code == 422
    assert client.post(
        "/faces/feedback",
        json={"verdict": "same", "face_ids": ["A0", "missing"]},
    ).status_code == 404
    assert client.post("/faces/feedback", json={"verdict": "same"}).status_code == 422

    response = client.delete("/faces/feedback")
    assert response.status_code == 200
    assert response.json() == {"cleared": True}
    assert client.get("/faces/feedback").json()["counts"] == {
        "same": 0,
        "different": 0,
    }


def test_docker_entrypoint_script_contract():
    root = Path(__file__).resolve().parent.parent
    script = root / "scripts" / "docker-entrypoint.sh"
    assert script.is_file()
    assert os.access(script, os.X_OK)
    content = script.read_text(encoding="utf-8")
    assert 'find "$DATA_DIR" -xdev ! -user "$APP_USER" -exec chown -h' in content
    assert "flock -n -x" in content
    assert "exec gosu" in content
    assert "chown -R" not in content
    assert "rm -rf" not in content

    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
    assert "gosu" in dockerfile
    assert 'ENTRYPOINT ["/app/scripts/docker-entrypoint.sh"]' in dockerfile
    assert "\nUSER appuser" not in dockerfile


def test_doctor_reports_unwritable_database_file(tmp_path, monkeypatch):
    from scripts import bootstrap

    python = bootstrap.venv_python(tmp_path)
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    streamlit = bootstrap.venv_streamlit(tmp_path)
    streamlit.parent.mkdir(parents=True, exist_ok=True)
    streamlit.write_text("", encoding="utf-8")
    data_dir = tmp_path / "data"
    bootstrap.ensure_data_dirs(data_dir)
    database = data_dir / "face_vectors.db"
    database.write_text("", encoding="utf-8")

    real_access = os.access

    def fake_access(path, mode):
        if Path(path) == database and mode == os.W_OK:
            return False
        return real_access(path, mode)

    monkeypatch.setattr(bootstrap.os, "access", fake_access)
    monkeypatch.setenv("FACE_DATA_DIR", str(data_dir))
    checks = bootstrap.doctor_checks(
        tmp_path, runner=lambda command: "Python 3.12.14"
    )
    by_name = {check["name"]: check for check in checks}
    assert by_name["Database permissions"]["status"] == "FAIL"
    assert "face_vectors.db" in by_name["Database permissions"]["detail"]
    assert "entrypoint" in by_name["Database permissions"]["detail"]
