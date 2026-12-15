"""Tests for scripts/bootstrap.py (setup/start/doctor helpers).

These tests use only the standard library and temporary directories:
no network, no package installation, no real virtual environment.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("face_bootstrap", ROOT / "scripts" / "bootstrap.py")
bootstrap = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(bootstrap)


def test_parse_python_version():
    assert bootstrap.parse_python_version("Python 3.12.14") == (3, 12)
    assert bootstrap.parse_python_version("Python 3.11.9\n") == (3, 11)
    assert bootstrap.parse_python_version("Python 3.14.8") == (3, 14)
    assert bootstrap.parse_python_version("") is None
    assert bootstrap.parse_python_version("no version here") is None


def test_supported_versions_are_3_11_and_3_12():
    assert bootstrap.is_supported((3, 11))
    assert bootstrap.is_supported((3, 12))
    assert not bootstrap.is_supported((3, 10))
    assert not bootstrap.is_supported((3, 13))
    assert not bootstrap.is_supported(None)


def test_find_supported_python_skips_unsupported_interpreters():
    answers = {
        ("python3.14",): "Python 3.14.8",
        ("python3.12",): "Python 3.12.14",
    }

    def runner(command):
        return answers.get(tuple(command))

    found = bootstrap.find_supported_python(
        commands=[["python3.14"], ["python3.12"], ["python3.11"]],
        runner=runner,
    )
    assert found == (["python3.12"], (3, 12))


def test_find_supported_python_returns_none_without_match():
    found = bootstrap.find_supported_python(
        commands=[["python3.13"]],
        runner=lambda command: "Python 3.13.0",
    )
    assert found is None


def test_venv_paths_per_platform(tmp_path):
    assert bootstrap.venv_python(tmp_path, platform="linux") == tmp_path / ".venv" / "bin" / "python"
    assert bootstrap.venv_python(tmp_path, platform="win32") == tmp_path / ".venv" / "Scripts" / "python.exe"
    assert bootstrap.venv_streamlit(tmp_path, platform="linux") == tmp_path / ".venv" / "bin" / "streamlit"
    assert bootstrap.venv_streamlit(tmp_path, platform="win32") == tmp_path / ".venv" / "Scripts" / "streamlit.exe"


def test_ensure_data_dirs_creates_config_layout(tmp_path):
    data_dir = tmp_path / "data"
    created = bootstrap.ensure_data_dirs(data_dir)
    for directory in (data_dir, data_dir / "images", data_dir / "embeddings", data_dir / "scraped"):
        assert directory.is_dir()
        assert directory in created
    # Idempotent: a second call must not fail or delete anything.
    sentinel = data_dir / "images" / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    bootstrap.ensure_data_dirs(data_dir)
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_ensure_env_file_copies_once_and_never_overwrites(tmp_path):
    (tmp_path / ".env.example").write_text("FACE_DATA_DIR=./data\n", encoding="utf-8")
    assert bootstrap.ensure_env_file(tmp_path) is True
    assert (tmp_path / ".env").read_text(encoding="utf-8") == "FACE_DATA_DIR=./data\n"
    (tmp_path / ".env").write_text("# meine Einstellungen\n", encoding="utf-8")
    assert bootstrap.ensure_env_file(tmp_path) is False
    assert (tmp_path / ".env").read_text(encoding="utf-8") == "# meine Einstellungen\n"


def test_resolve_data_dir_defaults_and_override(tmp_path):
    assert bootstrap.resolve_data_dir(tmp_path, environ={}) == tmp_path / "data"
    assert bootstrap.resolve_data_dir(tmp_path, environ={"FACE_DATA_DIR": "/srv/faces"}) == Path("/srv/faces")
    assert bootstrap.resolve_data_dir(tmp_path, environ={"FACE_DATA_DIR": "rel"}) == tmp_path / "rel"


def test_build_setup_steps_variants(tmp_path):
    plain = bootstrap.build_setup_steps(tmp_path, with_browser=False)
    joined = [" ".join(step) for step in plain]
    assert any("requirements.txt" in step for step in joined)
    assert not any("requirements-dev.txt" in step for step in joined)
    assert not any("playwright" in step for step in joined)

    full = bootstrap.build_setup_steps(tmp_path, dev=True, with_browser=True)
    joined_full = [" ".join(step) for step in full]
    assert any("requirements-dev.txt" in step for step in joined_full)
    assert any("playwright" in step and "chromium" in step for step in joined_full)

    assert bootstrap.build_setup_steps(tmp_path, skip_install=True) == []


def test_build_start_command_binds_localhost_by_default(tmp_path):
    command = bootstrap.build_start_command(tmp_path)
    assert command[1] == "run"
    assert command[2].endswith("app.py")
    assert f"--server.address={bootstrap.DEFAULT_HOST}" in command
    assert "--server.port=8501" in command
    assert bootstrap.DEFAULT_HOST == "127.0.0.1"


def test_doctor_reports_missing_venv_as_failure(tmp_path):
    checks = bootstrap.doctor_checks(tmp_path)
    by_name = {check["name"]: check["status"] for check in checks}
    assert any(status == "FAIL" for status in by_name.values())
    assert bootstrap.doctor_exit_code(checks) == 1


def test_doctor_passes_with_venv_and_data(tmp_path, monkeypatch):
    python = bootstrap.venv_python(tmp_path)
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    streamlit = bootstrap.venv_streamlit(tmp_path)
    streamlit.parent.mkdir(parents=True, exist_ok=True)
    streamlit.write_text("", encoding="utf-8")
    bootstrap.ensure_data_dirs(tmp_path / "data")

    def fake_runner(command):
        return "Python 3.12.14"

    monkeypatch.setenv("FACE_DATA_DIR", str(tmp_path / "data"))
    checks = bootstrap.doctor_checks(tmp_path, runner=fake_runner)
    assert bootstrap.doctor_exit_code(checks) == 0, checks


def test_version_matches_pyproject():
    if sys.version_info < (3, 11):
        pytest.skip("tomllib needs Python 3.11+")
    import tomllib

    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["version"] == bootstrap.APP_VERSION
    assert data["project"]["requires-python"] == ">=3.11,<3.13"


@pytest.mark.parametrize(
    "wrapper",
    ["setup.sh", "start.sh", "doctor.sh", "setup.bat", "start.bat", "doctor.bat",
     "setup.ps1", "start.ps1", "doctor.ps1"],
)
def test_platform_wrappers_exist_and_delegate_to_bootstrap(wrapper):
    text = (ROOT / wrapper).read_text(encoding="utf-8")
    assert "scripts/bootstrap.py" in text or "scripts\\bootstrap.py" in text


def test_docker_files_exist_and_bind_localhost_only():
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "127.0.0.1:8501:8501" in compose
    assert "face-data:/app/data" in compose
    assert "python:3.12-slim" in dockerfile
    assert "_stcore/health" in dockerfile
    assert (ROOT / ".dockerignore").read_text(encoding="utf-8").count(".venv") == 1
