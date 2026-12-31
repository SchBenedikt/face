"""Installation, launcher, and package-structure smoke checks."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def test_bootstrap_help_and_version_run_from_any_shell():
    version = subprocess.run(
        [PYTHON, "scripts/bootstrap.py", "--version"],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )
    assert version.returncode == 0, version.stderr
    import tomllib

    declared = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    assert version.stdout.strip() == f"Face Search {declared}"

    doctor_help = subprocess.run(
        [PYTHON, "scripts/bootstrap.py", "doctor", "--help"],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )
    assert doctor_help.returncode == 0, doctor_help.stderr


def test_shell_launchers_are_valid_and_resolve_repo_root():
    scripts = ROOT / "scripts"
    for name in ("setup.sh", "start.sh", "doctor.sh"):
        path = scripts / name
        assert path.is_file(), path
        text = path.read_text(encoding="utf-8")
        assert 'dirname "$0")/..' in text, name
        assert "bootstrap.py" in text, name
        syntax = subprocess.run(
            ["bash", "-n", str(path)], capture_output=True, text=True, timeout=30
        )
        assert syntax.returncode == 0, f"{name}: {syntax.stderr}"


def test_windows_launchers_cd_to_repo_root():
    scripts = ROOT / "scripts"
    for name in ("setup.bat", "start.bat", "doctor.bat"):
        text = (scripts / name).read_text(encoding="utf-8")
        assert 'cd /d "%~dp0.."' in text, name
        assert "scripts\\bootstrap.py" in text, name
    for name in ("setup.ps1", "start.ps1", "doctor.ps1"):
        text = (scripts / name).read_text(encoding="utf-8")
        assert 'Join-Path $PSScriptRoot ".."' in text, name
        assert 'Join-Path $PSScriptRoot "bootstrap.py"' in text, name


def test_root_keeps_entry_point_and_groups_library_in_face_core():
    assert (ROOT / "app.py").is_file()
    assert (ROOT / "face_core" / "config.py").is_file()
    assert (ROOT / "face_core" / "vector_store.py").is_file()
    assert not (ROOT / "vector_store.py").exists()
    assert not (ROOT / "setup.sh").exists()
    assert (ROOT / "scripts" / "setup.sh").is_file()


def test_core_modules_import_cleanly():
    code = (
        "import face_core.config, face_core.utils, face_core.similarity, "
        "face_core.face_grouping, face_core.vector_store, "
        "face_core.settings_store, face_core.face_recognition_engine"
    )
    completed = subprocess.run(
        [PYTHON, "-c", code],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]



def test_importing_service_metadata_does_not_initialize_data_paths(tmp_path):
    import os

    env = dict(os.environ, FACE_DATA_DIR=str(tmp_path / "should-not-exist"))
    code = "import sys, face_service; assert 'face_core.config' not in sys.modules"
    result = subprocess.run([PYTHON, "-c", code], cwd=ROOT, env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "should-not-exist").exists()
