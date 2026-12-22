#!/usr/bin/env python3
"""Cross-platform setup, start and diagnostics for Face Search.

This module uses only the Python standard library so it can run with any
reasonably recent Python before the project virtual environment exists.
The thin wrappers in ``scripts/`` (``setup.sh`` / ``setup.bat`` /
``setup.ps1`` and the matching ``start.*`` / ``doctor.*`` scripts) all delegate
to the commands defined here:

    python scripts/bootstrap.py setup           # venv + deps + data dirs
    python scripts/bootstrap.py setup --dev     # additionally pytest
    python scripts/bootstrap.py setup --no-browser
    python scripts/bootstrap.py start           # auto-setup, then launch
    python scripts/bootstrap.py doctor           # check the installation
    python scripts/bootstrap.py doctor --imports

Setup is idempotent: re-running it reuses an existing compatible ``.venv``
and never overwrites an existing ``.env`` file.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

APP_VERSION = "1.9.0"  # Keep in sync with [project] version in pyproject.toml.
SUPPORTED_PYTHONS: tuple[tuple[int, int], ...] = ((3, 11), (3, 12))
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8501
_IMPORT_CHECK = "import streamlit, chromadb, deepface, cv2, numpy, pandas, PIL"


def default_root() -> Path:
    """Repository root (the parent of the ``scripts`` directory)."""
    return Path(__file__).resolve().parents[1]


def is_supported(version: tuple[int, int] | None) -> bool:
    return version in SUPPORTED_PYTHONS


def parse_python_version(text: str) -> tuple[int, int] | None:
    """Extract ``(major, minor)`` from ``python --version`` output."""
    match = re.search(r"Python\s+(\d+)\.(\d+)", text or "")
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def candidate_commands(platform: str | None = None) -> list[list[str]]:
    """Interpreter commands to probe, most preferred first."""
    platform = platform or sys.platform
    override = os.environ.get("FACE_PYTHON", "").strip()
    commands: list[list[str]] = []
    if override:
        commands.append(override.split())
    if platform.startswith("win"):
        commands += [["py", "-3.12"], ["py", "-3.11"], ["python"], ["python3"]]
    else:
        commands += [["python3.12"], ["python3.11"], ["python3"], ["python"]]
    # De-duplicate while preserving order.
    seen: set[tuple[str, ...]] = set()
    unique: list[list[str]] = []
    for command in commands:
        key = tuple(command)
        if key not in seen:
            seen.add(key)
            unique.append(command)
    return unique


def _probe_version(command: Sequence[str]) -> str | None:
    try:
        result = subprocess.run(
            [*command, "--version"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return (result.stdout or result.stderr or "").strip() or None


def find_supported_python(
    commands: Iterable[Sequence[str]] | None = None,
    runner: Callable[[Sequence[str]], str | None] | None = None,
) -> tuple[list[str], tuple[int, int]] | None:
    """Return ``(command, version)`` of the first supported interpreter."""
    probe = runner or _probe_version
    for command in commands or candidate_commands():
        text = probe(command)
        version = parse_python_version(text or "")
        if is_supported(version):
            return list(command), version  # type: ignore[return-value]
    return None


def venv_dir(root: Path) -> Path:
    return root / ".venv"


def venv_python(root: Path, platform: str | None = None) -> Path:
    platform = platform or sys.platform
    if platform.startswith("win"):
        return venv_dir(root) / "Scripts" / "python.exe"
    return venv_dir(root) / "bin" / "python"


def venv_streamlit(root: Path, platform: str | None = None) -> Path:
    platform = platform or sys.platform
    if platform.startswith("win"):
        return venv_dir(root) / "Scripts" / "streamlit.exe"
    return venv_dir(root) / "bin" / "streamlit"


def venv_python_version(root: Path, runner: Callable[[Sequence[str]], str | None] | None = None) -> tuple[int, int] | None:
    executable = venv_python(root)
    if not executable.exists():
        return None
    text = (runner or _probe_version)([str(executable)])
    return parse_python_version(text or "")


def resolve_data_dir(root: Path, environ: dict[str, str] | None = None) -> Path:
    """Mirror ``config.py``: ``FACE_DATA_DIR`` or ``<root>/data``."""
    values = os.environ if environ is None else environ
    raw = (values.get("FACE_DATA_DIR") or "").strip()
    if not raw:
        return root / "data"
    path = Path(raw).expanduser()
    return path if path.is_absolute() else root / path


def ensure_data_dirs(data_dir: Path) -> list[Path]:
    """Create the directory layout used by ``config.py`` and return it."""
    directories = [
        data_dir,
        data_dir / "images",
        data_dir / "embeddings",
        data_dir / "scraped",
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    return directories


def ensure_env_file(root: Path) -> bool:
    """Copy ``.env.example`` to ``.env`` once; never overwrite user edits."""
    target = root / ".env"
    source = root / ".env.example"
    if target.exists() or not source.exists():
        return False
    shutil.copyfile(source, target)
    return True


def build_setup_steps(
    root: Path,
    *,
    dev: bool = False,
    with_browser: bool = True,
    skip_install: bool = False,
) -> list[list[str]]:
    """Commands (``venv python ...``) that install all runtime dependencies."""
    python = str(venv_python(root))
    if skip_install:
        return []
    steps = [
        [python, "-m", "pip", "install", "--upgrade", "pip"],
        [python, "-m", "pip", "install", "-r", str(root / "requirements.txt")],
    ]
    if dev:
        steps.append(
            [python, "-m", "pip", "install", "-r", str(root / "requirements-dev.txt")]
        )
    if with_browser:
        steps.append([python, "-m", "playwright", "install", "chromium"])
    return steps


def build_start_command(root: Path, *, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> list[str]:
    return [
        str(venv_streamlit(root)),
        "run",
        str(root / "app.py"),
        f"--server.address={host}",
        f"--server.port={port}",
        "--browser.gatherUsageStats=false",
    ]


def _run(command: Sequence[str]) -> int:
    print(f"  $ {' '.join(command)}", flush=True)
    return subprocess.run(list(command), check=False).returncode


def doctor_checks(
    root: Path,
    *,
    check_imports: bool = False,
    check_port: int | None = None,
    runner: Callable[[Sequence[str]], str | None] | None = None,
) -> list[dict[str, str]]:
    """Collect installation checks as ``{status, name, detail}`` dicts."""
    checks: list[dict[str, str]] = []

    def add(status: str, name: str, detail: str) -> None:
        checks.append({"status": status, "name": name, "detail": detail})

    version = venv_python_version(root, runner=runner)
    executable = venv_python(root)
    if not executable.exists():
        add("FAIL", "Virtual environment (.venv)", "missing – please run setup first (see README)")
    elif is_supported(version):
        add("PASS", "Python version (.venv)", f"{version[0]}.{version[1]} is supported (3.11 or 3.12)")
    else:
        shown = f"{version[0]}.{version[1]}" if version else "unbekannt"
        add("FAIL", "Python version (.venv)", f"{shown} is not supported – Python 3.11 or 3.12 required; recreate .venv if needed")

    if venv_streamlit(root).exists():
        add("PASS", "Streamlit", "launcher found in .venv")
    else:
        add("FAIL", "Streamlit", "launcher missing – please run setup")

    data_dir = resolve_data_dir(root)
    if data_dir.is_dir() and os.access(data_dir, os.W_OK):
        add("PASS", "Data directory", f"{data_dir} exists and is writable")
    elif data_dir.exists():
        add("FAIL", "Data directory", f"{data_dir} is not writable")
    else:
        add("WARN", "Data directory", f"{data_dir} does not exist yet – created automatically on start")

    if data_dir.exists():
        protected_paths = [
            data_dir / "face_vectors.db",
            data_dir / "detected_faces.db",
            data_dir / "identity_feedback.json",
            data_dir / "settings.json",
        ]
        unwritable = [
            path.name
            for path in protected_paths
            if path.exists() and not os.access(path, os.W_OK)
        ]
        if unwritable:
            add(
                "FAIL",
                "Database permissions",
                f"not writable: {', '.join(unwritable)} – fix the ownership of {data_dir} "
                "(Docker: the container entrypoint repairs /app/data on start; "
                "host install: chown the data directory to the user running Face Search)",
            )
        else:
            add("PASS", "Database permissions", "existing database and settings files are writable")

    if (root / ".env").exists():
        add("PASS", ".env", "configuration file present (values are never overwritten)")
    else:
        add("WARN", ".env", "optional – defaults are used; setup can copy .env.example")

    if check_imports:
        if not executable.exists():
            add("FAIL", "Python packages", "not checked because .venv is missing")
        elif runner is not None:
            # Tests inject a version runner; never import heavy packages there.
            add("PASS", "Python packages", "(import check skipped in test)")
        else:
            try:
                result = subprocess.run(
                    [str(executable), "-c", _IMPORT_CHECK],
                    capture_output=True,
                    text=True,
                    timeout=180,
                    check=False,
                )
                if result.returncode == 0:
                    add("PASS", "Python-Pakete", "streamlit, chromadb, deepface, cv2, numpy, pandas, Pillow are importable")
                else:
                    lines = (result.stderr or result.stdout).strip().splitlines()
                    detail = lines[-1] if lines else "unknown import error"
                    add("FAIL", "Python-Pakete", detail)
            except (OSError, subprocess.SubprocessError) as exc:
                add("FAIL", "Python-Pakete", str(exc))

    if check_port is not None:
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(1)
            try:
                sock.bind((DEFAULT_HOST, check_port))
                add("PASS", f"Port {check_port}", "free")
            except OSError:
                add("WARN", f"Port {check_port}", "already in use (is the app already running?)")
    return checks


def doctor_exit_code(checks: Iterable[dict[str, str]]) -> int:
    return 1 if any(check["status"] == "FAIL" for check in checks) else 0


def print_doctor(checks: Iterable[dict[str, str]]) -> None:
    for check in checks:
        print(f"[{check['status']}] {check['name']}: {check['detail']}")


def cmd_setup(args: argparse.Namespace) -> int:
    root = Path(args.root).expanduser().resolve()
    print(f"Face Search {APP_VERSION} – setup in {root}")
    found = find_supported_python()
    if found is None:
        supported = ", ".join(f"{major}.{minor}" for major, minor in SUPPORTED_PYTHONS)
        print(f"ERROR: no supported Python found (required: {supported}).")
        print("Please install Python 3.11 or 3.12 (https://www.python.org/downloads/)")
        print("and try again – the setup scripts find it automatically.")
        return 2
    command, version = found
    print(f"Found Python {version[0]}.{version[1]}: {' '.join(command)}")

    executable = venv_python(root)
    if executable.exists():
        existing = venv_python_version(root)
        if not is_supported(existing):
            shown = f"{existing[0]}.{existing[1]}" if existing else "unknown"
            print(f"ERROR: existing .venv uses Python {shown}; supported versions are 3.11/3.12.")
            print("Please rename or delete .venv and run setup again (data in data/ is preserved).")
            return 2
        print("Existing .venv found – reusing it.")
    else:
        print("Creating virtual environment .venv …")
        if args.dry_run:
            print(f"  $ {' '.join(command)} -m venv {venv_dir(root)}")
        elif _run([*command, "-m", "venv", str(venv_dir(root))]) != 0:
            print("ERROR: could not create .venv.")
            return 1

    failures = 0
    for step in build_setup_steps(root, dev=args.dev, with_browser=not args.no_browser, skip_install=args.skip_install):
        is_browser = "playwright" in step
        if args.dry_run:
            print(f"  $ {' '.join(step)}")
            continue
        if _run(step) != 0:
            failures += 1
            if is_browser:
                print("WARNING: Chromium for the web import could not be installed.")
                print("The app continues to run; some websites may need the browser.")
                print("Install it later with: .venv python -m playwright install chromium")
                failures -= 1  # optional component: not a setup failure
            else:
                print("ERROR: an installation step failed (see output above).")
                return 1

    data_dir = resolve_data_dir(root)
    if args.dry_run:
        print(f"  Data directory: {data_dir} (images/, embeddings/, scraped/)")
        print("  Create .env from .env.example if it does not exist yet")
    else:
        ensure_data_dirs(data_dir)
        created_env = ensure_env_file(root)
        print(f"Data directory ready: {data_dir}")
        if created_env:
            print(".env was created from .env.example (defaults; adjust if needed).")
    print()
    print("Done! Start the app with one of the following commands:")
    print("  Linux/macOS:  ./scripts/start.sh")
    print("  Windows:      scripts\\start.bat  or  .\\scripts\\start.ps1")
    print("  or:           python scripts/bootstrap.py start")
    print(f"Then open the app in your browser: http://{DEFAULT_HOST}:{DEFAULT_PORT}")
    return 0 if failures == 0 else 1


def cmd_doctor(args: argparse.Namespace) -> int:
    root = Path(args.root).expanduser().resolve()
    print(f"Face Search {APP_VERSION} – system check in {root}")
    checks = doctor_checks(root, check_imports=args.imports, check_port=args.check_port)
    print_doctor(checks)
    code = doctor_exit_code(checks)
    print("Result: " + ("OK – installation is ready." if code == 0 else "ERRORS found – please run setup and fix the messages above."))
    return code


def cmd_start(args: argparse.Namespace) -> int:
    root = Path(args.root).expanduser().resolve()
    host, port = args.host, args.port
    if host not in {"127.0.0.1", "localhost", "::1"}:
        print("WARNING: the app is being bound to a non-local address.")
        print("Face and embedding data counts as biometric data:")
        print("without login protection (OIDC + FACE_ALLOWED_EMAILS, see docs/CONFIGURATION.md)")
        print("never expose it to the internet.")
    if not venv_python(root).exists() or not venv_streamlit(root).exists():
        if args.no_auto_setup:
            print("ERROR: .venv is missing. Please run setup first.")
            return 2
        print(".venv is missing – running the automatic setup first …")
        setup_args = argparse.Namespace(
            root=str(root), dev=False, no_browser=args.no_browser,
            skip_install=False, dry_run=args.dry_run,
        )
        if cmd_setup(setup_args) != 0:
            return 1
    else:
        ensure_data_dirs(resolve_data_dir(root))
        ensure_env_file(root)

    command = build_start_command(root, host=host, port=port)
    print(f"Starting Face Search at http://{host}:{port} (press Ctrl+C to stop) …")
    if args.dry_run:
        print(f"  $ {' '.join(command)}")
        return 0
    try:
        return subprocess.run(command, check=False).returncode
    except KeyboardInterrupt:
        return 130


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bootstrap.py",
        description="Set up, start and check Face Search (cross-platform).",
    )
    parser.add_argument("--version", action="version", version=f"Face Search {APP_VERSION}")
    parser.add_argument("--root", default=str(default_root()), help="project directory (default: repository root)")
    sub = parser.add_subparsers(dest="command")

    p_setup = sub.add_parser("setup", help="create the virtual environment, install dependencies and data folders (idempotent)")
    p_setup.add_argument("--dev", action="store_true", help="also install test dependencies (pytest)")
    p_setup.add_argument("--no-browser", action="store_true", help="do not install Chromium for the web import (saves time/space)")
    p_setup.add_argument("--skip-install", action="store_true", help="do not install packages (only create .venv/folders)")
    p_setup.add_argument("--dry-run", action="store_true", help="only print what would happen")
    p_setup.set_defaults(func=cmd_setup)

    p_start = sub.add_parser("start", help="start the app (runs setup first if needed)")
    p_start.add_argument("--host", default=DEFAULT_HOST, help=f"bind address (default: {DEFAULT_HOST} = local only)")
    p_start.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port (default: {DEFAULT_PORT})")
    p_start.add_argument("--no-browser", action="store_true", help="do not install Chromium during auto-setup")
    p_start.add_argument("--no-auto-setup", action="store_true", help="abort instead of setting up automatically when .venv is missing")
    p_start.add_argument("--dry-run", action="store_true", help="only print what would happen")
    p_start.set_defaults(func=cmd_start)

    p_doctor = sub.add_parser("doctor", help="check the installation and explain problems")
    p_doctor.add_argument("--imports", action="store_true", help="also check that all core packages can be imported")
    p_doctor.add_argument("--check-port", type=int, default=None, metavar="PORT", help="check whether a port is free (e.g. 8501)")
    p_doctor.set_defaults(func=cmd_doctor)

    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return 2
    return int(func(args))


if __name__ == "__main__":
    raise SystemExit(main())
