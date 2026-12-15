"""Cross-platform setup, start and diagnostics for Face Search.

This module uses only the Python standard library so it can run with any
reasonably recent Python before the project virtual environment exists.
The thin wrappers ``setup.sh`` / ``setup.bat`` / ``setup.ps1`` (and the
matching ``start.*`` scripts) all delegate to the commands defined here:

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

APP_VERSION = "1.0.0"  # Keep in sync with [project] version in pyproject.toml.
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
        add("FAIL", "Virtuelle Umgebung (.venv)", "fehlt – bitte zuerst setup ausführen (siehe README)")
    elif is_supported(version):
        add("PASS", "Python-Version (.venv)", f"{version[0]}.{version[1]} wird unterstützt (3.11 oder 3.12)")
    else:
        shown = f"{version[0]}.{version[1]}" if version else "unbekannt"
        add("FAIL", "Python-Version (.venv)", f"{shown} wird nicht unterstützt – Python 3.11 oder 3.12 nötig, .venv ggf. neu erstellen")

    if venv_streamlit(root).exists():
        add("PASS", "Streamlit", "Startprogramm in .venv gefunden")
    else:
        add("FAIL", "Streamlit", "Startprogramm fehlt – bitte setup ausführen")

    data_dir = resolve_data_dir(root)
    if data_dir.is_dir() and os.access(data_dir, os.W_OK):
        add("PASS", "Datenverzeichnis", f"{data_dir} ist vorhanden und beschreibbar")
    elif data_dir.exists():
        add("FAIL", "Datenverzeichnis", f"{data_dir} ist nicht beschreibbar")
    else:
        add("WARN", "Datenverzeichnis", f"{data_dir} fehlt noch – wird beim Start automatisch erstellt")

    if (root / ".env").exists():
        add("PASS", ".env", "Konfigurationsdatei vorhanden (Werte werden nie überschrieben)")
    else:
        add("WARN", ".env", "optional – Standardwerte werden verwendet; setup kann .env.example kopieren")

    if check_imports:
        if not executable.exists():
            add("FAIL", "Python-Pakete", "nicht geprüft, weil .venv fehlt")
        elif runner is not None:
            # Tests inject a version runner; never import heavy packages there.
            add("PASS", "Python-Pakete", "(Importprüfung im Test übersprungen)")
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
                    add("PASS", "Python-Pakete", "streamlit, chromadb, deepface, cv2, numpy, pandas, Pillow importierbar")
                else:
                    lines = (result.stderr or result.stdout).strip().splitlines()
                    detail = lines[-1] if lines else "unbekannter Importfehler"
                    add("FAIL", "Python-Pakete", detail)
            except (OSError, subprocess.SubprocessError) as exc:
                add("FAIL", "Python-Pakete", str(exc))

    if check_port is not None:
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(1)
            try:
                sock.bind((DEFAULT_HOST, check_port))
                add("PASS", f"Port {check_port}", "frei")
            except OSError:
                add("WARN", f"Port {check_port}", "bereits belegt (läuft die App evtl. schon?)")
    return checks


def doctor_exit_code(checks: Iterable[dict[str, str]]) -> int:
    return 1 if any(check["status"] == "FAIL" for check in checks) else 0


def print_doctor(checks: Iterable[dict[str, str]]) -> None:
    for check in checks:
        print(f"[{check['status']}] {check['name']}: {check['detail']}")


def cmd_setup(args: argparse.Namespace) -> int:
    root = Path(args.root).expanduser().resolve()
    print(f"Face Search {APP_VERSION} – Einrichtung in {root}")
    found = find_supported_python()
    if found is None:
        supported = ", ".join(f"{major}.{minor}" for major, minor in SUPPORTED_PYTHONS)
        print(f"FEHLER: Kein unterstütztes Python gefunden (nötig: {supported}).")
        print("Bitte Python 3.11 oder 3.12 installieren (https://www.python.org/downloads/)")
        print("und es erneut versuchen – Setup-Skripte finden es automatisch.")
        return 2
    command, version = found
    print(f"Python {version[0]}.{version[1]} gefunden: {' '.join(command)}")

    executable = venv_python(root)
    if executable.exists():
        existing = venv_python_version(root)
        if not is_supported(existing):
            shown = f"{existing[0]}.{existing[1]}" if existing else "unbekannt"
            print(f"FEHLER: Bestehende .venv nutzt Python {shown}, unterstützt wird 3.11/3.12.")
            print("Bitte .venv umbenennen/löschen und Setup erneut ausführen (Daten in data/ bleiben erhalten).")
            return 2
        print(".venv existiert bereits und wird wiederverwendet.")
    else:
        print("Erstelle virtuelle Umgebung .venv …")
        if args.dry_run:
            print(f"  $ {' '.join(command)} -m venv {venv_dir(root)}")
        elif _run([*command, "-m", "venv", str(venv_dir(root))]) != 0:
            print("FEHLER: .venv konnte nicht erstellt werden.")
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
                print("WARNUNG: Chromium für den Web-Import konnte nicht installiert werden.")
                print("Die App läuft weiter; einige Webseiten brauchen evtl. den Browser.")
                print("Später nachholen: .venv python -m playwright install chromium")
                failures -= 1  # optional component: not a setup failure
            else:
                print("FEHLER: Ein Installationsschritt ist fehlgeschlagen (siehe Ausgabe oben).")
                return 1

    data_dir = resolve_data_dir(root)
    if args.dry_run:
        print(f"  Datenverzeichnis: {data_dir} (images/, embeddings/, scraped/)")
        print("  .env aus .env.example erstellen, falls noch nicht vorhanden")
    else:
        ensure_data_dirs(data_dir)
        created_env = ensure_env_file(root)
        print(f"Datenverzeichnis bereit: {data_dir}")
        if created_env:
            print(".env wurde aus .env.example erstellt (Standard-Werte, bei Bedarf anpassen).")
    print("")
    print("Fertig! Starten mit einem der folgenden Befehle:")
    print("  Linux/macOS:  ./start.sh")
    print("  Windows:      start.bat  oder  .\\start.ps1")
    print("  oder:         python scripts/bootstrap.py start")
    print(f"Danach die App im Browser öffnen: http://{DEFAULT_HOST}:{DEFAULT_PORT}")
    return 0 if failures == 0 else 1


def cmd_doctor(args: argparse.Namespace) -> int:
    root = Path(args.root).expanduser().resolve()
    print(f"Face Search {APP_VERSION} – Systemprüfung in {root}")
    checks = doctor_checks(root, check_imports=args.imports, check_port=args.check_port)
    print_doctor(checks)
    code = doctor_exit_code(checks)
    print("Ergebnis: " + ("OK – Installation einsatzbereit." if code == 0 else "FEHLER gefunden – bitte setup ausführen und Fehlermeldungen oben beheben."))
    return code


def cmd_start(args: argparse.Namespace) -> int:
    root = Path(args.root).expanduser().resolve()
    host, port = args.host, args.port
    if host not in {"127.0.0.1", "localhost", "::1"}:
        print("WARNUNG: Die App wird an eine nicht-lokale Adresse gebunden.")
        print("Gesichts- und Embedding-Daten gelten als biometrische Daten:")
        print("ohne Login-Schutz (OIDC + FACE_ALLOWED_EMAILS, siehe docs/KONFIGURATION.md)")
        print("niemals ins Internet stellen.")
    if not venv_python(root).exists() or not venv_streamlit(root).exists():
        if args.no_auto_setup:
            print("FEHLER: .venv fehlt. Bitte zuerst setup ausführen.")
            return 2
        print(".venv fehlt noch – führe zuerst die automatische Einrichtung aus …")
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
    print(f"Starte Face Search auf http://{host}:{port} (Beenden mit Ctrl+C) …")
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
        description="Face Search einrichten, starten und prüfen (plattformübergreifend).",
    )
    parser.add_argument("--version", action="version", version=f"Face Search {APP_VERSION}")
    parser.add_argument("--root", default=str(default_root()), help="Projektverzeichnis (Standard: Repository-Wurzel)")
    sub = parser.add_subparsers(dest="command")

    p_setup = sub.add_parser("setup", help="Virtuelle Umgebung, Abhängigkeiten und Datenordner einrichten (wiederholbar)")
    p_setup.add_argument("--dev", action="store_true", help="zusätzlich Test-Abhängigkeiten (pytest) installieren")
    p_setup.add_argument("--no-browser", action="store_true", help="Chromium für den Web-Import nicht installieren (spart Zeit/Platz)")
    p_setup.add_argument("--skip-install", action="store_true", help="Pakete nicht installieren (nur .venv/Ordner anlegen)")
    p_setup.add_argument("--dry-run", action="store_true", help="nur anzeigen, was passieren würde")
    p_setup.set_defaults(func=cmd_setup)

    p_start = sub.add_parser("start", help="App starten (richtet bei Bedarf zuerst alles ein)")
    p_start.add_argument("--host", default=DEFAULT_HOST, help=f"Adresse (Standard: {DEFAULT_HOST} = nur lokal)")
    p_start.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Port (Standard: {DEFAULT_PORT})")
    p_start.add_argument("--no-browser", action="store_true", help="bei Auto-Setup Chromium nicht installieren")
    p_start.add_argument("--no-auto-setup", action="store_true", help="ohne Setup abbrechen, statt automatisch einzurichten")
    p_start.add_argument("--dry-run", action="store_true", help="nur anzeigen, was passieren würde")
    p_start.set_defaults(func=cmd_start)

    p_doctor = sub.add_parser("doctor", help="Installation prüfen und Probleme verständlich melden")
    p_doctor.add_argument("--imports", action="store_true", help="zusätzlich prüfen, ob alle Kern-Pakete importierbar sind")
    p_doctor.add_argument("--check-port", type=int, default=None, metavar="PORT", help="prüfen, ob ein Port frei ist (z. B. 8501)")
    p_doctor.set_defaults(func=cmd_doctor)

    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return 2
    return int(func(args))


if __name__ == "__main__":
    raise SystemExit(main())
