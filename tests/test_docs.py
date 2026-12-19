"""Repository documentation & layout guards.

These tests keep the (English) documentation honest after restructures:
every relative Markdown link must resolve, user-facing text files must not
reintroduce German umlauts, and the folder layout agreed in 1.1.1 (CLI
tools under scripts/, docs under docs/) must not silently drift back.
They use only the standard library and temporary reads – no network.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DOC_FILES = (
    [ROOT / "README.md", ROOT / "CONTRIBUTING.md", ROOT / "SECURITY.md", ROOT / "CHANGELOG.md"]
    + sorted((ROOT / "docs").glob("*.md"))
)

MOVED_SCRIPTS = [
    "evaluate_face_search.py", "evaluate_lfw_pairs.py", "evaluate_cfp_pairs.py",
    "benchmark_vector_search.py", "clean_duplicates.py", "clear_caches.py",
    "repair_metadata.py", "quick_process.py", "fast_process.py",
    "debug_persons.py", "image.py",
]


def test_all_relative_markdown_links_resolve():
    broken = []
    for doc in DOC_FILES:
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            target = target.split("#")[0].strip()
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            if not (doc.parent / target).resolve().exists():
                broken.append(f"{doc.relative_to(ROOT)} -> {target}")
    assert broken == [], "broken relative links:\n" + "\n".join(broken)


def test_user_facing_text_is_english_without_umlauts():
    wrappers = [
        ROOT / "scripts" / name for name in (
            "setup.sh", "start.sh", "doctor.sh", "setup.bat", "start.bat",
            "doctor.bat", "setup.ps1", "start.ps1", "doctor.ps1",
            "bootstrap.py", "demo_data.py",
        )
    ]
    offenders = []
    for path in DOC_FILES + wrappers:
        text = path.read_text(encoding="utf-8")
        if re.search(r"[äöüÄÖÜß]", text):
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == [], f"German umlauts found in: {offenders}"


def test_scripts_live_in_scripts_folder_and_docs_in_docs_folder():
    for name in MOVED_SCRIPTS:
        assert (ROOT / "scripts" / name).is_file(), f"scripts/{name} missing"
        assert not (ROOT / name).exists(), f"{name} should not be at the repository root"
    for name in ("FEATURES.md", "TESTING-GUIDE.md", "PROJECT-STRUCTURE.md",
                 "USER-GUIDE.md", "INSTALLATION.md", "CONFIGURATION.md",
                 "ARCHITECTURE.md", "EVALUATION.md", "SERVICE.md", "RELEASING.md"):
        assert (ROOT / "docs" / name).is_file(), f"docs/{name} missing"
    # Root keeps only the top-level project documents.
    root_docs = {p.name for p in ROOT.glob("*.md")}
    assert root_docs == {"README.md", "CHANGELOG.md", "CONTRIBUTING.md", "SECURITY.md"}
