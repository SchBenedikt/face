"""Release workflow safeguards."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_publishing_jobs_only_run_for_version_tags():
    workflow = (ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8")
    jobs_section = workflow.split("jobs:", 1)[1]
    job_blocks = re.split(r"(?m)^  (?=\w[\w-]*:)", jobs_section)
    publishing_jobs = {
        block.split(":", 1)[0]: block
        for block in job_blocks
        if "docker/build-push-action" in block
        or "pypa/gh-action-pypi-publish" in block
        or "softprops/action-gh-release" in block
    }

    assert set(publishing_jobs) == {"docker", "pypi", "release"}
    for job_name, job in publishing_jobs.items():
        assert re.search(
            r"(?m)^    if: startsWith\(github\.ref, 'refs/tags/v'\)$",
            job,
        ), f"{job_name} can publish without a version tag"

def test_lower_or_prerelease_version_cannot_replace_latest():
    from scripts.release_version import allow_latest

    tags=["v1.9.0","v1.9.2","v0.2.0","v2.0.0-rc.1"]
    assert not allow_latest("v0.2.0",tags)
    assert not allow_latest("v2.0.0-rc.1",tags)
    assert allow_latest("v1.9.2",tags)
    assert allow_latest("v2.0.0",tags)
