"""Protect the moving Docker tag when publishing an intentionally lower version."""
from __future__ import annotations

import os
import re
import subprocess
import tomllib
from pathlib import Path

STABLE = re.compile(r"v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


def stable_version(tag: str) -> tuple[int, int, int] | None:
    match = STABLE.fullmatch(tag)
    if not match:
        return None
    return tuple(int(v) for v in match.groups())


def allow_latest(tag: str, tags: list[str]) -> bool:
    version = stable_version(tag)
    if version is None:
        return False
    return all(version >= old for old in map(stable_version, tags) if old is not None)


def main():
    version = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    tag = os.environ["GITHUB_REF_NAME"]
    if tag != "v" + version:
        raise SystemExit(f"Tag {tag!r} does not match package version {version!r}")
    tags = subprocess.check_output(["git", "tag", "--list", "v*"], text=True).splitlines()
    latest = "true" if allow_latest(tag, tags) else "false"
    print(f"Verified package version {version}. Update latest: {latest}")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        output.write(f"latest={latest}\n")


if __name__ == "__main__":
    main()
