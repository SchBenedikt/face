"""Report every installed advisory; fail on new, newly fixable or expired exceptions.

A temporary exception applies only to the exact reviewed package/version/advisory.
The bundled Chroma HTTP server is not used by Face. Review the external worker
deployment boundary and SECURITY.md before extending this list.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

REVIEW_UNTIL = dt.date(2027, 1, 31)
KNOWN = {
    ("chromadb", "1.5.9"): {
        "PYSEC-2026-311", "PYSEC-2026-3813", "PYSEC-2026-3814", "PYSEC-2026-3815",
    },
    ("orjson", "3.13.0"): {
        "PYSEC-2026-4403", "PYSEC-2026-4404", "PYSEC-2026-4405", "PYSEC-2026-4406",
    },
    ("pillow", "13.0.0"): {"CVE-2026-137940"},
}


def check(report: dict, today: dt.date | None = None) -> tuple[list[str], list[str]]:
    """Return documented observations and non-allowlisted blockers."""
    today = today or dt.date.today()
    dependencies = report.get("dependencies")
    if not isinstance(dependencies, list) or not dependencies:
        raise ValueError("Missing or empty dependency audit")
    observations, blockers = [], []
    seen = set()
    for package in dependencies:
        name, version = str(package.get("name", "")).lower(), str(package.get("version", ""))
        if package.get("skip_reason"):
            blockers.append(f"{name} not audited: {package['skip_reason']}")
            continue
        if not name or not version or not isinstance(package.get("vulns"), list):
            raise ValueError("Malformed dependency audit entry")
        for advisory in package["vulns"]:
            identity = str(advisory.get("id", ""))
            if not identity:
                raise ValueError("Missing advisory identity")
            key = name, version, identity
            if key in seen:
                continue
            seen.add(key)
            fixes = advisory.get("fix_versions") or []
            allowed = today <= REVIEW_UNTIL and identity in KNOWN.get((name, version), set()) and not fixes
            message = f"{name} {version}: {identity}; fixes={fixes or 'none reported'}"
            if allowed:
                observations.append("TEMPORARY REVIEWED EXCEPTION: " + message)
            else:
                blockers.append("UNRESOLVED: " + message)
    return observations, blockers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json", type=Path)
    args = parser.parse_args()
    report = json.loads(args.json.read_text(encoding="utf-8"))
    observations, blockers = check(report)
    for line in observations + blockers:
        print(line)
    print(f"{len(observations)} reviewed (not fixed), {len(blockers)} blockers; review deadline {REVIEW_UNTIL}")
    raise SystemExit(1 if blockers else 0)


if __name__ == "__main__":
    main()
