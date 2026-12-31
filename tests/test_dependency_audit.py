from datetime import date

from scripts.check_dependency_audit import check


def report(version="1.5.9", fixes=None, identity="PYSEC-2026-311"):
    return {"dependencies": [{"name": "chromadb", "version": version,
            "vulns": [{"id": identity, "fix_versions": fixes or []}]}]}


def test_only_exact_unfixed_exception_until_review_deadline():
    assert check(report(), date(2026, 12, 31))[1] == []
    assert check(report(), date(2027, 2, 1))[1]
    assert check(report(version="1.5.10"), date(2026, 12, 31))[1]
    assert check(report(fixes=["1.6.0"]), date(2026, 12, 31))[1]
    assert check(report(identity="new-advisory"), date(2026, 12, 31))[1]
