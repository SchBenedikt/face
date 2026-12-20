"""Web import rejects unapproved and non-public destinations."""
from __future__ import annotations

import socket
import asyncio
import importlib.util
from pathlib import Path
import urllib.robotparser

import pytest

from face_core.scraper_safety import HostRequestBudget, approved_public_url


def _resolver(addresses):
    return lambda host, port, type=socket.SOCK_STREAM: [
        (socket.AF_INET, type, 6, "", (address, port)) for address in addresses
    ]


def test_approved_public_host_is_allowed():
    allowed, reason = approved_public_url(
        "https://example.test/gallery",
        {"example.test"},
        resolver=_resolver(["93.184.216.34"]),
    )

    assert allowed, reason


def test_unapproved_host_and_private_ip_are_rejected():
    unapproved, _ = approved_public_url(
        "https://cdn.example.test/photo.jpg",
        {"example.test"},
        resolver=_resolver(["93.184.216.34"]),
    )
    private, reason = approved_public_url(
        "http://example.test/photo.jpg",
        {"example.test"},
        resolver=_resolver(["127.0.0.1"]),
    )

    assert not unapproved
    assert not private
    assert "private" in reason


def test_credentials_nonstandard_ports_and_mixed_dns_answers_are_rejected():
    credential_url, _ = approved_public_url(
        "https://user:pass@example.test/",
        {"example.test"},
        resolver=_resolver(["93.184.216.34"]),
    )
    port_url, _ = approved_public_url(
        "https://example.test:8443/",
        {"example.test"},
        resolver=_resolver(["93.184.216.34"]),
    )
    mixed_answers, _ = approved_public_url(
        "https://example.test/",
        {"example.test"},
        resolver=_resolver(["93.184.216.34", "10.0.0.1"]),
    )

    assert not credential_url
    assert not port_url
    assert not mixed_answers


def test_crawler_ignores_robots_disallow_rules(monkeypatch):
    from face_core.old_image_scraper import AdvancedImageScraper

    def allow_public(url, hosts):
        assert hosts == {"example.test"}
        return True, ""

    monkeypatch.setattr("face_core.old_image_scraper.approved_public_url", allow_public)
    monkeypatch.setattr(
        "face_core.old_image_scraper.public_addresses_for_host",
        lambda host, port: ["93.184.216.34"],
    )
    scraper = AdvancedImageScraper()
    scraper.approved_hosts = {"example.test"}
    parser = urllib.robotparser.RobotFileParser()
    parser.parse(["User-agent: *", "Disallow: /private"])
    scraper.robots_parser = parser  # ignored; robots.txt rules must not block requests

    public_result = asyncio.run(scraper._url_is_allowed("https://example.test/gallery"))
    private_result = asyncio.run(scraper._url_is_allowed("https://example.test/private/photo.jpg"))

    assert public_result == (True, "")
    assert private_result == (True, "")


def test_approved_host_setup_does_not_fetch_robots_txt(monkeypatch):
    from face_core.old_image_scraper import AdvancedImageScraper

    monkeypatch.setattr(
        "face_core.old_image_scraper.approved_public_url",
        lambda url, hosts: (True, ""),
    )
    monkeypatch.setattr(
        "face_core.old_image_scraper.public_addresses_for_host",
        lambda host, port: ["93.184.216.34"],
    )

    def fail_session(*_args, **_kwargs):
        raise AssertionError("approving a host must not fetch robots.txt")

    monkeypatch.setattr("face_core.old_image_scraper.aiohttp.ClientSession", fail_session)
    scraper = AdvancedImageScraper()
    allowed, reason = asyncio.run(
        scraper._set_approved_host("https://www.example.test/gallery")
    )
    assert allowed, reason
    assert scraper.approved_hosts == {"www.example.test", "example.test"}


def test_crawl_stops_early_after_finding_enough_images(monkeypatch):
    from face_core.old_image_scraper import AdvancedImageScraper

    class Page:
        def __init__(self):
            self.urls = []

        async def goto(self, url, **_kwargs):
            self.urls.append(url)

        async def wait_for_timeout(self, _milliseconds):
            return None

        async def evaluate(self, _script):
            return ["https://example.test/gallery/page-2.html"]

    async def allowed(_url):
        return True, ""

    async def page_images(_page, _url):
        return [
            "https://example.test/a.jpg",
            "https://example.test/b.jpg",
            "https://example.test/c.jpg",
        ]

    scraper = AdvancedImageScraper()
    scraper.approved_hosts = {"example.test"}
    monkeypatch.setattr(scraper, "_url_is_allowed", allowed)
    monkeypatch.setattr(scraper, "find_highest_quality_images", page_images)
    page = Page()
    images, visited = asyncio.run(scraper._crawl_for_images(
        "https://example.test/gallery", page, max_images=2
    ))
    assert len(images) == 3
    assert visited == {"https://example.test/gallery"}
    assert page.urls == ["https://example.test/gallery"]


def test_crawl_follows_robots_disallowed_links_when_robots_blocks_all(monkeypatch):
    from face_core.old_image_scraper import AdvancedImageScraper

    class Page:
        def __init__(self):
            self.current = ""
            self.urls = []

        async def goto(self, url, **_kwargs):
            self.current = url
            self.urls.append(url)

        async def wait_for_timeout(self, _milliseconds):
            return None

        async def evaluate(self, _script):
            if "private" not in self.current:
                return ["https://example.test/private/gallery"]
            return []

    async def allowed(_url):
        return True, ""

    async def page_images(_page, url):
        if "private" in url:
            return ["https://example.test/private/photo.jpg"]
        return []

    scraper = AdvancedImageScraper()
    scraper.approved_hosts = {"example.test"}
    parser = urllib.robotparser.RobotFileParser()
    parser.parse(["User-agent: *", "Disallow: /"])
    scraper.robots_parser = parser
    monkeypatch.setattr(scraper, "_url_is_allowed", allowed)
    monkeypatch.setattr(scraper, "find_highest_quality_images", page_images)
    page = Page()
    images, visited = asyncio.run(scraper._crawl_for_images(
        "https://example.test/gallery", page, max_images=5, max_pages=4
    ))
    assert "https://example.test/private/gallery" in visited
    assert "https://example.test/private/photo.jpg" in images


def test_http_connector_resolves_only_the_pinned_approved_address():
    from face_core.old_image_scraper import _PinnedHostResolver

    resolver = _PinnedHostResolver("example.test", "93.184.216.34")
    result = asyncio.run(resolver.resolve("example.test", 443))
    assert result[0]["host"] == "93.184.216.34"
    assert result[0]["family"] == socket.AF_INET

    try:
        asyncio.run(resolver.resolve("internal.example.test", 443))
    except OSError as exc:
        assert "only permits the approved hostname" in str(exc)
    else:
        raise AssertionError("unapproved hosts must not resolve through the pinned connector")


@pytest.mark.parametrize("script_name", ["image.py"])
def test_legacy_bulk_crawler_entry_point_is_disabled(capsys, script_name):
    script = Path(__file__).resolve().parents[1] / "scripts" / script_name
    spec = importlib.util.spec_from_file_location("legacy_image_download", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    asyncio.run(module.main())

    output = capsys.readouterr().out
    assert "is disabled" in output
    assert "Web import" in output


def test_host_request_budget_stops_at_limit_and_tracks_hosts_separately():
    async def run():
        budget = HostRequestBudget(max_requests=2, min_interval=0)
        assert await budget.acquire("example.test")
        assert await budget.acquire("example.test")
        assert not await budget.acquire("example.test")
        assert await budget.acquire("other.test")

    asyncio.run(run())


def test_cancelled_budget_wait_does_not_consume_another_request():
    async def run():
        budget = HostRequestBudget(max_requests=2, min_interval=1)
        assert await budget.acquire("example.test")
        pending = asyncio.create_task(budget.acquire("example.test"))
        await asyncio.sleep(0)
        pending.cancel()
        try:
            await pending
        except asyncio.CancelledError:
            pass
        budget.min_interval = 0
        assert await budget.acquire("example.test")
        assert not await budget.acquire("example.test")

    asyncio.run(run())


def test_directory_discovery_is_disabled():
    from face_core.old_image_scraper import AdvancedImageScraper

    scraper = AdvancedImageScraper()
    assert asyncio.run(scraper.find_images_from_directories("https://example.test")) == []
    assert asyncio.run(scraper._discover_common_pages("https://example.test")) == set()


def test_multiple_urls_share_one_host_image_budget(monkeypatch):
    import face_core.old_image_scraper as module

    async def no_wait(_duration):
        return None

    monkeypatch.setattr(module.asyncio, "sleep", no_wait)
    scraper = module.AdvancedImageScraper()
    requested = []

    async def fake_scrape(
        url, limit, *, _reset_budget=True, authorization_confirmed=False
    ):
        assert authorization_confirmed is True
        requested.append(limit)
        return {"success": True, "url": url, "images_found": limit, "images_downloaded": limit}

    monkeypatch.setattr(scraper, "scrape_website", fake_scrape)
    results = asyncio.run(scraper.scrape_multiple_websites(
        ["https://example.test/a", "https://example.test/b", "https://example.test/c"],
        max_images_per_site=3,
        authorization_confirmed=True,
    ))

    assert requested == [3]
    assert results[1]["images_found"] == 0
    assert "budget was exhausted" in results[1]["error"]


def test_scraper_entry_points_require_authorization_confirmation():
    from face_core.old_image_scraper import AdvancedImageScraper

    scraper = AdvancedImageScraper()
    results = asyncio.run(scraper.scrape_multiple_websites(
        ["https://example.test/gallery"]
    ))
    single = asyncio.run(scraper.scrape_website("https://example.test/gallery"))
    enhanced = asyncio.run(
        scraper.scrape_website_enhanced("https://example.test/gallery")
    )

    assert results[0]["success"] is False
    assert single["success"] is False
    assert enhanced["success"] is False
    assert all("authorization" in result["error"].lower() for result in (
        results[0], single, enhanced
    ))


def test_image_download_retries_with_backoff_and_disables_redirects(tmp_path, monkeypatch):
    import face_core.old_image_scraper as module
    from face_core.image_provenance import read_image_provenance

    async def allowed(_url):
        return True, ""

    async def no_wait(_seconds):
        return None

    class Response:
        def __init__(self, status):
            self.status = status
            self.headers = {"Retry-After": "0"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        def release(self):
            return None

        async def read(self):
            return b"\xff\xd8\xff" + b"x" * 2048

    class Session:
        def __init__(self):
            self.options = []

        def get(self, _url, **kwargs):
            self.options.append(kwargs)
            return Response(503 if len(self.options) == 1 else 200)

    monkeypatch.setattr(module.asyncio, "sleep", no_wait)
    monkeypatch.setattr(module.duplicate_detector, "is_duplicate", lambda _path: False)
    monkeypatch.setattr(module.duplicate_detector, "add_file_hash", lambda _path: None)
    scraper = module.AdvancedImageScraper()
    monkeypatch.setattr(scraper, "_request_is_allowed", allowed)
    monkeypatch.setattr(scraper, "_quick_image_validation", lambda _path: True)
    session = Session()

    succeeded = asyncio.run(scraper.download_image(
        session,
        "https://example.test/photos/portrait.jpg",
        tmp_path,
        authorization_confirmed=True,
    ))

    assert succeeded
    assert len(session.options) == 2
    assert all(option["allow_redirects"] is False for option in session.options)
    provenance = read_image_provenance(tmp_path / "portrait.jpg")
    assert provenance["source_url"] == "https://example.test/photos/portrait.jpg"
    assert provenance["authorization_confirmed"] is True


def test_cancelling_crawler_closes_browser(monkeypatch, tmp_path):
    from face_core.old_image_scraper import AdvancedImageScraper

    class Browser:
        closed = False

        async def close(self):
            self.closed = True

    async def run():
        scraper = AdvancedImageScraper()
        browser = Browser()
        started = asyncio.Event()

        async def approved(_url):
            return True, ""

        async def setup():
            return browser, object()

        async def discover(*_args, **_kwargs):
            started.set()
            await asyncio.Event().wait()

        monkeypatch.setattr("face_core.old_image_scraper.SCRAPED_DIR", tmp_path / "scraped")
        monkeypatch.setattr(scraper, "_set_approved_host", approved)
        monkeypatch.setattr(scraper, "setup_browser", setup)
        monkeypatch.setattr(scraper, "_crawl_for_images", discover)
        task = asyncio.create_task(scraper.scrape_website(
            "https://example.test/gallery", authorization_confirmed=True
        ))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert browser.closed

    asyncio.run(run())


def test_subdomain_and_extensionless_image_urls_are_supported(monkeypatch):
    from face_core.old_image_scraper import AdvancedImageScraper

    seen_hosts = []

    def allow_public(url, hosts):
        seen_hosts.append(set(hosts))
        return True, ""

    monkeypatch.setattr("face_core.old_image_scraper.approved_public_url", allow_public)
    scraper = AdvancedImageScraper()
    scraper.approved_hosts = {"example.test"}

    allowed_subdomain, _ = asyncio.run(
        scraper._url_is_allowed("https://gallery.example.test/album")
    )
    assert allowed_subdomain
    assert seen_hosts[-1] == {"gallery.example.test"}
    assert scraper._is_valid_image_url("https://example.test/media/12345")
    assert not scraper._is_valid_image_url("https://example.test/album.html")


def test_download_follows_validated_redirect_for_extensionless_url(tmp_path, monkeypatch):
    import face_core.old_image_scraper as module
    from face_core.image_provenance import read_image_provenance

    async def allowed(_url):
        return True, ""

    async def no_wait(_seconds):
        return None

    class Response:
        def __init__(self, status, headers=None):
            self.status = status
            self.headers = headers or {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        def release(self):
            return None

        async def read(self):
            return b"\xff\xd8\xff" + b"x" * 2048

    class Session:
        def __init__(self):
            self.urls = []

        def get(self, url, **kwargs):
            self.urls.append((url, kwargs))
            if len(self.urls) == 1:
                return Response(302, {"Location": "/media/final"})
            return Response(200, {"Content-Type": "image/jpeg"})

    monkeypatch.setattr(module.asyncio, "sleep", no_wait)
    monkeypatch.setattr(module.duplicate_detector, "is_duplicate", lambda _path: False)
    monkeypatch.setattr(module.duplicate_detector, "add_file_hash", lambda _path: None)
    scraper = module.AdvancedImageScraper()
    monkeypatch.setattr(scraper, "_request_is_allowed", allowed)
    monkeypatch.setattr(scraper, "_quick_image_validation", lambda _path: True)
    session = Session()

    succeeded = asyncio.run(scraper.download_image(
        session,
        "https://example.test/media/start",
        tmp_path,
        authorization_confirmed=True,
    ))

    assert succeeded
    assert [url for url, _options in session.urls] == [
        "https://example.test/media/start",
        "https://example.test/media/final",
    ]
    assert all(options["allow_redirects"] is False for _url, options in session.urls)
    saved = tmp_path / "start.jpg"
    assert saved.exists()
    assert read_image_provenance(saved)["source_url"] == "https://example.test/media/start"


def test_direct_image_url_is_downloaded_without_browser(monkeypatch, tmp_path):
    from face_core.old_image_scraper import AdvancedImageScraper

    scraper = AdvancedImageScraper()

    async def approved(url):
        scraper.approved_hosts = {"example.test"}
        return True, ""

    async def downloaded(session, url, output_dir, **kwargs):
        assert kwargs["authorization_confirmed"] is True
        assert output_dir.exists()
        return True

    async def browser_must_not_start():
        raise AssertionError("browser setup must not run for a direct image URL")

    monkeypatch.setattr("face_core.old_image_scraper.SCRAPED_DIR", tmp_path / "scraped")
    monkeypatch.setattr(scraper, "_set_approved_host", approved)
    monkeypatch.setattr(scraper, "download_image", downloaded)
    monkeypatch.setattr(scraper, "setup_browser", browser_must_not_start)

    result = asyncio.run(scraper.scrape_website(
        "https://example.test/photo.jpg",
        max_images=0,
        authorization_confirmed=True,
    ))

    assert result["success"] is True
    assert result["images_selected"] == 1
    assert result["images_downloaded"] == 1


def test_unlimited_image_limit_is_not_clamped():
    from face_core.scraper_safety import HostRequestBudget

    budget = HostRequestBudget(max_requests=3, min_interval=0)
    assert budget.remaining("example.test") == 3
    asyncio.run(budget.acquire("example.test"))
    assert budget.remaining("example.test") == 2
