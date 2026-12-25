"""Regression tests for the web-import page actions and full page navigation."""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_FILE = Path(__file__).resolve().parents[1] / "app.py"

PAGE_IDS = (
    "face_search",
    "live_camera",
    "image_import",
    "batch_processing",
    "web_import",
    "face_gallery",
    "people",
    "person_groups",
    "duplicates",
    "database_statistics",
    "settings",
)


class FakeScraper:
    """Stand-in for the optional crawler so the page action can run offline."""

    def __init__(self):
        self.calls: list[tuple[list[str], int, bool]] = []

    async def scrape_multiple_websites(
        self, urls, max_images, authorization_confirmed=False
    ):
        self.calls.append((list(urls), int(max_images), bool(authorization_confirmed)))
        return [
            {
                "success": True,
                "url": url,
                "images_found": 1,
                "images_downloaded": 1,
            }
            for url in urls
        ]

    def get_scraped_images(self):
        return []


def test_web_import_button_calls_scraper_with_required_arguments(seeded_data):
    """Regression: the page called scrape_websites() without its two helpers."""
    scraper = FakeScraper()
    at = AppTest.from_file(APP_FILE, default_timeout=120)
    at.run()
    assert not at.exception, [str(element.value) for element in at.exception]
    at.session_state["image_scraper"] = scraper

    at.sidebar.selectbox[0].set_value("web_import").run()
    assert not at.exception, [str(element.value) for element in at.exception]

    at.text_area[0].set_value("https://example.com/gallery")
    auth_checkbox = next(
        checkbox for checkbox in at.checkbox
        if "authorized" in checkbox.label.lower()
    )
    auth_checkbox.set_value(True)
    start_button = next(
        button for button in at.button if "Start Scraping" in button.label
    )
    start_button.click().run()

    assert not at.exception, [str(element.value) for element in at.exception]
    assert scraper.calls == [(["https://example.com/gallery"], 100, True)]
    assert any(
        "Successfully scraped 1/1 websites" in str(message.value)
        for message in at.success
    ), [str(message.value) for message in at.success]


def test_every_page_renders_without_exception(seeded_data):
    """Smoke test: every navigation entry renders in a fresh session."""
    at = AppTest.from_file(APP_FILE, default_timeout=120)
    at.run()
    assert not at.exception, [str(element.value) for element in at.exception]

    for page_id in PAGE_IDS:
        at.sidebar.selectbox[0].set_value(page_id).run()
        assert not at.exception, (
            f"page {page_id} raised: {[str(element.value) for element in at.exception]}"
        )


def test_web_import_all_images_checkbox_passes_no_limit(seeded_data):
    scraper = FakeScraper()
    at = AppTest.from_file(APP_FILE, default_timeout=120)
    at.run()
    at.session_state["image_scraper"] = scraper

    at.sidebar.selectbox[0].set_value("web_import").run()
    at.text_area[0].set_value("https://example.com/gallery")
    next(
        checkbox for checkbox in at.checkbox
        if "authorized" in checkbox.label.lower()
    ).set_value(True)
    next(
        checkbox for checkbox in at.checkbox
        if "all images" in checkbox.label.lower()
    ).set_value(True)
    next(button for button in at.button if "Start Scraping" in button.label).click().run()

    assert not at.exception, [str(element.value) for element in at.exception]
    assert scraper.calls == [(["https://example.com/gallery"], 0, True)]
