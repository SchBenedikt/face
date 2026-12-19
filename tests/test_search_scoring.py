import csv
import io

import pytest

from face_core.search_scoring import format_similarity, top_score_gap


def test_top_score_gap_uses_the_two_highest_scores():
    results = [
        {"similarity": 0.62},
        {"similarity": 0.91},
        {"similarity": 0.74},
    ]

    assert top_score_gap(results) == pytest.approx(0.17)


def test_top_score_gap_reports_tied_leaders_as_zero():
    assert top_score_gap([{"similarity": 0.8}, {"similarity": 0.8}]) == 0.0


def test_top_score_gap_needs_two_valid_scores():
    assert top_score_gap([{"similarity": 0.8}]) is None
    assert top_score_gap([{"similarity": 0.8}, {"similarity": float("nan")}]) is None


def test_top_score_gap_ignores_invalid_scores():
    results = [
        {"similarity": 0.9},
        {"similarity": "invalid"},
        {"similarity": 10**10000},
        {"similarity": 0.7},
        {},
    ]

    assert top_score_gap(results) == pytest.approx(0.2)


def test_format_similarity_shows_a_readable_percentage():
    assert format_similarity(0.41) == "41.0%"
    assert format_similarity(1.0) == "100.0%"
    assert format_similarity(0) == "0.0%"
    # Display formatting must never crash a results grid.
    assert format_similarity("invalid") == "—"
    assert format_similarity(None) == "—"
    assert format_similarity(float("nan")) == "—"


def test_search_results_csv_export_contains_rank_and_score():
    from app_pages.search_results import search_results_to_csv

    rows = list(csv.DictReader(io.StringIO(search_results_to_csv([
        {
            "face_id": "face_a",
            "similarity": 0.987,
            "metadata": {
                "image_path": "/data/images/portrait.jpg",
                "location": "40,160,160,40",
                "full_name": "Erika Mustermann",
            },
        },
        {
            "face_id": "face_b",
            "similarity": 0.41,
            "metadata": {
                "image_path": "/data/images/other.jpg",
                "location": "10,110,110,10",
            },
        },
    ]))))

    assert rows[0]["rank"] == "1"
    assert rows[0]["similarity_percent"] == "98.7%"
    assert rows[0]["similarity"] == "0.987"
    assert rows[0]["file_name"] == "portrait.jpg"
    assert rows[0]["person_name"] == "Erika Mustermann"
    assert rows[0]["face_size_px"] == "120"
    assert rows[1]["rank"] == "2"
    assert rows[1]["person_name"] == ""


def test_collection_stats_count_named_faces(seeded_data):
    from face_core.vector_store import FaceVectorStore

    store = FaceVectorStore()
    stats = store.get_collection_stats(force_refresh=True)

    # The fixture DB is shared across the session and other tests assign
    # names too, so compare against an independent count of the live rows
    # instead of a fixed number.
    expected_named = sum(
        1
        for face in store.get_all_faces_metadata()
        if str(face["metadata"].get("full_name") or "").strip()
        or str(face["metadata"].get("person_id") or "").strip()
    )
    assert stats["named_faces"] == expected_named
    assert expected_named >= 4  # the seeded Erika faces are always named