from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def results_html() -> str:
    return (FIXTURES / "matches_results.html").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def match_html() -> str:
    """vlr.gg match 793744 (Wildcard 0-2 Shopify Rebellion Black, Bo3, Dec 2 2026)."""
    return (FIXTURES / "match_793744.html").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def events_html() -> str:
    """vlr.gg /events page 1, saved 2026-12-05."""
    return (FIXTURES / "events_list.html").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def event_matches_html() -> str:
    """vlr.gg /event/matches/2470 (Challengers 2025 MENA Resilience, Split 2)."""
    return (FIXTURES / "event_matches_2470.html").read_text(encoding="utf-8")
