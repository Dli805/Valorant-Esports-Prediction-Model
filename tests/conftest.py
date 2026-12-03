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
