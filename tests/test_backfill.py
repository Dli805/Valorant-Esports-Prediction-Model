"""Tests for the historical event backfill.

Everything here runs offline: the event listing and event matches pages are
saved fixtures, and match pages are served by a fake HTTP session.
"""

import pytest

from valpred.fetch import VlrClient
from valpred.ingest import backfill_events, in_window
from valpred.models import MatchStub
from valpred.parse import parse_event_list, parse_event_match_list
from valpred.store import Store

from test_fetch_and_ingest import FakeResponse, FakeSession


def test_parse_event_list_reads_event_cards(events_html):
    events = parse_event_list(events_html)
    assert len(events) > 20
    first = events[0]
    assert first.event_id == 3179
    assert first.name == (
        "VCT 2027: America Kickoff - North America Qualifier Playoffs"
    )
    assert first.status == "ongoing"
    assert first.region == "us"
    assert first.dates and "Nov 20" in first.dates
    # ids are unique: vlr repeats some events across the page's columns
    assert len({e.event_id for e in events}) == len(events)


def test_event_match_list_dates_every_match(event_matches_html):
    stubs = parse_event_match_list(event_matches_html)
    assert len(stubs) == 18
    assert all(s.date for s in stubs)
    assert stubs[0].date == "2025-05-24"
    assert stubs[-1].date == "2025-07-21"
    assert sorted(s.date for s in stubs) == [s.date for s in stubs]


@pytest.mark.parametrize(
    "date,expected",
    [
        ("2026-12-31", True),
        ("2027-01-01", False),
        ("2023-12-31", False),
        ("2024-01-01 18:00:00", True),
        (None, True),  # unknown date: decided later from the match page
    ],
)
def test_in_window(date, expected):
    assert in_window(date, "2024-01-01", "2026-12-31") is expected


def _client(tmp_path, pages):
    session = FakeSession(pages)
    return VlrClient(
        cache_dir=tmp_path / "cache", delay=0, max_retries=1, session=session
    ), session


def test_backfill_skips_out_of_window_events_without_fetching_matches(
    tmp_path, events_html, event_matches_html, match_html
):
    """An event entirely in 2027 costs one page, not one page per match."""
    pages = {
        "https://www.vlr.gg/events": FakeResponse(text=events_html),
        "https://www.vlr.gg/event/matches/3179/?series_id=all": FakeResponse(
            text=event_matches_html.replace("2025", "2027")
        ),
    }
    client, session = _client(tmp_path, pages)
    with Store(tmp_path / "t.sqlite") as store:
        totals = backfill_events(
            client,
            store,
            pages=1,
            max_date="2026-12-31",
            name_filter="North America Qualifier Playoffs$",
        )
        assert totals["events_out_of_window"] == 1
        assert totals["matches_stored"] == 0
        assert store.event_backfill_state(3179) == "out_of_window"
    # one listing page + one event page, and no match pages
    assert len(session.calls) == 2


def test_backfill_ingests_in_window_matches_and_is_rerunnable(
    tmp_path, events_html, event_matches_html, match_html
):
    stubs = parse_event_match_list(event_matches_html)
    pages = {
        "https://www.vlr.gg/events": FakeResponse(text=events_html),
        "https://www.vlr.gg/event/matches/3179/?series_id=all": FakeResponse(
            text=event_matches_html
        ),
    }
    # every match page of the event returns the same saved match page
    for stub in stubs:
        pages[f"https://www.vlr.gg{stub.url}"] = FakeResponse(text=match_html)

    client, session = _client(tmp_path, pages)
    db = tmp_path / "t.sqlite"
    with Store(db) as store:
        totals = backfill_events(
            client,
            store,
            pages=1,
            min_date="2024-01-01",
            max_date="2026-12-31",
            name_filter="North America Qualifier Playoffs$",
        )
    # the fixture match page is always match 793744, so one row survives
    assert totals["events_ingested"] == 1
    assert totals["matches_stored"] >= 1
    first_run_calls = len(session.calls)

    # second run: the event is ongoing, so it is revisited, but its matches
    # are already stored and are not downloaded again
    client, session = _client(tmp_path, pages)
    with Store(db) as store:
        totals = backfill_events(
            client,
            store,
            pages=1,
            min_date="2024-01-01",
            max_date="2026-12-31",
            name_filter="North America Qualifier Playoffs$",
        )
        assert totals["matches_stored"] == 0
        assert totals["matches_skipped"] >= 1
    assert len(session.calls) < first_run_calls


def test_backfill_skips_events_recorded_done(tmp_path, events_html):
    pages = {"https://www.vlr.gg/events": FakeResponse(text=events_html)}
    client, session = _client(tmp_path, pages)
    with Store(tmp_path / "t.sqlite") as store:
        store.record_event_backfill(event_id=3179, name="x", state="done")
        totals = backfill_events(
            client, store, pages=1, name_filter="North America Qualifier Playoffs$"
        )
        assert totals["events_skipped_done"] == 1
    assert len(session.calls) == 1


def test_ingest_stubs_drops_out_of_window_stubs(tmp_path, match_html):
    from valpred.ingest import ingest_stubs

    pages = {"https://www.vlr.gg/793744/a": FakeResponse(text=match_html)}
    client, session = _client(tmp_path, pages)
    with Store(tmp_path / "t.sqlite") as store:
        counts = ingest_stubs(
            client,
            store,
            [MatchStub(match_id=793744, url="/793744/a", date="2027-02-01")],
            max_date="2026-12-31",
        )
        assert counts == {
            "stored": 0,
            "skipped": 0,
            "failed": 0,
            "maps": 0,
            "players": 0,
            "out_of_window": 1,
        }
    assert session.calls == []


@pytest.mark.parametrize(
    "name,season",
    [
        ("VCT 2027: EMEA Kickoff - Europe Qualifier", 2027),
        ("Champions Tour 2024: Masters Madrid", 2024),
        ("Valorant Champions 2026", 2026),
        ("FunPay Clutch Masters", None),
    ],
)
def test_event_season_reads_the_season_label(name, season):
    from valpred.parse import event_season

    assert event_season(name) == season


def test_backfill_skips_next_season_events_on_the_name(tmp_path, events_html):
    """VCT 2027 qualifiers are played in 2026; they must still be left out."""
    pages = {"https://www.vlr.gg/events": FakeResponse(text=events_html)}
    client, session = _client(tmp_path, pages)
    with Store(tmp_path / "t.sqlite") as store:
        totals = backfill_events(
            client,
            store,
            pages=1,
            min_date="2024-01-01",
            max_date="2026-12-31",
            max_season=2026,
            name_filter="VCT 2027: America Kickoff - Brazil Qualifier Playoffs",
        )
        assert totals["events_skipped_season"] == 1
        assert totals["matches_stored"] == 0
        assert store.event_backfill_state(3183) == "season_out_of_window"
    # the listing page only: no event page, no match pages
    assert len(session.calls) == 1


def test_backfill_exclude_name_wins_over_the_filter(tmp_path, events_html):
    pages = {"https://www.vlr.gg/events": FakeResponse(text=events_html)}
    client, session = _client(tmp_path, pages)
    with Store(tmp_path / "t.sqlite") as store:
        totals = backfill_events(
            client,
            store,
            pages=1,
            name_filter="VCT 2027: EMEA Kickoff - Europe Qualifier Playoffs",
            exclude_name="Kickoff",
        )
        assert totals["events_ingested"] == 0
        # excluded on the name, so not even its season is looked at
        assert totals["events_skipped_name"] == totals["events_seen"]
        assert totals["events_skipped_season"] == 0
    assert len(session.calls) == 1
