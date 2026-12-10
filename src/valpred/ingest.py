"""Ingest orchestration: walk vlr listings, fetch match pages, store results."""

from __future__ import annotations

import logging
import re
from typing import Iterable, Iterator, Optional

from .fetch import FetchError, VlrClient
from .models import EventStub, Match, MatchStub
from .parse import (
    event_season,
    has_next_page,
    parse_event_list,
    parse_event_match_list,
    parse_match,
    parse_match_list,
)
from .store import Store

log = logging.getLogger(__name__)


def iter_results_stubs(
    client: VlrClient, pages: int = 1, refresh: bool = False
) -> Iterator[MatchStub]:
    """Yield completed-match stubs from /matches/results, newest first."""
    for page in range(1, pages + 1):
        path = "/matches/results" if page == 1 else f"/matches/results/?page={page}"
        html = client.get(path, refresh=refresh)
        stubs = parse_match_list(html)
        log.info("results page %d: %d matches", page, len(stubs))
        yield from stubs
        if not stubs or not has_next_page(html, page):
            break


def iter_upcoming_stubs(client: VlrClient, refresh: bool = False) -> Iterator[MatchStub]:
    """Yield scheduled-match stubs from /matches."""
    html = client.get("/matches", refresh=refresh)
    yield from parse_match_list(html)


def iter_event_stubs(
    client: VlrClient, event_id: int, refresh: bool = False
) -> Iterator[MatchStub]:
    """Yield every match of one event from /event/matches/<id>, with dates."""
    yield from fetch_event_stubs(client, event_id, refresh=refresh)


def fetch_event_stubs(
    client: VlrClient, event_id: int, refresh: bool = False
) -> list[MatchStub]:
    """Every match of one event, each stub carrying the day it was played."""
    html = client.get(f"/event/matches/{event_id}/?series_id=all", refresh=refresh)
    stubs = parse_event_match_list(html)
    log.info("event %s: %d matches listed", event_id, len(stubs))
    return stubs


def iter_event_list_stubs(
    client: VlrClient, pages: int = 1, region: Optional[str] = None, refresh: bool = False
) -> Iterator[EventStub]:
    """Yield events from /events, newest first, one listing page at a time."""
    for page in range(1, pages + 1):
        query = []
        if region:
            query.append(f"region={region}")
        if page > 1:
            query.append(f"page={page}")
        path = "/events" if not query else "/events/?" + "&".join(query)
        html = client.get(path, refresh=refresh)
        events = parse_event_list(html)
        log.info("events page %d: %d events", page, len(events))
        yield from events
        if not events or not has_next_page(html, page):
            break


def fetch_match(
    client: VlrClient, stub_or_id: MatchStub | int, refresh: bool = False
) -> Match:
    if isinstance(stub_or_id, MatchStub):
        url, match_id = stub_or_id.url, stub_or_id.match_id
    else:
        url, match_id = f"/{stub_or_id}/", int(stub_or_id)
    html = client.get(url, refresh=refresh)
    return parse_match(html, match_id=match_id, url=url)


def in_window(
    date: Optional[str], min_date: Optional[str], max_date: Optional[str]
) -> bool:
    """Is a "YYYY-MM-DD" (or longer) timestamp inside the training window?

    An unknown date counts as inside: it is checked again against the match
    page's own schedule time once the page is parsed.
    """
    if not date:
        return True
    day = date[:10]
    if min_date and day < min_date:
        return False
    if max_date and day > max_date:
        return False
    return True


def ingest_stubs(
    client: VlrClient,
    store: Store,
    stubs: Iterable[MatchStub],
    limit: Optional[int] = None,
    skip_existing: bool = True,
    refresh: bool = False,
    min_date: Optional[str] = None,
    max_date: Optional[str] = None,
) -> dict[str, int]:
    """Fetch and store the match page behind each stub.

    Returns counts of stored / skipped / failed matches. A match that fails to
    fetch or parse is logged and skipped, so one bad page cannot end a backfill.
    """
    counts = {"stored": 0, "skipped": 0, "failed": 0, "maps": 0, "players": 0, "out_of_window": 0}
    for stub in stubs:
        if limit is not None and counts["stored"] >= limit:
            break
        if not in_window(stub.date, min_date, max_date):
            counts["out_of_window"] += 1
            continue
        if skip_existing and not refresh and store.has_match(stub.match_id):
            counts["skipped"] += 1
            continue
        try:
            match = fetch_match(client, stub, refresh=refresh)
        except (FetchError, ValueError) as exc:
            log.warning("match %s failed: %s", stub.match_id, exc)
            counts["failed"] += 1
            continue
        if not in_window(match.scheduled_at, min_date, max_date):
            # The listing date was missing or disagreed; the match page wins.
            counts["out_of_window"] += 1
            continue
        store.upsert_match(match)
        counts["stored"] += 1
        counts["maps"] += len(match.maps)
        counts["players"] += len(match.players)
        log.info(
            "stored %s: %s %s-%s %s (%d maps)",
            match.match_id,
            match.team1_name,
            match.team1_score,
            match.team2_score,
            match.team2_name,
            len(match.maps),
        )
    return counts


# ---------------------------------------------------------------------------
# historical backfill: walk /events, ingest every event inside the window
# ---------------------------------------------------------------------------


def backfill_events(
    client: VlrClient,
    store: Store,
    pages: int = 1,
    min_date: Optional[str] = None,
    max_date: Optional[str] = None,
    name_filter: Optional[str] = None,
    exclude_name: Optional[str] = None,
    max_season: Optional[int] = None,
    region: Optional[str] = None,
    max_events: Optional[int] = None,
    refresh: bool = False,
    revisit_done: bool = False,
    on_event=None,
) -> dict:
    """Ingest the matches of every listed event that falls inside the window.

    How it works, and why:

    1. Walk ``/events`` pages, which list tournaments newest first. Each card
       gives the event id, its name and whether it has finished.
    2. Skip an event already recorded as ``done`` - that is what makes the
       backfill re-runnable: a second run costs one listing request per page
       and nothing per finished event.
    3. For every other event, read its matches page once. That page groups
       matches under a date header per day, which is where the event's year
       comes from (the listing page prints no year).
    4. Events entirely outside the window are recorded as ``out_of_window``
       and never cost a match-page request. Inside the window, each unseen
       match page is fetched, parsed and stored.

    ``name_filter`` and ``exclude_name`` are regexes on the event name, and are
    how a tier is chosen. Note that vlr's naming changed: in 2021-2022 the top
    regional circuit was "Champions Tour <region> Stage 2: Challengers", with no
    year in the name, while from 2023 the name carries the season and
    "Challengers" means the tier *below* the franchised leagues.

    ``max_season`` filters on the season in the event's name, which is not the
    same as the dates its matches were played on: VCT 2027 Kickoff qualifiers
    run in November and December 2026. Keeping the 2027 season out of the
    training set means dropping those events too, so they are skipped on the
    name alone, before their matches page is read.

    An event is marked ``done`` only when vlr says it is completed and no
    match of it failed, so an ongoing event is picked up again next run.
    """
    pattern = re.compile(name_filter, re.IGNORECASE) if name_filter else None
    excluded = re.compile(exclude_name, re.IGNORECASE) if exclude_name else None
    totals = {
        "events_seen": 0,
        "events_ingested": 0,
        "events_skipped_done": 0,
        "events_skipped_name": 0,
        "events_skipped_season": 0,
        "events_out_of_window": 0,
        "matches_stored": 0,
        "matches_skipped": 0,
        "matches_out_of_window": 0,
        "matches_failed": 0,
        "maps_stored": 0,
        "player_rows_stored": 0,
    }

    for event in iter_event_list_stubs(client, pages=pages, region=region, refresh=refresh):
        if max_events is not None and totals["events_ingested"] >= max_events:
            break
        totals["events_seen"] += 1

        if pattern is not None and not pattern.search(event.name or ""):
            totals["events_skipped_name"] += 1
            continue
        if excluded is not None and excluded.search(event.name or ""):
            totals["events_skipped_name"] += 1
            continue
        season = event_season(event.name)
        if max_season is not None and season is not None and season > max_season:
            totals["events_skipped_season"] += 1
            store.record_event_backfill(
                event_id=event.event_id,
                name=event.name,
                url=event.url,
                season=season,
                vlr_status=event.status,
                state="season_out_of_window",
            )
            log.info("event %s (%s): season %s outside window", event.event_id, event.name, season)
            continue
        if (
            not refresh
            and not revisit_done
            and store.event_backfill_state(event.event_id) == "done"
        ):
            totals["events_skipped_done"] += 1
            continue

        try:
            stubs = fetch_event_stubs(client, event.event_id, refresh=refresh)
        except (FetchError, ValueError) as exc:
            log.warning("event %s matches page failed: %s", event.event_id, exc)
            store.record_event_backfill(
                event_id=event.event_id,
                name=event.name,
                url=event.url,
                season=season,
                vlr_status=event.status,
                state="failed",
            )
            continue

        dates = sorted(s.date for s in stubs if s.date)
        inside = [s for s in stubs if in_window(s.date, min_date, max_date)]
        record = {
            "event_id": event.event_id,
            "name": event.name,
            "url": event.url,
            "season": season,
            "vlr_status": event.status,
            "first_match_date": dates[0] if dates else None,
            "last_match_date": dates[-1] if dates else None,
            "matches_listed": len(stubs),
            "matches_in_window": len(inside),
        }

        if not inside:
            totals["events_out_of_window"] += 1
            store.record_event_backfill(state="out_of_window", **record)
            log.info(
                "event %s (%s) outside window [%s..%s], skipped",
                event.event_id,
                event.name,
                dates[0] if dates else "?",
                dates[-1] if dates else "?",
            )
            continue

        counts = ingest_stubs(
            client,
            store,
            inside,
            refresh=refresh,
            min_date=min_date,
            max_date=max_date,
        )
        complete = (event.status or "").lower() == "completed" and counts["failed"] == 0
        store.record_event_backfill(
            state="done" if complete else "partial",
            matches_stored=counts["stored"],
            matches_failed=counts["failed"],
            **record,
        )
        totals["events_ingested"] += 1
        totals["matches_stored"] += counts["stored"]
        totals["matches_skipped"] += counts["skipped"]
        totals["matches_out_of_window"] += counts["out_of_window"]
        totals["matches_failed"] += counts["failed"]
        totals["maps_stored"] += counts["maps"]
        totals["player_rows_stored"] += counts["players"]
        log.info(
            "event %s (%s): +%d matches, %d already stored, %d failed",
            event.event_id,
            event.name,
            counts["stored"],
            counts["skipped"],
            counts["failed"],
        )
        if on_event is not None:
            on_event(event, counts, totals)

    return totals
