"""Ingest orchestration: walk vlr listings, fetch match pages, store results."""

from __future__ import annotations

import logging
from typing import Iterable, Iterator, Optional

from .fetch import FetchError, VlrClient
from .models import Match, MatchStub
from .parse import has_next_page, parse_match, parse_match_list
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
    """Yield every match of one event from /event/matches/<id>."""
    html = client.get(f"/event/matches/{event_id}/?series_id=all", refresh=refresh)
    stubs = parse_match_list(html)
    log.info("event %s: %d matches", event_id, len(stubs))
    yield from stubs


def fetch_match(
    client: VlrClient, stub_or_id: MatchStub | int, refresh: bool = False
) -> Match:
    if isinstance(stub_or_id, MatchStub):
        url, match_id = stub_or_id.url, stub_or_id.match_id
    else:
        url, match_id = f"/{stub_or_id}/", int(stub_or_id)
    html = client.get(url, refresh=refresh)
    return parse_match(html, match_id=match_id, url=url)


def ingest_stubs(
    client: VlrClient,
    store: Store,
    stubs: Iterable[MatchStub],
    limit: Optional[int] = None,
    skip_existing: bool = True,
    refresh: bool = False,
) -> dict[str, int]:
    """Fetch and store the match page behind each stub.

    Returns counts of stored / skipped / failed matches. A match that fails to
    fetch or parse is logged and skipped, so one bad page cannot end a backfill.
    """
    counts = {"stored": 0, "skipped": 0, "failed": 0, "maps": 0}
    for stub in stubs:
        if limit is not None and counts["stored"] >= limit:
            break
        if skip_existing and not refresh and store.has_match(stub.match_id):
            counts["skipped"] += 1
            continue
        try:
            match = fetch_match(client, stub, refresh=refresh)
        except (FetchError, ValueError) as exc:
            log.warning("match %s failed: %s", stub.match_id, exc)
            counts["failed"] += 1
            continue
        store.upsert_match(match)
        counts["stored"] += 1
        counts["maps"] += len(match.maps)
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
