"""Command line entry point: ``valpred <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .fetch import VlrClient
from .ingest import (
    backfill_events,
    fetch_match,
    ingest_stubs,
    iter_event_stubs,
    iter_results_stubs,
    iter_upcoming_stubs,
)
from .store import DEFAULT_DB_PATH, Store


def _client(args) -> VlrClient:
    return VlrClient(cache_dir=args.cache_dir, delay=args.delay, use_cache=not args.no_cache)


def _report(counts: dict, store: Store) -> None:
    print(json.dumps({"ingest": counts, "totals": store.counts(), **store.summary()}, indent=2))


def cmd_results(args) -> int:
    client, store = _client(args), Store(args.db)
    try:
        counts = ingest_stubs(
            client,
            store,
            iter_results_stubs(client, pages=args.pages, refresh=args.refresh),
            limit=args.limit,
            refresh=args.refresh,
        )
        _report(counts, store)
    finally:
        store.close()
    return 0


def cmd_upcoming(args) -> int:
    client, store = _client(args), Store(args.db)
    try:
        counts = ingest_stubs(
            client,
            store,
            iter_upcoming_stubs(client, refresh=args.refresh),
            limit=args.limit,
            skip_existing=False,
            refresh=True,  # scheduled matches change; always re-read
        )
        _report(counts, store)
    finally:
        store.close()
    return 0


def cmd_event(args) -> int:
    client, store = _client(args), Store(args.db)
    try:
        counts = ingest_stubs(
            client,
            store,
            iter_event_stubs(client, args.event_id, refresh=args.refresh),
            limit=args.limit,
            refresh=args.refresh,
        )
        _report(counts, store)
    finally:
        store.close()
    return 0


def cmd_backfill(args) -> int:
    """Walk vlr's event listings and ingest every event inside the window."""
    client, store = _client(args), Store(args.db)
    min_date = f"{args.min_year}-01-01" if args.min_year else None
    max_date = f"{args.max_year}-12-31" if args.max_year else None
    try:
        totals = backfill_events(
            client,
            store,
            pages=args.pages,
            min_date=min_date,
            max_date=max_date,
            name_filter=args.name_filter,
            exclude_name=args.exclude_name,
            max_season=args.max_year,
            region=args.region,
            max_events=args.max_events,
            refresh=args.refresh,
            revisit_done=args.revisit_done,
        )
        print(
            json.dumps(
                {
                    "window": {
                        "from": min_date,
                        "to": max_date,
                        "max_season": args.max_year,
                    },
                    "backfill": totals,
                    "requests": client.stats,
                    "totals": store.counts(),
                    "per_season": store.season_counts(),
                    **store.summary(),
                },
                indent=2,
            )
        )
    finally:
        store.close()
    return 0


def cmd_events(args) -> int:
    """List what the backfill has recorded per event."""
    store = Store(args.db)
    try:
        print(json.dumps(store.event_backfill_rows(), indent=2))
    finally:
        store.close()
    return 0


def cmd_match(args) -> int:
    client, store = _client(args), Store(args.db)
    try:
        match = fetch_match(client, args.match_id, refresh=args.refresh)
        store.upsert_match(match)
        print(json.dumps({"match": match.as_dict(), "maps": [m.as_dict() for m in match.maps],
                          "odds": [o.as_dict() for o in match.odds]}, indent=2))
    finally:
        store.close()
    return 0


def cmd_status(args) -> int:
    store = Store(args.db)
    try:
        print(json.dumps({"db": str(store.path), "totals": store.counts(), **store.summary()}, indent=2))
    finally:
        store.close()
    return 0


def cmd_export(args) -> int:
    store = Store(args.db)
    try:
        written = store.export_csv(args.out_dir)
        print("\n".join(str(p) for p in written))
    finally:
        store.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="valpred", description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite file to write")
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/vlr"))
    parser.add_argument("--no-cache", action="store_true", help="do not read or write the HTML cache")
    parser.add_argument("--refresh", action="store_true", help="re-download pages even if cached")
    parser.add_argument("--delay", type=float, default=1.5, help="seconds between requests")
    parser.add_argument("-v", "--verbose", action="store_true")

    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("results", help="ingest completed matches from /matches/results")
    p.add_argument("--pages", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=cmd_results)

    p = sub.add_parser("upcoming", help="ingest scheduled matches from /matches")
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=cmd_upcoming)

    p = sub.add_parser("event", help="ingest every match of one event")
    p.add_argument("event_id", type=int)
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=cmd_event)

    p = sub.add_parser(
        "backfill",
        help="walk /events and ingest every event inside a date window",
    )
    p.add_argument("--pages", type=int, default=1, help="event listing pages to walk")
    p.add_argument("--min-year", type=int, default=None, help="earliest season to keep")
    p.add_argument(
        "--max-year",
        type=int,
        default=2026,
        help=(
            "latest season to keep. Filters both match dates and the season in "
            "the event name, so VCT 2027 events played in 2026 stay out"
        ),
    )
    p.add_argument(
        "--name-filter",
        default=None,
        help="only events whose name matches this regex, e.g. 'VCT|Masters|Champions'",
    )
    p.add_argument(
        "--exclude-name",
        default=None,
        help="drop events whose name matches this regex, e.g. 'Game Changers'",
    )
    p.add_argument("--region", default=None, help="vlr region filter id, e.g. 1 for EMEA")
    p.add_argument("--max-events", type=int, default=None)
    p.add_argument(
        "--revisit-done",
        action="store_true",
        help="re-read events already recorded as done (default: skip them)",
    )
    p.set_defaults(func=cmd_backfill)

    p = sub.add_parser("events", help="show the backfill record per event")
    p.set_defaults(func=cmd_events)

    p = sub.add_parser("match", help="ingest one match by id and print it")
    p.add_argument("match_id", type=int)
    p.set_defaults(func=cmd_match)

    p = sub.add_parser("status", help="show what is in the database")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("export", help="dump tables to CSV")
    p.add_argument("--out-dir", type=Path, default=Path("data/exports"))
    p.set_defaults(func=cmd_export)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
