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


def _contests(args):
    from .dataset import load_contests, summarise

    contests = load_contests(
        args.db,
        tier=args.tier,
        include=args.include_event,
        exclude=args.exclude_event,
        min_season=args.min_season,
        max_season=args.max_season,
    )
    if not contests:
        raise SystemExit(
            f"no finished matches in {args.db} for tier {args.tier!r}. "
            "Run `valpred backfill` first, or widen --tier / --include-event."
        )
    return contests, summarise(contests)


def _elo_config(args):
    from .rate import EloConfig

    return EloConfig(
        k=args.k,
        scale=args.scale,
        provisional_k=args.provisional_k,
        provisional_matches=args.provisional_matches,
        season_regression=args.season_regression,
        margin_weight=args.margin_weight,
    )


def cmd_ratings(args) -> int:
    """Fit Elo over the window and print the current strength table."""
    from .rate import EloRater, team_names

    contests, summary = _contests(args)
    rater = EloRater(_elo_config(args)).fit(contests)
    names = team_names(contests)
    table = [
        {
            "rank": i + 1,
            "team": names.get(team, str(team)),
            "team_id": team,
            "rating": round(rating, 1),
            "matches": games,
        }
        for i, (team, rating, games) in enumerate(rater.leaderboard(min_games=args.min_games))
        if i < args.top
    ]
    print(json.dumps({"training_set": summary, "config": _config_dict(args), "ratings": table}, indent=2))
    return 0


def _config_dict(args) -> dict:
    cfg = _elo_config(args)
    return {
        "k": cfg.k,
        "scale": cfg.scale,
        "provisional_k": cfg.provisional_k,
        "provisional_matches": cfg.provisional_matches,
        "season_regression": cfg.season_regression,
        "margin_weight": cfg.margin_weight,
    }


def cmd_backtest(args) -> int:
    """Walk-forward backtest: predict each match from the past only, then score."""
    from .backtest import calibration, compare, walk_forward

    contests, summary = _contests(args)
    predictions, _ = walk_forward(
        contests,
        _elo_config(args),
        eval_from=args.eval_from,
        eval_to=args.eval_to,
        min_games=args.min_games,
        vig=args.vig,
    )
    if not predictions:
        raise SystemExit(
            f"no matches to score from {args.eval_from}; the window may be empty "
            "or --min-games too high"
        )
    out = {
        "training_set": summary,
        "config": _config_dict(args),
        "evaluation": {
            "from": args.eval_from,
            "to": args.eval_to,
            "min_games": args.min_games,
            "assumed_vig": args.vig,
            "scored": len(predictions),
            "first": predictions[0].date,
            "last": predictions[-1].date,
        },
        "scores": compare(predictions),
    }
    if args.by_season:
        seasons = sorted({p.season for p in predictions})
        out["by_season"] = {
            str(s): compare([p for p in predictions if p.season == s]) for s in seasons
        }
    if args.calibration:
        out["calibration"] = {
            "model": calibration(predictions, bins=args.bins),
            "market": calibration(
                predictions,
                key=lambda p: p.market_p,
                outcome=lambda p: p.market_outcome,
                bins=args.bins,
            ),
        }
    print(json.dumps(out, indent=2))
    if args.out_csv:
        _write_predictions(args.out_csv, predictions)
        print(f"wrote {len(predictions)} predictions to {args.out_csv}", file=sys.stderr)
    return 0


def _write_predictions(path: Path, predictions) -> None:
    import csv
    from dataclasses import asdict

    path = Path(path)
    if path.parent and str(path.parent) not in ("", "."):
        path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(p) for p in predictions]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cmd_tune(args) -> int:
    """Grid-search Elo's knobs on a validation window that ends before the test."""
    from .backtest import tune

    contests, summary = _contests(args)
    results = tune(
        contests,
        eval_from=args.eval_from,
        eval_to=args.eval_to,
        base=_elo_config(args),
        min_games=args.min_games,
    )
    print(
        json.dumps(
            {
                "training_set": summary,
                "validation_window": {"from": args.eval_from, "to": args.eval_to},
                "best": results[: args.top],
                "worst": results[-3:],
            },
            indent=2,
        )
    )
    return 0


def cmd_predict(args) -> int:
    """Win probability for a match-up, from the ratings as they stand now."""
    from .rate import EloRater, team_names

    contests, summary = _contests(args)
    rater = EloRater(_elo_config(args)).fit(contests)
    names = team_names(contests)
    lookup = {name.casefold(): team for team, name in names.items()}

    def resolve(token: str) -> int:
        if token.isdigit() and int(token) in names:
            return int(token)
        if token.casefold() in lookup:
            return lookup[token.casefold()]
        hits = [t for n, t in lookup.items() if token.casefold() in n]
        if len(hits) == 1:
            return hits[0]
        if not hits:
            raise SystemExit(f"no rated team matches {token!r}")
        raise SystemExit(
            f"{token!r} matches several teams: "
            + ", ".join(sorted(names[t] for t in hits)[:8])
        )

    a, b = resolve(args.team_a), resolve(args.team_b)
    p = rater.predict(a, b)
    print(
        json.dumps(
            {
                "as_of": summary["last"],
                "team_a": {"name": names.get(a), "id": a, "rating": round(rater.rating(a), 1),
                           "matches": rater.games(a)},
                "team_b": {"name": names.get(b), "id": b, "rating": round(rater.rating(b), 1),
                           "matches": rater.games(b)},
                "p_team_a_wins": round(p, 4),
                "p_team_b_wins": round(1 - p, 4),
            },
            indent=2,
        )
    )
    return 0


def _add_model_args(p) -> None:
    """Options shared by every command that fits a rating."""
    p.add_argument("--tier", default="t1", help="event tier to fit on: t1 (default) or all")
    p.add_argument("--include-event", default=None, help="regex on event name, overrides --tier")
    p.add_argument("--exclude-event", default=None, help="regex on event name to drop")
    p.add_argument("--min-season", type=int, default=None)
    p.add_argument("--max-season", type=int, default=2026, help="last season to train on")
    # The defaults are the settings `valpred tune` picked on the 2023-07 to
    # 2024-12 validation window; the textbook Elo starting point is
    # --k 24 --scale 400 --margin-weight 0 --season-regression 0.
    p.add_argument("--k", type=float, default=48.0, help="Elo learning rate")
    p.add_argument("--scale", type=float, default=400.0, help="rating points per 10:1 odds")
    p.add_argument("--provisional-k", type=float, default=None)
    p.add_argument("--provisional-matches", type=int, default=0)
    p.add_argument(
        "--season-regression",
        type=float,
        default=0.5,
        help="fraction each rating is pulled to the mean at a season break",
    )
    p.add_argument(
        "--margin-weight",
        type=float,
        default=1.0,
        help="0 counts only the winner, 1 counts the share of maps won",
    )
    p.add_argument("--min-games", type=int, default=5, help="matches a team needs to be scored")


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

    p = sub.add_parser("ratings", help="fit Elo ratings and print the strength table")
    _add_model_args(p)
    p.add_argument("--top", type=int, default=30)
    p.set_defaults(func=cmd_ratings)

    p = sub.add_parser(
        "backtest",
        help="walk-forward backtest of the win probabilities against the market",
    )
    _add_model_args(p)
    p.add_argument("--eval-from", default="2023-01-01", help="start scoring here; earlier matches are burn-in")
    p.add_argument("--eval-to", default=None)
    p.add_argument("--by-season", action="store_true", help="also score each season separately")
    p.add_argument("--calibration", action="store_true", help="print the calibration table")
    p.add_argument("--bins", type=int, default=10)
    p.add_argument(
        "--vig",
        type=float,
        default=0.05,
        help=(
            "assumed bookmaker margin divided out of the posted price; vlr "
            "publishes one side only, so it cannot be measured from the data"
        ),
    )
    p.add_argument("--out-csv", type=Path, default=None, help="write every prediction to CSV")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("tune", help="grid-search Elo settings on a validation window")
    _add_model_args(p)
    p.add_argument("--eval-from", default="2023-07-01")
    p.add_argument("--eval-to", default="2025-01-01", help="keep later seasons unseen")
    p.add_argument("--top", type=int, default=10)
    p.set_defaults(func=cmd_tune)

    p = sub.add_parser("predict", help="win probability for one match-up")
    _add_model_args(p)
    p.add_argument("team_a")
    p.add_argument("team_b")
    p.set_defaults(func=cmd_predict)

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
