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
from .simulate import DEFAULT_RATING_SD, DEFAULT_REF_GAMES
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


def cmd_merge(args) -> int:
    """Merge other valpred databases into --db (parallel backfills, one file each)."""
    store = Store(args.db)
    try:
        added = {str(src): store.merge_from(src) for src in args.sources}
        print(json.dumps({"added": added, "totals": store.counts(), **store.summary()}, indent=2))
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


# The settings each model was tuned to, and where they came from: a grid search
# by walk-forward log loss on the 2023-07 to 2024-12 *validation* window, which
# ends before the 2025-2026 window every headline number is reported on. Any
# command-line flag overrides the value here; a flag left alone falls back to
# this table, and anything this table omits keeps the plain textbook default
# written into the config dataclass.
TUNED: dict[str, dict] = {
    "match-elo": {"k": 48.0, "scale": 400.0, "margin_weight": 1.0, "season_regression": 0.5},
    "map-elo": {"k": 20.0, "scale": 300.0, "margin_weight": 0.5, "season_regression": 0.5},
    # Glicko derives its own learning rate, so there is no k. It prefers the
    # full round-margin signal and no season regression: its RD already handles
    # "we are less sure after an off-season".
    "map-glicko": {
        "scale": 300.0,
        "margin_weight": 1.0,
        "season_regression": 0.0,
        "c": 3.0,
        "min_rd": 30.0,
    },
    # The roster models start from map-elo's tuned settings - with
    # player_weight at 0 and perf_weight at 0 they *are* map-elo without the
    # per-map offsets, so the baseline is shared and only the new knobs differ.
    # player_weight and the rest come from the grid search in docs/results-rosters.md.
    "roster-elo": {
        "k": 20.0,
        "scale": 300.0,
        "margin_weight": 0.5,
        "season_regression": 0.5,
        "player_k": 32.0,
        "player_weight": 0.0,
        "perf_weight": 0.0,
    },
    # Same machinery, roster parts switched on at their fitted values. The team
    # knobs are left at map-elo's so the only difference from the baseline is
    # the roster; player_weight 0.9 was the log-loss winner on validation, with
    # 0.8-1.0 a plateau, i.e. the team component adds nothing measurable once
    # the five players are rated. perf_weight stayed at 0: the per-player
    # scoreboard did not beat the round score it was meant to improve on.
    "player-elo": {
        "k": 20.0,
        "scale": 300.0,
        "margin_weight": 0.5,
        "season_regression": 0.5,
        "player_k": 32.0,
        "player_weight": 0.9,
        "player_prior_maps": 20.0,
        "player_season_regression": 0.25,
        "perf_weight": 0.0,
    },
}

ROSTER_MODELS = ("roster-elo", "player-elo")
ALL_MODELS = ("match-elo", "map-elo", "map-glicko", "roster-elo", "player-elo")

# Which command-line flag feeds which config field, per model. Several models
# share a flag (``--season-regression``) while wanting different defaults for
# it, which is why the flags default to None and the table above fills the gaps.
_FIELDS: dict[str, dict[str, str]] = {
    "match-elo": {
        "k": "k",
        "scale": "scale",
        "margin_weight": "margin_weight",
        "season_regression": "season_regression",
        "provisional_k": "provisional_k",
        "provisional_matches": "provisional_matches",
    },
    "map-elo": {
        "k": "map_k",
        "scale": "map_scale",
        "margin_weight": "round_margin_weight",
        "season_regression": "season_regression",
        "team_map_k": "team_map_k",
        "team_map_decay": "team_map_decay",
        "correlation": "correlation",
        "veto": "veto",
        "use_played_maps": "use_played_maps",
    },
    "map-glicko": {
        "scale": "map_scale",
        "margin_weight": "round_margin_weight",
        "season_regression": "season_regression",
        "initial_rd": "initial_rd",
        "min_rd": "min_rd",
        "c": "rd_growth",
        "correlation": "correlation",
        "veto": "veto",
    },
    "roster-elo": {
        "k": "map_k",
        "player_k": "player_k",
        "scale": "map_scale",
        "margin_weight": "round_margin_weight",
        "season_regression": "season_regression",
        "player_weight": "player_weight",
        "player_prior_maps": "player_prior_maps",
        "player_season_regression": "player_season_regression",
        "continuity_shrink": "continuity_shrink",
        "perf_weight": "perf_weight",
        "perf_scale": "perf_scale",
        "correlation": "correlation",
        "use_known_lineup": "use_known_lineup",
    },
}

# player-elo is the same machinery with the roster knobs on, so it reads the
# same flags.
_FIELDS["player-elo"] = _FIELDS["roster-elo"]



def _settings(args, model: str) -> dict:
    """Tuned defaults, overridden by whatever the caller passed explicitly."""
    out = dict(TUNED.get(model, {}))
    for field, flag in _FIELDS[model].items():
        value = getattr(args, flag, None)
        if value is not None and value is not False:
            out[field] = value
    return out


def _elo_config(args, model: str = "match-elo"):
    from .rate import EloConfig

    return EloConfig(**_settings(args, model))


def _build_model(args, model: str | None = None):
    """One of the three raters, per ``--model``.

    They are interchangeable to everything downstream: each one forecasts a
    series and learns a series (see ``valpred.backtest.SeriesModel``).
    """
    model = model or args.model
    if model == "match-elo":
        from .rate import EloRater

        return EloRater(_elo_config(args, model))
    if model == "map-elo":
        from .maprate import MapElo, MapEloConfig

        return MapElo(MapEloConfig(**_settings(args, model)))
    if model == "map-glicko":
        from .glicko import GlickoConfig, GlickoMapRater

        return GlickoMapRater(GlickoConfig(**_settings(args, model)))
    if model in ROSTER_MODELS:
        from .playerrate import RosterElo, RosterEloConfig

        rater = RosterElo(RosterEloConfig(**_settings(args, model)))
        rater.name = model
        return rater
    raise SystemExit(f"unknown model {model!r}")


def _model_config_dict(args, model: str | None = None) -> dict:
    from dataclasses import asdict

    model = model or args.model
    return {"model": model, **asdict(_build_model(args, model).config)}


def cmd_ratings(args) -> int:
    """Fit the chosen rating over the window and print the strength table."""
    from .rate import team_names

    contests, summary = _contests(args)
    model = _build_model(args).fit(contests)
    names = team_names(contests)
    table = []
    for i, (team, rating, games) in enumerate(model.leaderboard(min_games=args.min_games)):
        if i >= args.top:
            break
        row = {
            "rank": i + 1,
            "team": names.get(team, str(team)),
            "team_id": team,
            "rating": round(rating, 1),
            "matches": games,
        }
        if hasattr(model, "map_games"):
            row["maps"] = model.map_games(team)
        if hasattr(model, "rd"):
            # Glicko: how sure the rating is, in rating points.
            row["rd"] = round(model.rd(team), 1)
        profile = model.map_profile(team) if hasattr(model, "map_profile") else []
        if profile:
            row["best_maps"] = [f"{m} {o:+.0f}" for m, o in profile[:3]]
            row["worst_maps"] = [f"{m} {o:+.0f}" for m, o in profile[-3:]]
        table.append(row)
    out = {
        "training_set": summary,
        "config": _model_config_dict(args),
        "ratings": table,
    }
    if hasattr(model, "map_pool"):
        out["map_pool"] = model.map_pool()
    if hasattr(model, "player_leaderboard"):
        from .roster import player_names

        names_by_id = player_names(args.db)
        out["players"] = [
            {
                "rank": i + 1,
                "player": names_by_id.get(pid, str(pid)),
                "player_id": pid,
                "rating": round(rating, 1),
                "maps": maps,
            }
            for i, (pid, rating, maps) in enumerate(
                model.player_leaderboard(min_maps=args.min_player_maps)
            )
            if i < args.top
        ]
    print(json.dumps(out, indent=2))
    return 0


def cmd_churn(args) -> int:
    """How much the rosters actually move - the check before any roster model."""
    from .playerrate import roster_churn
    from .roster import lineup_coverage, transfers

    contests, summary = _contests(args)
    print(
        json.dumps(
            {
                "training_set": summary,
                "coverage": lineup_coverage(contests),
                "churn": roster_churn(contests),
                "transfers": transfers(contests, top=args.top),
            },
            indent=2,
        )
    )
    return 0


def cmd_backtest(args) -> int:
    """Walk-forward backtest: predict each match from the past only, then score."""
    from .backtest import calibration, compare, walk_forward

    contests, summary = _contests(args)
    predictions, _ = walk_forward(
        contests,
        model=_build_model(args),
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
        "config": _model_config_dict(args),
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
    """Grid-search the chosen model on a validation window that ends before the test."""
    from .backtest import DEFAULT_GRID, MAP_GRID, ROSTER_GRID, tune_grid

    contests, summary = _contests(args)
    if args.model in ROSTER_MODELS:
        grid = ROSTER_GRID
    elif args.model.startswith("map-"):
        grid = MAP_GRID
    else:
        grid = DEFAULT_GRID
    if args.model == "map-glicko":
        # Glicko derives its own learning rate, so there is no k to search.
        grid = {k: v for k, v in grid.items() if k not in ("k", "team_map_k")}

    def build(**params):
        model = _build_model(args)
        model.config = model.config.with_(**params)
        return model

    results = tune_grid(
        contests,
        build,
        grid,
        eval_from=args.eval_from,
        eval_to=args.eval_to,
        min_games=args.min_games,
    )
    print(
        json.dumps(
            {
                "training_set": summary,
                "model": args.model,
                "grid": {k: list(v) for k, v in grid.items()},
                "validation_window": {"from": args.eval_from, "to": args.eval_to},
                "combinations": len(results),
                "best": results[: args.top],
                "worst": results[-3:],
            },
            indent=2,
        )
    )
    return 0


def cmd_compare(args) -> int:
    """Score every model, head to head, on the same matches and the market."""
    from .backtest import calibration, compare_models, walk_forward

    contests, summary = _contests(args)
    models = args.models or list(ALL_MODELS)
    out = {
        "training_set": summary,
        "evaluation": {
            "from": args.eval_from,
            "to": args.eval_to,
            "min_games": args.min_games,
            "assumed_vig": args.vig,
        },
        "configs": {m: _model_config_dict(args, m) for m in models},
        "comparison": compare_models(
            contests,
            {m: (lambda m=m: _build_model(args, m)) for m in models},
            eval_from=args.eval_from,
            eval_to=args.eval_to,
            min_games=args.min_games,
            vig=args.vig,
        ),
    }
    if args.calibration:
        out["calibration"] = {}
        for m in models:
            preds, _ = walk_forward(
                contests,
                model=_build_model(args, m),
                eval_from=args.eval_from,
                eval_to=args.eval_to,
                min_games=args.min_games,
                vig=args.vig,
            )
            out["calibration"][m] = calibration(preds, bins=args.bins)
            if m == models[-1]:
                out["calibration"]["market"] = calibration(
                    preds,
                    key=lambda p: p.market_p,
                    outcome=lambda p: p.market_outcome,
                    bins=args.bins,
                )
    print(json.dumps(out, indent=2))
    return 0


def cmd_predict(args) -> int:
    """Win probability for a match-up, from the ratings as they stand now."""
    from .rate import team_names

    contests, summary = _contests(args)
    model = _build_model(args).fit(contests)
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

    def side(team: int) -> dict:
        row = {
            "name": names.get(team),
            "id": team,
            "rating": round(model.rating(team), 1),
            "matches": model.games(team),
        }
        if hasattr(model, "map_games"):
            row["maps"] = model.map_games(team)
        if hasattr(model, "rd"):
            row["rd"] = round(model.rd(team), 1)
        return row

    out = {
        "as_of": summary["last"],
        "model": args.model,
        "team_a": side(a),
        "team_b": side(b),
    }
    if hasattr(model, "explain_match"):
        # Map models answer per map first, then compose. Showing both makes the
        # mechanism visible: a modest map edge becomes a larger series edge.
        if hasattr(model, "last_lineup"):
            # A roster model needs to be told which five it is pricing; the
            # honest pre-match answer is each team's last known lineup.
            lineups = {k: model.last_lineup(t) for k, t in (("team_a", a), ("team_b", b))}
            p_map = model.map_probability(a, b, lineups["team_a"], lineups["team_b"])
            from .roster import player_names

            known = player_names(args.db)
            for key, lineup in lineups.items():
                out[key]["lineup"] = [known.get(pid, str(pid)) for pid in lineup]
                out[key]["strength"] = round(
                    model.strength({"team_a": a, "team_b": b}[key], lineup), 1
                )
        else:
            p_map = model.map_probability(a, b)
        out["p_team_a_wins_one_map"] = round(p_map, 4)
        out["per_series"] = {}
        for bo in (1, 3, 5):
            p, per_map = model.explain_match(team_a=a, team_b=b, best_of=bo)
            out["per_series"][f"bo{bo}"] = {
                "p_team_a_wins": round(p, 4),
                "maps": [round(x, 4) for x in per_map],
            }
        if hasattr(model, "map_pool"):
            out["map_pool"] = model.map_pool()
        if hasattr(model, "map_profile"):
            for key, team in (("team_a", a), ("team_b", b)):
                profile = model.map_profile(team)
                if profile:
                    out[key]["map_offsets"] = {m: round(o, 1) for m, o in profile}
        p_headline = out["per_series"][f"bo{args.best_of}"]["p_team_a_wins"]
    else:
        # The match-level Elo has one number per team-pair; there are no maps
        # to compose, so the best-of does not enter it at all.
        p_headline = model.predict(a, b)
    out["best_of"] = args.best_of
    out["p_team_a_wins"] = round(p_headline, 4)
    out["p_team_b_wins"] = round(1 - p_headline, 4)
    print(json.dumps(out, indent=2))
    return 0


def _event_rows(args, contests):
    """The matches of the one event a ``simulate`` call is about.

    An event can be named by its vlr id or by a piece of its name, because the
    id is what the data uses and the name is what a person remembers.
    """
    from .eventfmt import events_in

    by_event = events_in(contests, min_matches=args.min_matches)
    if not by_event:
        raise SystemExit("no event in this database has enough matches to have a format")
    token = str(args.event)
    if token.isdigit() and int(token) in by_event:
        return by_event[int(token)]
    hits = {
        eid: rows
        for eid, rows in by_event.items()
        if token.casefold() in (rows[0].event_name or "").casefold()
    }
    if len(hits) == 1:
        return next(iter(hits.values()))
    if not hits:
        recent = sorted(by_event.values(), key=lambda r: r[0].date, reverse=True)[:8]
        raise SystemExit(
            f"no event matches {token!r}. Recent events: "
            + "; ".join(f"{r[0].event_id} {r[0].event_name}" for r in recent)
        )
    # Several matched: the most recent one is almost always what was meant, but
    # say so rather than pick silently.
    raise SystemExit(
        f"{token!r} matches several events: "
        + "; ".join(
            f"{rows[0].event_id} {rows[0].event_name}"
            for rows in sorted(hits.values(), key=lambda r: r[0].date, reverse=True)[:8]
        )
    )


def cmd_format(args) -> int:
    """Show the format inferred for an event, with no simulation."""
    from .eventfmt import infer_tournament, realised_finish

    contests, _ = _contests(args)
    rows = _event_rows(args, contests)
    tournament = infer_tournament(rows, draw=args.draw)
    names = tournament.names
    out = {
        "format": tournament.describe(),
        "matches": len(rows),
        "actual_finish": [
            [names.get(t, str(t)) for t in block] for block in realised_finish(rows)
        ],
    }
    if args.fixtures:
        out["fixtures"] = [
            {
                "stage": stage.name,
                "key": f.key,
                "round": f.label,
                "bo": f.best_of,
                "side1": _slot_text(f.side1, names),
                "side2": _slot_text(f.side2, names),
            }
            for stage in tournament.stages
            for f in stage.fixtures
        ]
    print(json.dumps(out, indent=2))
    return 0


def _slot_text(slot, names: dict) -> str:
    from .tournament import Entrant, LoserOf, Placed, WinnerOf

    if isinstance(slot, Entrant):
        return names.get(slot.team, str(slot.team))
    if isinstance(slot, WinnerOf):
        return f"winner of {slot.fixture}"
    if isinstance(slot, LoserOf):
        return f"loser of {slot.fixture}"
    if isinstance(slot, Placed):
        return f"#{slot.position} of {slot.stage}"
    return str(slot)


def cmd_simulate(args) -> int:
    """Simulate an event and print the finish distribution a Pick'ems needs."""
    from .eventfmt import infer_tournament, realised_finish
    from .simulate import compare_sampling, match_probability_shift, simulate_event

    contests, summary = _contests(args)
    rows = _event_rows(args, contests)
    first = rows[0].date
    # Everything before the event's first match, and nothing else: a bracket
    # forecast is made before a ball is bowled, so the ratings freeze here.
    history = [c for c in contests if c.date < first] if not args.use_all else contests
    if not history:
        raise SystemExit(
            f"no matches before {first[:10]}, so there is nothing to rate this event from"
        )
    model = _build_model(args).fit(history)
    tournament = infer_tournament(rows, draw=args.draw)
    forecast = simulate_event(
        tournament,
        model,
        runs=args.runs,
        seed=args.seed,
        sample=args.sd_scale > 0,
        rating_sd=args.rating_sd,
        ref_games=args.ref_games,
        sd_scale=args.sd_scale,
        as_of=first,
    )
    out = {
        "training_set": summary,
        "config": _model_config_dict(args),
        "forecast_as_of": first,
        "fitted_on": len(history),
        **forecast.as_dict(top=args.top),
    }
    names = tournament.names
    actual = realised_finish(rows)
    if actual:
        out["actual_finish"] = [[names.get(t, str(t)) for t in b] for b in actual[:4]]
    if args.compare_sampling:
        out["sampling_experiment"] = compare_sampling(
            tournament,
            model,
            runs=args.runs,
            seed=args.seed,
            rating_sd=args.rating_sd,
            ref_games=args.ref_games,
            sd_scale=args.sd_scale or 1.0,
            as_of=first,
        )
        out["per_match_shift"] = match_probability_shift(
            model,
            tournament.entrants,
            draws=max(200, args.runs // 10),
            seed=args.seed,
            rating_sd=args.rating_sd,
            ref_games=args.ref_games,
        )
    print(json.dumps(out, indent=2))
    return 0


def cmd_forecast(args) -> int:
    """Produce the Pick'ems answer sheet for one event, played or not.

    The difference from ``simulate`` is where the bracket comes from. ``simulate``
    infers the format from an event's *results*, which means it can only be
    pointed at an event that has already happened. This command reads the bracket
    vlr has published, so it works on the event you actually have to fill a
    Pick'ems in for.
    """
    from .fetch import VlrClient
    from .pickems import build_forecast, find_event, write_report

    event_id, event_name = find_event(args.db, args.event)
    contests, summary = _contests(args)
    rows = [r for r in contests if r.event_id == event_id]
    # The freeze: everything before the event's first scheduled match. Taken from
    # the fixture list rather than from the results, because for an upcoming
    # event there are no results to take it from.
    from .pickems import event_rows

    scheduled = [r["scheduled_at"] for r in event_rows(args.db, event_id) if r["scheduled_at"]]
    first = min(scheduled)
    history = [c for c in contests if c.date < first]
    if len(history) < args.min_history:
        raise SystemExit(
            f"only {len(history)} matches before {first[:10]}: not enough to rate this event from"
        )
    client = _client(args)
    html = client.get(f"/event/{event_id}")
    out = build_forecast(
        args.db,
        event_id,
        event_name,
        html,
        history,
        _build_model(args),
        runs=args.runs,
        seed=args.seed,
        match_uncertainty=args.match_uncertainty,
        sd_scale=args.sd_scale,
    )
    out["training_set"] = summary
    out["played_already"] = len(rows)
    slug = args.slug or _slug(event_name)
    paths = write_report(out, args.out, slug)
    out["written"] = paths
    print(json.dumps({k: v for k, v in out.items() if k != "fixtures"}, indent=2))
    for kind, path in paths.items():
        logging.info("wrote %s: %s", kind, path)
    return 0


def _slug(name: str) -> str:
    import re as _re

    return _re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def cmd_bracket_check(args) -> int:
    """Check the published-bracket reader against events whose results are known.

    The forecast depends on reading an unplayed tree correctly, and the only
    evidence available for that is played trees: resolve every slot with the real
    winners and losers, and ask whether each fixture ends up with the two teams
    that really played it.
    """
    from .bracketpage import check_against_results
    from .fetch import VlrClient

    contests, _ = _contests(args)
    by_event: dict[int, list] = {}
    for c in contests:
        by_event.setdefault(c.event_id, []).append(c)
    client = _client(args)
    rows = []
    checked = agreed = 0
    for event_id, matches in sorted(by_event.items(), key=lambda kv: kv[1][0].date):
        if len(matches) < args.min_matches:
            continue
        if args.since and matches[0].date < args.since:
            continue
        try:
            res = check_against_results(client.get(f"/event/{event_id}"), matches)
        except (ValueError, KeyError, IndexError) as exc:
            rows.append({"event": matches[0].event_name, "error": str(exc)})
            continue
        checked += res["checked"]
        agreed += res["agreed"]
        rows.append(
            {
                "event": matches[0].event_name,
                "fixtures": res["fixtures"],
                "checked": res["checked"],
                "agreed": res["agreed"],
                "problems": res["problems"][:5],
            }
        )
    print(
        json.dumps(
            {
                "events": len(rows),
                "fixtures_checked": checked,
                "fixtures_agreed": agreed,
                "agreement": round(agreed / checked, 4) if checked else None,
                "per_event": rows,
            },
            indent=2,
        )
    )
    return 0


def cmd_event_backtest(args) -> int:
    """Replay past events the model never saw and score the finish distributions."""
    from .eventbacktest import (
        compare_variants,
        replay_events,
        summarise_replay,
        sweep_sd_scale,
    )

    contests, summary = _contests(args)
    notes: list[str] = []

    def log(line: str) -> None:
        notes.append(line)
        logging.info(line)

    common = dict(
        eval_from=args.eval_from,
        eval_to=args.eval_to,
        runs=args.runs,
        seed=args.seed,
        rating_sd=args.rating_sd,
        ref_games=args.ref_games,
        sd_scale=args.sd_scale,
        match_uncertainty=args.match_uncertainty,
        draw=args.draw,
        min_matches=args.min_matches,
        min_history=args.min_history,
    )
    out = {
        "training_set": summary,
        "config": _model_config_dict(args),
        "evaluation": {**{k: v for k, v in common.items()}, "model": args.model},
    }
    if args.sweep_sd:
        scales = tuple(args.sweep_sd)
        out["sd_scale_sweep"] = sweep_sd_scale(
            contests,
            lambda: _build_model(args),
            scales=scales,
            on_event=log,
            **{k: v for k, v in common.items() if k not in ("sd_scale", "match_uncertainty")},
        )
    elif args.compare:
        out["scores"] = compare_variants(
            contests,
            lambda: _build_model(args),
            bins=args.bins,
            on_event=log,
            # Each variant sets its own uncertainty handling, so neither of
            # those two can come from the shared options.
            **{k: v for k, v in common.items() if k not in ("sd_scale", "match_uncertainty")},
        )
    else:
        outcomes = replay_events(
            contests,
            lambda: _build_model(args),
            sample=args.sd_scale > 0,
            on_event=log,
            **common,
        )
        if not outcomes:
            raise SystemExit(
                f"no event could be replayed from {args.eval_from}. Widen the window, "
                "or lower --min-history."
            )
        out["scores"] = summarise_replay(outcomes, bins=args.bins)
        out["events"] = [o.as_dict() for o in outcomes]
    out["log"] = notes
    print(json.dumps(out, indent=2))
    return 0


def _add_model_args(p, models: bool = False) -> None:
    """Options shared by every command that fits a rating.

    Every knob defaults to ``None``, meaning "use the tuned value for this
    model" (see :data:`TUNED`). That is how one flag such as
    ``--season-regression`` can serve three models that were tuned to different
    values for it.
    """
    if models:
        p.add_argument(
            "--models",
            nargs="+",
            default=None,
            choices=list(ALL_MODELS),
            help="models to score head to head (default: every one)",
        )
    p.add_argument(
        "--model",
        default="map-elo",
        choices=list(ALL_MODELS),
        help=(
            "match-elo: one rating per team, fitted on who won the series. "
            "map-elo (default): fitted on individual maps, composed into a "
            "series. map-glicko: map-level, with an uncertainty term. "
            "roster-elo: map-level, able to blend in player ratings. "
            "player-elo: the same with team strength taken from the lineup"
        ),
    )
    p.add_argument("--tier", default="t1", help="event tier to fit on: t1 (default) or all")
    p.add_argument("--include-event", default=None, help="regex on event name, overrides --tier")
    p.add_argument("--exclude-event", default=None, help="regex on event name to drop")
    p.add_argument("--min-season", type=int, default=None)
    p.add_argument("--max-season", type=int, default=2026, help="last season to train on")
    p.add_argument("--min-games", type=int, default=5, help="matches a team needs to be scored")

    # -- match-level Elo (--model match-elo)
    p.add_argument("--k", type=float, default=None, help="Elo learning rate per match")
    p.add_argument("--scale", type=float, default=None, help="rating points per 10:1 match odds")
    p.add_argument("--provisional-k", type=float, default=None)
    p.add_argument("--provisional-matches", type=int, default=None)
    p.add_argument(
        "--margin-weight",
        type=float,
        default=None,
        help="match Elo: 0 counts only the winner, 1 counts the share of maps won",
    )

    # -- shared
    p.add_argument(
        "--season-regression",
        type=float,
        default=None,
        help="fraction each rating is pulled to the mean at a season break",
    )

    # -- map-level (--model map-elo / map-glicko)
    p.add_argument(
        "--map-k",
        type=float,
        default=None,
        help="learning rate per map (there are 2.5x as many updates as matches)",
    )
    p.add_argument("--map-scale", type=float, default=None, help="rating points per 10:1 map odds")
    p.add_argument(
        "--round-margin-weight",
        type=float,
        default=None,
        help="0 counts the map winner only, 1 counts the share of rounds won",
    )
    p.add_argument(
        "--team-map-k",
        type=float,
        default=None,
        help="learning rate of per-(team, map) offsets; 0 keeps one rating per team",
    )
    p.add_argument(
        "--team-map-decay",
        type=float,
        default=None,
        help="shrinkage pulling every map offset back toward zero on each update",
    )
    p.add_argument(
        "--correlation",
        type=float,
        default=None,
        help=(
            "how correlated the maps of a series are: 0 composes them as "
            "independent, 1 makes the series probability equal the map one"
        ),
    )
    p.add_argument(
        "--veto",
        action="store_true",
        help="compose the series from map-specific picks rather than the pool average",
    )
    p.add_argument(
        "--use-played-maps",
        action="store_true",
        help=(
            "compose the series from the maps actually played. Not available "
            "before a veto, so this measures what knowing them would be worth "
            "rather than being a usable forecast"
        ),
    )

    # -- roster / player ratings (--model roster-elo / player-elo)
    p.add_argument(
        "--player-k",
        type=float,
        default=None,
        help="learning rate of each player's rating, per map played",
    )
    p.add_argument(
        "--player-weight",
        type=float,
        default=None,
        help=(
            "share of a team's strength taken from the mean rating of its "
            "lineup; 0 ignores the roster, 1 ignores the team id"
        ),
    )
    p.add_argument(
        "--player-prior-maps",
        type=float,
        default=None,
        help="maps a player needs before his rating is trusted (shrinkage)",
    )
    p.add_argument(
        "--player-season-regression",
        type=float,
        default=None,
        help="season-break regression for player ratings (defaults to the team one)",
    )
    p.add_argument(
        "--continuity-shrink",
        type=float,
        default=None,
        help=(
            "how far a team rating is pulled to the mean when its lineup has "
            "changed since the results that earned it"
        ),
    )
    p.add_argument(
        "--perf-weight",
        type=float,
        default=None,
        help=(
            "weight on the mean player-rating gap in the learning target, "
            "alongside the win and the round share"
        ),
    )
    p.add_argument("--perf-scale", type=float, default=None,
                   help="mean player-rating gap that counts as clearly better")
    p.add_argument(
        "--use-known-lineup",
        action="store_true",
        help=(
            "forecast from the lineup actually fielded rather than the last one "
            "seen. A day-of forecast has this; a pre-tournament bracket does "
            "not, so it measures what knowing the lineup is worth"
        ),
    )

    # -- Glicko only
    p.add_argument("--initial-rd", type=float, default=None, help="Glicko: starting uncertainty")
    p.add_argument("--min-rd", type=float, default=None, help="Glicko: floor on uncertainty")
    p.add_argument(
        "--rd-growth",
        type=float,
        default=None,
        help="Glicko: rating points of uncertainty added per sqrt(day) of inactivity",
    )


def _add_sim_args(p) -> None:
    """Options shared by the simulator and its backtest."""
    p.add_argument("--runs", type=int, default=20000, help="simulated tournaments")
    p.add_argument("--seed", type=int, default=0, help="rng seed, so a run is reproducible")
    p.add_argument(
        "--rating-sd",
        type=float,
        default=DEFAULT_RATING_SD,
        help=(
            "rating points of uncertainty per team, for a model with no notion "
            "of its own. Glicko supplies its own rd and ignores this"
        ),
    )
    p.add_argument(
        "--ref-games",
        type=float,
        default=DEFAULT_REF_GAMES,
        help="matches at which --rating-sd applies; it scales as sqrt(ref/games)",
    )
    p.add_argument(
        "--match-uncertainty",
        action="store_true",
        help=(
            "play each series at the model's own uncertainty-aware probability "
            "(Glicko's g(rd)) instead of a sharp logistic, with no rating draw"
        ),
    )
    p.add_argument(
        "--sd-scale",
        type=float,
        default=0.0,
        help=(
            "multiply every team's rating uncertainty by this before drawing a "
            "rating table per simulated run. 0 is the point estimate, 1 takes "
            "the model's own posterior at face value. The default is 0 because "
            "the event backtest chose it: see docs/results-brackets.md"
        ),
    )
    p.add_argument(
        "--draw",
        default="full",
        choices=["full", "observed"],
        help=(
            "full: simulate every stage, feeding later brackets from simulated "
            "standings. observed: take each stage's entrants as they really were"
        ),
    )
    p.add_argument(
        "--min-matches",
        type=int,
        default=8,
        help="matches an event needs before it is treated as having a format",
    )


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

    p = sub.add_parser(
        "merge",
        help="merge other valpred databases into --db (one per parallel backfill)",
    )
    p.add_argument("sources", nargs="+", type=Path, help="SQLite files to merge in")
    p.set_defaults(func=cmd_merge)

    p = sub.add_parser("export", help="dump tables to CSV")
    p.add_argument("--out-dir", type=Path, default=Path("data/exports"))
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("ratings", help="fit Elo ratings and print the strength table")
    _add_model_args(p)
    p.add_argument("--top", type=int, default=30)
    p.add_argument(
        "--min-player-maps",
        type=int,
        default=30,
        help="maps a player needs to appear in the player table",
    )
    p.set_defaults(func=cmd_ratings)

    p = sub.add_parser(
        "churn",
        help="how often tier-1 rosters change, and who moved between teams",
    )
    _add_model_args(p)
    p.add_argument("--top", type=int, default=20)
    p.set_defaults(func=cmd_churn)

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

    p = sub.add_parser(
        "compare",
        help="score the models head to head on the same matches and the market",
    )
    _add_model_args(p, models=True)
    p.add_argument("--eval-from", default="2025-01-01", help="start scoring here")
    p.add_argument("--eval-to", default=None)
    p.add_argument("--calibration", action="store_true")
    p.add_argument("--bins", type=int, default=10)
    p.add_argument("--vig", type=float, default=0.05)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("tune", help="grid-search a model's settings on a validation window")
    _add_model_args(p)
    p.add_argument("--eval-from", default="2023-07-01")
    p.add_argument("--eval-to", default="2025-01-01", help="keep later seasons unseen")
    p.add_argument("--top", type=int, default=10)
    p.set_defaults(func=cmd_tune)

    p = sub.add_parser("predict", help="win probability for one match-up")
    _add_model_args(p)
    p.add_argument("team_a")
    p.add_argument("team_b")
    p.add_argument("--best-of", type=int, default=3, choices=[1, 3, 5])
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser(
        "format",
        help="show the tournament format inferred for one event",
    )
    _add_model_args(p)
    p.add_argument("event", help="vlr event id, or part of the event name")
    p.add_argument("--draw", default="full", choices=["full", "observed"])
    p.add_argument("--min-matches", type=int, default=8)
    p.add_argument("--fixtures", action="store_true", help="list every fixture and its slots")
    p.set_defaults(func=cmd_format)

    p = sub.add_parser(
        "simulate",
        help="simulate an event and print who wins it, how often",
    )
    _add_model_args(p)
    _add_sim_args(p)
    p.add_argument("event", help="vlr event id, or part of the event name")
    p.add_argument("--top", type=int, default=16)
    p.add_argument(
        "--use-all",
        action="store_true",
        help=(
            "fit on every match in the database, including the event's own. "
            "Dishonest as a forecast; useful only for inspecting the machinery"
        ),
    )
    p.add_argument(
        "--compare-sampling",
        action="store_true",
        help="also run the event without the rating draw, and report the difference",
    )
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser(
        "forecast",
        help="the Pick'ems answer sheet for one event, from its published bracket",
    )
    _add_model_args(p)
    _add_sim_args(p)
    p.add_argument("event", help="vlr event id, or part of the event name")
    p.add_argument("--out", default="docs/forecasts", help="directory for the report")
    p.add_argument("--slug", default=None, help="file name stem; defaults to the event name")
    p.add_argument(
        "--min-history",
        type=int,
        default=200,
        help="matches the ratings must be fitted on before the event",
    )
    p.add_argument(
        "--sharp",
        action="store_false",
        dest="match_uncertainty",
        help=(
            "play each series at a plain logistic of the rating gap instead of "
            "the model's uncertainty-aware probability. The event backtest "
            "prefers the latter, which is why it is the default here"
        ),
    )
    # Measured, not assumed: over 46 events and four seeds, playing each series
    # at the model's own g(rd)-aware probability beat the sharp logistic on
    # champion log loss every time (mean -0.018, see docs/results-pickems.md).
    p.set_defaults(func=cmd_forecast, match_uncertainty=True)

    p = sub.add_parser(
        "bracket-check",
        help="check the published-bracket reader against events already played",
    )
    _add_model_args(p)
    p.add_argument("--min-matches", type=int, default=8)
    p.add_argument("--since", default=None, help="only events starting on or after this date")
    p.set_defaults(func=cmd_bracket_check)

    p = sub.add_parser(
        "event-backtest",
        help="replay past events blind and score the simulated finish distributions",
    )
    _add_model_args(p)
    _add_sim_args(p)
    p.add_argument("--eval-from", default="2024-01-01", help="replay events starting here")
    p.add_argument("--eval-to", default=None)
    p.add_argument(
        "--min-history",
        type=int,
        default=200,
        help="matches the ratings must be fitted on before an event is replayed",
    )
    p.add_argument(
        "--compare",
        action="store_true",
        help="also score the point-estimate and format-only variants",
    )
    p.add_argument(
        "--sweep-sd",
        type=float,
        nargs="+",
        default=None,
        metavar="SCALE",
        help=(
            "replay the same events at each of these uncertainty scales, to "
            "measure how much uncertainty the event forecast wants. 0 is the "
            "point estimate, 1 the model's own posterior"
        ),
    )
    p.add_argument("--bins", type=int, default=5)
    p.set_defaults(func=cmd_event_backtest)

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
