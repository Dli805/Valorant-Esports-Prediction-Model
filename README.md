# Valorant-Esports-Prediction-Model

Predicting likely outcomes of Valorant esports tournaments — built for filling in
VCT Pick'ems.

This repository currently holds the **match data pipeline**: the layer that turns
public [vlr.gg](https://www.vlr.gg) results into a clean, queryable dataset of
matches and maps. Ratings and the tournament simulator are built on top of it.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

valpred results --pages 5        # recent completed matches, newest first
valpred event 3179               # every match of one event (id from its vlr URL)
valpred upcoming                 # the scheduled matches, to predict against
valpred status                   # what is in the database
valpred export                   # dump every table to data/exports/*.csv
```

The data lands in `data/valorant.sqlite` (override with `--db`), which is
git-ignored: the database is reproducible from the commands above.

## How it works

| Module | Job |
| --- | --- |
| `valpred.fetch` | Cached, rate-limited, retrying HTTP access to vlr.gg |
| `valpred.parse` | vlr HTML → records (match list pages and match pages) |
| `valpred.models` | The record types: `Match`, `MapResult`, `Odds`, `MatchStub` |
| `valpred.store` | SQLite schema and idempotent upserts |
| `valpred.ingest` | Walks listings, fetches match pages, stores results |
| `valpred.cli` | The `valpred` command |

Two properties matter for a backfill that may run for a long time:

- **Every page is cached on disk** (`.cache/vlr`, also git-ignored). Re-running an
  ingest re-parses from cache instead of re-downloading, so fixing a parser bug
  and rebuilding the database costs nothing. `--refresh` forces a re-download.
- **Writes are idempotent.** Re-ingesting a match replaces its rows, including its
  maps, so a match ingested while it was still live is corrected cleanly once it
  finishes. Finished matches already stored are skipped by default.

Requests are spaced by `--delay` seconds (1.5 by default) and retried with backoff
on 429/5xx, which keeps the load on a community-run site light.

## What the dataset contains

`matches` — one row per match: UTC schedule time, status, best-of, game patch,
event id/name, bracket stage, both team ids/names, series score, winner, and the
map veto note.

`maps` — one row per map played: map name, order in the series, both scores, the
winner, which team picked it (`NULL` for the decider), duration, and the
regulation CT/T half scores. vlr publishes only the two halves, so overtime rounds
are derived into `team1_ot_rounds` / `team2_ot_rounds` with an `overtime` flag.

`odds` — pre-match decimal odds as displayed per bookmaker. Useful as a
calibration benchmark: a model worth trusting should beat the closing market, and
these give something concrete to score against.

`teams`, `events` — id → name lookups.

Matches that have not been played yet are stored too, with `status = 'upcoming'`
and null scores, which is what prediction runs read.

### Known limits

- Scores and map results come from vlr's own tables, so they are only as correct
  as vlr is. Spot checks on VCT 2027 Kickoff qualifiers matched the site exactly.
- Player and agent-level stats are on the same pages but are not parsed yet.
- Unplayed deciders in a 2-0 Bo3 are not recorded as rows, since no map was played.
- vlr's markup is not an API and can change. The parsers are pinned by tests
  against saved pages in `tests/fixtures/`, so a change shows up as a test failure
  rather than as silently empty columns.

## Tests

```bash
pytest
```

The suite runs entirely offline: parser tests read saved vlr pages, and the HTTP
tests use a fake session.

## Next steps

1. Backfill past VCT seasons by event id, to get a training set with depth.
2. Team and map ratings (Elo/Glicko) with a backtest against the stored odds.
3. Monte Carlo group and bracket simulation, turning map/match probabilities into
   the tournament outcome odds a Pick'ems sheet asks for.
