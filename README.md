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
valpred event 2766               # every match of one event (id from its vlr URL)
valpred backfill --pages 24 --min-year 2024   # past seasons, see below
valpred upcoming                 # the scheduled matches, to predict against
valpred status                   # what is in the database
valpred events                   # what the backfill has done, event by event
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

## Backfilling past seasons

A rating model needs history, and history on vlr is addressed by **event id**:
the number in an event's URL. `https://www.vlr.gg/event/2766/valorant-champions-2026`
is event `2766`, and every other page about that tournament hangs off that
number — in particular `/event/matches/2766/?series_id=all`, which lists every
match it played. So an event id is the handle for "one tournament", the same way
a match id is the handle for "one series".

`valpred backfill` walks that structure for you:

```bash
# three seasons of tier-1 play, newest first
valpred backfill --pages 24 --min-year 2024 --max-year 2026 \
  --name-filter 'VCT [0-9]{4}|Champions Tour [0-9]{4}|Valorant Masters\b|Valorant Champions [0-9]{4}'
```

What it does, step by step:

1. **Discover events.** It reads `/events` pages, which list tournaments newest
   first. Each card gives the event id, the name, and whether the event has
   finished. `--pages` is how far back to walk (24 pages reaches early 2024);
   `--name-filter` is a regex on the name, which is how you choose a tier —
   drop it to take everything, or widen it to `Challengers|Game Changers`.
2. **Decide if the event is in the window** before spending requests on it.
3. **Read the event's match list** once, and fetch each match page that is not
   already stored, through the same cached, rate-limited client as every other
   command.
4. **Record what it did** in an `event_backfill` row per event, which is what
   makes a re-run cheap.

### Two different meanings of "2026"

The project trains on the 2026 season and earlier, keeping 2027 unseen. That is
a *season* filter, not a calendar filter, and the two disagree: the **VCT 2027
Kickoff qualifiers were played in November and December 2026**. Counting them as
2026 data would leak next season into the training set.

So the backfill filters twice:

- `--max-year 2026` drops any event whose **name** carries a later season
  (`VCT 2027: EMEA Kickoff` is out, whatever its dates), before its match list
  is even read.
- `--min-year` / `--max-year` also bound **match dates**: a stub dated outside
  the window is dropped before its page is downloaded, and the match page's own
  `scheduled_at` is checked again after parsing, since the page is the
  authority and a listing may not print a date at all.

### Re-running it

The backfill is meant to be run again, and is cheap when it is:

- An event recorded as `done` — vlr says completed, and no match of it failed —
  is skipped without a single request. A second run over the same window costs
  one request per listing page.
- An event that was `ongoing`, or had a match fail, is `partial` and gets
  revisited; its already-stored matches are skipped, so only new ones download.
- An event outside the window is recorded as `out_of_window` (by date) or
  `season_out_of_window` (by name) and is never fetched again at that window.
- Every page is in the on-disk cache anyway, so even a full re-read is local.

Extending the backfill later is a wider window or a wider filter on the same
command: `--min-year 2022`, more `--pages`, or a filter that lets Challengers
and Game Changers in. `valpred events` prints the per-event record, which is
where to look if an event came out short.

### First completed run (2026-12-05)

The command above, over 24 listing pages:

| | |
| --- | --- |
| Events listed / name-matched / ingested | 1,241 / 86 / 51 |
| Events skipped as a later season | 35 (every VCT 2027 event) |
| Matches stored | 1,698 (2024: 476, 2025: 578, 2026: 644) |
| Maps stored | 4,322 |
| Bookmaker odds rows | 2,613 |
| Teams | 141 |
| Date range | 2024-02-16 to 2026-11-01 |
| Matches failed | 0 |
| Requests | 1,721 downloads, ~35 minutes at 1.1s apart |

Re-running the same command straight afterwards: 24 cached listing reads, 0
downloads, 51 events skipped as already done, nothing re-stored.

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

`event_backfill` — the backfill's own record per event: season, vlr status,
first and last match date, how many matches were listed, in the window, stored
and failed, and the state (`done` / `partial` / `out_of_window` /
`season_out_of_window` / `failed`).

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

## What a rating model needs from this

The next piece is a team rating (Elo or Glicko). Both are the same idea: every
team carries a number, the gap between two numbers becomes a win probability,
and after each result the winner's number goes up and the loser's goes down by
an amount that depends on how surprising the result was. Glicko adds a second
number per team, how *uncertain* the rating is, which matters here because
Valorant rosters sit idle between stages and then change.

What that asks of the data:

- **One row per contest, in time order.** Ratings are updated by replaying
  results chronologically, so the training set is `matches` sorted by
  `scheduled_at`, filtered to the window. Shuffling the rows, or training on a
  match before one that happened earlier, quietly breaks the model.
- **Stable team identities.** Ratings are keyed by `team1_id` / `team2_id`
  rather than names, because vlr names get re-branded mid-season while the id
  stays put.
- **A choice of contest.** `matches` gives one result per series; `maps` gives
  one per map, so rating on maps gives roughly 2.3× the data and allows
  per-map ratings (a team that is strong on Lotus and weak on Icebox). The plan
  is a map-level rating, with series probability built up from map
  probabilities.
- **Margin, not just the winner.** `maps` keeps round scores, so a 13-3 can
  count as stronger evidence than a 13-11, and the half scores are there if
  side strength turns out to matter.
- **Something to score against.** `odds` holds pre-match bookmaker prices.
  Converted to probabilities they are a strong baseline: a backtest compares
  the model's probabilities and the market's against what happened, on log loss
  and Brier score, over matches the model never trained on.

A concrete training-set query, the window applied both ways:

```sql
SELECT m.*
FROM matches m
WHERE m.status = 'final'
  AND m.scheduled_at < '2027-01-01'
  AND m.event_name NOT LIKE '%2027%'   -- 2027-season events played in 2026
ORDER BY m.scheduled_at;
```

## Next steps

1. ~~Backfill past VCT seasons by event id.~~ Done: `valpred backfill`.
2. Team and map ratings (Elo/Glicko) with a backtest against the stored odds.
3. Monte Carlo group and bracket simulation, turning map/match probabilities into
   the tournament outcome odds a Pick'ems sheet asks for.
