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

valpred compare --eval-from 2025-01-01        # every rating model, head to head
valpred predict "Paper Rex" "G2 Esports"      # a win probability, with lineups
valpred churn                                 # how much the rosters move

valpred format "Masters London"               # the tournament format, read off the data
valpred simulate "Masters London"             # who wins the event, how often
valpred event-backtest --eval-from 2024-01-01 --compare   # score the finish distributions

valpred forecast "Pacific Kickoff" --runs 20000   # the Pick'ems answer sheet, for an
                                                  # event nobody has played yet
valpred bracket-check                             # does the bracket reader agree with
                                                  # the brackets that were played?
```

The data lands in `data/valorant.sqlite` (override with `--db`), which is
git-ignored: the database is reproducible from the commands above.

## How it works

| Module | Job |
| --- | --- |
| `valpred.fetch` | Cached, rate-limited, retrying HTTP access to vlr.gg |
| `valpred.parse` | vlr HTML → records (match list pages and match pages) |
| `valpred.models` | The record types: `Match`, `MapResult`, `Odds`, `PlayerStat`, `MatchStub` |
| `valpred.store` | SQLite schema and idempotent upserts |
| `valpred.ingest` | Walks listings, fetches match pages, stores results |
| `valpred.roster` | Lineups out of the database, and how much rosters move |
| `valpred.playerrate` | Roster-aware ratings: rate the five players, not the badge |
| `valpred.bracketpage` | vlr's *published* bracket → the same wiring, for an unplayed event |
| `valpred.pickems` | The forecast report: per team, per fixture, markdown and CSV |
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
command: `--min-year 2022`, more `--pages`, a `--name-filter` that lets
Challengers and Game Changers in, or `--exclude-name` to keep a circuit out. `valpred events` prints the per-event record, which is
where to look if an event came out short.

### Running it in parallel, then merging

The slow part of a backfill is being polite: one request every 1.5 seconds. A
full tier-1 re-scrape is ~1,800 match pages, so about 90 minutes in one process.
SQLite allows one writer at a time, so the way to go faster is one process per
season window, each with **its own database file**, merged afterwards:

```bash
valpred --db data/y2022-23.sqlite backfill --pages 62 --min-year 2022 --max-year 2023 ... &
valpred --db data/y2024.sqlite    backfill --pages 62 --min-year 2024 --max-year 2024 ... &
valpred --db data/main.sqlite     backfill --pages 62 --min-year 2025 --max-year 2026 ... &
wait
valpred --db data/main.sqlite merge data/y2022-23.sqlite data/y2024.sqlite
```

They share the HTTP cache, so the event listing pages are fetched once and read
from disk by the others. `merge` is idempotent for the same reason the ingest
is — every table has a primary key and rows are replaced rather than appended —
so merging the same file twice changes nothing.

Three streams at 1.5-2.0s each was comfortable for vlr (no 429s, no retries) and
cut the re-scrape to ~35 minutes. Do not push this much further: the delay
exists so the scrape stays a guest on someone else's server.

### Completed runs

**2024–2026 seasons** (2026-12-05), tier-1 only:

```bash
valpred backfill --pages 24 --min-year 2024 --max-year 2026 \
  --name-filter 'VCT [0-9]{4}|Champions Tour [0-9]{4}|Valorant Masters\b|Valorant Champions [0-9]{4}'
```

51 events, 1,698 matches, 4,322 maps, 2,613 odds rows, 141 teams,
2024-02-16 → 2026-11-01, nothing failed, 1,721 downloads in ~35 minutes.
An immediate re-run: 0 downloads, 51 events skipped as done.

**Extended back to 2022** (2026-12-06), same scope, Game Changers left out:

```bash
valpred backfill --pages 62 --min-year 2022 --max-year 2026 \
  --name-filter 'Champions Tour|VCT [0-9]{4}|Valorant Masters\b|Valorant Champions [0-9]{4}' \
  --exclude-name 'Game Changers'
```

The name filter drops the year here on purpose: see below. 71 new events
(52 already done were skipped for free), 4,179 new matches, 0 failures,
4,385 downloads in ~75 minutes.

**Re-scraped for the map-level model** (2026-12-10), tier-1 only, three
parallel windows merged as above:

```bash
valpred backfill --pages 62 --min-year <window> --max-year <window> \
  --name-filter 'VCT [0-9]{4}|Champions Tour [0-9]{4}|Valorant Masters\b|Valorant Champions [0-9]{4}|LOCK//IN' \
  --exclude-name 'Game Changers'
```

61 events, 2,294 matches, **5,747 maps**, 2,982 odds rows, 229 teams,
2022-01-08 → 2026-11-01, nothing failed, ~1,770 downloads in ~35 minutes
wall-clock across three processes. The year is kept in the name filter this
time, which is why the count is lower than the run above: it leaves out the
2022 Challengers-era events that the tier-1 cut discards at modelling time
anyway. The match-level Elo scores 0.6611 on this database against 0.6612 on
the previous one, which is the check that the re-scrape reproduced it.

Database after both runs:

| | |
| --- | --- |
| Matches | 5,877 — 2022: 3,691, 2023: 431, 2024: 533, 2025: 578, 2026: 644 |
| Maps | 13,781 |
| Odds rows / teams / events | 3,213 / 1,647 / 122 |
| Date range | 2022-01-08 → 2026-11-01 |
| Matches failed | 0 |
| Events skipped as a later season | 35 (every VCT 2027 event) |

Every edition of Valorant Champions from 2022 to 2026 is in, along with every
Masters (Reykjavík and Copenhagen 2022 through London 2026), LOCK//IN, the
franchised league seasons, Ascension and the Last Chance Qualifiers.

### What is different about the older seasons

Going back past 2023 is not just "more of the same rows", and three of the
differences matter for modelling:

1. **vlr's naming changed, so a tier filter is era-dependent.** In 2021–2022
   the top regional circuit was `Champions Tour North America Stage 2:
   Challengers` — no year in the name at all. From 2023 the name carries the
   season (`Champions Tour 2023: EMEA League`) and "Challengers" means the tier
   *below* the franchised leagues. That is why the second run's filter is a
   bare `Champions Tour`, and why the season guard has to tolerate an event
   with no year in its name (it falls through to the date window).
2. **2022 is mostly not elite play.** Those 2022 Challengers events ran open
   brackets as deep as a round of 128, so 2022 alone is 3,691 matches against
   roughly 600 a year afterwards, and the team count went from 141 to 1,647 as
   amateur rosters came in. It is real VCT-circuit data, but a rating fitted on
   all of it is mostly rating amateurs. Cut it with `event_name` /
   `event_id`, or with the per-event rows in `event_backfill`, rather than by
   date.
3. **Odds thin out fast going back.** Share of matches with at least one
   bookmaker price: 2026 97%, 2025 97%, 2024 85%, 2023 75%, **2022 6%**. The
   market baseline a backtest is scored against is therefore only usable from
   about 2023 onward; 2022 can train a rating but cannot judge one.

Smaller gaps in the old rows: which team picked a map (`maps.picked_by`) is
missing for about two thirds of 2022 maps, because those events published no
veto, and map duration is patchy. Round scores and the regulation halves are
there almost everywhere (99.8% of maps), so margin-aware ratings are fine
across the whole range.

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

`player_stats` — one row per player per scoreboard. `map_order` 0 is vlr's
"All Maps" tab, which is the match **lineup** (five players per team);
`map_order` 1..n are the individual maps. Each row carries the agent(s) played
and the both-sides figures from the scoreboard: Rating 2.0, ACS, K/D/A, KAST,
ADR, headshot %, and first kills/deaths. These cost no extra requests — the
scoreboards are on the match pages the pipeline already downloads.

`teams`, `events`, `players` — id → name lookups.

`event_backfill` — the backfill's own record per event: season, vlr status,
first and last match date, how many matches were listed, in the window, stored
and failed, and the state (`done` / `partial` / `out_of_window` /
`season_out_of_window` / `failed`).

Matches that have not been played yet are stored too, with `status = 'upcoming'`
and null scores, which is what prediction runs read.

### Known limits

- Scores and map results come from vlr's own tables, so they are only as correct
  as vlr is. Spot checks on VCT 2027 Kickoff qualifiers matched the site exactly.
- Player stats are the both-sides figures only; vlr also publishes each number
  split by attack and defence, which is not stored.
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

## The rating model

The second layer is in place: team-strength ratings, a match win probability,
and a walk-forward backtest scored against the bookmaker prices. Three models
share one interface and one backtest — a **match-level Elo**, a **map-level
Elo** (the default), and a **map-level Glicko** that also carries how sure it is.

```bash
valpred ratings --top 20                       # the strength table
valpred compare --eval-from 2025-01-01 --calibration   # all three vs the market
valpred backtest --model map-elo --eval-from 2025-01-01 --calibration --by-season
valpred tune --model map-elo --eval-from 2023-07-01 --eval-to 2025-01-01
valpred predict "G2 Esports" "Sentinels" --best-of 5   # per map, then composed
```

| Module | Job |
| --- | --- |
| `valpred.dataset` | matches (and their maps) → the time-ordered list of contests a rating replays, plus the season and tier cuts |
| `valpred.rate` | match-level Elo: one rating per team, rating gap → win probability |
| `valpred.maprate` | map-level Elo, per-(team, map) offsets, and the Bo3/Bo5 composition maths |
| `valpred.glicko` | Glicko-1 over maps: a rating *and* a rating deviation, so the learning rate is derived and idleness costs confidence |
| `valpred.playerrate` | roster-aware ratings: a team's strength from the mean rating of the five players in its lineup, plus roster-continuity and performance terms |
| `valpred.roster` | lineups out of the database, roster churn, and who moved between teams |
| `valpred.backtest` | the walk-forward loop, log loss / Brier / calibration, the market comparison, and head-to-head model scoring |

**The docs explain the concepts, not just the changes:**

- **[docs/modelling.md](docs/modelling.md)** — what a rating system is doing,
  why Elo rather than Bradley-Terry, why log loss and Brier score rather than
  accuracy, why a walk-forward split rather than a random one, and what the odds
  benchmark does and does not prove.
- **[docs/map-modelling.md](docs/map-modelling.md)** — why maps are the better
  unit, why composing maps into a series raises confidence (and what it assumes
  about independence), how per-map team strength is shrunk toward zero so a
  three-game sample cannot shout, and what Glicko's uncertainty term buys.
- **[docs/roster-modelling.md](docs/roster-modelling.md)** — why rating the five
  players beats rating the badge in principle (a rating travels with a
  transfer), how a team's strength is blended out of its lineup, why
  inexperienced players are shrunk toward average, and the discipline of
  separating what a pre-tournament forecast knows from what a day-of forecast
  knows.
- **[docs/results.md](docs/results.md)**,
  **[docs/results-maps.md](docs/results-maps.md)** and
  **[docs/results-rosters.md](docs/results-rosters.md)** — the numbers,
  including what did *not* work and why that was informative.

Where it stands on the held-out 2025-2026 window (1,033 matches, nothing tuned
on them):

| | log loss ↓ | Brier ↓ | accuracy ↑ |
| --- | --- | --- | --- |
| Always 50% | 0.6931 | 0.2500 | — |
| Match Elo | 0.6611 | 0.2345 | 60.7% |
| **Map Elo** | **0.6576** | **0.2329** | **61.5%** |
| Map Glicko | 0.6580 | 0.2329 | 60.5% |
| **Player Elo** | **0.6562** | **0.2323** | 61.5% |
| Bookmakers (5% margin assumed) | 0.6155 | 0.2142 | 64.8% |

Rating maps rather than matches is a small, statistically real gain (paired 95%
CI [−0.0065, −0.0004] of log loss). Rating the five *players* rather than the
team is a further 0.0013, which is **not** statistically real (CI
[−0.0053, +0.0027]) — but it lifts the model's top-end confidence from 88.5% to
90.3% against the market's 92.9%, and its advantage grows elevenfold on the
matches played after a roster change. What these models add is precision, not
reach: see [docs/results-maps.md](docs/results-maps.md) and
[docs/results-rosters.md](docs/results-rosters.md) for why, which is the most
useful thing in them.

Three things are worth knowing before reading either:

- **The tier cut is on the event, not the date.** `--tier t1` is the franchised
  circuit (VCT league play, Masters, Champions, LOCK//IN) and excludes
  Challengers, Ascension and Game Changers. The 2022 Challengers circuit ran
  open brackets down to amateur rosters — 3,691 matches and 1,647 teams in one
  season — so a rating fitted on everything would mostly be rating amateurs.
- **The season cut is on the event name.** `--max-season 2026` keeps the VCT
  2027 Kickoff qualifiers out even though they were played in late 2026.
- **The bookmaker prices are one-sided.** vlr prints one team's price per book,
  and on 99% of matches it is the eventual winner's. That is still enough to
  score the market on log loss and Brier — those need only the probability of
  what happened — but it is not a two-way market, so the margin is assumed
  (`--vig`, 5% by default) rather than measured, and the market is never used as
  a forecast. Details in docs/modelling.md §4.

## The bracket simulator

The third layer turns match probabilities into the thing a Pick'ems actually
asks for: **who wins the event, who makes playoffs, who finishes top four.**
That is a Monte Carlo simulation — play the tournament 20,000 times and count —
and it needs one thing no rating model has, the shape of the tournament.

```bash
valpred format "Valorant Champions 2026" --fixtures     # the inferred format
valpred simulate "Valorant Champions 2026" --model map-glicko --runs 20000
valpred simulate "Masters London" --sd-scale 1 --compare-sampling
valpred event-backtest --model map-glicko --eval-from 2024-01-01 --compare
valpred event-backtest --eval-from 2024-01-01 --sweep-sd 0 0.25 0.5 1.0
```

**The format comes from the data, not from a hand-written catalogue.** vlr
labels every match with its round (`Group Stage: Opening (A)`, `Playoffs: Lower
Final`, `Swiss Stage: Round 2 (1-0)`), and inside a bracket who plays whom is
decided in advance by the structure — so the realised bracket is a faithful
picture of it. Following each team's path through a stage recovers the wiring in
three lines, with no notion of "quarterfinal" anywhere: if a team won its
previous match in the stage, this side of the fixture is `WinnerOf(previous)`;
if it lost, `LoserOf(previous)`; if it has no previous match, it entered here.
That reconstructs single elimination, double elimination, GSL groups of four,
brackets with byes, Swiss and round-robin, and it read all 46 events of
2024-2026 without a catalogue.

The concepts are in [docs/bracket-simulation.md](docs/bracket-simulation.md) —
the slot graph, reverse order of elimination, the two kinds of uncertainty,
ranked probability score, and why the format-only baseline is the one that
matters. The numbers are in [docs/results-brackets.md](docs/results-brackets.md).

**What the backtest found**, replaying 46 events blind from ratings frozen at
each event's first match:

| | Champion log loss | RPS | Top-4 log loss |
| --- | --- | --- | --- |
| point estimate | **2.3945** | **0.1599** | **0.5815** |
| sampled ratings | 2.5512 | 0.1630 | 0.5940 |
| format only | 2.4696 | 0.1737 | 0.6152 |
| uniform | 2.4872 | 0.1813 | — |

The ratings beat the format-only baseline on every score, so they add real
tournament-level skill, and the pooled markers are calibrated to three decimal
places. But **propagating the rating uncertainty through the bracket makes the
forecast worse, monotonically** — the opposite of what step 4 below expected.
The mechanism is real (drawing the ratings moves a single series by 0.4 points
and the title by three times that), but the event forecast is already too flat
to be improved by flattening: the largest title probability over four seasons
was 0.41. `--sd-scale` therefore defaults to 0, chosen by the sweep rather than
set as an off switch.

## Filling in a Pick'ems

The simulator above can only read a format from an event's **results**, which
means it can be pointed at any event except the one you actually need: the next
one. For VCT 2027: Pacific Kickoff, 27 of its 31 fixtures read `TBD vs TBD`, so
there is no previous match to follow and the three-line rule has nothing to work
with.

The information is not missing, though — **vlr publishes the bracket**. The
event page draws the whole tree before a map is played, with each slot either a
team, or the words `Loser of 8`, or blank because the line drawn on the page
already says where that side comes from.

```bash
valpred forecast "Pacific Kickoff" --model map-glicko --runs 20000
valpred forecast 3176 --out docs/forecasts            # by vlr event id
valpred bracket-check                                 # the self-check, over every past event
```

`valpred.bracketpage` reads that page: the three-digit `data-key` says which
tree (upper / middle / lower) a fixture is in, the column says which round, and
the pixel height says the vertical order. Loser feeds are written down, so they
are read off. **Winner feeds never are**, because the bracket line draws them, so
they are recovered the way your eye recovers them — inside one tree, the
previous round's cells top to bottom fill this round's blank slots top to
bottom. That leaves one gap, the fixture fed from a *different* tree (a grand
final), which is joined to the nearest tree-end whose winner nothing else has
claimed.

**The self-check, and the trap in it.** A forecast built on a mis-read bracket
is a forecast of a tournament that never existed and looks perfectly reasonable,
so the rule is checked against brackets that were played. The catch: a finished
page prints the *team* in every slot — vlr shows `Loser of 8` only while the slot
is empty — so on a finished page every slot parses as a plain entrant and the
check has no content. `valpred bracket-check` therefore puts the page back into
its pre-event state, blanking the slots the results say were feeds and handing
back the loser feeds, so what is tested is exactly the part that is inferred:
**640 of 640 winner feeds over 58 events**, with one event refused outright
because it draws two cells with the same key.

The report that comes out has two kinds of number in it, and they answer
different questions: for the opening round, where both sides are known, a plain
series probability; for a later fixture, how often a team *reaches* it (about
the bracket) alongside how often it wins it once there (about the match).
Reporting only the product of those reads like a statement about the match and
is mostly a statement about the draw.

See [docs/pickems-forecast.md](docs/pickems-forecast.md) for the concepts,
[docs/results-pickems.md](docs/results-pickems.md) for the numbers, and
[docs/forecasts/](docs/forecasts) for the forecasts themselves.

### Where the uncertainty belongs, settled

The bracket work left one thread hanging. With the rating draw fitted at zero,
each series was played at a plain logistic of the rating gap — sharper than
anything the model claims, because Glicko's own probability is flattened by
`g(rd)` for how little it knows. `--match-uncertainty` plays the bracket at the
model's published probability instead, and the event backtest scores it:
champion log loss **2.4024 → 2.3781**, the same sign in all four seeds (mean
−0.018, sd 0.004), with placement RPS and the top-4 marker unmoved.

So the two corrections are opposites, and only one pays: a rating draw is a
*correlated* widening and made the forecast worse, `g(rd)` is an *independent*
narrowing and makes it better. It is the default of `valpred forecast` (opt out
with `--sharp`) and an explicit flag everywhere else.

## What a rating model needs from the data

A rating is one number per team: the gap between two numbers becomes a win
probability, and after each result the winner's number goes up and the loser's
goes down by an amount that depends on how surprising the result was. Elo is
what `valpred rate` implements; Glicko would add a second number per team, how
*uncertain* the rating is, which matters here because Valorant rosters sit idle
between stages and then change.

What that asks of the data, and how the pipeline answers it:

- **One row per contest, in time order.** Ratings are updated by replaying
  results chronologically, so the training set is `matches` sorted by
  `scheduled_at`, filtered to the window. Shuffling the rows, or training on a
  match before one that happened earlier, quietly breaks the model.
- **Stable team identities.** Ratings are keyed by `team1_id` / `team2_id`
  rather than names, because vlr names get re-branded mid-season while the id
  stays put.
- **A choice of contest.** `matches` gives one result per series; `maps` gives
  one per map, which is 2.5× the data. Both are now modelled: the match-level
  Elo rates series (with the map score entering through `--margin-weight`), and
  the map-level models rate individual maps and compose the series probability
  back out of them. See [docs/map-modelling.md](docs/map-modelling.md).
- **Margin, not just the winner.** `maps` keeps round scores, so a 13-3 can
  count as stronger evidence than a 13-11, and the half scores are there if
  side strength turns out to matter.
- **Who was on the server.** `player_stats` keeps the five players each team
  fielded, so a rating can be attached to the players rather than to the badge
  and travel with a transfer. See
  [docs/roster-modelling.md](docs/roster-modelling.md).
- **Something to score against.** `odds` holds pre-match bookmaker prices, one
  side per book. Converted to probabilities they are a strong baseline: the
  backtest scores the market and the model against what happened, on log loss
  and Brier score, over matches the model never trained on. See the one-sided
  caveat above.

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
2. ~~A team rating with a backtest against the stored odds.~~ Done: `valpred
   ratings` / `backtest` / `tune` / `predict`, explained in
   [docs/modelling.md](docs/modelling.md).
3. ~~Map-level ratings with the series probability composed from map
   probabilities.~~ Done: `valpred ratings/backtest/compare --model map-elo`,
   explained in [docs/map-modelling.md](docs/map-modelling.md). Worth 0.0035 of
   log loss and ~1 point of accuracy; per-map team strength (map pools) turned
   out not to be measurable at this sample size.
4. ~~Uncertainty per rating (Glicko).~~ Done: `--model map-glicko`. It scores
   level with map Elo and says something useful on the way — much of the spread
   in an Elo table is estimation noise, so a bracket simulator should propagate
   uncertainty rather than simulate from point estimates.
5. ~~Roster information.~~ Done: lineups and player scoreboards are scraped
   (`player_stats`), and `--model player-elo` rates the five players instead of
   the badge, explained in [docs/roster-modelling.md](docs/roster-modelling.md).
   The result, in [docs/results-rosters.md](docs/results-rosters.md), is a
   qualified no: it widens the measured spread and lifts the model's top-end
   confidence from 88.5% to 90.3%, and improves held-out log loss by 0.0013,
   which is inside the noise. The gain is concentrated exactly where the
   mechanism predicts — it is eleven times larger on the 2.7% of matches played
   after three or more roster changes — and tier-1 teams simply keep the same
   five in 88% of their matches. Knowing *today's* lineup rather than the last
   one seen is worth 0.0004.
6. ~~Monte Carlo group and bracket simulation, propagating rating uncertainty
   through the bracket.~~ Done: `valpred format` / `simulate` /
   `event-backtest`, explained in
   [docs/bracket-simulation.md](docs/bracket-simulation.md). The simulator is
   sound — formats are read off the data for 46 of 46 events, the pooled
   markers are calibrated to three decimals, and the ratings beat a
   format-only baseline on every score. The uncertainty propagation is a
   measured **no**: the sweep in
   [docs/results-brackets.md](docs/results-brackets.md) is monotone and picks
   zero, because a forecast whose largest title probability over four seasons
   is 0.41 cannot be improved by flattening it further.
7. ~~A forecast for an event that has not been played.~~ Done: `valpred
   forecast` / `bracket-check`, explained in
   [docs/pickems-forecast.md](docs/pickems-forecast.md). The bracket is read off
   vlr's published tree rather than off results, checked at 640 of 640 winner
   feeds over 58 past events, and the hanging thread from the simulator is
   settled: `g(rd)` inside the per-match probability is worth 0.018 of champion
   log loss, consistently, where propagating the same uncertainty as a rating
   draw cost 0.24.
8. **An announced lineup, fed to the roster model.** The flattest part of the
   current forecast is teams with no tier-1 history at all — four of EMEA's
   twelve. `--model player-elo` is the layer that could rate them from their
   players, but the forecast hands it team ids and its lineup lookup is "that
   team's last known lineup", which a new team does not have. vlr publishes
   expected rosters for upcoming matches and the scrape already stores them.
9. **A two-sided pre-match price from a bookmaker API.** This is now the only
   outstanding lead, and the bracket work made it more pressing rather than
   less. vlr publishes one side of each price and no outright event price at
   all, so the event backtest has a uniform baseline where it should have a
   market one. Everything measured so far says the gap is resolution: the
   market's 0.04 per match, compounded over six rounds, is exactly the 0.41
   ceiling above. Four rating systems land within 0.005 of each other, so the
   next gain is not a fifth.
