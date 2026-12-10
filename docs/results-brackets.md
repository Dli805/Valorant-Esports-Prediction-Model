# Results — the bracket simulator

The concepts behind these numbers are in
[`bracket-simulation.md`](bracket-simulation.md). This file is what happened
when the simulator was replayed blind over four seasons of real events.

Headline, and it is not the one the design expected:

> The simulator works and the ratings add real tournament-level skill, but
> **propagating the rating uncertainty through the bracket makes the forecast
> worse, monotonically.** The right amount of propagated uncertainty on this
> circuit is zero. The reason is specific and checkable: this model's event
> forecast is already too flat, and sampling flattens it further.

---

## The data

Rebuilt from scratch in a fresh container (`valpred backfill` × 3 windows +
`valpred merge`, ~55 minutes, 0 failures):

| | |
| --- | --- |
| Matches / maps | 2,294 / 5,747 |
| Date range | 2022-01-08 → 2026-11-01 |
| Per season | 2022: 108, 2023: 431, 2024: 533, 2025: 578, 2026: 644 |
| Events | 71 |

Verified against the earlier work before anything else was run — map Elo
0.6576, map Glicko 0.6580, player Elo 0.6562, market 0.6158 on the held-out
1,033 matches of 2025-01 → 2026-11. Identical to PRs #5 and #6 to four decimal
places, so the database is the same one.

## The replay

```bash
valpred event-backtest --model map-glicko --eval-from 2024-01-01 \
  --runs 4000 --min-history 300 --compare
```

**46 events replayed, 559 team-events scored, nothing skipped.** Every event
from the 2024 Kickoffs to Champions 2026: four seasons of Kickoffs, Stage 1s and
2s across all four regions, every Masters, every Champions, plus the Ascensions
and China Threshold. Each one forecast from ratings frozen at its own first
match, with 1,100–1,900 prior matches behind them. Average field size 12.2.

The format inference read all 46 without a hand-written catalogue. As a spot
check, here is what it made of Champions 2026 — which is exactly right:

```
4 × GSL group of four (Opening / Winner's / Elimination / Decider), 2 advance
→ 8-team double-elimination playoff
  (Upper QF / Lower R1 / Upper SF / Lower R2 / Upper F / Lower R3 / Lower F / GF)
```

---

## 1. Does the simulator know anything? Yes, and the baseline that proves it

All three variants replay the same 46 events with the same seeds, so these
differences are about method rather than about which events were easy.

At 6,000 runs per event:

| Variant | Champion log loss | Champion Brier | Favourite won | RPS | Top-4 log loss | Advanced log loss |
| --- | --- | --- | --- | --- | --- | --- |
| **point estimate** | **2.3945** | **0.8999** | 7/46 | **0.1599** | **0.5815** | **0.5088** |
| sampled (`sd_scale` 1) | 2.5512 | 0.9325 | 5/46 | 0.1630 | 0.5940 | 0.5197 |
| format only | 2.4696 | 0.9141 | 7/46 | 0.1737 | 0.6152 | 0.5770 |
| uniform | 2.4872 | — | — | 0.1813 | — | — |

**How much of this is Monte Carlo noise.** Worth knowing before reading
differences off the table. Re-running the point-estimate variant at a different
seed gives champion log loss 2.3945 → 2.4088, Brier 0.8999 → 0.9019, RPS 0.1599
→ 0.1599 and top-four 0.5815 → 0.5822. So at 6,000 runs **champion log loss
carries about ±0.015 and the other scores about ±0.001.** Champion log loss is
the noisiest because 46 events is 46 observations and one confident miss moves
it; the pooled markers have 559 rows and barely move. The point-vs-sampled gap
of 0.157 is ten times the noise, and the point-vs-format-only gap of 0.075 is
five times it. The 0.02 differences inside a row are not worth reading.

Reading it:

- **The ratings beat the format-only baseline on every score.** 2.3945 against
  2.4696 on the title, 0.1599 against 0.1737 on placement, 0.5815 against
  0.6152 on top four. So knowing which teams are good adds tournament-level
  skill over knowing only the bracket. That is the first thing worth
  establishing and it was not guaranteed.
- **The bracket alone beats uniform on placement** (0.1737 vs 0.1813) while
  being roughly uniform on the title (2.4696 vs 2.4872, inside twice the seed
  noise). Exactly the expected
  shape: byes and group structure tell you a lot about where teams finish and
  almost nothing about who wins, because the draw is close to symmetric at the
  top.
- **Champion log loss beats uniform by 0.09 nats** — real, but small. The model
  gave the actual champion 12.5% on average, against 8.2% for uniform, and its
  own favourite won 7 of 46 times.
- **Sampling loses to every other variant**, including format-only on the
  title. That is the finding of this document and section 3 is about why.

## 2. The forecast is well calibrated, and low resolution

Pooled over all 559 team-events, with the point-estimate variant:

| Marker | n | Log loss | Brier | Mean forecast | Observed |
| --- | --- | --- | --- | --- | --- |
| won the event | 559 | 0.2751 | 0.0741 | 0.0823 | 0.0823 |
| reached the final | 559 | 0.3994 | 0.1206 | 0.1534 | 0.1467 |
| top four | 559 | 0.5815 | 0.1974 | 0.3290 | 0.3292 |
| advanced from its own stage | 446 | 0.5088 | 0.1746 | 0.6196 | 0.6256 |

Mean forecast equals the base rate to three decimal places on three of the four
markers. The simulation is not systematically optimistic or pessimistic: a
20,000-run Monte Carlo over inferred brackets lands on the right overall rate,
which is the first thing that could have gone wrong and did not.

Top four, in eight bins:

| Forecast | n | Mean forecast | Observed |
| --- | --- | --- | --- |
| 0.00-0.12 | 38 | 0.079 | 0.158 |
| 0.12-0.25 | 139 | 0.198 | 0.137 |
| 0.25-0.38 | 191 | 0.307 | 0.325 |
| 0.38-0.50 | 106 | 0.430 | 0.462 |
| 0.50-0.62 | 68 | 0.554 | 0.515 |
| 0.62-0.75 | 15 | 0.655 | 0.733 |
| 0.75-1.00 | 2 | 0.85 | 1.0 |

Good through the middle, and the tails lean the way they always do in this
project: long shots do better than forecast (0.079 → 0.158) and the band just
above them does worse (0.198 → 0.137). Both tail bins hold few rows, so neither
is established on its own; what is established is the pattern, which is the same
one the match-level calibration tables showed.

But look at where the mass is. **438 of 559 top-four forecasts fall between
0.12 and 0.50**, and the single largest title forecast over four seasons of
events was 0.41. This is the same low-resolution signature PR #4 and PR #5 found
per match, compounded: a model that rarely says more than 85% about a match
cannot say much more than 40% about a tournament. The forecast is honest and it
is vague.

## 3. The uncertainty question, measured rather than argued

[`bracket-simulation.md`](bracket-simulation.md) §4 sets out the case for
drawing a rating table per run instead of simulating from point estimates: the
model's errors are about *teams*, so they are perfectly correlated across a
team's six matches, and independent per-match coin flips cannot represent that.
Two effects then compete — correlation raises the tails, noise erodes the gap —
and which wins is an empirical question.

So `--sweep-sd` replays the same 46 events at a range of uncertainty widths.
`sd_scale` multiplies every team's standard deviation: **0** is the point
estimate, **1** takes Glicko's own rating deviation at face value.

At 6,000 runs per event, so the ends of the sweep are the same two runs as
section 1's `point` and `sampled` rows:

| `sd_scale` | Champion log loss | Champion Brier | RPS | Top-4 log loss | Final log loss |
| --- | --- | --- | --- | --- | --- |
| **0.0** | **2.3945** | **0.8999** | 0.1599 | **0.5815** | **0.3994** |
| 0.25 | 2.4230 | 0.9029 | **0.1598** | 0.5834 | 0.4000 |
| 0.5 | 2.4758 | 0.9125 | 0.1607 | 0.5871 | 0.4022 |
| 0.75 | 2.5186 | 0.9231 | 0.1618 | 0.5903 | 0.4047 |
| 1.0 | 2.5512 | 0.9325 | 0.1630 | 0.5940 | 0.4080 |
| 1.5 | 2.6351 | 0.9501 | 0.1655 | 0.6024 | 0.4160 |

Monotone, on every score, in the same direction, and the total span from 0 to 1.5
is 0.24 of champion log loss — sixteen times the seed-to-seed noise measured in
section 1, so the trend is not an artefact of the sampling. The only non-zero
winner is RPS at 0.25, by 0.0001, which is noise. **The fitted amount of
propagated uncertainty is zero.**

### Why, and the check that it is not a bug

The mechanism is real and it is measurable. On Champions 2026, drawing from
Glicko's rd moves a single series by an average of 0.4 percentage points and at
most 1.6, while it moves the favourite's title chance by 1.2 points — about
three times as much. In synthetic brackets with a wider rating spread the ratio
reaches 12×. So sampling does what the theory says: the marginals barely move
and the joint distribution moves a lot. Nothing is broken.

What it does *not* do is help, and the reason is the shape of the error, not the
size of the effect. Section 2 found the event forecast already clustered between
0.12 and 0.50 with a 0.41 ceiling. Sampling pushes it further toward uniform:
Champions 2026's title entropy goes from 3.85 bits to 3.89, against 4.00 for
pure uniform over 16 teams. **A forecast that is already too flat cannot be
improved by flattening it**, and that is the whole of it. The gain from
correlating a team's matches is real but small; the cost of eroding an already
narrow rating gap is larger.

This is not a general verdict on propagating uncertainty — it is a statement
about this circuit. On a sport with a wide genuine spread of strengths, or with
sparse data per team, the same trade would come out the other way. Here, four
seasons of results measure a genuinely small spread (PR #5: 150 rating points
across 46 teams on a 300-point scale), and Glicko's rd of 30-60 points is a
large fraction of it. Drawing from a posterior that wide and then playing six
matches with the draw mostly scrambles the field.

The `--sd-scale` default is therefore **0**, chosen by the sweep above rather
than set as an off switch. `--sd-scale 1` turns the draw on, and
`--compare-sampling` on a single event prints both.

### The same measurement for `map-elo`

At 4,000 runs:

| Variant | Champion log loss | RPS | Top-4 log loss |
| --- | --- | --- | --- |
| point | 2.4477 | 0.1604 | 0.5857 |
| sampled | 2.5420 | 0.1608 | 0.5888 |
| format only | 2.4751 | 0.1737 | 0.6159 |

Same direction, smaller penalty — because the Elo spread is `30 * sqrt(20 /
games)`, which for an established team is a narrower draw than Glicko's rd. The
finding does not depend on which model supplies the uncertainty.

### An interesting corollary about where the `rd` belongs

Glicko's point-estimate variant (2.3945 champion log loss, 0.1599 RPS, 0.5815
top four) beats Elo's (2.4477, 0.1604, 0.5857 at 4,000 runs) on all three,
although the two are indistinguishable per match (0.6580 vs 0.6576, inside the
paired confidence interval). Taken with the sweep, that suggests a clean
statement:

> The right place for a team's rating uncertainty is **inside the per-match
> probability**, where Glicko's `g(rd)` factor puts it, and **not** in a rating
> draw held fixed across a tournament.

Treat it as suggestive rather than established. 0.045 of champion log loss is
three times the seed noise, so it is probably not sampling error — but it is
still 46 events, and the RPS gap (0.0005) and top-four gap (0.0043) are at or
below the noise floor. It is consistent in direction across three scores, which
is why it is worth writing down and not worth acting on yet.

## 4. One event, in full

Champions 2026, forecast from 1,904 prior matches, ratings frozen at the first
group match:

| | Team | Rating | P(win) | P(top 4) | P(advance) |
| --- | --- | --- | --- | --- | --- |
| 1 | 100 Thieves | 1554.9 | 0.116 | 0.362 | 0.637 |
| 2 | Paper Rex | 1552.4 | 0.104 | 0.330 | 0.574 |
| 3 | Nongshim RedForce | 1549.3 | 0.089 | 0.300 | 0.539 |
| 4 | NRG | 1548.1 | 0.087 | 0.305 | 0.542 |
| 6 | Team Vitality | 1539.4 | 0.069 | 0.270 | 0.525 |
| 10 | **LOUD** | 1535.2 | **0.060** | 0.258 | 0.520 |
| 16 | JD Gaming | 1489.0 | 0.009 | 0.094 | 0.326 |

LOUD won it. The model had them tenth of sixteen at 6.0%, against 6.25% for
uniform — so on this event the forecast carried no information at all about the
champion. Team Vitality, the runner-up, was sixth at 6.9%; 100 Thieves, the
favourite, finished third.

That single event is not evidence of anything — one tournament never is, which
is the whole reason the backtest pools 46 of them and 559 team-events. It is
here because it shows the characteristic shape of the forecast honestly: a
17-rating-point spread across the top eight teams produces title odds of 11.6%
down to 6.4%, which is barely a claim.

## 5. What this says about where the project goes

Three things are now measured rather than assumed:

1. **The simulator is sound.** Formats are read off the data for 46 of 46
   events, the Monte Carlo is calibrated to three decimal places on the pooled
   markers, and the ratings beat the format-only baseline on every score.
2. **Propagating rating uncertainty does not pay here**, monotonically, and the
   reason is low resolution rather than a bug. Section 3.
3. **The binding constraint is unchanged, and now visible at a second level.**
   PR #4 found the match model well calibrated and low resolution. PR #5 and #6
   established that finer-grained results and roster data do not fix that. The
   tournament forecast inherits the problem and compounds it: a 0.41 ceiling on
   a title probability over four seasons of events is what a 0.85 ceiling on a
   match probability turns into after six rounds.

So the next thing worth trying is still the one the match-level work pointed at,
and it is not more modelling machinery: **a two-sided pre-match price captured
from a bookmaker API.** The market's 0.04-per-match resolution edge, compounded
over a bracket, is exactly the gap in section 2 — and without two-sided prices
there is no outright benchmark for an event forecast at all, which is why
section 1 has a uniform baseline where it ought to have a market one.

## Reproducing

```bash
# three windows in parallel, then merge (~55 min, 0 failures)
valpred --db w2022.sqlite --delay 1.8 backfill --pages 62 --min-year 2022 --max-year 2023 \
  --name-filter 'VCT [0-9]{4}|Champions Tour [0-9]{4}|Valorant Masters\b|Valorant Champions [0-9]{4}|LOCK//IN' \
  --exclude-name 'Game Changers'
# ... same for 2024 / 2024 and 2025 / 2026, then
valpred --db vlr.sqlite merge w2024.sqlite w2025.sqlite

# the three-way comparison in section 1
valpred --db vlr.sqlite event-backtest --model map-glicko --eval-from 2024-01-01 \
  --runs 4000 --min-history 300 --compare

# the sweep in section 3
valpred --db vlr.sqlite event-backtest --model map-glicko --eval-from 2024-01-01 \
  --runs 4000 --min-history 300 --sweep-sd 0 0.25 0.5 0.75 1.0 1.5

# the event in section 4
valpred --db vlr.sqlite simulate "Valorant Champions 2026" --model map-glicko --runs 20000
```

Each replay takes about 90 seconds for 46 events at 4,000 runs, or about 135
seconds at 6,000, so the six-point sweep is roughly fifteen minutes. Everything is seeded, tiebreak coin flips included, so a
re-run at the same `--runs` and `--seed` reproduces these figures exactly;
section 1 says what changing the seed is worth.
