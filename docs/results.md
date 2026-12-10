# Results: the first match win probability model

Run on 2026-12-09, on the tier-1 dataset described below. The concepts behind
every number here are explained in [modelling.md](modelling.md); this page is
only the findings.

**Short version.** The model is clearly better than guessing and it is honestly
calibrated, but it does **not** beat the bookmakers, and blending it with the
market does not help either. Its weakness is not that its probabilities are
wrong — it is that they are timid: it almost never commits past 85%, while the
market regularly prices a team at 93%.

---

## The data it was fitted on

`--tier t1`, `--max-season 2026`:

| | |
| --- | --- |
| Matches (series) | 1,866 |
| Per season | 2023: 282 · 2024: 436 · 2025: 504 · 2026: 644 |
| Teams / events | 93 / 55 |
| Date range | 2023-02-13 → 2026-11-01 |
| Matches with a bookmaker price | 1,712 (91.7%) |

The database holds 2,186 matches for this window; the 320 that `--tier t1`
drops are Ascension (269 — the tier-2 promotion tournament) and the 2023
Champions China Qualifier (51, which predates Chinese franchising and had a
mixed field). Last Chance Qualifiers are kept, because those are
league teams playing for the final Champions slot.

## How the three time blocks were used

| Block | Window | Used for |
| --- | --- | --- |
| Burn-in | 2023-02 → 2023-06 | moving the ratings off their 1500 start; not scored |
| Validation | 2023-07 → 2024-12 | choosing `k`, `scale`, `margin-weight`, `season-regression` |
| Held-out test | 2025-01 → 2026-11 | every number in the next section |

Nothing in the test block influenced a setting, and within each block every
forecast was made before its own match was learned.

## Tuning

`valpred tune --eval-from 2023-07-01 --eval-to 2025-01-01` searched 216
combinations on 438 validation matches. The top of the table:

| | k | scale | margin-weight | season-regression | Validation log loss |
| --- | --- | --- | --- | --- | --- |
| 1 | 64 | 500 | 1.0 | 0.5 | 0.6588 |
| 2 | 48 | 400 | 1.0 | 0.5 | 0.6590 |
| 3 | 48 | 300 | 1.0 | 0.5 | 0.6591 |

Row 2 is what the CLI defaults are set to:

```
--k 48 --scale 400 --margin-weight 1.0 --season-regression 0.5
```

Picking the second row rather than the first is deliberate. The two are
0.0002 of log loss apart on 438 matches, which is nothing, and 400 is the
conventional scale, so taking the top row would be reading a ranking that the
sample size cannot support. Which brings up the two honest observations:

- **The grid is a plateau, not a peak.** Validation log loss ran from 0.6588
  (best) to 0.7327 (worst), but the top twenty combinations sit inside 0.0021
  of each other — far inside sampling noise on 438 matches. What the search
  genuinely establishes is the *shape*: margin weighting helps (every one of
  the top rows has `--margin-weight 1.0`, and the worst rows all have 0),
  season regression helps, a learning rate between 32 and 64 is right, and
  `scale` barely matters between 300 and 500. What it cannot establish is a
  single best setting.
- **Tuning bought almost nothing.** On the held-out test block, textbook Elo
  (`--k 24 --scale 400 --margin-weight 0 --season-regression 0`) scores 0.6655
  against the tuned 0.6612. A gain of 0.004 is not a result to lean on. The one
  setting that clearly *does* matter is avoiding the bad corner of the grid: a
  high learning rate with no margin weighting and no season regression (0.7327)
  is worse than saying 50% to everything.

A provisional higher `K` for a team's first five matches was also tested
(0.6575 vs 0.6590 on validation). It is left off by default: the difference is
noise, and a baseline is worth more with fewer moving parts.

## The headline backtest

`valpred backtest --eval-from 2025-01-01 --by-season --calibration` —
1,031 matches scored, 2025-01-11 to 2026-11-01, 98.3% of them priced by a
bookmaker. Lower is better for log loss and Brier.

| Forecaster | n | Log loss | Brier | Accuracy |
| --- | --- | --- | --- | --- |
| Always 50% | 1,031 | 0.6931 | 0.2500 | 50.1% |
| **Elo (all matches)** | 1,031 | **0.6612** | **0.2345** | **60.6%** |
| Elo (priced matches only) | 1,013 | 0.6611 | 0.2344 | 60.9% |
| Market, 5% margin removed | 1,013 | 0.6152 | 0.2140 | 65.0% |
| Market, margin left in | 1,013 | 0.5671 | 0.1936 | 68.7% |

So the model takes 4.6% off the coin-flip log loss, and the market takes 11.2%
off it. The gap between them, 0.046 of log loss, is about 1.4 times the model's
entire gain over guessing — the market is not slightly better, it is roughly
twice as informative. Per season, with the model first: 2025 is 0.6476 vs
0.6071, 2026 is 0.6728 vs 0.6222, so the picture does not change between the two
held-out seasons.

(The margin-removed row is the fair comparison; the margin-left-in row is the
market's most flattering reading, since vlr publishes one side only and the
overround cannot be measured from it. Both are shown because the model loses to
both, which makes the assumption moot here.)

### The blend says there is no edge

Mixing the two forecasts, 0.00 being all market and 1.00 all model:

| Model weight | 0.00 | 0.25 | 0.50 | 0.75 | 1.00 |
| --- | --- | --- | --- | --- | --- |
| Log loss | 0.6152 | 0.6227 | 0.6329 | 0.6457 | 0.6611 |

Monotone: every ounce of model weight makes the forecast worse. If the ratings
held information the market lacked, some mix in the middle would beat both ends.
This one does not, so on these 1,013 matches the model knows nothing the
bookmakers did not already know. That is the sharpest test available, and the
model fails it.

### Calibration: honest but timid

Forecasts folded onto the favourite's side — of the matches called *x*%, how
often did that side win?

| Confidence | Model n | Model says | Model observed | Market n | Market says | Market observed |
| --- | --- | --- | --- | --- | --- | --- |
| 50-55% | 343 | 52.4% | 53.9% | 174 | 52.6% | 51.1% |
| 55-60% | 270 | 57.3% | 59.3% | 197 | 57.4% | 54.3% |
| 60-65% | 217 | 62.2% | 65.0% | 184 | 62.4% | 63.0% |
| 65-70% | 111 | 67.2% | 61.3% | 157 | 67.2% | 67.5% |
| 70-75% | 56 | 71.9% | 76.8% | 119 | 72.4% | 75.6% |
| 75-80% | 23 | 77.2% | 82.6% | 79 | 77.4% | 74.7% |
| 80-85% | 10 | 82.5% | 90.0% | 51 | 82.1% | 84.3% |
| 85-90% | 1 | 85.0% | 0.0% | 43 | 87.2% | 90.7% |
| 90-95% | 0 | — | — | 9 | 91.2% | 100.0% |

Read the two `n` columns, not the percentages: that is where the finding is.
**613 of the model's 1,031 forecasts fall in the 50-60% band, and only 34 of
them ever pass 75%.** The market puts 182 forecasts past 75%. The model's
average distance from 50% is 0.093; the market's is 0.151, and its most
confident price is 92.9% against the model's 85.0%.

This is the difference between *calibration* and *resolution*. The model is
reasonably calibrated — in six of its seven populated bins the observed rate is
within a few points of what it said, and where it misses it is usually
**under**-confident (it says 62%, 65% happens). What it lacks is resolution: it
cannot tell the mismatches apart. Being right that a match is 55/45 when it is
really 85/15 is a well-behaved way of knowing very little, and log loss
correctly refuses to reward it.

That matters for how to improve the model, because it rules out the cheap fix.
Recalibration — a steeper `--scale` — cannot manufacture resolution; it would
spread the same ordering wider and start being confidently wrong. The ordering
itself has to get better.

## Current strength table

`valpred ratings`, as of the last match in the window (2026-11-01). Ratings are
on the usual Elo scale, where +100 is about a 64% favourite and +200 about 76%.

| # | Team | Rating | Matches |
| --- | --- | --- | --- |
| 1 | 100 Thieves | 1663.6 | 87 |
| 2 | LEVIATÁN | 1649.0 | 94 |
| 3 | NRG | 1639.3 | 102 |
| 4 | LOUD | 1638.1 | 88 |
| 5 | G2 Esports | 1632.9 | 114 |
| 6 | Team Vitality | 1628.7 | 91 |
| 7 | Nongshim RedForce | 1618.4 | 49 |
| 8 | Paper Rex | 1613.4 | 130 |
| 9 | T1 | 1610.2 | 107 |
| 10 | Team Liquid | 1592.3 | 100 |

The spread is the story again. Across the 46 teams with at least 20 tier-1
matches, the ratings run from 1663.6 (100 Thieves) to 1378.7 (Team Secret) —
285 points end to end, with a standard deviation of 76. Two teams drawn at
random from that distribution are about a 60/40 match-up, and even the best
against the worst is only 84/16. That is precisely why so few forecasts leave
the 50-65% band: the model's probabilities are narrow because its ratings are.
Either tier-1 Valorant really is that tight, or a series-level Elo on ~500
matches a season cannot see the differences that exist. The market's
willingness to price a team at 93% is evidence for the second.

## What to try next, in the order the results suggest

1. **Rate maps, not series.** `maps` holds 2.3× the results, and a Bo3 is a
   noisy three-sample view of a map-level difference. More observations per team
   per season is the most direct attack on the resolution problem, and composing
   the series probability from map probabilities also uses the Bo3 structure
   instead of flattening it.
2. **Per-map team strength.** A team that is strong on Lotus and weak on Icebox
   is a real effect, and the veto in `maps.picked_by` says which maps each team
   chose — so the map pool of a specific match is predictable information the
   current model throws away.
3. **Bradley-Terry per season, as a cross-check.** A static fit over one season
   uses every result to pin down every rating at once. If it is sharper than Elo
   over the same season, the loss is in Elo's one-pass fitting; if it is not,
   the loss is in the series-level data.
4. **Uncertainty per rating (Glicko).** Partly for its own sake, and partly
   because the tournament simulation that comes next wants to know how confident
   each probability is.
5. **A two-sided odds source.** Prices captured from a bookmaker before the
   match would make the benchmark a true forecast, so the model could be
   compared on matches whose results are not already baked into which side got
   printed.

For the Pick'ems goal, the practical reading is that the market remains the
better single input, and the model's value today is that it prices *every*
match, including the ones no bookmaker touched, and that it can be driven
forward through a bracket. Both of those matter for a simulation; neither
requires beating the market first.
