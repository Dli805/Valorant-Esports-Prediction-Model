# Results: map-level ratings

Run on 2026-12-10, on a freshly re-scraped database (2,294 matches, 5,747 maps,
2022-01-08 → 2026-11-01). Concepts behind every number here are in
[map-modelling.md](map-modelling.md).

**The short version.** Rating maps instead of matches is a real improvement, and
a small one: log loss 0.6611 → 0.6576 on the held-out window, accuracy 60.7% →
61.5%. A paired test says the gain is unlikely to be noise (95% CI
[−0.0065, −0.0004]) but it is a fiftieth of the gap to the bookmakers, which
stays at 0.042. Glicko is indistinguishable from map Elo. Per-map team strength
(map pools) and veto-aware composition add nothing measurable.

The useful result is the *diagnosis* at the end: the resolution ceiling was not
caused by rating the wrong unit, and the numbers now say where it does come
from.

---

## The data it was fitted on

Tier-1 only (`--tier t1`: VCT league play, Masters, Champions, LOCK//IN, Last
Chance Qualifiers), 2026 season and earlier:

| | |
| --- | --- |
| Matches | 1,960 — 2022: 94, 2023: 282, 2024: 436, 2025: 504, 2026: 644 |
| **Maps** | **4,954 (2.53 per match)** |
| Teams / events | 137 / 58 |
| Matches with a bookmaker price | 1,690 (86%) |

The match-level model had 1,960 observations to separate 137 teams. The map
model has 4,954. That is the entire premise of this change.

The three time blocks are the same as before, so the comparison is clean:
burn-in 2022-01 → 2023-06, tuning 2023-07 → 2024-12, **held-out 2025-01 →
2026-11**. Nothing reported below was tuned on. As a check that the re-scrape
reproduced the old dataset, the match-level Elo scores 0.6611 here against
0.6612 in [results.md](results.md) — the same matches, to within rounding.

## Tuning

`valpred tune --model map-elo --eval-from 2023-07-01 --eval-to 2025-01-01`,
1,215 combinations, ranked by walk-forward log loss on the validation window:

| k | scale | round margin | season regression | correlation | team-map k | log loss |
| --- | --- | --- | --- | --- | --- | --- |
| 20 | 300 | 0.5 | 0.5 | 0.0 | 5 | 0.6610 |
| 28 | 400 | 0.5 | 0.5 | 0.0 | 5 | 0.6610 |
| 20 | 300 | 0.5 | 0.5 | 0.0 | 0 | 0.6611 |
| … | | | | | | |
| 36 | 300 | 0.0 | 0.0 | 0.0 | 5 | 0.7224 (worst) |

Four things this says, and all four matter more than the winning row:

- **Only the ratio k/scale matters.** 20/300, 28/400 and 36/500 tie. That is
  not a coincidence: `k/scale` is the step size measured in probability, and
  the rating points themselves are an arbitrary unit.
- **The round margin earns its place.** Every top row uses 0.5, and the worst
  rows are the ones that ignore margin (`0.0`) *and* carry ratings across
  seasons unregressed. Counting a 13-3 as stronger evidence than a 13-11 is
  worth ~0.06 of log loss here, which is an order of magnitude more than the
  entire map-vs-match change.
- **`correlation` wants to be 0.** Composing maps as independent is, as far as
  this window can tell, right. The data's answer to "are maps correlated?" is
  "not enough to matter after the ratings have spoken".
- **The grid is a plateau.** The top 20 combinations sit inside 0.0004 of each
  other. Same conclusion as the match-level tune: the knobs are not where the
  remaining performance is.

Glicko's own grid (81 combinations, no `k` to search) picks scale 300, round
margin 1.0, no season regression — its RD already encodes "we are less sure
after an off-season" — at 0.6640. A separate sweep over the uncertainty
parameters (`--rd-growth` 0 to 6, `--min-rd` 20 to 50) spans 0.6637 to 0.6644,
so it too is flat; the defaults were left at `--rd-growth 3 --min-rd 30`.

## The headline backtest

`valpred compare --eval-from 2025-01-01 --calibration` — 1,033 matches, 2025-01-11
to 2026-11-01, all three models walked forward over exactly the same matches in
the same order, then scored on the common subset.

| | log loss ↓ | Brier ↓ | accuracy ↑ | mean forecast |
| --- | --- | --- | --- | --- |
| Always 50% | 0.6931 | 0.2500 | — | 0.500 |
| Match Elo (PR #4) | 0.6611 | 0.2345 | 60.7% | 0.514 |
| **Map Elo** | **0.6576** | **0.2329** | **61.5%** | 0.514 |
| Map Glicko | 0.6580 | 0.2329 | 60.5% | 0.512 |
| Market (5% margin assumed) | 0.6158 | 0.2143 | 64.8% | 0.569 |
| Market (no margin removed) | 0.5677 | 0.1938 | 68.8% | 0.597 |

Per season: map Elo 0.6440 in 2025 and 0.6692 in 2026, against match Elo's
0.6474 and 0.6728 — the same small gain in both, which is mildly reassuring
that it is not one period's noise.

### Is the gain real?

Accuracy and log loss are averages over 1,033 matches, so a difference of 0.0035
needs a significance check rather than a nod. Because both models forecast the
*same* matches, the right test is **paired**: take the per-match difference in
log loss and ask whether its mean is distinguishable from zero.

| comparison | mean difference | t | 95% CI (bootstrap, 4,000 resamples) | better on |
| --- | --- | --- | --- | --- |
| map Elo − match Elo | −0.0035 | −2.29 | [−0.0065, −0.0004] | 53.9% of matches |
| map Glicko − match Elo | −0.0031 | −0.84 | [−0.0108, +0.0042] | 47.8% of matches |
| map Glicko − map Elo | +0.0004 | +0.11 | [−0.0067, +0.0074] | 44.9% of matches |

So: map Elo's improvement over match Elo is small but consistent enough that
the interval clears zero. Glicko is **not** distinguishable from either — its
average is similar, but match by match it disagrees far more (hence the wide
interval), which is what a different, more cautious model looks like.

Note the direction of the pairing: a model that wins on 53.9% of matches by a
hair is not a different animal, it is the same animal with slightly less noise
in its estimates. That is exactly what you should expect from 2.5× the
observations and nothing else new.

### The market is still 0.042 ahead, and every blend says so

| weight on model | 0% (market) | 25% | 50% | 75% | 100% (model) |
| --- | --- | --- | --- | --- | --- |
| log loss, map Elo blended with market | 0.6158 | 0.6224 | 0.6316 | 0.6432 | 0.6570 |

Monotone, exactly as in PR #4: the best mix is 100% market, so the map model
carries no information the market lacks. The same caveat as before applies to
the market's absolute figures — vlr publishes one side per bookmaker and on 99%
of matches it is the winner's, so these are scores *on the priced team's known
result*, not a two-way market. The comparison is still fair match-for-match,
because the model is scored on exactly the same side of exactly the same
matches, but "0.6158" is not the market's true log loss.

### Calibration: still honest, still timid

Both map models are well calibrated (forecast ≈ observed in every populated
bucket), and the interesting column is where the forecasts *stop*:

| confidence | match Elo | map Elo | map Glicko | market |
| --- | --- | --- | --- | --- |
| 50-60% | 59.5% of forecasts | 58.4% | 71.4% | 36.8% |
| ≥70% | 8.6% | 9.5% | 3.9% | 29.8% |
| ≥80% | 1.1% | 1.7% | 0.2% | 10.2% |
| highest forecast made | 0.850 | **0.885** | 0.840 | 0.929 |

The composition did lift the ceiling — 0.850 → 0.885 — and doubled the share of
confident calls, but nothing like enough. On the 20 matches the market priced at 93% or more
before its margin is removed (all 20 won), map Elo averaged 78% and match Elo
75%.

## Why the resolution gap did not close — the actual finding

This is the part worth keeping. Look at what each model thinks the *spread* of
tier-1 strength is, across the 46 teams with 20+ matches:

| | rating sd | best − worst | in scale units | implied odds, best vs worst |
| --- | --- | --- | --- | --- |
| Match Elo (scale 400) | 76 | 285 | 0.71 | 83.8% per **match** |
| Map Elo (scale 300) | 40 | 150 | 0.50 | 76.0% per **map** → 85.5% in a Bo3, 90.7% in a Bo5 |
| Map Glicko (scale 300) | 24 | 102 | 0.34 | 68.7% per map → 76.7% in a Bo3 |

The two models end up in almost the same place. The match-level Elo said the
best team beats the worst tier-1 team 84% of the time; the map model says 76%
per map, which composes to 85% over a Bo3. **The composition argument was
right, but the per-map edge it had to work with turned out to be
correspondingly smaller** — so the gain is precision, not reach.

That reframes the problem. The ceiling was not an artefact of rating the wrong
unit. It is what *results-only* rating of this circuit measures: between the
best and the worst tier-1 roster there really is only about a 76% per-map edge,
and almost every actual pairing is much closer than best-vs-worst. For the model
to price a match at 93% it would have to know something that is not in the
results — and the obvious candidates are exactly what the model cannot see:

- **Who is playing.** Stand-ins, a benched star, a roster that changed four of
  five players in the off-season. A 93% line is very often a full roster against
  a depleted one, and the rating is attached to the team id either way.
- **Recent form inside the stage**, at a finer grain than a rating that updates
  2.5 times per match can track.
- **Stakes and context.** A dead rubber, a team already qualified, a patch that
  broke a comp. Bookmakers price these; results do not report them.

Glicko's row says something further: when uncertainty is modelled honestly, the
spread *shrinks*. The cautious model is not worse at log loss, which means much
of the apparent spread in an Elo table is estimation noise rather than real
strength. That is a useful warning for the Pick'ems simulator — simulating a
bracket from Elo's point estimates will overstate how predictable the tournament
is.

## The things that did not work, and why that is informative

Both were tried on the validation window first and then confirmed on the
held-out window, so these are not conclusions drawn from one run:

| variant | validation log loss | held-out log loss |
| --- | --- | --- |
| map Elo, one rating per team | 0.6611 | **0.6576** |
| \+ per-map offsets (`--team-map-k 5`) | 0.6610 | 0.6577 |
| \+ offsets and veto-aware composition (`--veto`) | 0.6612 | 0.6578 |
| \+ offsets, composed on the maps *actually played* | 0.6609 | 0.6579 |
| `--correlation 0.15` | 0.6613 | 0.6579 |
| `--correlation 0.5` | — | 0.6593 |

**Per-map team strength is not measurable here.** The fitted offsets are tiny:
the largest in the entire table is LEVIATÁN +9 on Split, against a 300-point
scale — a 1.7% swing in map win probability. Shrinkage is doing its job, and
what it is telling us is that a (team, map) cell holds too few results for an
offset to survive it. A team plays ~40 maps a season across 7+ maps, rosters
change, and the pool rotates; "strong on Lotus" may well be true, but it cannot
be *estimated* from this many results.

The clincher is the third row: composing the series from **the maps that were
actually played** — information a real forecast does not have, since the veto
happens minutes before the match — is worth 0.0002 on validation and nothing at
all on the held-out window. If knowing the maps for certain is worth nothing,
then modelling the veto better cannot be worth anything either. That closes off
a whole branch of work, which is the most useful thing a negative result can do.

**Maps compose as if independent.** `--correlation` only ever hurts, and it
hurts smoothly with size. Within the resolution of this data, "win the next map"
is as independent of "lost the last one" as the arithmetic assumes.

## Current strength table

Map Elo, end of the 2026 season (`valpred ratings --model map-elo --top 10`),
with the per-map offsets that `--team-map-k 5` fits shown for the top few:

| # | team | rating | matches | maps | strongest maps | weakest maps |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | LOUD | 1595 | 95 | 252 | Summit +8, Sunset +6, Abyss +3 | Bind −1, Ascent −2 |
| 2 | 100 Thieves | 1587 | 90 | 222 | Haven +3, Ascent +3, Summit +2 | Pearl −1, Lotus −2 |
| 3 | LEVIATÁN | 1581 | 98 | 256 | Split +9, Ascent +4, Haven +3 | Breeze −3, Summit −5 |
| 4 | Team Vitality | 1573 | 91 | 233 | Lotus +5, Breeze +2, Pearl +2 | Sunset −2, Haven −5 |
| 5 | G2 Esports | 1565 | 114 | 294 | Lotus +4, Sunset +3, Pearl +2 | Summit −1, Haven −3 |
| 6 | NRG | 1563 | 102 | 261 | Lotus +4, Summit +4, Breeze +3 | Abyss −4, Sunset −4 |

Read the offset column as "noise that shrinkage has mostly squeezed out", not as
a scouting report: ±9 points on a 300-point scale is under 2% of map win
probability.

A worked example of the composition, which is the mechanism in one screen:

```
$ valpred predict --model map-elo "G2 Esports" "Sentinels" --best-of 3
# (JSON, abbreviated)
  G2 1565 (114 matches, 294 maps)  vs  Sentinels 1476 (92 matches, 237 maps)
  p_team_a_wins_one_map  0.665
  bo1                    0.665
  bo3                    0.738   <- the headline for --best-of 3
  bo5                    0.787
```

An 89-point rating gap is a 66% map edge, which the Bo3 format turns into 74%
and a Bo5 into 79%. That is the series acting as a noise filter, and it is also
why upsets are more likely in a Bo1 group stage than in a Bo5 final — useful to
keep in mind when the Pick'ems sheet asks about both.

## What to try next, in the order these results suggest

1. ~~**Roster information.**~~ **Done, and the answer is a qualified no** —
   see [results-rosters.md](results-rosters.md). The lineups were scraped and
   `--model player-elo` rates the five players rather than the badge. It did
   reach 90%+ honestly: the top-end forecast moved from 88.5% to 90.3% and the
   rating spread from 150 to 190 points, so the ceiling diagnosed below was not
   fixed. But the held-out log loss improved by only 0.0013, inside the noise,
   because tier-1 teams field the same five in 88% of their matches. The gain is
   eleven times larger on the matches played after three or more roster changes,
   and those are 2.7% of the window.
2. **The tournament simulator.** Now the clear front-runner, with four rating
   systems landing inside 0.005 of each other. It needs no further match-model
   accuracy to be
   worth building, and Glicko's narrower spread is a warning it should heed:
   propagate uncertainty rather than simulating from point estimates. A Pick'ems
   sheet asks "who reaches playoffs", and a 61.5%-accurate match model is
   already enough to answer that better than intuition.
3. **A patch-aware or stage-aware time decay.** Ratings currently decay only by
   the Elo update itself plus a season-break regression. Weighting recent maps
   more heavily inside a stage is cheap to try and is the one knob the tuning
   grid has not already flattened.
4. **Leave map pools alone** until there is a reason to believe the sample size
   changed. The played-maps upper bound says there is nothing there to find.
