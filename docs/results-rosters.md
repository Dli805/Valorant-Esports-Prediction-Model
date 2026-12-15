# Rating players instead of teams — what it actually did

The concepts are in [roster-modelling.md](roster-modelling.md). This is the
measurement, and the short version is:

> Rating the five players instead of the badge does **exactly what the theory
> said it would** — it widens the measured spread between teams and pushes the
> model's top-end confidence from 88.5% to 90.3%, toward the market's 92.9%.
> It also improves the held-out log loss by only 0.0013, which is **not
> distinguishable from zero** on 1,033 matches. The advantage is concentrated
> precisely where the mechanism predicts (matches played after a roster
> change), grows with how many players changed, and is worth almost nothing on
> average because tier-1 teams keep the same five in 88% of their matches.

That is a negative result for the *forecast* and a positive one for the
*diagnosis*, and the second is what redirects the next piece of work.

---

## 1. The data: rosters were free

The player scoreboards sit on the match pages the pipeline already downloads,
so the lineups cost **no extra requests**. The re-scrape that produced this
database is the same one as PR #5 — three season windows at 1.8 s, merged —
and it reproduced the previous match and map counts exactly, which is the check
that nothing about the scraper changed except what it now keeps:

| | matches | maps | odds | player rows | players |
| --- | --- | --- | --- | --- | --- |
| database, tier-1 2022-2026 | 2,294 | 5,747 | 2,970 | **80,344** | **1,181** |

Nothing failed: 2,294 matches stored from 2,451 downloads (602 + 590 + 1,259)
in ~55 minutes of wall clock across three processes.

**Lineup coverage is 100%** — every match in the fitted training set
(1,960 contests after the tier-1 and season cuts) has five named players per
side, in every season from 2022 to 2026. That is unusually clean for scraped
data and it means no model below is fitted on a subset.

A sanity check on the parse: 3,846 of 3,919 lineups are exactly five players.
The 65 with six are mid-series substitutions (both players appear on the
combined tab), and a handful with fewer are forfeits.

## 2. First: is there any churn to exploit?

This has to be answered before fitting anything, because every mechanism in the
model depends on it. `valpred churn`, over 3,783 consecutive match pairs:

| change between a team's consecutive matches | pairs | share |
| --- | --- | --- |
| all five the same | 3,326 | **87.9%** |
| 1 new player | 291 | 7.7% |
| 2 new | 92 | 2.4% |
| 3 new | 47 | 1.2% |
| 4 new | 14 | 0.4% |
| all five new | 13 | 0.3% |
| mean continuity | | **0.962** |

And across the window, **257 of 888 players (29%) appear for more than one
team** — the transfer market is busy even if any individual week is quiet. The
most-travelled player in the window played for six organisations.

So the answer is: *there is churn, but it is rare per match.* Keep that 88%
in mind; it turns out to be the whole story.

## 3. Tuning, on a window that ends before the test

Grid-searched by walk-forward log loss on **2023-07 → 2025-01** (438 matches),
which ends before every number in §4. The team-level knobs were left at map
Elo's tuned values so that the only difference from the baseline is the roster.

`player_weight` is the measurement the model exists to make — the share of a
team's strength taken from the mean rating of its five players:

| `player_weight` | 0.0 | 0.2 | 0.4 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| validation log loss | 0.6611 | 0.6602 | 0.6594 | 0.6588 | 0.6586 | 0.6585 | **0.6583** | 0.6583 |

Monotone from "team only" to "players only". Nothing in the middle beats the
ends, so there is no evidence here for the "organisation adds something the
five players do not" story — the tuned default is 0.9, chosen on log loss with
the tie to 1.0 broken on accuracy. The rest of the fitted settings:

| knob | fitted | note |
| --- | --- | --- |
| `player_k` | 32 | plateau over 24-40; higher than the team `k` of 20 |
| `player_prior_maps` | 20 | shrinkage; 5 and 40 both slightly worse |
| `player_season_regression` | 0.25 | **half the team's 0.5**, as predicted: the off-season shuffles units, not individuals |
| `perf_weight` | **0** | every non-zero value was worse |
| `continuity_shrink` | **0** | no effect without lineup news, and harmful with it |

Two of those are negative results worth stating plainly:

- **vlr's Rating 2.0 did not help.** Mixing the mean per-player rating gap into
  the learning target was the idea with the best prior — round margin had been
  the biggest single win of the project — and it cost between 0.001 and 0.003
  at every weight tried. The likely reason is that the round score already
  carries most of what "how the map went" means, and Rating 2.0 adds the
  individual-attribution noise on top without adding information about the
  team. Worth knowing before anyone reaches for ACS-based features again.
- **`continuity_shrink` is structurally inert.** With the default forecast
  (from the last seen lineup) continuity is 1 by construction, so the knob
  cannot do anything; with today's lineup known it only ever hurt. Discounting
  a stale team rating is redundant once the players are rated, because an
  unrated newcomer already pulls the lineup mean toward average.

## 4. Held out: 2025-01 → 2026-11, 1,033 matches

Every model walks the same contests in the same order and is scored on exactly
the matches all of them priced.

| model | log loss | Brier | accuracy | mean forecast |
| --- | --- | --- | --- | --- |
| Always 50% | 0.6931 | 0.2500 | — | 0.500 |
| Match Elo (PR #4) | 0.6611 | 0.2345 | 60.7% | 0.513 |
| Map Elo (PR #5) | 0.6576 | 0.2329 | 61.5% | 0.514 |
| Map Glicko (PR #5) | 0.6580 | 0.2329 | 60.5% | 0.512 |
| Roster Elo, roster parts off | 0.6576 | 0.2329 | 61.5% | 0.514 |
| **Player Elo** | **0.6562** | **0.2323** | 61.5% | 0.517 |
| Player Elo, today's lineup known | 0.6558 | 0.2320 | 61.5% | 0.516 |
| Market (5% margin assumed) | 0.6155 | 0.2142 | 64.8% | 0.569 |
| Market (no margin removed) | 0.5674 | 0.1937 | 68.5% | 0.597 |

The fifth row is the control: with `player_weight` and `perf_weight` at zero
the new model reproduces map Elo to four decimals, which is what makes the
sixth row a comparison of one thing. (A unit test asserts the two agree
exactly, forecast by forecast and rating by rating.)

Per season: 0.6426 vs map Elo's 0.6440 in 2025, 0.6679 vs 0.6692 in 2026 — the
same small gain in both halves.

### Is the gain real? No.

Paired per-match differences in log loss, 4,000 bootstrap resamples:

| comparison | mean | t | 95% CI | better on |
| --- | --- | --- | --- | --- |
| player Elo − map Elo | −0.0013 | −0.65 | [−0.0053, +0.0027] | 56.7% |
| player Elo − match Elo | −0.0049 | −1.70 | [−0.0103, +0.0009] | 58.2% |
| players only (λ=1) − map Elo | −0.0012 | −0.54 | [−0.0056, +0.0033] | 56.6% |
| today's lineup known − player Elo | −0.0004 | −0.47 | [−0.0023, +0.0013] | 8.2% |

Every interval contains zero. Compare PR #5, where map Elo − match Elo was
−0.0035 with a CI of [−0.0065, −0.0004] and *did* clear zero: this change is
about a third of that size, and the honest statement is that on a season and a
half of tier-1 play it cannot be distinguished from noise.

The last row is worth reading carefully. "Better on 8.2% of matches" is not a
failure, it is arithmetic: on the 88% of matches where today's lineup *is* the
last seen lineup the two models emit identical forecasts, so neither is
"better". Among the matches where they differ, knowing the lineup wins — see
below.

## 5. Where the roster model does win

The mechanism makes a specific, testable prediction: the advantage should be
concentrated on matches played after a roster change, and should grow with how
many players changed. It does.

| held-out subset | n | map Elo | player Elo | today's lineup known | player Elo − map Elo |
| --- | --- | --- | --- | --- | --- |
| all | 1,033 | 0.6576 | 0.6562 | 0.6558 | −0.0013 [−0.0054, +0.0028] |
| roster unchanged | 847 | 0.6547 | 0.6536 | 0.6536 | −0.0011 |
| 1+ new player | 186 | 0.6709 | 0.6684 | 0.6661 | −0.0024 |
| 2+ new | 69 | 0.6641 | 0.6588 | 0.6532 | −0.0053 |
| **3+ new** | **28** | **0.6603** | **0.6456** | **0.6345** | **−0.0148** |

A clean dose-response curve, which is the strongest kind of evidence that a
mechanism is doing what you think rather than fitting noise: eleven times the
effect where four fifths of the mechanism applies, and the "lineup known"
column pulls further ahead at every step, exactly as it should.

And then the reason it does not matter: **28 matches.** Teams with three or more
new players account for 2.7% of the held-out window. A 0.015 improvement on
2.7% of matches is 0.0004 of the overall average — which is what the headline
number says. The signal is real; the circuit does not serve it often enough.

## 6. The resolution finding, revisited

PR #5's conclusion was that results-only rating of this circuit measures a
genuinely small spread, so ~85% was near its ceiling, and that the market's 93%
had to come from information outside the results. Player ratings test that
directly, and the answer is more interesting than yes or no.

**Rating players really does widen the spread.** Final fitted state:

| | teams/players | sd | span | best-vs-worst over a Bo3 |
| --- | --- | --- | --- | --- |
| map Elo, teams with 20+ matches | 46 | 39.9 | 150 pts | 85.5% |
| player Elo strength, same 46 teams | 46 | 47.1 | **190 pts** | **90.7%** |
| player ratings, 50+ maps | 299 | 56.0 | 279 pts | — |

And the forecasts follow:

| | median confidence | 90th pct | max | share above 80% | above 90% |
| --- | --- | --- | --- | --- | --- |
| map Elo | 0.581 | 0.699 | 0.885 | 1.7% | 0.0% |
| player Elo | 0.594 | 0.720 | **0.903** | 2.7% | 0.1% |
| market | 0.634 | 0.801 | 0.929 | 10.3% | 0.9% |

So the ceiling was not fixed at 85% after all — changing the unit of rating
from the team to the player lifted it to 90.7%, which is most of the way to the
market's 92.9%. Player Elo's calibration stands up where it matters, too: in
the 0.80-0.85 and 0.85-0.90 buckets it observed 88% and 100% against forecasts
of 82% and 87%, i.e. it is still slightly *under*-confident at the top end
rather than over-reaching.

The catch is that the extra spread does not convert into a better score. A
wider spread raises the loss on the favourites that lose by as much as it
lowers the loss on the favourites that win, and the net is the 0.0013 above.
Put another way: **the missing resolution was recoverable, but most of what
makes the market's extra confidence pay off still is not.** The remaining gap
is 0.040 of log loss, and the blend confirms nothing has changed about who
knows what:

| weight on model | 0% (market) | 25% | 50% | 75% | 100% |
| --- | --- | --- | --- | --- | --- |
| player Elo blended with market | 0.6155 | 0.6220 | 0.6309 | 0.6421 | 0.6554 |

Monotone, so the best mix is still 100% market: the model carries no
information the market lacks. Same caveat as always on the market's absolute
figures — vlr publishes one side per bookmaker and on ~99% of matches it is the
winner's, so these are scores on the priced team's known result, not a two-way
market. The comparison stays fair match-for-match because the model is scored
on the same side of the same match.

## 7. Face validity: the player table

Log loss is not the only test of a rating. Fitted over the whole window, the
top of the player table (60+ maps, shrunk ratings — the numbers the model
actually uses):

| rank | player | rating | maps |
| --- | --- | --- | --- |
| 1 | Chronicle | 1687 | 326 |
| 2 | PatMen | 1670 | 153 |
| 3 | Cryocells | 1643 | 228 |
| 4 | aspas | 1642 | 301 |
| 5 | Darker | 1642 | 71 |
| 6 | Ethan | 1639 | 273 |
| 7 | bang | 1633 | 261 |
| 8 | Neon | 1627 | 74 |
| 9 | Asuna | 1627 | 222 |
| 10 | LewN | 1625 | 110 |

Nobody told the model who the stars are; it has never seen a name, only player
ids attached to map results. Getting Chronicle, aspas, nAts, Cryocells and
Ethan into the top dozen out of 1,181 players is a genuine check that the
latent variable it fitted is "how good is this player", and the reason to trust
the mechanism even though the forecast barely moved.

## 8. What this means for the next piece of work

Three things are now established, and they point the same way.

1. **Results-only rating is finished as a source of gains.** Four models —
   match Elo, map Elo, map Glicko, player Elo — land between 0.6562 and 0.6611,
   a range of 0.005, while the market is 0.040 better. Changing the unit of
   observation (match → map → player) bought resolution and almost no accuracy.
   A fifth rating system is not where the next 0.04 is.
2. **The information bottleneck is not the roster either.** This work was
   commissioned on the theory that the market's confidence came from knowing
   who was playing. It demonstrably does not, at least not mostly: knowing
   today's lineup is worth 0.0004 overall, because the lineup is almost always
   the one you would have guessed.
3. **What is left is the things no results table contains.** Form and travel
   (a team at its fourth event in six weeks), stakes (a dead rubber against an
   elimination match), patch and meta timing, and the market's own structure.
   The one lever this project has not pulled at all is **the strength of
   schedule and the structure of the bracket**: the next practical step is less
   likely to be another rating and more likely to be a bracket simulator that
   propagates rating *uncertainty* through a tournament — which is, after all,
   what a Pick'ems entry actually asks for, and where Glicko's finding (much of
   an Elo table's spread is estimation noise) pays off directly.

## 9. Reproducing this

```bash
# the database, three windows in parallel, then merged (~45 min)
valpred --db data/y2022.sqlite --delay 1.8 backfill --pages 62 --min-year 2022 --max-year 2023 \
  --name-filter 'VCT [0-9]{4}|Champions Tour [0-9]{4}|Valorant Masters\b|Valorant Champions [0-9]{4}|LOCK//IN' \
  --exclude-name 'Game Changers'   # and the same for 2024 / 2025-2026
valpred merge data/y2022.sqlite data/y2024.sqlite data/y2025.sqlite

valpred churn                                        # §2
valpred tune --model roster-elo --eval-from 2023-07-01 --eval-to 2025-01-01   # §3
valpred compare --eval-from 2025-01-01               # §4
valpred ratings --model player-elo --min-player-maps 60   # §7
valpred backtest --model player-elo --use-known-lineup --eval-from 2025-01-01 --calibration
```

The paired bootstrap and the subset table in §5 are a short script over
`walk_forward`, not a CLI command — the per-match predictions it needs come out
of `valpred backtest --out-csv`.
