# Map-level ratings, explained

The first model ([modelling.md](modelling.md)) rated whole matches and came out
*honest but timid*: well calibrated, clearly better than a coin flip, but it
almost never went past 85% confidence while the bookmakers price a clear
favourite at 93%. That is a **resolution** problem — the model could not tell
teams apart sharply enough — and resolution comes from observations.

This is the fix. It rates teams on individual **maps** instead of matches, and
then composes the map probabilities back into a match probability. Nothing new
was scraped: the map rows were already in the database.

---

## 1. Why maps are the better unit

A tier-1 season is about 600 matches. Those matches contain about 1,400 maps,
because a Bo3 is at least two maps and often three. So:

- **2.3× the observations.** Every rating system is an estimator, and an
  estimator's precision grows with the number of observations. The match model
  was trying to separate ~90 teams using ~600 results a season.
- **Finer-grained evidence.** To the match model, a 2-0 and a 2-1 were nearly
  the same thing. To a map model they are two wins versus two wins and a loss,
  and with `--round-margin-weight` a 13-3 inside a map is stronger evidence
  than a 13-11.
- **Per-map strength exists.** Teams practise a subset of the active pool, and
  the veto exists so they can steer toward it. "Strong on Lotus, weak on
  Icebox" is a real thing about a roster that a single rating cannot express.

## 2. Why composing maps makes the model more confident

This is the mechanism that fixes the timidity, and it is worth being precise
about because it is not obvious.

Suppose the model thinks a team wins any single map with probability `p = 0.65`.
A Bo3 asks it to win two maps before the opponent does:

```
p_series = p² + 2·p²·(1−p) = p²·(3 − 2p) = 0.72
```

A Bo5 turns the same 0.65 into 0.77. **The series format is a noise filter.** It
converts a modest per-map edge into a larger per-match edge — which is exactly
what the real tournament does, and why finals are played as Bo5.

So a map rater does not have to believe any team is overwhelming on a single
map to produce a 90% match favourite: a 0.78 per-map edge is a 0.90 Bo3. The
match-level Elo could only reach 90% by learning a ~380-point rating gap, and
with 600 matches a season spread over 90 teams it never had the data to justify
one. Same probability model, far better resolution, because the information is
used where it is actually independent.

The general case, for maps whose probabilities differ, is a small dynamic
program over the series score (`series_probability` in `valpred.maprate`): put
all the probability mass on 0-0, split each live state by the next map's
probability, stop splitting a state once someone has the wins they need, and
add up the mass that ended on a winning score.

### The assumption, and the knob that relaxes it

Multiplying map probabilities together assumes the maps are **independent** —
that losing map 1 tells you nothing about map 2. That is not quite true. Teams
tilt, adapt, read each other's defaults, and a roster simply having a bad day is
having it on both maps. Correlated maps make a series *less* decisive than the
independent calculation says, because the favourite's edge gets fewer
independent chances to show up.

`--correlation` interpolates between the extremes:

| value | meaning |
| --- | --- |
| `0.0` | maps independent — the full composition above |
| `0.5` | halfway |
| `1.0` | maps perfectly correlated — whoever wins one wins them all, so the series probability equals the single-map probability |

It is a parameter, not a guess: `valpred tune` fits it on a validation window,
which is also a cheap empirical answer to "how independent are maps really?".

## 3. Per-map team strength, and why it needs shrinkage

`--team-map-k` turns on a second, much smaller rating per *(team, map)* pair: an
**offset** in rating points added to the team's global rating when that map is
played. A team with +40 on Ascent and −30 on Bind has a map pool, expressed in
the same units as everything else.

The danger is the sample size. There are ~7 active maps, a team plays maybe 40
maps a season, so a (team, map) cell holds a handful of results — and a rating
fitted on three results is mostly noise. Two guards:

- **A much smaller learning rate** than the global rating, so an offset needs
  many consistent results to grow.
- **`--team-map-decay`: shrinkage.** Every offset is pulled a little way back
  toward zero on each update. This is ridge regularisation in disguise: the
  model's default belief is "this team is as good here as anywhere", and the
  data has to keep arguing it out of that. An offset that stops being renewed
  fades away, which is also the right behaviour when a roster changes or the map
  pool rotates.

Offsets are regressed at season breaks too, along with the global ratings: last
season's Icebox mastery is weak evidence about this season's, since both the
pool and the roster moved.

### Which maps get played: the veto

Once the model has per-map opinions, *which* maps the series is composed of
matters. Three options, in increasing order of information:

1. **Pool average** (default) — every map of the series gets the average
   probability. Correct when the model has no per-map opinion.
2. **`--veto`** — team 1 picks the pool map where it is strongest, team 2 picks
   the one where team 1 is weakest, and the decider is the average of what is
   left. That is the veto's actual incentive applied to the model's own
   estimates. Which team picks first is a coin flip not recorded in the data, so
   the two sides are treated symmetrically.
3. **The maps actually played** — reported separately as an *information upper
   bound*, never as the headline. A Pick'ems bracket is filled in before the
   veto happens, so a model that needs the veto is answering an easier question
   than the one being asked.

The active pool is read off the recent data (the last few hundred maps seen)
rather than hardcoded, because Riot rotates maps every few months and a retired
map should stop being a candidate pick a few weeks after it leaves.

## 4. Glicko: a rating that knows how sure it is

Elo moves every rating by `K × error`, the same `K` for everyone. That is wrong
in both directions: a newcomer's 1500 is a placeholder that should move a long
way on new evidence, and a veteran's rating is hard-won and should not swing on
one bad day. Worse, Elo cannot *say* it is unsure — asked about a team it has
barely seen, it answers as confidently as about one it knows well.

Glicko carries two numbers per team: the rating `r` and a **rating deviation**
`RD`, the standard error of that rating. Three consequences:

1. **The learning rate becomes automatic.** The update step is proportional to
   the team's own uncertainty, so an unknown team moves far and a well-measured
   one barely budges. `K` stops being a knob and becomes something derived.
2. **Uncertainty enters the forecast.** The probability is computed through
   `g(RD)`, a factor below 1 that flattens the curve when either side is poorly
   measured, so a match between two unknowns is correctly pulled toward 50-50
   rather than reading a noisy rating gap literally. Log loss rewards that kind
   of honesty.
3. **Idleness is modelled.** `RD` grows with time off (`--rd-growth`, as a
   random walk, so four months adds about twice what one month does). For
   Valorant that is the right shape: the gap between stages is exactly where
   rosters change and drift.

Per map, with `q = ln(10)/scale`:

```
g(RD)  = 1 / sqrt(1 + 3q²RD²/π²)
E      = 1 / (1 + 10^(−g(RD_j)(r − r_j)/scale))
d²     = 1 / (q² g(RD_j)² E (1−E))
r'     = r + q/(1/RD² + 1/d²) · g(RD_j) · (s − E)
RD'    = sqrt(1 / (1/RD² + 1/d²))
```

`s − E` is the same forecast error Elo uses, so **Glicko is Elo with a learning
rate that knows how much it already knows**. `RD` only shrinks on a result and
only grows with time: information accumulates, then goes stale.

This is Glicko-1, updated once per map (the standard online approximation of
Glickman's rating periods). Glicko-2 adds a volatility parameter — how *erratic*
a team is, as opposed to how little we have seen of it — which needs an
iterative solve and more games per competitor than this circuit plays.

## 5. What is scored, and how the comparison is kept fair

All three models — match Elo, map Elo, map Glicko — implement the same tiny
interface (`SeriesModel`: forecast a series, learn a series, say how many
matches it has seen of a team), so the same walk-forward loop drives them. They
see the same matches in the same order, and `valpred compare` scores them on the
**common subset** every model priced, so a difference in log loss is a
difference between the models rather than between the matches each happened to
cover.

The market comparison is unchanged and still one-sided: vlr publishes one
team's price per bookmaker, so the market can be scored on the priced team's
known result but cannot price a future match. See
[modelling.md §4](modelling.md).

## 6. The commands

```bash
# map-level ratings, with each team's map pool
valpred ratings --model map-elo --team-map-k 3 --top 20

# all three models plus the market, on the same matches
valpred compare --eval-from 2025-01-01 --calibration

# one model's backtest in full
valpred backtest --model map-elo --eval-from 2025-01-01 --calibration --by-season

# fit the knobs on a validation window that ends before the test window
valpred tune --model map-elo --eval-from 2023-07-01 --eval-to 2025-01-01

# one match-up: per-map, then composed into Bo1 / Bo3 / Bo5
valpred predict --model map-elo "G2 Esports" "Sentinels" --best-of 5
```

`--model map-elo` is the default everywhere. The numbers these produced are in
[results-maps.md](results-maps.md), and the follow-up those numbers pointed to
— rating the five players instead of the team — is in
[roster-modelling.md](roster-modelling.md).
