# Rating the players, not the badge — explained

The two models before this one rated **teams**. The match-level Elo
([modelling.md](modelling.md)) rated them on who won the series; the map-level
one ([map-modelling.md](map-modelling.md)) rated them on individual maps and
composed the series back together. The second was a real improvement, and a
tiny one: 0.0035 of log loss.

The post-mortem of that result is the reason this document exists, so it is
worth restating. The map model did not fail to close the gap to the bookmakers
because the machinery was wrong. It failed because **there was less to win than
the previous write-up assumed**. Across the 46 teams with 20+ matches, the whole
span of the rating table is worth about 85% for the best team against the worst
over a Bo3. The market routinely prices a clear favourite at 93%. Those two
numbers cannot be reconciled by a better estimator: rating this circuit *on
results alone* measures a genuinely small spread, and ~85% is close to the
ceiling of that approach. The market's extra confidence must come from
information that is not in the results.

The obvious candidate is **who is actually playing**.

---

## 1. The thing a team rating cannot see

A Valorant team is two things at once: a roster of five players and a brand.
The brand is stable — "Sentinels" is the same row in the database in 2023 and
2026 — and the roster is not. Over a season:

- a star is benched, or sits out with a visa problem, and an academy player
  stands in;
- a mid-season signing changes one of the five;
- an off-season rebuild changes four of five and keeps the name and the logo.

A rating attached to the team id treats all of that as the same team. It
therefore carries a strength that was earned by players who are no longer in
the server, and it has to *re-learn* the roster change from results — which
takes a month of play the team may not have before the match you are trying to
forecast.

A human handicapper does not have this problem, because the first thing they
read is the lineup. The model could not, because the lineups were never
scraped. They are now, and they cost **nothing extra** to collect: the player
scoreboards are on the same match pages the pipeline already downloads for the
map scores. Five players per team per match, plus every player's agent and
statistics per map.

## 2. Player ratings: the same Elo, one level down

The idea is a one-line change to what a rating is attached to:

> A team's strength on a map is the **mean rating of the five players in its
> lineup**.

And the update is the same Elo update, applied to ten players instead of two
teams. After a map, the forecast error moves everyone: the five winners up, the
five losers down, by `player_k × error` each.

```
strength(team) = mean(rating[p] for p in lineup)
expected       = 1 / (1 + 10 ** ((strength_B − strength_A) / scale))
error          = actual − expected
rating[p]     += ±player_k · error        for each of the ten players
```

Why this is not just a more complicated way of writing the same model:
**ratings become portable**. When a player transfers, his rating goes with him.
The receiving team is stronger, and the team he left is weaker, *before either
of them plays a single match*. No team-level rating can do that — it has no
mechanism for "these three results belong to a roster that no longer exists".

It is also the standard answer to this shape of problem outside esports. The
same structure, "the strength of a unit is the sum of the strengths of its
parts, fitted from unit-level results", is what plus-minus ratings do in
basketball, what adjusted plus-minus and RAPM do with regularisation on top,
and what pairwise rating systems for team games generally reduce to.

### The blend, which is the actual experiment

Setting a team's strength entirely from its five players throws something away:
everything about a team that is *not* the sum of its players. Coaching, the
practice regime, the analyst, how long the five of them have played together,
how they handle a comeback. That is real, and it attaches to the organisation,
not to any individual.

So the model does not choose. `player_weight` (call it λ) is the share of
strength taken from the lineup:

```
strength = λ · mean(lineup ratings) + (1 − λ) · team rating
```

- **λ = 0** — the team rating alone. This *is* the map-level rater, which is
  what makes the comparison a controlled one; there is a test that asserts the
  two produce identical forecasts and identical ratings.
- **λ = 1** — the players alone; the team id is ignored entirely.
- **in between** — a blend, and the interesting case.

Fitting λ on a validation window is therefore a measurement, not just tuning:
*how much of a Valorant team's strength travels with its five players, and how
much stays with the organisation?* Both answers are informative, and a λ that
comes out at 0 is a clean negative result worth having.

### Shrinkage: claiming less about players you have barely seen

A player with three maps played has a rating that is mostly its starting value
plus noise, and averaging five noisy ratings does not make them less noisy — a
debuting stand-in who happened to have one good game would make his team a
favourite. So each rating is pulled back toward the starting value in
proportion to how little has been seen of that player:

```
effective = initial + n/(n + prior) · (rating − initial)
```

with `n` the player's maps played and `prior` = `player_prior_maps`. With
`prior = 20`, a player with 20 maps gets half of his rating movement believed,
one with 60 maps gets three quarters, and a debutant gets none of it — his team
is dragged toward *average*, which is the honest statement about someone you
have never seen.

This is the same device used three times in this project now, which is worth
noticing because it is one of the most generally useful ideas in applied
statistics: the per-map team offsets shrink toward zero
([map-modelling.md](map-modelling.md)), Glicko's RD does the same job by
carrying an explicit uncertainty, and here the player ratings shrink toward the
mean. All three are the same instinct — **regularisation** — which in
regression is a ridge penalty, in Bayesian terms is a prior, and in plain
English is: *don't make a big claim on a small sample.*

## 3. Roster continuity: a rating can be stale

Player ratings handle a roster change implicitly — new players sit near average,
so a rebuilt lineup is rated near average. `continuity_shrink` is the explicit
version of the same idea, applied to the **team** component:

```
continuity = |today's lineup ∩ previous lineup| / 5
stale      = continuity_shrink · (1 − continuity)
team rating ← 1500 + (1 − stale) · (team rating − 1500)
```

A team that kept all five keeps its rating. A team that changed four of five
keeps only a fifth of its edge over average, because four fifths of the
evidence behind that edge is about players who are not playing. It is the same
move as `season_regression`, which already pulls every rating toward the mean
at a season break for exactly this reason — this one just reacts to the roster
change when it happens instead of waiting for January.

## 4. Performance, not just the result

The scoreboards carry more than names. vlr publishes a composite per-player
score, **Rating 2.0**, on every map. Averaged over a team's five players it
measures *how* a map went rather than who won it: a 13-11 won while being
out-fragged is weaker evidence of strength than a 13-11 won on top.

`perf_weight` mixes that into the target the ratings chase, alongside the win
and the round share:

```
target = (1 − margin − perf) · won
       + margin              · round share
       + perf                · squashed(mean rating gap)
```

The gap is squashed through `tanh` because it is unbounded and a blow-out
should not be able to push the target past certainty.

The reason to expect something here is empirical: round margin was the single
largest improvement in the whole project so far (~0.06 of log loss, far more
than the entire map-versus-match change). The pattern that keeps paying is
**finer-grained evidence about each result**, not more machinery wrapped around
the same evidence. Player ratings per map are the next step down that road.

## 5. What a forecast is allowed to know

This matters more here than anywhere else in the project, and it is easy to get
wrong in a way that quietly invalidates the numbers.

A lineup is known **on the day**: teams announce it, and vlr prints it. It is
*not* known when a Pick'ems bracket is filled in weeks before the event. So
there are two honest versions of this model, and the project reports both:

| | What it reads | When you could use it |
| --- | --- | --- |
| `use_known_lineup=False` (default) | the team's **last seen** lineup | before the tournament — the usable model |
| `use_known_lineup=True` | the lineup **actually fielded** | on the day, once the roster is posted |

Neither leaks a result: both only ever read ratings built from earlier matches.
The difference between them is itself the measurement this whole piece of work
was commissioned to make — **what is knowing who is playing worth?** If the
second is much better than the first, lineup news is where the market's
confidence comes from, and the practical advice is to fill brackets late.

This is the same discipline as `--use-played-maps` in the map model, which
composes the series from the maps that were really played. That is not
available before the veto, so it was reported as an information upper bound and
never as the headline. Same here.

Note what this means for `continuity_shrink`: with the default, no-lineup-news
setting, the forecast lineup *is* the last seen lineup, so continuity is always
1 and the knob does nothing. That is the correct behaviour rather than a bug —
with no news about the roster there is nothing to discount.

## 6. Before any of this: is there churn to find?

Every one of these mechanisms depends on an empirical fact that has to be
checked first, not assumed: **do tier-1 rosters actually change?** If a team
fields the same five all season, the lineup carries no information its team
rating does not already have, and all four ideas above are dead for a reason
that has nothing to do with the model.

So `valpred churn` answers that question directly, from the data, before
anything is fitted:

```bash
valpred churn            # how often a lineup changes, and who moved teams
```

It reports how many consecutive match pairs kept all five players, the mean
continuity, the distribution of changed slots, and which players appear for
more than one team inside the window. The numbers are in
[results-rosters.md](results-rosters.md), and they are the first thing to read
there, because they bound everything that follows.

## 7. Using it

```bash
# descriptive first: is there any churn to exploit?
valpred churn

# the roster-aware rater, with the knobs fitted on validation
valpred ratings  --model player-elo --top 15     # also prints a player table
valpred backtest --model player-elo --eval-from 2025-01-01

# every model head to head on exactly the same matches
valpred compare --eval-from 2025-01-01

# what is knowing today's lineup worth?
valpred backtest --model player-elo --use-known-lineup --eval-from 2025-01-01

# fit the blend yourself, on a window that ends before the test window
valpred tune --model roster-elo --eval-from 2023-07-01 --eval-to 2025-01-01
```

The models are `roster-elo` (the machinery, roster parts off by default — the
map rater) and `player-elo` (the same machinery with the roster parts on).
Both satisfy the same `SeriesModel` protocol as the three before them, so they
drop into the same walk-forward loop and the same head-to-head comparison
without any special casing.

What the numbers came out as, and what that implies for the next piece of work,
is in [results-rosters.md](results-rosters.md).
