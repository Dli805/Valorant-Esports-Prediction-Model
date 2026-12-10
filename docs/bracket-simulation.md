# Bracket simulation — turning match probabilities into tournament odds

Everything in the project before this answered one question: *given these two
teams, who wins the series?* A Pick'ems asks a different one — *who wins the
event, who makes playoffs, who finishes top four?* — and there is no formula
that converts the first answer into the second. This document is about the
machinery that does convert it, and about the one modelling decision inside it
that genuinely changes the answer.

If you want the numbers instead of the ideas, they are in
[`results-brackets.md`](results-brackets.md).

---

## 1. Why a tournament is not just a lot of matches

A team with a 70% chance against anybody in the field still has only about a
12% chance of winning six series in a row. A team that merely has to survive a
four-team group does much better than its match probabilities suggest, because
the format gives it two chances rather than one. Neither of those numbers is
readable off a rating table; both depend on the bracket.

So the answer has to be computed by brute force: play the tournament thousands
of times and count how often each team ends where. That is a **Monte Carlo
simulation**. The only reason it is respectable rather than lazy is that the
thing being counted is exactly the thing being asked. There is no approximation
in "we played it 20,000 times and this team won 3,412 of them" beyond the noise
of 20,000 samples, which is about ±0.3 percentage points.

**Concept: Monte Carlo.** When a quantity is defined as an average over a
complicated process, you can either do the integral or run the process a lot
and take the average. Running it is usually easier to get right, and the error
falls as `1/sqrt(runs)` — so ten times more runs is about three times more
precision. The cost is time, which is why the number of runs is a flag.

---

## 2. Representing a format: a graph of slots

The obvious way to code a bracket is a loop — take eight teams, pair them up,
play, keep the winners, repeat. That works for single elimination and nothing
else. A double-elimination bracket sends *losers* somewhere. A GSL group sends
the loser of the winners' match into a decider. A playoff bracket's entrants
are the standings of a group stage that has not been played yet.

So `valpred/tournament.py` represents a format as a small **directed acyclic
graph**. A fixture's two sides are not teams but *slots*, which say where the
team will come from:

| Slot | Means |
| --- | --- |
| `Entrant(team)` | this team, in the draw from the start |
| `WinnerOf("qf1")` | whoever wins the fixture keyed `qf1` |
| `LoserOf("qf1")` | whoever loses it |
| `Placed("group-a", 2)` | the runner-up of the stage named `group-a` |

Playing the event is then one pass in topological order: resolve each fixture's
two slots, flip the biased coin, record the result. There is no
format-specific control flow anywhere, and a new format is a new set of
fixtures rather than new code.

`LoserOf` is the piece that earns its keep. It is the whole reason a double
bracket is expressible: in a double-elimination event, what happens to you
after a defeat is part of the format, not the end of your tournament.

### The two kinds of stage

Not every format is a tree.

- A **`Bracket`** is a list of fixtures whose slots refer to each other.
  Elimination brackets and GSL groups are both this.
- A **`Table`** plays a set of fixtures and then *sorts* the teams by record.
  Round-robin is this with a fixed fixture list. Swiss is this with fixtures
  generated as it goes, because who you play in round three depends on whether
  you are 2-0 or 0-2.

Both hand standings to the outside, so `Placed` can read either.

### How a finish is decided, without knowing the format

A bracket's finishing order is not written down anywhere; it is implied. The
rule used here is **reverse order of elimination**: your event ends at your last
series, and if you lost it, that is where you went out. Teams eliminated later
finish higher; the one team whose last series was a win is the champion; and
teams knocked out in the *same round with the same record* genuinely **tie**.

That last point is a deliberate refusal to invent precision. A
double-elimination bracket does not rank its two lower-round-two losers — they
finished 5th-6th and that is all the format says. The code reports a tie block,
and the scoring downstream handles it.

Two refinements make the rule exact. Among teams whose run ended on a win,
fewer defeats ranks higher, then more wins. That is what separates a GSL group's
winner (2-0, never eliminated) from the team that came second through the
decider (2-1, also never eliminated) — and it is why record comes before the
calendar in the sort.

This is why there is no per-format table of finishing positions in the
codebase. Single elimination, double elimination and a GSL group all fall out
of the same three lines, and so will whatever shape Riot runs next season.

---

## 3. Getting the format from the data instead of typing it in

To simulate an event you need its format, and the format is not a column in the
database. The tempting fix is a catalogue — a dict saying "Masters Madrid 2024
was eight teams, double elimination, Bo3 until the final". The problem with a
catalogue is that it is a hand-typed copy of something Riot changes every
season, it covers only the events somebody has entered, and nothing checks it.

`valpred/eventfmt.py` infers the format instead, from what the scrape already
has. vlr labels every match with the round it was played in:

```
Group Stage: Opening (A)
Group Stage: Winner's (C)
Playoffs: Upper Semifinals
Main Event: Lower Round 3
Swiss Stage: Round 2 (1-0)
```

The grammar is regular — `<phase>: <round>` with an optional `(group)` tag — so
the phase plus the group tag carves an event into stages.

### The trick that recovers the wiring

Here is the idea that makes this work without any knowledge of brackets.

Inside a bracket, who plays whom is fixed in advance by the structure — "the
winner of the first quarterfinal plays the winner of the second" — so the
*realised* bracket is a faithful picture of the structure. And the realised
bracket can be read straight off the results:

> For each team entering each match, look for that team's previous match in the
> same stage. If it **won** that match, this side of the fixture is
> `WinnerOf(previous)`. If it **lost**, this side is `LoserOf(previous)`. If
> there is no previous match, the team entered the stage here, so this side is
> `Entrant(team)`.

Three lines. No notion of "upper bracket" or "quarterfinal" anywhere, and it
reconstructs single elimination, double elimination, GSL groups, brackets with
byes, and formats nobody has written down. The round labels survive only as
labels — they make the output readable; they do not drive it.

**This trick does not work on a table stage**, and understanding why is the
point. A Swiss round-three pairing exists *because of* the results of rounds one
and two. Freezing it as a fixture would be hard-coding one particular history
and then simulating that history rather than the format. So table stages are
detected by their labels and rebuilt as a `Table`, whose pairings are generated
afresh in every run.

### Three smaller things the inference has to get right

**A Swiss record is not a group letter.** `Round 2 (1-0)` is vlr saying "this
round is for the teams that are 1-0", not "group 1-0". Stripping it is what
lets the round read as `Round 2` and so be recognised as a table at all — and
the presence of a record is itself the clearest sign of Swiss.

**One odd label must not flip a stage.** A league group stage is thirty-odd
`Week N` matches plus one `Seeding` tiebreaker. The table-or-tree decision is
therefore a vote by match, not by distinct label.

**Untagged groups are found from the pairings.** vlr sometimes runs two groups
of six and labels both `Group Stage: Week N` with no letter, which looks like
one twelve-team stage. The opponent graph gives it away: if nobody in one group
ever played anybody in the other, the graph has two **connected components**,
and those components *are* the groups. A union-find pass finds them exactly, for
free, and stops a pair of round-robins from being mistaken for a Swiss stage in
which half the pairings never happened.

### Group stage to playoffs: the one thing results cannot tell you

A playoff quarterfinal's two sides came out of the group stage, and the format
says *which group places* meet — "winner of group A plays runner-up of group B".
The database only records that two particular teams played. So the wiring is
recovered one level up: each playoff entrant is matched to the group it came
from and the place it finished in, turning `Entrant(team)` into
`Placed("group-b", 2)`.

That gives two modes, answering different questions:

- **`--draw full`** — simulate the whole event from the first group match, with
  the playoff bracket fed by *simulated* group standings. This is the Pick'ems
  question: you fill the bracket before anything is played.
- **`--draw observed`** — take each stage's entrants as the teams that really
  entered it. This answers "given the draw, was the model right about who
  wins?", which is the fair test of the match model on its own.

**A caveat worth stating.** In `full` mode the place-to-slot map is recovered
from one realisation, and the realised group places depend on tiebreaks. The
code breaks ties on map difference and then round difference — the real rules,
as far as the data supports them — which settles nearly every six-team
round-robin. Where it does not, a group place can be off by one, which shifts
which seed gets a bye. The *structure* (how many each group sends, where the
byes are, how long each series is) is right either way.

### What it refuses to guess

Inference that quietly invents structure is worse than no inference. So
showmatches and third-place playoffs are dropped, an event with no stages raises
rather than returning something that would simulate to nonsense, and an event
whose bracket cannot be played is skipped from the backtest with a note instead
of being patched up. A guess there would corrupt the scores silently.

---

## 4. The decision that actually changes the answer: sampling the ratings

Everything above is plumbing. This part is the modelling.

The straightforward way to run the simulation is: take the Elo table as it
stands, and in each run flip a coin per match at the probability those ratings
imply. That is wrong — invisibly at the level of one match, and substantially at
the level of a tournament.

A forecast carries two different kinds of uncertainty, and they behave
differently:

- **Aleatoric uncertainty** — the match is genuinely random. A 65% favourite
  loses 35% of the time and nothing you could learn would change that.
- **Epistemic uncertainty** — we are not sure what the ratings *are*. The model
  says a team is 1650; the truth might be 1600 or 1700 and the data so far
  cannot tell.

Flipping a coin per match represents the first and not the second. Over a
bracket, the difference is decisive, because **aleatoric noise averages out and
epistemic error does not**. If the model has overrated a team by 50 points, that
error is present in all six of its matches, identically. Independent coin flips
can never produce that: they treat the team's six matches as six unrelated
events when in truth they share one unknown.

So `valpred/simulate.py` samples. Before each simulated tournament it draws a
whole rating table — one rating per team, from that team's posterior — and then
plays the event out with *that* table. The matches inside a run are correlated
through the shared draw, which is the honest structure: the model's errors are
about teams, not about matches.

### This follows directly from what Glicko measured

PR #5 found that Glicko shrank the standard deviation of the rating table from
40 points to 24 at no cost in log loss. That is a measurement, and what it
measures is that **much of an Elo table's spread is estimation noise rather than
real difference in strength**. A simulation that treats the table as exact is
therefore simulating a league whose teams are further apart than the real one —
and a tournament simulation compounds that error six matches deep.

### Where the spread comes from, per model

| Model | Per-team standard deviation |
| --- | --- |
| `map-glicko` | its own rating deviation `rd`, inflated for time since the team last played. Nothing to invent — this is what Glicko is for. |
| Elo family | `--rating-sd`, scaled by experience as `sd * sqrt(ref_games / games)`, which is the shape a standard error has. The default of 30 comes from Glicko's own measurement on this data, not from a guess. |

One subtlety that is easy to get wrong: when the ratings are being drawn, the
per-match probability must be computed from the **sharp** rating — the plain
logistic of the sampled gap — and not from Glicko's uncertainty-aware one. Doing
both would count the same uncertainty twice, once by widening the per-match
probability and again by drawing the rating. So `SampledRating` deliberately
bypasses Glicko's `g(rd)` flattening, and there is a test that holds it to that.

### What sampling does to the answer

Two effects, and they pull in opposite directions.

**Per match, almost nothing happens.** Averaged over the draws, a single match's
probability barely moves — it is pulled very slightly toward 50%, because the
logistic curve is concave above 0.5. (That is Jensen's inequality; Glicko's
`g(rd)` factor is a closed-form version of the same correction.) Measured on
real ratings, the average shift is under one percentage point.

**Per tournament, a lot happens.** Two mechanisms compete:

1. *Correlation raises the tails.* "Wins six in a row" is now a product of six
   correlated probabilities, and `E[p^6] > E[p]^6`, so a correlated run is more
   likely to be swept than six independent ones at the same average. This pushes
   the favourite's title chance **up**.
2. *Noise erodes the gap.* When the posterior spread is comparable to the real
   spread of strengths, a drawn rating gap is mostly noise, so the favourite's
   edge in each match shrinks — and six matches compound that. This pushes the
   title chance **down**.

Which one wins is an empirical question about this circuit, not a matter of
taste, and that is what makes it worth measuring rather than arguing about. The
measurement is in [`results-brackets.md`](results-brackets.md). It is reported
as `--compare-sampling` on a single event and scored properly in the event
backtest, so the question "was propagating uncertainty the right call?" has a
number rather than an argument behind it.

---

## 5. Backtesting a finish distribution

`valpred/backtest.py` walks forward through matches and scores each forecast
against the result. That is the right test for a match. It is not the test for a
tournament: a model can be right about every match and wrong about the event,
because the bracket, the format, the shared-rating correlation and the tiebreaks
are all invisible to a match score.

So `valpred/eventbacktest.py` backtests the simulation, with the same
walk-forward discipline one level up:

1. Take a past event.
2. Fit the ratings on **every match played before that event started**, and
   nothing else.
3. Simulate the event with its real format.
4. Score the resulting distribution against what actually happened.

Step 2 is **stricter** than the match backtest's rule, and deliberately so. A
walk-forward match backtest lets the model learn match three of an event before
forecasting match four. Here it may not: a bracket forecast is made before the
event, so the ratings freeze at the first whistle and all sixty-odd matches are
forecast from that one state. Any weaker rule would be scoring a forecast nobody
could have made.

### Four scores, because "who wins" and "who finishes well" are different claims

**Champion log loss** — `-log P(the team that actually won)`. The outright
market's question. It is a multiclass log score, so the baseline to beat is
`log(n)` for *n* entrants: about 2.6 for a 14-team event, which is what "no
idea" costs.

**Champion Brier** — the multiclass version, `sum over teams (p - y)^2`.
Reported next to log loss because it is gentler about a confident miss, and with
only a few dozen events in the sample a single confident miss can dominate a log
score.

**Ranked probability score (RPS)** — the proper scoring rule for an *ordered*
outcome. Saying a team finishes 3rd when it finished 4th should cost less than
saying it finishes 12th, and a log score on the exact place cannot tell the
difference. RPS scores the *cumulative* distribution: the mean squared error of
"P(1st or better), P(2nd or better), …" against the step function the truth
makes, divided by `n-1` so events of different sizes are comparable. This is the
score closest to how a Pick'ems bracket is actually graded.

**Pooled markers** — "won the event", "reached the final", "top four",
"advanced from the first stage", each treated as an ordinary binary forecast and
pooled over every team of every event. This is where the statistical power is:
forty events give forty champion observations but several hundred team-event
rows. The calibration table on the pooled markers answers the question that
matters most for filling in a bracket: *of the teams the model gave a 20% chance
of making top four, did about 20% do it?*

A note on that calibration table: it is **not** folded onto the favourite's
side, the way the match backtest's table is. For a two-sided match, "30% for A"
and "70% for B" are the same claim and folding them is right. Here they are not:
"20% to make top four" is a claim about a long shot, and reporting it as an 80%
claim about everyone else would hide exactly the bias worth looking for.

### The baselines, and why the format-only one is the important one

**The market cannot be a baseline here.** vlr publishes match prices only, one
side of each (see `docs/modelling.md`), and no outright "winner of the event"
price at all. There is nothing to compare an event forecast against. That has to
be stated rather than worked around — it is the one place in this project where
the hard external benchmark simply is not available.

What stands in its place is better than it sounds:

- **Uniform** — every entrant equally likely. The floor.
- **Format only** — the same brackets, simulated with *every team given the same
  rating*. This is the baseline that matters, because it isolates what the
  ratings add. The format alone already knows plenty: a team with a bye into the
  semifinals wins more often than one entering in the lower bracket, and a team
  in a weak group advances more often. If the rated model cannot beat the
  format-only simulation, the ratings contribute nothing at tournament level,
  whatever they do per match.
- **Point estimate vs sampled** — the same ratings with and without the rating
  draw. All three variants replay the same events with the same seeds, so the
  differences are about the method rather than about which events happened to be
  easy.

---

## 6. Using it

```bash
# What format does the model think this event was?
valpred format "Masters London" --fixtures

# Simulate it, from ratings frozen at its first match
valpred simulate "Masters London" --model map-glicko --runs 20000

# ... and show what propagating the rating uncertainty did
valpred simulate "Masters London" --compare-sampling

# Replay every event from 2025 on, blind, and score the finish distributions
valpred event-backtest --eval-from 2025-01-01 --compare
```

`map-glicko` is the model to prefer for a simulation, for one reason: it is the
only one that brings its own per-team uncertainty, so the rating draw is from a
measured posterior rather than from a flag. On per-match log loss the four
rating systems are within 0.005 of each other, so there is nothing to give up by
choosing it.

### The flags that matter

| Flag | What it does |
| --- | --- |
| `--runs` | simulated tournaments. Precision goes as `1/sqrt(runs)`; 20,000 gives about ±0.3 points. |
| `--draw full\|observed` | simulate the group stage too, or take each stage's entrants as they were |
| `--no-sample` | simulate from point estimates. Kept for the comparison, not for forecasting |
| `--rating-sd` | rating points of uncertainty for a model with none of its own. Glicko ignores it |
| `--compare` | on the backtest: also score the point-estimate and format-only variants |
| `--seed` | every run is reproducible, tiebreak coin flips included |

---

## 7. What this does *not* model, and why

Honest limitations, rather than a list of future work:

- **Head-to-head tiebreaks.** A table sorts on wins, then map difference, then
  round difference, then a coin flip drawn from the rng. Head-to-head and
  circular-tie rules differ between organisers, and the error they would fix is
  small next to the error already in the match probabilities. Where a tie is
  broken by chance, that chance is the honest statement: the tiebreak rules
  decide it and we are not modelling them.
- **Swiss pairing detail.** The real system pairs inside a record bucket by seed
  and avoids rematches; this shuffles inside the bucket and avoids rematches
  where it can. What a Swiss stage decides — who reaches three wins before three
  losses — depends on a team's record far more than on which particular 1-1 team
  it drew.
- **Map scores.** A simulated series produces a winner and a rough map score,
  the latter only so that "level on wins, who had the better map difference?"
  has an answer with roughly the right spread. It is a shape for a tiebreak, not
  a model of map scores.
- **Series correlation inside the bracket.** Maps compose as if independent,
  which PR #5 established is the best available reading of this data
  (`--correlation > 0` only ever hurt). The same assumption carries here.
- **Roster changes mid-event.** Settled earlier: knowing today's lineup rather
  than the last seen one is worth about 0.0004 of log loss, so filling a bracket
  late buys almost nothing.
