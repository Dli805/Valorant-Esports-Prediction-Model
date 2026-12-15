# Filling in a Pick'ems — forecasting an event nobody has played yet

Every layer of this project so far has been measured on the past: ratings fitted
on matches that happened, backtests replaying events whose winners are known.
This document is about the last step, which is different in kind — pointing the
machinery at an event that has **not** been played and writing down what it says.

Two things stood in the way, and they are the subject of the two halves below:

1. The simulator could only read a format from an event's **results**, so it
   could not be pointed at an upcoming event at all.
2. With the rating draw turned off (which the backtest asked for), the
   tournament was being played at sharp ratings that no model in the project
   actually claims. Glicko's `g(rd)` was being discarded.

If you want the numbers rather than the ideas, they are in
[`results-pickems.md`](results-pickems.md), and the forecasts themselves are in
[`forecasts/`](forecasts).

---

## 1. Where a bracket comes from when there are no results

[`eventfmt.py`](../src/valpred/eventfmt.py) recovers a format with one rule:

> For each team entering each match, find its previous match in the same stage.
> Won it → this side is `WinnerOf(that match)`. Lost it → `LoserOf(that match)`.
> No previous match → the team entered here, `Entrant(team)`.

That is exact and needs no catalogue of formats. It also needs the event to have
happened. For VCT 2027: Pacific Kickoff, 27 of its 31 fixtures read `TBD vs
TBD`; there is no previous match to look up, and the rule has nothing to work
with.

But the information is not missing — it is just somewhere else. **vlr publishes
the bracket.** The event page draws the whole tree before a map is played, and
each fixture's two slots are either a team, or the words `Loser of 8`, or blank
because the line drawn on the page already says where that side comes from.
[`bracketpage.py`](../src/valpred/bracketpage.py) reads that page.

Three things on each cell matter:

| On the page | What it gives |
| --- | --- |
| `data-key`, three digits `<round><position><tree>` | which tree (upper / middle / lower) the fixture is in |
| `data-col` and a pixel `top` | the round, and the vertical order inside it |
| the two slots | a team id, or `Loser of N`, or nothing |

A loser feed is written down, so it is read off directly. A **winner** feed never
is, because the bracket line draws it — so it is recovered the way your eye
recovers it:

> Inside one tree, take the previous round's cells top to bottom. Their winners
> fill this round's blank slots, also top to bottom.

That rebuilds an entire upper, middle or lower tree with no idea what those
words mean. It leaves exactly one kind of gap: a fixture fed from a *different*
tree — the grand final. Those are resolved last, and the only candidates are
cells whose winner nothing else has claimed, which is to say the end of each
other tree. The nearest one vertically is taken, because that is what the
drawing means by joining them.

### Checking a rule you are going to depend on

A forecast built on a mis-read bracket is a forecast of a tournament that never
existed, and it would look perfectly reasonable. So the rule is checked against
the one thing that can prove it wrong: brackets that have been played, where
`eventfmt`'s results rule gives the answer independently.

There is a trap in doing that, and the first version of this check fell into it.
**A finished bracket page prints the team in every slot.** vlr shows `Loser of 8`
only while the slot is still empty; afterwards it shows who it turned out to be.
So on a finished page every slot parses as a plain `Entrant`, and "does the
reader agree with the results?" is a question with no content — of course it
does, it is reading the results.

The check therefore puts the page *back* into the state it was in before the
event: every slot the results say was a feed is blanked, and the loser feeds —
the part vlr writes rather than draws — are handed back. What is then under test
is precisely the part this module infers: the winner feeds taken from the
drawing, and the joins between trees.

```
valpred bracket-check
```

→ **640 of 640 winner feeds, across 58 events, agree with the wiring the results
prove** — including all four 2026 Kickoffs, which are the same 30-fixture triple
bracket the 2027 Kickoffs use. One event (`Road to VCT 2022`, an open qualifier)
draws two cells with the same key, which makes its wiring unreadable; the reader
**refuses it** rather than guessing, because a bracket inferred wrongly is worse
than a bracket not inferred at all.

### A slot that is still being decided

Pacific Kickoff's fourth opening fixture is `TBD vs Xipto Esports`: the other
side is whoever wins a Last Chance qualifier that is still being played. That is
a real competitor, not a missing side, so it enters as an **unrated entrant** —
the model's opening rating with the model's opening uncertainty. Under Glicko
that is `rd = 350`, which flattens every probability that team appears in toward
50%. The model saying "I do not know" is the correct output here, and it is a
different statement from "these teams are evenly matched".

---

## 2. Where the uncertainty goes: `g(rd)` inside the match

[`results-brackets.md`](results-brackets.md) measured something awkward:
propagating rating uncertainty through the bracket as a **rating draw** — one
sampled rating table per simulated run — makes the event forecast *worse*,
monotonically, so `--sd-scale` is fitted at 0.

That left a hole. With the draw off, `SampledRating` recomputes each series as a
plain logistic of the rating gap, deliberately: a drawn rating must not *also*
be flattened for uncertainty or the same doubt is counted twice. But with
nothing drawn, the doubt leaves the forecast altogether, and the bracket is
played at ratings sharper than the model claims. Glicko publishes a probability
that already accounts for how little it knows — that is its `g(rd)` factor — and
the simulator was throwing it away.

**Concept: two corrections of different shape.** They are not two versions of
one idea.

- A **rating draw** is a *correlated* perturbation. Within a run a team is
  uniformly better or worse than its rating, in every match it plays. Runs of
  wins become more likely (`E[p⁶] > E[p]⁶` — Jensen's inequality), so the title
  distribution gets **wider**: the favourite and the longshot both gain, the
  middle of the field pays.
- **`g(rd)`** is a per-series *flattening*, with no correlation at all: each
  probability moves toward 0.5 on its own. Compounded over a bracket that makes
  the title distribution **narrower**.

So one widens and one narrows, and which the event forecast wants is a
measurement rather than an argument. `--match-uncertainty` runs the bracket at
the model's own `explain_match` probability — the exact number the per-match
backtest scores it on — with no draw, and the event backtest scores it beside
the point estimate, the rating draw and the format-only baseline.

What the measurement said is in [`results-pickems.md`](results-pickems.md).

---

## 3. What the report says, and what it refuses to say

```
valpred forecast "Pacific Kickoff" --model map-glicko --runs 20000
```

writes a markdown report plus CSVs, with two kinds of number in it.

**Per team** — champion, reaches the grand final, top four, mean place. The
"reaches the grand final" column is read off the grand final *fixture*, not off
the finishing places, because in a triple-elimination bracket a team can finish
second without playing the last match, and the fixture is what a Pick'ems asks
about.

**Per fixture** — for the opening round, where both sides are known, the plain
series probability, no bracket involved. For a later fixture, two numbers that
are easy to confuse:

- `p_in` — how often the team reaches that fixture at all. This is about the
  bracket.
- `p_win_given_in` — how often it wins it, *given* it got there. This is about
  the match.

Reporting only the product of the two ("wins the upper final: 18%") reads like a
statement about the match and is mostly a statement about the draw. Both are
printed for that reason.

Three things the report deliberately does not claim:

- **There is no market to check it against.** vlr publishes one side of a
  per-match bookmaker price and no tournament-winner price at all, so the only
  benchmarks are the backtest's own: a format-only bracket and a uniform field.
- **Roster moves are invisible to it.** Between seasons the model sees only
  Glicko's `rd` growing over the off-season, not who was signed. A team new to
  the league is unrated even when its players are not — the player-level model
  in [`roster-modelling.md`](roster-modelling.md) is the layer that could fix
  that, and the forecast command takes `--model player-elo` for exactly that
  comparison.
- **The ratings never see the event.** Everything is fitted on matches strictly
  before the event's first scheduled match, which is the same freeze the event
  backtest uses, so a forecast made now is comparable with the ones scored
  there.
