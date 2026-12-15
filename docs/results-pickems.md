# Results — the forecast, and what `g(rd)` inside the match is worth

Two measurements and one forecast. The ideas behind them are in
[`pickems-forecast.md`](pickems-forecast.md); this file is the numbers.

Everything here is `map-glicko` on 1,960 tier-1 matches (2022-01-08 to
2026-11-01), replayed over 46 events from 2024-01-01 with at least 300 matches
of history, 4,000 simulated tournaments per event.

---

## 1. Can the bracket reader be trusted?

The forecast is only as good as the tree it plays, so the reader is checked
against brackets whose wiring the results already prove. The check blanks the
slots that were feeds and hands back the loser feeds (the part vlr writes rather
than draws), leaving the inferred part — winner feeds and joins between trees —
under test.

```
valpred bracket-check
```

| | |
| --- | --- |
| Events with a published tree and results | 58 |
| Winner feeds tested | 640 |
| Winner feeds agreeing with the results wiring | **640** |
| Events refused rather than guessed | 1 |

The refusal is `Road to VCT 2022`, an open qualifier whose page draws two cells
with the same key; a key is what every slot refers to, so its wiring cannot be
read and the reader raises instead of inventing one. The 640 include all four
2026 Kickoffs — 27 winner feeds each, in the same 30-fixture triple bracket the
2027 Kickoffs use.

---

## 2. Where the uncertainty belongs

Four ways of handling the same ratings over the same brackets with the same
seeds. Lower is better everywhere except `favourite won`.

| Variant | Champion log loss | Champion Brier | Placement RPS | Top-4 marker LL | Favourite won |
| --- | --: | --: | --: | --: | --: |
| Rating draw (`--sd-scale 1`) | 2.5555 | 0.9334 | 0.1632 | 0.5946 | 10.9% |
| Point estimate | 2.4024 | 0.9010 | 0.1599 | 0.5814 | 15.2% |
| **`g(rd)` in the match** | **2.3781** | **0.8976** | **0.1597** | 0.5820 | 15.2% |
| Format-only baseline | 2.4751 | 0.9147 | 0.1737 | 0.6159 | 10.9% |
| Uniform field | 2.4872 | — | 0.1813 | — | — |

The champion log loss gain over the point estimate is small, and the seed-to-seed
spread of a single variant (0.0256 across four seeds) is larger than it — which
is exactly why it has to be measured **paired**, same seeds, same brackets:

| Seed | Champion LL, point | with `g(rd)` | Difference |
| --: | --: | --: | --: |
| 0 | 2.4024 | 2.3781 | −0.0243 |
| 1 | 2.3834 | 2.3634 | −0.0200 |
| 2 | 2.3799 | 2.3643 | −0.0156 |
| 3 | 2.4055 | 2.3917 | −0.0138 |
| | | **mean** | **−0.0184** (sd 0.0041) |

Same sign in every seed, and about 4½ times its own variability. On the other
two scores it is nothing: placement RPS moves −0.0001 and the top-4 marker
+0.0004, both inside noise.

**So: it is worth keeping, and only for the title.** `--match-uncertainty` is
therefore the default of `valpred forecast` (opt out with `--sharp`), and stays
an explicit flag in `simulate` and `event-backtest`, where the point estimate is
the documented baseline.

### Why that is the answer it is

[`results-brackets.md`](results-brackets.md) found that *widening* the forecast
— a sampled rating table per run — makes it monotonically worse. This finding is
the same statement from the other side. `g(rd)` *narrows* each series toward
50%, and over a bracket that narrows the title distribution, and that is the
direction this circuit's event forecasts want to move.

The two differ in shape, not in size:

- A rating draw is **correlated** within a run — one team, one error, every
  match — so it makes long winning runs *more* likely (`E[p⁶] > E[p]⁶`) and
  spreads the title distribution out.
- `g(rd)` is an **independent** per-series flattening, so compounding it over
  six series pulls the favourite's run probability *down*.

The title is the quantity most sensitive to compounding — it is a product of six
probabilities — which is why both effects show up there and neither shows up in
placement, where a team's finish depends on one or two series rather than a
sweep. `favourite won` is unchanged at 15.2%: `g(rd)` does not reorder anybody,
it only softens how strongly the favourite is backed, and the scoring rule says
that softening was right.

---

## 3. The forecasts

Both 2027 Kickoff brackets, fitted on everything before their first match
(1,960 matches to 2026-11-01), 20,000 runs each. Full reports in
[`forecasts/`](forecasts).

**VCT 2027: Pacific Kickoff** (12 teams, Jan 11, three trees and a grand final)

| Team | Champion | Reaches GF | Top 4 |
| --- | --: | --: | --: |
| Paper Rex | 25.9% | 41.4% | 62.4% |
| T1 | 19.1% | 35.5% | 54.8% |
| VARREL | 9.7% | 22.7% | 39.0% |
| FULL SENSE | 9.1% | 20.4% | 36.2% |
| Gen.G | 7.8% | 15.6% | 37.2% |

**VCT 2027: EMEA Kickoff** (12 teams, Jan 14, no grand final — three trees, three
qualification spots)

| Team | Champion | Top 2 | Top 4 |
| --- | --: | --: | --: |
| Team Vitality | 17.8% | 33.1% | 50.7% |
| Karmine Corp | 16.7% | 31.5% | 49.8% |
| Team Liquid | 15.8% | 29.4% | 47.3% |
| FUT Esports | 11.9% | 23.1% | 38.8% |
| Team Heretics | 6.3% | 13.7% | 32.6% |

### What is weak about these, specifically

The EMEA forecast is nearly flat at the top — three teams within 2 points — and
that is not modesty, it is **missing data**. Four of its twelve teams (Mix My
Miks, Galatasaray, Mandatory, Barça eSports) have no tier-1 match in the
database at all, so they enter at the opening rating with `rd = 350` and every
probability they appear in sits near a coin flip. Pacific has the same problem
for Crazy Raccoon and GAM Esports, plus one slot still being decided by a Last
Chance qualifier.

`--model player-elo` does **not** fix it as currently wired: it rates the five
players rather than the badge, but the forecast hands it team ids, and its
lineup lookup is "that team's last known lineup", which a team with no matches
does not have. vlr does publish expected rosters for upcoming matches, and the
scrape already stores them — feeding those into the forecast is the obvious next
step, and the first one that would give a newly promoted team a rating other
than 1500.
