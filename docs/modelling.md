# The first model, explained

This is the companion to `valpred ratings`, `valpred backtest`, `valpred tune`
and `valpred predict`. It explains what each piece is doing and why it was
chosen, in plain language, before any of the numbers. The numbers themselves,
from the run on this repository's data, are in the last section.

---

## 1. What a rating system is

Every team carries one number, its **rating**. The number has no meaning on its
own — only the *gap* between two of them does, and the gap is converted into a
win probability:

```
P(A beats B) = 1 / (1 + 10 ** ((rating_B - rating_A) / scale))
```

With the conventional `scale = 400`, a 400-point lead means a 10:1 favourite
(90.9%), 200 points means about 76%, and equal ratings mean exactly 50%. That
S-shaped curve is the **logistic function**, the same one logistic regression
uses; `scale` only sets how steep it is.

After a match, both numbers move:

```
P_expected = P(A beats B)              # what we believed beforehand
A's rating += K * (actual - P_expected)   # actual is 1 if A won, 0 if it lost
B's rating -= K * (actual - P_expected)   # the same amount, the other way
```

`actual - P_expected` is the **forecast error**, so the whole model is one
sentence: *ratings are fitted by walking down the forecast error, one match at a
time.* Three consequences are worth seeing:

- **Surprise is what teaches.** A 90% favourite winning moves the ratings by
  `K * 0.1`; losing moves them by `K * 0.9`. Results you already predicted carry
  almost no information, which is exactly right.
- **It is zero-sum.** The winner gains what the loser drops, so the average
  rating never drifts and the numbers stay comparable across seasons.
- **`K` is a learning rate.** Low `K` means the ratings move slowly and lag a
  roster that has genuinely improved; high `K` means they chase single results.
  This is the bias/variance trade-off in its simplest possible form, and it is
  settled by tuning on past data rather than by taste.

### Why Elo and not Bradley-Terry

Bradley-Terry is the *same probability model* — a strength per team, the logistic
of the difference is the win probability — fitted differently: by maximum
likelihood over a whole block of results at once, rather than one match at a
time. On a fixed set of teams playing a fixed season it is the better estimator,
because every result helps pin down every rating simultaneously instead of in a
single pass.

Elo wins here for three reasons specific to this problem:

1. **Strength is a moving target.** Valorant rosters change between stages, and
   a method that treats a 2023 result as evidence about a 2026 roster answers the
   wrong question. Elo's one-at-a-time update forgets the past geometrically;
   plain Bradley-Terry has no notion of time at all.
2. **An honest backtest is free.** Elo only ever looks backwards, so
   "forecast, then learn the result" is simply how it runs. Bradley-Terry would
   have to be refitted from scratch before every single match to produce
   genuinely out-of-sample forecasts.
3. **New teams arrive constantly.** Ascension, promotion and re-brands change
   the team list every season. Elo hands a newcomer the starting rating and lets
   results move it, with no refit.

Elo is in fact the online, time-decaying special case of the likelihood
Bradley-Terry maximises, so this is a choice of *fitting procedure*, not of
model. A per-season Bradley-Terry fit is a sensible later comparison, and it
would give confidence intervals that Elo does not.

### The four knobs

| Knob | What it does | Why it exists |
| --- | --- | --- |
| `--k` | learning rate | how fast a rating follows new evidence |
| `--scale` | steepness of the probability curve | *calibration*: whether the model's 80% means 80% |
| `--season-regression` | pulls every rating this fraction toward the mean at a season break | rosters shuffle in the off-season, so last season's gaps overstate this season's |
| `--margin-weight` | 0 counts only the winner, 1 counts the share of maps won | a 2-0 is stronger evidence than a 2-1, and the map score is free information |
| `--provisional-k`, `--provisional-matches` | a bigger `K` for a team's first few matches | a new team's starting rating is a guess, so it should move fast at first |

---

## 2. Why log loss and Brier score, not accuracy

The model outputs a probability, so the question is not "was it right" but "was
the number honest". Accuracy throws the probability away: saying 51% and saying
99% score identically when the favourite wins, and for a Pick'ems sheet the
difference between those two is the whole game.

- **Brier score** — mean squared error of the probability,
  `mean((p − outcome)²)`. Lower is better. Always saying 50% scores 0.25.
- **Log loss** — `mean(−log(probability assigned to what happened))`. Lower is
  better. Always saying 50% scores 0.693 (= ln 2). It punishes confident
  mistakes brutally: assigning 1% to the thing that happened costs 4.6, where
  Brier charges at most 1.

Both are **proper scoring rules**: each is minimised by stating what you
actually believe, so you cannot game them by shading everything toward 50% or
toward 0 and 1. (The test suite checks this directly — on 20,000 simulated
coin flips at p = 0.7, both rules score the honest 0.7 better than a timid 0.5
or a bold 0.95.) Log loss is also the loss Elo's update implicitly descends,
which is why it is the headline number here.

Accuracy and a **calibration table** are reported alongside, because they answer
a different and useful question: of the matches called 70%, did roughly 70%
happen? A systematic gap is readable — forecasts too close to 0 and 1 mean the
rating scale is too steep, and the fix is `--scale`, not `--k`.

---

## 3. Why a walk-forward split, not a random one

The standard machine-learning habit is to shuffle the rows and hold out a random
20%. For anything that evolves in time, that is cheating twice over:

1. **Leakage.** A June 2025 match in the training set tells the model roughly how
   good that roster was in May 2025, so "predicting" the May match is partly
   remembering the June one. Real forecasts never have that.
2. **It answers the wrong question.** You are not going to predict a match from
   2024 — you are going to predict next week's. The honest test is the one you
   will actually face.

So the backtest is **walk-forward** (also called rolling-origin): stand at a
point in time, forecast the next match knowing only what had happened by then,
record the forecast, *then* let the rater learn the result, and step forward.
Nothing the model sees is dated after the match it is forecasting. Two further
rules come with it:

- **Burn-in.** Every team starts at 1500, so early forecasts are noise.
  Matches before `--eval-from` move the ratings but are not scored.
- **Minimum experience.** A team with fewer than `--min-games` results is still
  carrying its default rating, so its matches are left out of the *scores*
  (they still update the ratings). Otherwise the numbers measure how often
  newcomers happen to win.

The same discipline applies one level up, to the knobs. Tuning `K` on the period
you then report scores for is the other classic way to fool yourself: try enough
settings and one of them will fit that period's noise. So the data is used in
three time-ordered blocks — **past → validation → held-out future**. `valpred
tune` searches on the validation window only, and the headline numbers come from
seasons the search never saw.

---

## 4. What the odds benchmark means, and its catch here

The `odds` table holds pre-match bookmaker prices. Decimal odds of 1.80 mean a
stake of 1 returns 1.80, so the price implies a probability of 1/1.80 = 0.556.
That is the closest thing available to a consensus: real money, posted before
the match, by people whose business is being right. If the model cannot match
it, the model knows nothing the market did not.

Two wrinkles turn the raw prices into something scoreable.

**The bookmaker's margin.** In a normal two-way market the two implied
probabilities sum to more than 1, and the excess — the *overround*, or vig — is
how the book makes money. Dividing both by their sum removes it and leaves two
numbers that sum to 1.

**But vlr publishes only one side.** A finished match page shows, per bookmaker,
a single line: "$100 on *team* returned $X at pre-match odds" — and on 99% of
the stored matches that team is the one that went on to win. This was found
while building the backtest, and it has two consequences:

- The margin cannot be *measured* from the data, because there is no second
  price to add. `--vig` divides it out at an assumed rate (default 5%, typical
  for esports two-way markets), and the un-corrected figure is reported beside
  it as `market_no_vig`. The un-corrected one flatters the market, so a model
  that beats *that* has beaten the market's most favourable reading.
- The market cannot be asked "who wins this?" after the fact — the question is
  already answered by which side got printed. It **can** be asked the only
  question the scoring rules need: *what probability did you give to the thing
  that happened?* So on each priced match the market is scored on the priced
  team's result, and the model is scored on the same match the same way. Log
  loss and Brier only ever need the probability of the realised outcome, so the
  comparison is sound match for match.

What this benchmark cannot do is price a future match, which is why nothing in
the code treats it as a forecast. Getting a genuine two-sided market would mean
capturing prices from a bookmaker's own API *before* matches are played — worth
doing, and the natural next step for the benchmark.

Scores are reported on three sets: everything the model priced (`model_all`),
the subset a bookmaker also priced (`model_overlap`), and the market on that
same subset. A **blend table** is printed too — mixing the model and the market
at 0%, 25%, 50%, 75%, 100%. If the best mix is not 100% market, the model is
carrying information the market lacked, which is the sharpest single test there
is.

---

## 5. The commands

```bash
# the strength table as it stands at the end of the window
valpred ratings --top 20

# the headline backtest: tuned settings, scored on seasons the tuning never saw
valpred backtest --eval-from 2025-01-01 --calibration --by-season

# search the knobs on a validation window that ends before that
valpred tune --eval-from 2023-07-01 --eval-to 2025-01-01

# one match-up, from the current ratings
valpred predict "G2 Esports" "Sentinels"
```

Every command takes the same window and tier options: `--tier t1` (default) or
`--tier all`, `--include-event` / `--exclude-event` for a custom regex, and
`--max-season 2026`, which is a *season* cut rather than a calendar one — the
VCT 2027 Kickoff qualifiers were played in late 2026, and counting them as 2026
data would leak next season into the training set.

### Which events the model is fitted on

`--tier t1` means the franchised international circuit: VCT league play,
Masters, Champions and LOCK//IN. It excludes Challengers, Ascension and Game
Changers. The reason is in the data: the pre-2023 Challengers circuit ran open
brackets as deep as a round of 128, which is why 2022 alone holds 3,691 matches
against roughly 600 a year afterwards, and why the team count jumps from ~140 to
1,647 when those events are included. A rating fitted on all of it would be
mostly a rating of amateur rosters that never meet a tier-1 team. Game Changers
is excluded for a different reason — it is a separate player pool, so it is a
separate rating problem rather than more data about the same one.

---

## 6. Results

See **[results.md](results.md)**. In short: the model beats a coin flip by a
clear margin and is honestly calibrated, but it loses to the bookmakers and a
blend with them does not help. Its weakness is *resolution*, not calibration —
it rarely commits past 85% where the market goes to 93%.

## 7. What this model does not do yet

- ~~**No map-level rating.**~~ Built: **[map-modelling.md](map-modelling.md)**
  rates teams on individual maps (2.3× the observations) and composes the map
  probabilities into a Bo3/Bo5 probability, which is also what fixes the
  resolution problem above. Per-map team strength (map pools) is in there too.
- ~~**No uncertainty.**~~ Built: the same doc covers Glicko, which carries a
  rating *and* a rating deviation, so the learning rate is derived rather than
  tuned and an idle roster is treated as less known than its last rating
  suggests.
- **No roster information.** A rating is attached to a team id, so a team that
  replaces four of five players inherits its old rating. Player-level data is on
  the same vlr pages and is not parsed yet.
- **No tournament simulation.** A Pick'ems sheet asks "who reaches playoffs",
  not "who wins this match". That is a Monte Carlo over the bracket, driven by
  these match probabilities, and it is the next piece to build.
