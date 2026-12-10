"""Walk-forward backtesting, and the scores that say whether a model is any good.

### Why walk-forward rather than a random split

The usual machine-learning habit is to shuffle the rows and hold out a random
20%. For anything that evolves in time that is cheating, in two ways at once:

1. **Leakage.** A match from June 2025 in the training set tells the model
   roughly how good that roster was in May 2025, so a "prediction" of the May
   match is partly a memory of the June one. Real forecasts never have that.
2. **It answers the wrong question.** You are not going to predict a match from
   2024 — you are going to predict next week's. The honest test is therefore the
   one the model will actually face: stand at a point in time, forecast the next
   match knowing only what had happened by then, then step forward.

That is a *walk-forward* (or rolling-origin) backtest, and it is what the loop
below does: for each contest in chronological order, predict it, record the
forecast, and only then let the rater learn the result. Nothing the model sees
is dated after the match it is forecasting.

Two more rules this applies:

- **Burn-in.** Elo starts every team at 1500, so the first few months of
  forecasts are mostly noise. Scoring starts at ``eval_from``, and the matches
  before it are used only to move the ratings.
- **Minimum experience.** A team with fewer than ``min_games`` results is still
  carrying its default rating, so its matches are excluded from the *scores*
  (they still update the ratings). Otherwise the numbers measure how often
  newcomers happen to win.

### Why log loss and Brier score, not accuracy

The output is a probability, so the question is not "was it right" but "was the
number honest". Accuracy throws the probability away: a model that says 51% and
a model that says 99% score the same when the favourite wins, and for Pick'ems
the difference between those two is everything.

- **Brier score** is the mean squared error of the probability,
  ``mean((p - outcome)^2)``. Lower is better; 0.25 is what you get by saying 50%
  every time. It is gentle about being confidently wrong.
- **Log loss** is ``mean(-log(p assigned to what actually happened))``. Lower is
  better; 0.693 (= ln 2) is the always-50% baseline. It punishes confident
  mistakes brutally — a 1% assigned to the thing that happened costs 4.6, while
  Brier charges at most 1. That is the right incentive for a forecaster, and it
  is the loss Elo's update is implicitly descending.

Both are *proper* scoring rules: they are minimised by stating your true belief,
so you cannot game them by shading probabilities toward 50% or toward 0/1.
Reported alongside are accuracy and a calibration table, which answers a
different question — of the matches called 70%, did about 70% happen?

### What the odds benchmark means

The ``odds`` table holds pre-match bookmaker prices: real money, posted before
the match, by people whose business is being right. It is the hard baseline — if
the model cannot match it, the model knows nothing the market did not.

There is a catch in how vlr publishes them, and it shapes the comparison. A
finished match page shows **one side per bookmaker**, and on 99% of matches it is
the team that won (see :mod:`valpred.dataset`). So the market cannot be asked
"who wins this?" after the fact. It can be asked the only question the scoring
rules need — *what probability did you give to the thing that happened?* — and
that is what :func:`compare` does: on each match a bookmaker priced, the market
is scored on the priced team's result, and the model is scored on the very same
match, so the two numbers are comparable match for match.

Two caveats are reported rather than hidden:

- **The margin is assumed, not measured.** With only one side published, the
  bookmaker's overround cannot be derived by summing the two implied
  probabilities. ``vig`` divides it out at an assumed rate, and the table
  reports the un-corrected figure too: that one flatters the market, so a model
  that beats *it* has beaten the market's best possible reading.
- **Only priced matches count.** Scores are reported on the overlapping subset
  as well as on everything the model could price. A model that merely gets close
  to the market, while also pricing matches no bookmaker touched, is still what
  a Pick'ems bracket needs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Protocol, Sequence

from .dataset import Contest
from .rate import EloConfig, EloRater

EPS = 1e-15


class SeriesModel(Protocol):
    """What the backtest needs of a model, and nothing more.

    Three methods: forecast a series, learn it, and say how much it has seen of
    a team (so inexperienced teams can be left out of the scores). Everything
    in :mod:`valpred.rate`, :mod:`valpred.maprate` and :mod:`valpred.glicko`
    satisfies it, which is what makes the models comparable on exactly the same
    matches, in exactly the same order.
    """

    name: str

    def predict_match(self, contest: Contest) -> float:
        ...

    def update_match(self, contest: Contest) -> None:
        ...

    def games(self, team: int) -> int:
        ...


@dataclass(frozen=True)
class Prediction:
    """One out-of-sample forecast, next to what the market said and what happened."""

    match_id: int
    date: str
    season: int
    event_name: Optional[str]
    team1_name: Optional[str]
    team2_name: Optional[str]
    model_p1: float
    outcome: float  # 1.0 team1 won, 0.0 team2 won
    rating_gap: float
    # The market's side of the match, when a bookmaker priced it: which team was
    # priced, the probability that price implies (margin divided out at the
    # assumed ``vig``), the same before the correction, and that team's result.
    market_team: Optional[int] = None
    market_p: Optional[float] = None
    market_p_raw: Optional[float] = None
    market_outcome: Optional[float] = None

    @property
    def model_p_market_team(self) -> Optional[float]:
        """The model's probability for whichever team the bookmaker priced."""
        if self.market_team is None:
            return None
        return self.model_p1 if self.market_team == 1 else 1.0 - self.model_p1


@dataclass(frozen=True)
class Scores:
    n: int
    log_loss: float
    brier: float
    accuracy: float
    mean_p: float
    base_rate: float

    def as_dict(self) -> dict:
        return {
            "n": self.n,
            "log_loss": round(self.log_loss, 4),
            "brier": round(self.brier, 4),
            "accuracy": round(self.accuracy, 4),
            "mean_forecast": round(self.mean_p, 4),
            "base_rate": round(self.base_rate, 4),
        }


def score(pairs: Sequence[tuple[float, float]]) -> Optional[Scores]:
    """Score (probability, outcome) pairs. ``probability`` is for outcome == 1."""
    if not pairs:
        return None
    n = len(pairs)
    ll = brier = hits = p_sum = o_sum = 0.0
    for p, outcome in pairs:
        p = min(max(p, EPS), 1 - EPS)
        ll -= outcome * math.log(p) + (1 - outcome) * math.log(1 - p)
        brier += (p - outcome) ** 2
        hits += (p >= 0.5) == (outcome >= 0.5)
        p_sum += p
        o_sum += outcome
    return Scores(
        n=n,
        log_loss=ll / n,
        brier=brier / n,
        accuracy=hits / n,
        mean_p=p_sum / n,
        base_rate=o_sum / n,
    )


def walk_forward(
    contests: Iterable[Contest],
    config: EloConfig | None = None,
    eval_from: Optional[str] = None,
    eval_to: Optional[str] = None,
    min_games: int = 5,
    vig: float = 0.0,
    rater: Any = None,
    model: Any = None,
) -> tuple[list[Prediction], Any]:
    """Replay contests in order, forecasting each one before learning it.

    Returns the forecasts that fall inside the evaluation window, and the model
    as it stands after the last contest (its ratings are the current ones).

    ``model`` is anything satisfying :class:`SeriesModel` — a match-level Elo, a
    map-level Elo, or Glicko. With neither ``model`` nor ``rater`` given it
    builds a match-level Elo from ``config``, which keeps the original
    behaviour.
    """
    rater = model or rater or EloRater(config)
    predictions: list[Prediction] = []
    for contest in contests:
        in_window = (eval_from is None or contest.date >= eval_from) and (
            eval_to is None or contest.date < eval_to
        )
        experienced = (
            rater.games(contest.team1) >= min_games and rater.games(contest.team2) >= min_games
        )
        if in_window and experienced:
            p1 = rater.predict_match(contest)
            predictions.append(
                Prediction(
                    match_id=contest.match_id,
                    date=contest.date,
                    season=contest.season,
                    event_name=contest.event_name,
                    team1_name=contest.team1_name,
                    team2_name=contest.team2_name,
                    model_p1=p1,
                    outcome=contest.outcome,
                    rating_gap=rater.rating(contest.team1) - rater.rating(contest.team2),
                    market_team=contest.market_team,
                    market_p=contest.market_probability(vig),
                    market_p_raw=contest.market_probability(0.0),
                    market_outcome=contest.market_outcome(),
                )
            )
        # The update always happens, inside the window or not: matches before
        # eval_from are the burn-in that gives the ratings something to say.
        rater.update_match(contest)
    return predictions, rater


def compare(predictions: Sequence[Prediction]) -> dict:
    """Score the model, the market, and the always-50% baseline.

    ``model_all`` is every forecast the model made. ``model_overlap``,
    ``market`` and ``market_no_vig`` are restricted to the matches a bookmaker
    priced, and are scored on that bookmaker's side of the match, which is the
    only comparison the one-sided prices support.
    """
    overlap = [p for p in predictions if p.market_p is not None]
    model_overlap = [(p.model_p_market_team, p.market_outcome) for p in overlap]
    out = {
        "model_all": _d(score([(p.model_p1, p.outcome) for p in predictions])),
        "model_overlap": _d(score(model_overlap)),
        "market": _d(score([(p.market_p, p.market_outcome) for p in overlap])),
        "market_no_vig": _d(score([(p.market_p_raw, p.market_outcome) for p in overlap])),
        "coinflip": _d(score([(0.5, p.outcome) for p in predictions])),
        "odds_coverage": round(len(overlap) / len(predictions), 3) if predictions else None,
    }
    if out["model_overlap"] and out["market"]:
        out["model_minus_market"] = {
            "log_loss": round(out["model_overlap"]["log_loss"] - out["market"]["log_loss"], 4),
            "brier": round(out["model_overlap"]["brier"] - out["market"]["brier"], 4),
        }
        # A blend is the standard check for whether the model knows anything the
        # market does not: if the best mix is not 100% market, it does.
        out["blend"] = {
            f"{w:.2f}": _d(
                score(
                    [
                        (w * p.model_p_market_team + (1 - w) * p.market_p, p.market_outcome)
                        for p in overlap
                    ]
                )
            )
            for w in (0.0, 0.25, 0.5, 0.75, 1.0)
        }
    return out


def _d(s: Optional[Scores]) -> Optional[dict]:
    return s.as_dict() if s else None


def calibration(
    predictions: Sequence[Prediction],
    key: Callable[[Prediction], Optional[float]] = lambda p: p.model_p1,
    outcome: Callable[[Prediction], Optional[float]] = lambda p: p.outcome,
    bins: int = 10,
) -> list[dict]:
    """Bucket forecasts by confidence and report how often they came in.

    A well-calibrated model's ``mean_forecast`` and ``observed`` agree in every
    bucket. Systematic gaps are readable: forecasts too close to 0/1 mean the
    rating scale is too steep, and the fix is tuning ``scale``, not ``k``.
    """
    # Fold each forecast onto the favourite's side, so 0.2 and 0.8 are the same
    # kind of claim ("80% confident") and the table reads in one direction.
    buckets: list[list[tuple[float, float]]] = [[] for _ in range(bins)]
    for p in predictions:
        v, o = key(p), outcome(p)
        if v is None or o is None:
            continue
        conf = v if v >= 0.5 else 1 - v
        hit = o if v >= 0.5 else 1 - o
        idx = min(int((conf - 0.5) * 2 * bins), bins - 1)
        buckets[idx].append((conf, hit))
    table = []
    for i, rows in enumerate(buckets):
        lo, hi = 0.5 + i / (2 * bins), 0.5 + (i + 1) / (2 * bins)
        if not rows:
            table.append({"bin": f"{lo:.2f}-{hi:.2f}", "n": 0})
            continue
        table.append(
            {
                "bin": f"{lo:.2f}-{hi:.2f}",
                "n": len(rows),
                "mean_forecast": round(sum(c for c, _ in rows) / len(rows), 3),
                "observed": round(sum(h for _, h in rows) / len(rows), 3),
            }
        )
    return table


# -- hyperparameter search ---------------------------------------------------

DEFAULT_GRID = {
    "k": (12.0, 24.0, 32.0, 48.0, 64.0, 96.0),
    "scale": (300.0, 400.0, 500.0),
    "margin_weight": (0.0, 0.5, 1.0),
    "season_regression": (0.0, 0.25, 0.5, 0.75),
}


# The map-level grid. ``k`` is lower than the match-level one because a map
# rater gets 2.3 updates per match, ``correlation`` asks how independent the
# maps of a series really are, and ``team_map_k`` asks whether per-map team
# strength survives contact with the sample size (0 switches it off).
MAP_GRID = {
    "k": (12.0, 16.0, 20.0, 28.0, 36.0),
    "scale": (300.0, 400.0, 500.0),
    "margin_weight": (0.0, 0.5, 1.0),
    "season_regression": (0.0, 0.25, 0.5),
    "correlation": (0.0, 0.15, 0.3),
    "team_map_k": (0.0, 2.0, 5.0),
}


# The roster grid. ``player_weight`` is the question the whole module exists to
# answer - how much of a team's strength travels with its five players - so it
# is searched finely. ``player_k`` and ``player_prior_maps`` trade off how fast
# a player's rating moves against how soon it is believed, and ``perf_weight``
# asks whether the per-player scoreboard adds anything the round score did not.
ROSTER_GRID = {
    "player_weight": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    "player_k": (8.0, 16.0, 24.0),
    "player_prior_maps": (10.0, 20.0, 40.0),
    "perf_weight": (0.0, 0.2, 0.4),
}


def tune(
    contests: Sequence[Contest],
    eval_from: str,
    eval_to: Optional[str] = None,
    grid: Optional[dict] = None,
    base: EloConfig | None = None,
    min_games: int = 5,
) -> list[dict]:
    """Grid-search Elo's knobs by walk-forward log loss on a *validation* window.

    Tuning on the same matches you report scores for is the other classic way to
    fool yourself: with enough settings tried, one of them fits that period's
    noise. So the window given here should end before the window the headline
    numbers come from — past, validation, then held-out future, in time order.
    """
    grid = grid or DEFAULT_GRID
    base = base or EloConfig()
    results = []
    for k in grid.get("k", (base.k,)):
        for scale in grid.get("scale", (base.scale,)):
            for mw in grid.get("margin_weight", (base.margin_weight,)):
                for sr in grid.get("season_regression", (base.season_regression,)):
                    cfg = base.with_(k=k, scale=scale, margin_weight=mw, season_regression=sr)
                    preds, _ = walk_forward(
                        contests,
                        cfg,
                        eval_from=eval_from,
                        eval_to=eval_to,
                        min_games=min_games,
                    )
                    s = score([(p.model_p1, p.outcome) for p in preds])
                    if s is None:
                        continue
                    results.append(
                        {
                            "k": k,
                            "scale": scale,
                            "margin_weight": mw,
                            "season_regression": sr,
                            "n": s.n,
                            "log_loss": round(s.log_loss, 4),
                            "brier": round(s.brier, 4),
                            "accuracy": round(s.accuracy, 4),
                        }
                    )
    return sorted(results, key=lambda r: r["log_loss"])


# -- comparing several models on the same matches ----------------------------


def compare_models(
    contests: Sequence[Contest],
    builders: dict[str, Callable[[], Any]],
    eval_from: Optional[str] = None,
    eval_to: Optional[str] = None,
    min_games: int = 5,
    vig: float = 0.0,
) -> dict:
    """Walk every model forward over the same contests and score them together.

    Each model gets its own fresh state and sees the matches in the same order,
    so the comparison is paired: on the common set of matches every model
    priced, each one's loss comes from the same results. That is what makes "the
    map model beats the match model by 0.03 of log loss" a statement about the
    models rather than about which matches each happened to cover.
    """
    runs = {
        label: walk_forward(
            contests,
            model=build(),
            eval_from=eval_from,
            eval_to=eval_to,
            min_games=min_games,
            vig=vig,
        )[0]
        for label, build in builders.items()
    }
    common: Optional[set[int]] = None
    for preds in runs.values():
        ids = {p.match_id for p in preds}
        common = ids if common is None else (common & ids)
    common = common or set()
    out: dict[str, Any] = {"scored": len(common), "models": {}}
    for label, preds in runs.items():
        shared = [p for p in preds if p.match_id in common]
        out["models"][label] = compare(shared)
    first = next(iter(runs.values()), [])
    if first:
        out["window"] = {"first": first[0].date, "last": first[-1].date}
    return out


# -- a grid search that works for any model ----------------------------------


def tune_grid(
    contests: Sequence[Contest],
    build: Callable[..., Any],
    grid: dict[str, Sequence],
    eval_from: str,
    eval_to: Optional[str] = None,
    min_games: int = 5,
    top: Optional[int] = None,
) -> list[dict]:
    """Try every combination in ``grid``, scored by walk-forward log loss.

    ``build(**params)`` makes a fresh model for one combination. The window
    given here is the *validation* window and must end before the window the
    headline numbers come from: with enough settings tried, one of them fits
    the noise of whatever period it was chosen on, so a setting picked on the
    test window would make the test meaningless.
    """
    import itertools

    keys = list(grid)
    results: list[dict] = []
    for values in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, values))
        preds, _ = walk_forward(
            contests,
            model=build(**params),
            eval_from=eval_from,
            eval_to=eval_to,
            min_games=min_games,
        )
        s = score([(p.model_p1, p.outcome) for p in preds])
        if s is None:
            continue
        results.append({**params, "n": s.n, "log_loss": round(s.log_loss, 4),
                        "brier": round(s.brier, 4), "accuracy": round(s.accuracy, 4)})
    results.sort(key=lambda r: r["log_loss"])
    return results[:top] if top else results
