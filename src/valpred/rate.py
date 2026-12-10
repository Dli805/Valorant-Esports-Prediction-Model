"""Elo ratings: one number per team, turned into a match win probability.

### What a rating system is doing

Every team carries a single number, its *rating*. The only thing the number
means is a comparison: the gap between two teams' ratings is converted into a
probability that one beats the other. After a match is played, both numbers
move — the winner's up, the loser's down — by an amount proportional to how
*surprising* the result was. Beating a team you were 90% likely to beat teaches
the model almost nothing and barely moves the ratings; beating a team you were
10% likely to beat moves them a lot.

Written out, with ``R1`` and ``R2`` the two ratings:

    expected1 = 1 / (1 + 10 ** ((R2 - R1) / scale))
    R1 <- R1 + K * (actual1 - expected1)
    R2 <- R2 + K * (actual2 - expected2)

``actual1`` is 1 if team1 won and 0 if it lost, so ``actual - expected`` is the
forecast error. That is the whole model: *ratings are fitted by gradient descent
on the forecast error, one match at a time.* The curve that maps a rating gap to
a probability is the logistic function, the same one a logistic regression uses;
``scale`` sets how steep it is (with the conventional 400, a 400-point lead means
a 10:1 favourite), and ``K`` is the learning rate.

### Why Elo rather than Bradley-Terry

Bradley-Terry is the same probability model — each team gets a strength, the
logistic of the difference is the win probability — fitted the other way round:
by maximum likelihood over a whole block of results at once. On a fixed set of
teams playing a fixed season it is the better estimator, because it uses every
result to pin down every rating simultaneously instead of in one pass.

Elo is the right tool *here*, for three reasons:

1. **Team strength is not constant.** Valorant rosters change between stages,
   and a method that treats a result from 2023 as evidence about a 2026 roster
   is answering the wrong question. Elo's one-match-at-a-time update forgets the
   past geometrically, which is what you want from a moving target. Plain
   Bradley-Terry has no notion of time at all.
2. **A walk-forward backtest is free.** Elo processes matches in order and only
   ever looks backwards, so "predict, then learn the result" is simply how it
   runs. Bradley-Terry would have to be refitted from scratch before every
   match to give an honest out-of-sample forecast.
3. **New teams arrive constantly.** Promotion, Ascension and re-brands mean the
   team list changes every season; Elo gives a newcomer the starting rating and
   lets results move it, with no refit.

Elo is in fact the online, time-decaying special case of the same likelihood
Bradley-Terry maximises, so this is a choice of *fitting procedure*, not of
model. A Bradley-Terry fit per season is a reasonable later comparison.

### The knobs, and what each is for

- ``k`` — learning rate. Too low and the ratings lag reality; too high and they
  chase noise. Tuned on past data, never guessed (see ``valpred tune``).
- ``scale`` — steepness of the rating-to-probability curve. Tuning it is really
  *calibration*: it decides whether the model's 80% means 80%.
- ``provisional_k`` / ``provisional_matches`` — a higher learning rate for a
  team's first few matches, since its starting rating carries no information.
- ``season_regression`` — at each season boundary every rating is pulled this
  fraction of the way back to the mean, modelling the off-season roster shuffle
  and the fact that last season's gaps overstate this season's.
- ``margin_weight`` — how much the map score counts, beyond who won. With 0 a
  2-0 and a 2-1 are the same evidence; with 1 the "actual" result becomes the
  share of maps won, so 2-0 (1.0) is stronger evidence than 2-1 (0.67). Margin
  is a noisy but real signal of strength, and this is the cheapest way to use it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Optional

from .dataset import Contest

INITIAL_RATING = 1500.0


@dataclass(frozen=True)
class EloConfig:
    k: float = 24.0
    scale: float = 400.0
    initial: float = INITIAL_RATING
    provisional_k: Optional[float] = None
    provisional_matches: int = 0
    season_regression: float = 0.0
    margin_weight: float = 0.0

    def with_(self, **kwargs) -> "EloConfig":
        return replace(self, **kwargs)


def win_probability(rating_a: float, rating_b: float, scale: float = 400.0) -> float:
    """Logistic of the rating gap: the chance A beats B."""
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / scale))


class EloRater:
    """Replays contests in time order, keeping one rating per team id.

    The class is deliberately *stateful and causal*: :meth:`predict` only uses
    what :meth:`update` has already been shown. Nothing here can see the future,
    which is what makes the backtest in :mod:`valpred.backtest` trustworthy.
    """

    name = "match-elo"

    def __init__(self, config: EloConfig | None = None) -> None:
        self.config = config or EloConfig()
        self.ratings: dict[int, float] = {}
        self.played: dict[int, int] = {}
        self.last_date: dict[int, str] = {}
        self._season: Optional[int] = None

    # -- reads ---------------------------------------------------------------

    def rating(self, team: int) -> float:
        return self.ratings.get(team, self.config.initial)

    def predict(self, team_a: int, team_b: int) -> float:
        """Probability that ``team_a`` beats ``team_b``, from current ratings."""
        return win_probability(self.rating(team_a), self.rating(team_b), self.config.scale)

    def games(self, team: int) -> int:
        return self.played.get(team, 0)

    # The two methods below are the whole interface :mod:`valpred.backtest`
    # needs, so a match-level Elo, a map-level Elo and Glicko are all
    # interchangeable there: "forecast this series" and "learn this series".
    def predict_match(self, contest: Contest) -> float:
        return self.predict(contest.team1, contest.team2)

    def update_match(self, contest: Contest) -> None:
        self.update(contest)

    def leaderboard(self, min_games: int = 1) -> list[tuple[int, float, int]]:
        rows = [
            (team, rating, self.played.get(team, 0))
            for team, rating in self.ratings.items()
            if self.played.get(team, 0) >= min_games
        ]
        return sorted(rows, key=lambda r: r[1], reverse=True)

    # -- the update ----------------------------------------------------------

    def _k_for(self, team: int) -> float:
        cfg = self.config
        if cfg.provisional_k is not None and self.played.get(team, 0) < cfg.provisional_matches:
            return cfg.provisional_k
        return cfg.k

    def _apply_season_break(self, season: int) -> None:
        """Pull every rating toward the mean when a new season starts."""
        cfg = self.config
        if self._season is None:
            self._season = season
            return
        if season <= self._season:
            return
        if cfg.season_regression > 0:
            for team, rating in self.ratings.items():
                self.ratings[team] = (
                    cfg.initial + (1.0 - cfg.season_regression) * (rating - cfg.initial)
                )
        self._season = season

    def update(self, contest: Contest) -> None:
        """Learn one result. Call *after* predicting it."""
        cfg = self.config
        self._apply_season_break(contest.season)

        r1, r2 = self.rating(contest.team1), self.rating(contest.team2)
        expected1 = win_probability(r1, r2, cfg.scale)

        # The target the ratings are pushed toward: the win/loss, optionally
        # blended with the share of maps won so that margin counts.
        actual1 = contest.outcome
        if cfg.margin_weight:
            actual1 = (
                1.0 - cfg.margin_weight
            ) * actual1 + cfg.margin_weight * contest.score_share1

        error = actual1 - expected1
        self.ratings[contest.team1] = r1 + self._k_for(contest.team1) * error
        self.ratings[contest.team2] = r2 - self._k_for(contest.team2) * error
        self.played[contest.team1] = self.played.get(contest.team1, 0) + 1
        self.played[contest.team2] = self.played.get(contest.team2, 0) + 1
        self.last_date[contest.team1] = contest.date
        self.last_date[contest.team2] = contest.date

    def fit(self, contests: Iterable[Contest]) -> "EloRater":
        """Replay a whole list of contests, in the order given."""
        for contest in contests:
            self.update(contest)
        return self


def team_names(contests: Iterable[Contest]) -> dict[int, str]:
    """Latest name seen per team id, for printing a readable leaderboard."""
    names: dict[int, str] = {}
    for c in contests:
        if c.team1_name:
            names[c.team1] = c.team1_name
        if c.team2_name:
            names[c.team2] = c.team2_name
    return names
