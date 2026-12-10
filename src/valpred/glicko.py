"""Glicko ratings over maps: a strength *and* how sure we are of it.

### The problem Elo has

Elo moves every rating by ``K * error``, with the same ``K`` for everyone. That
is the same step for a team with 80 maps on the board and for a team playing its
first international event, which is wrong in both directions: the newcomer's
1500 is a placeholder that should move a long way on new evidence, and the
veteran's rating is hard-won and should not swing on one bad day. Worse, Elo
cannot *say* that it is unsure. Asked about a team it has barely seen, it
answers with the same confidence as about a team it knows well.

### What Glicko adds

Glicko (Mark Glickman, 1995) carries two numbers per team: the rating ``r``, and
a **rating deviation** ``RD`` — the standard error of that rating. Three
consequences, all of them things we want here:

1. **The learning rate becomes automatic.** The update step is proportional to
   the team's own uncertainty, so an unknown team (RD 350) moves far and a
   well-measured one (RD 50) barely budges. Elo's ``K`` stops being a knob to
   tune and becomes something the model derives.
2. **Uncertainty flows into the forecast.** The win probability is computed
   through ``g(RD)``, a factor below 1 that flattens the curve when either side
   is poorly measured. Facing a team nobody has seen, the model correctly says
   something closer to 50-50 rather than reading a noisy rating gap literally.
   That is the honest version of "we don't know", and log loss rewards it.
3. **Idleness is modelled.** ``RD`` grows with time off, so a roster that has
   not played since Masters is treated as less known than its last rating
   suggests. For Valorant that is the right shape: the gap between stages is
   where rosters change, bootcamp, and drift.

The maths, per map, with ``q = ln(10) / scale``:

    g(RD)   = 1 / sqrt(1 + 3 q^2 RD^2 / pi^2)
    E       = 1 / (1 + 10^(-g(RD_j) (r - r_j) / scale))
    d^2     = 1 / (q^2 g(RD_j)^2 E (1 - E))
    r'      = r + q / (1/RD^2 + 1/d^2) * g(RD_j) * (s - E)
    RD'     = sqrt(1 / (1/RD^2 + 1/d^2))

``s`` is the result (1 won, 0 lost), so ``s - E`` is again the forecast error:
Glicko is Elo with a learning rate that knows how much it already knows. Note
``RD'`` only ever shrinks on a result and only grows with time, which is what
"information accumulates, then goes stale" means in arithmetic.

Glicko-2 adds a third parameter, volatility, which tracks how *erratic* a team
is rather than how little we have seen. It needs an iterative solve per update
and more data per competitor than this circuit provides, so this is Glicko-1,
updated once per map (the usual online approximation of Glickman's rating
periods).

The series composition — turning per-map probabilities into a Bo3/Bo5 number —
is shared with :mod:`valpred.maprate`; see that module for why it is the real
source of the model's confidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Iterable, Optional, Sequence

from .dataset import Contest, MapContest
from .maprate import DEFAULT_BEST_OF, INITIAL_RATING, compose_series

PI_SQ = math.pi**2


@dataclass(frozen=True)
class GlickoConfig:
    initial: float = INITIAL_RATING
    initial_rd: float = 350.0  # Glickman's default: "we know nothing"
    min_rd: float = 30.0  # a floor, so a rating never becomes unfalsifiable
    max_rd: float = 350.0
    scale: float = 400.0
    # RD growth per day of inactivity, in rating points per sqrt(day). The
    # square-root shape is Glicko's: uncertainty grows like a random walk, so
    # four months off adds twice what one month does, not four times.
    c: float = 3.0
    margin_weight: float = 0.0
    season_regression: float = 0.5
    season_rd_bump: float = 100.0  # extra uncertainty injected at a season break
    # Series composition (see valpred.maprate).
    correlation: float = 0.0
    veto: bool = False
    pool_window: int = 400
    pool_size: int = 7

    def with_(self, **kwargs) -> "GlickoConfig":
        return replace(self, **kwargs)


def _g(rd: float, scale: float) -> float:
    q = math.log(10.0) / scale
    return 1.0 / math.sqrt(1.0 + 3.0 * q * q * rd * rd / PI_SQ)


def expected_score(
    rating: float, rating_opp: float, rd_opp: float, scale: float = 400.0
) -> float:
    """Glicko's win probability, flattened by the opponent's uncertainty."""
    return 1.0 / (1.0 + 10.0 ** (-_g(rd_opp, scale) * (rating - rating_opp) / scale))


def _days_between(a: str, b: str) -> float:
    fmt = "%Y-%m-%d %H:%M:%S"
    try:
        return max(0.0, (datetime.strptime(b[:19], fmt) - datetime.strptime(a[:19], fmt)).days)
    except ValueError:
        return 0.0


class GlickoMapRater:
    """Glicko-1 over maps, with the same interface as :class:`valpred.maprate.MapElo`.

    Causal in the same way: :meth:`predict_match` reads only what
    :meth:`update_match` has already been given.
    """

    name = "map-glicko"

    def __init__(self, config: GlickoConfig | None = None) -> None:
        self.config = config or GlickoConfig()
        self.ratings: dict[int, float] = {}
        self.rds: dict[int, float] = {}
        self.played: dict[int, int] = {}
        self.played_maps: dict[int, int] = {}
        self.last_date: dict[int, str] = {}
        self._recent_maps: list[str] = []
        self._season: Optional[int] = None

    # -- reads ---------------------------------------------------------------

    def rating(self, team: int) -> float:
        return self.ratings.get(team, self.config.initial)

    def rd(self, team: int, as_of: Optional[str] = None) -> float:
        """The team's rating deviation, inflated for time since it last played."""
        cfg = self.config
        rd = self.rds.get(team, cfg.initial_rd)
        if as_of and team in self.last_date:
            days = _days_between(self.last_date[team], as_of)
            rd = math.sqrt(rd * rd + cfg.c * cfg.c * days)
        return min(cfg.max_rd, max(cfg.min_rd, rd))

    def games(self, team: int) -> int:
        return self.played.get(team, 0)

    def map_games(self, team: int) -> int:
        return self.played_maps.get(team, 0)

    def map_pool(self) -> list[str]:
        from collections import Counter

        window = self._recent_maps[-self.config.pool_window :]
        return [name for name, _ in Counter(window).most_common(self.config.pool_size)]

    def map_probability(
        self,
        team_a: int,
        team_b: int,
        map_name: Optional[str] = None,  # Glicko here rates teams, not team-maps
        as_of: Optional[str] = None,
    ) -> float:
        """Chance team A wins one map, with both sides' uncertainty folded in.

        Both RDs matter, so they are combined in quadrature: two independent
        standard errors add as ``sqrt(rd_a^2 + rd_b^2)``. A match between two
        unknowns is therefore pulled much closer to 50% than a match between
        two well-measured teams with the same rating gap.
        """
        scale = self.config.scale
        rd_pair = math.hypot(self.rd(team_a, as_of), self.rd(team_b, as_of))
        return expected_score(self.rating(team_a), self.rating(team_b), rd_pair, scale)

    def explain_match(
        self,
        contest: Contest | None = None,
        team_a: Optional[int] = None,
        team_b: Optional[int] = None,
        best_of: Optional[int] = None,
        known_maps: Sequence[Optional[str]] = (),
        as_of: Optional[str] = None,
    ) -> tuple[float, list[float]]:
        if contest is not None:
            team_a, team_b = contest.team1, contest.team2
            best_of = best_of or contest.best_of
            as_of = as_of or contest.date
        if team_a is None or team_b is None:
            raise ValueError("give a contest or both team ids")
        cfg = self.config
        return compose_series(
            lambda m: self.map_probability(team_a, team_b, m, as_of=as_of),
            best_of or DEFAULT_BEST_OF,
            pool=self.map_pool(),
            correlation=cfg.correlation,
            veto=cfg.veto,
            known_maps=known_maps,
        )

    def predict_match(self, *args, **kwargs) -> float:
        return self.explain_match(*args, **kwargs)[0]

    def leaderboard(self, min_games: int = 1) -> list[tuple[int, float, int]]:
        rows = [
            (team, rating, self.played.get(team, 0))
            for team, rating in self.ratings.items()
            if self.played.get(team, 0) >= min_games
        ]
        return sorted(rows, key=lambda r: r[1], reverse=True)

    def map_profile(self, team: int) -> list[tuple[str, float]]:
        return []  # this rater has no per-map term; see MapElo for that

    # -- the update ----------------------------------------------------------

    def _apply_season_break(self, season: int) -> None:
        cfg = self.config
        if self._season is None:
            self._season = season
            return
        if season <= self._season:
            return
        for team in list(self.ratings):
            if cfg.season_regression > 0:
                self.ratings[team] = cfg.initial + (1.0 - cfg.season_regression) * (
                    self.ratings[team] - cfg.initial
                )
            # A roster shuffle makes us less sure, not just more average.
            rd = self.rds.get(team, cfg.initial_rd)
            self.rds[team] = min(cfg.max_rd, math.hypot(rd, cfg.season_rd_bump))
        self._season = season

    def update_map(
        self, team1: int, team2: int, result: MapContest, as_of: Optional[str] = None
    ) -> None:
        cfg = self.config
        scale = cfg.scale
        q = math.log(10.0) / scale

        r1, r2 = self.rating(team1), self.rating(team2)
        rd1, rd2 = self.rd(team1, as_of), self.rd(team2, as_of)

        actual1 = result.outcome
        if cfg.margin_weight:
            actual1 = (1.0 - cfg.margin_weight) * actual1 + cfg.margin_weight * result.round_share1

        new: dict[int, tuple[float, float]] = {}
        for team, rating, rd, rating_opp, rd_opp, s in (
            (team1, r1, rd1, r2, rd2, actual1),
            (team2, r2, rd2, r1, rd1, 1.0 - actual1),
        ):
            g_opp = _g(rd_opp, scale)
            e = expected_score(rating, rating_opp, rd_opp, scale)
            e = min(max(e, 1e-9), 1 - 1e-9)
            d2 = 1.0 / (q * q * g_opp * g_opp * e * (1.0 - e))
            denom = 1.0 / (rd * rd) + 1.0 / d2
            new[team] = (
                rating + (q / denom) * g_opp * (s - e),
                max(cfg.min_rd, math.sqrt(1.0 / denom)),
            )

        for team, (rating, rd) in new.items():
            self.ratings[team] = rating
            self.rds[team] = rd
            self.played_maps[team] = self.played_maps.get(team, 0) + 1
            if as_of:
                self.last_date[team] = as_of
        if result.map_name:
            self._recent_maps.append(result.map_name)

    def update_match(self, contest: Contest) -> None:
        self._apply_season_break(contest.season)
        for result in contest.maps:
            self.update_map(contest.team1, contest.team2, result, as_of=contest.date)
        for team in (contest.team1, contest.team2):
            self.played[team] = self.played.get(team, 0) + 1
            self.last_date[team] = contest.date

    def fit(self, contests: Iterable[Contest]) -> "GlickoMapRater":
        for contest in contests:
            self.update_match(contest)
        return self


__all__ = ["GlickoConfig", "GlickoMapRater", "expected_score"]
