"""Roster-aware ratings: rate the players, not only the badge on the jersey.

### The problem this is here to solve

The map-level rater in :mod:`valpred.maprate` closed the gap to the bookmakers
by about 0.004 of log loss and then stopped. Measured on the teams with 20+
matches, the whole span of the rating table is worth about 85% for the best
team against the worst over a Bo3, while the market happily prices a clear
favourite at 93%. Rating machinery was not the bottleneck: *rating teams on
results alone measures a genuinely small spread*, and the market's extra
confidence has to come from information that is not in the results.

The obvious candidate is **who is actually playing**. A Valorant team is a
five-player roster and a brand. The brand is stable; the roster is not. Over a
season, teams bench a star, play a coach's academy prospect as a stand-in, or
rebuild four of five slots in an off-season and keep the name. A rating
attached to the team id treats all of that as the same team, so it carries a
strength earned by players who are no longer in the server. A human handicapper
reads the lineup before pricing the match; the model could not, because the
lineups were never scraped. Now they are.

### Three distinct ideas, one class

:class:`RosterElo` is a map-level Elo like :class:`valpred.maprate.MapElo`, with
three additions that can be switched on independently. Keeping them in one
class is deliberate: with every addition off it *is* the map rater, so each
knob is measured against the same baseline, on the same matches, in the same
walk-forward loop.

**1. Player ratings (``player_weight``).** Every *player* carries a rating, and
a team's strength for a map is the mean of the five ratings in its lineup. After
a map, the forecast error moves all ten players' ratings, winners up and losers
down, exactly as Elo moves two team ratings. The point is portability: when a
player transfers, his rating goes with him, so the receiving team is stronger
and the losing team weaker *before either plays a match*. A team rating can only
learn that from results, which takes a month of play it does not have.

``player_weight`` is the share of a team's strength taken from its lineup, the
rest coming from the usual team rating:

    strength = player_weight * mean(lineup ratings)
             + (1 - player_weight) * team rating

At 0 this is the map rater. At 1 the team id is ignored entirely and only the
five players matter. In between is a *blend*, and that is the interesting
setting, because the team rating is not merely a worse version of the player
ratings — it also holds everything about a team that is not the sum of its
players: the coach, the practice regime, how the five of them play together.
Fitting the weight is the experiment: whichever value wins says how much of
"team strength" is carried by the roster and how much by the organisation.

**2. Shrinkage for inexperienced players (``player_prior_maps``).** A player
with three maps played has a rating that is mostly its starting value plus
noise, and averaging five such ratings does not fix it. So each rating is pulled
back toward the starting value by how little the model has seen of that player:

    effective = initial + n / (n + prior) * (rating - initial)

with ``n`` the player's maps played. This is the same shrinkage the map offsets
use, and the same idea as Glicko's uncertainty: *claim less when you know less*.
A debuting stand-in therefore drags his team's strength toward average rather
than toward whatever his first good game suggested, which is the honest answer.

**3. Performance in the update target (``perf_weight``).** vlr publishes a
composite per-player score, "Rating 2.0", on every map. Averaged over a team's
five players it is a measure of *how* a map was won rather than that it was won:
a 13-11 won while being out-fragged is weaker evidence than a 13-11 won on top.
``perf_weight`` mixes that into the target the ratings chase, next to the
win/loss and the round share:

    target = (1 - margin - perf) * won
           + margin * round share
           + perf  * squashed(mean rating gap)

Round margin was the single biggest win of the previous model, which is the
reason to expect anything here at all: finer-grained evidence per map beats more
machinery around the same evidence.

### What a forecast is allowed to know

A lineup is known on the day — teams announce it, and vlr prints it — but *not*
when a Pick'ems bracket is filled in weeks ahead. That makes two honest
versions of the same model, and the difference between them is a measurement
worth having:

- ``use_known_lineup=False`` (the default): forecast from the team's **last
  seen** lineup. Available before the tournament, so this is the usable model.
- ``use_known_lineup=True``: forecast from the lineup actually fielded. This is
  only available to a day-of forecast, and its improvement over the default is
  exactly the value of knowing who is playing.

Both only ever read ratings built from earlier matches, so neither leaks
results. ``continuity_shrink`` is the matching idea for the team rating: when a
team fields a lineup that shares few players with the one that earned its
rating, that rating is stale, so pull it toward the mean in proportion. It can
only act when the lineup is known, since with no lineup news there is nothing
to discount.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace
from typing import Iterable, Optional, Sequence

from .dataset import Contest, MapContest
from .maprate import DEFAULT_BEST_OF, INITIAL_RATING, compose_series, win_probability


@dataclass(frozen=True)
class RosterEloConfig:
    """Knobs of the roster-aware rater. All the roster parts default to off.

    With ``player_weight``, ``perf_weight`` and ``continuity_shrink`` all at
    zero this is :class:`valpred.maprate.MapElo` without the per-map offsets,
    which is what makes every comparison below a controlled one.
    """

    k: float = 20.0  # team rating learning rate, per map
    player_k: float = 20.0  # player rating learning rate, per map
    scale: float = 300.0
    initial: float = INITIAL_RATING
    margin_weight: float = 0.5  # weight on the round share in the target
    season_regression: float = 0.5
    # -- player ratings
    player_weight: float = 0.0  # share of team strength taken from the lineup
    player_prior_maps: float = 20.0  # shrinkage: maps before a rating is trusted
    player_season_regression: Optional[float] = None  # defaults to season_regression
    # -- roster continuity
    continuity_shrink: float = 0.0  # how far a stale team rating is pulled to the mean
    # -- performance in the target
    perf_weight: float = 0.0
    perf_scale: float = 0.5  # mean-rating gap that counts as "clearly better"
    # -- series composition, as in maprate
    correlation: float = 0.0
    # -- what the forecast may read
    use_known_lineup: bool = False

    def with_(self, **kwargs) -> "RosterEloConfig":
        return replace(self, **kwargs)


class RosterElo:
    """A map-level Elo that also rates the individual players in each lineup.

    Causal by construction, like every other rater here: :meth:`predict_match`
    reads only state that :meth:`update_match` has already been shown, so a
    walk-forward backtest over it cannot see the future.
    """

    name = "roster-elo"

    def __init__(self, config: RosterEloConfig | None = None) -> None:
        self.config = config or RosterEloConfig()
        self.ratings: dict[int, float] = {}  # team id -> rating
        self.player_ratings: dict[int, float] = {}  # player id -> rating
        self.player_maps: dict[int, int] = {}
        self.played: dict[int, int] = {}  # team -> matches
        self.played_maps: dict[int, int] = {}
        self.last_date: dict[int, str] = {}
        # The last two lineups each team fielded, oldest first. Two is all the
        # continuity feature needs, and it keeps the state small.
        self._lineups: dict[int, deque[tuple[int, ...]]] = {}
        self._season: Optional[int] = None

    # -- reads ---------------------------------------------------------------

    def rating(self, team: int) -> float:
        return self.ratings.get(team, self.config.initial)

    def player_rating(self, player: int, shrink: bool = True) -> float:
        """A player's rating, pulled toward the mean if little has been seen of him."""
        cfg = self.config
        raw = self.player_ratings.get(player, cfg.initial)
        if not shrink or cfg.player_prior_maps <= 0:
            return raw
        n = self.player_maps.get(player, 0)
        weight = n / (n + cfg.player_prior_maps)
        return cfg.initial + weight * (raw - cfg.initial)

    def games(self, team: int) -> int:
        return self.played.get(team, 0)

    def map_games(self, team: int) -> int:
        return self.played_maps.get(team, 0)

    def last_lineup(self, team: int) -> tuple[int, ...]:
        """The most recent lineup seen for a team, or empty if none has been."""
        history = self._lineups.get(team)
        return history[-1] if history else ()

    def note_lineup(self, team: int, lineup: Sequence[int]) -> None:
        """Record a lineup as this team's most recent, without learning a result.

        What a forecast does with a roster announced for a team that has not
        played since signing it, and how a test sets a roster up.
        """
        if lineup:
            self._lineups.setdefault(team, deque(maxlen=2)).append(tuple(lineup))

    def lineup_rating(self, lineup: Sequence[int]) -> Optional[float]:
        """Mean (shrunk) rating of a lineup, or None when there is no lineup."""
        if not lineup:
            return None
        return sum(self.player_rating(p) for p in lineup) / len(lineup)

    def continuity(self, team: int, lineup: Sequence[int]) -> float:
        """Share of a lineup that also played in the team's previous match.

        1.0 means an unchanged roster. 0.2 means four of five slots are new to
        the team since the result that set its rating. With no lineup to compare
        (the first match seen, or a forecast made from the last known lineup)
        the answer is 1.0: no news is not evidence of change.
        """
        previous = self.last_lineup(team)
        if not lineup or not previous:
            return 1.0
        shared = len(set(lineup) & set(previous))
        return shared / max(len(previous), len(lineup))

    def strength(self, team: int, lineup: Sequence[int] = ()) -> float:
        """A team's rating for forecasting purposes: blend, then stale-discount."""
        cfg = self.config
        team_rating = self.rating(team)
        if cfg.continuity_shrink and lineup:
            # A rating earned by a roster that has largely gone is stale, so
            # pull it toward the mean in proportion to how much changed.
            stale = cfg.continuity_shrink * (1.0 - self.continuity(team, lineup))
            team_rating = cfg.initial + (1.0 - stale) * (team_rating - cfg.initial)
        if not cfg.player_weight:
            return team_rating
        mean_player = self.lineup_rating(lineup)
        if mean_player is None:
            # No roster on record: the team rating is all there is to go on.
            return team_rating
        return cfg.player_weight * mean_player + (1.0 - cfg.player_weight) * team_rating

    # -- forecasting ---------------------------------------------------------

    def _forecast_lineups(
        self, contest: Contest | None, team_a: int, team_b: int
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """The lineups a forecast is allowed to use for these two teams.

        With ``use_known_lineup`` off (the default) this is the last lineup each
        team was seen fielding, which a forecast made before the tournament
        really does have. With it on, the lineup actually fielded in this match,
        which only a day-of forecast has.
        """
        cfg = self.config
        if cfg.use_known_lineup and contest is not None:
            known = {contest.team1: contest.lineup1, contest.team2: contest.lineup2}
            return (
                known.get(team_a) or self.last_lineup(team_a),
                known.get(team_b) or self.last_lineup(team_b),
            )
        return self.last_lineup(team_a), self.last_lineup(team_b)

    def map_probability(
        self,
        team_a: int,
        team_b: int,
        lineup_a: Sequence[int] = (),
        lineup_b: Sequence[int] = (),
    ) -> float:
        return win_probability(
            self.strength(team_a, lineup_a),
            self.strength(team_b, lineup_b),
            self.config.scale,
        )

    def explain_match(
        self,
        contest: Contest | None = None,
        team_a: Optional[int] = None,
        team_b: Optional[int] = None,
        best_of: Optional[int] = None,
    ) -> tuple[float, list[float]]:
        """Match probability for team A, and the per-map probabilities composed."""
        if contest is not None:
            team_a, team_b = contest.team1, contest.team2
            best_of = best_of or contest.best_of
        if team_a is None or team_b is None:
            raise ValueError("give a contest or both team ids")
        lineup_a, lineup_b = self._forecast_lineups(contest, team_a, team_b)
        p_map = self.map_probability(team_a, team_b, lineup_a, lineup_b)
        return compose_series(
            lambda _name: p_map,
            best_of or DEFAULT_BEST_OF,
            correlation=self.config.correlation,
        )

    def predict_match(self, contest: Contest) -> float:
        return self.explain_match(contest)[0]

    def leaderboard(self, min_games: int = 1) -> list[tuple[int, float, int]]:
        """Teams by the strength the model actually forecasts with.

        Not by ``self.ratings``: with ``player_weight`` at 0.9 the team rating
        is a tenth of the answer, so a table of team ratings would not be the
        model's own opinion of who is strongest. This is the blend, evaluated
        on each team's last known lineup.
        """
        rows = [
            (team, self.strength(team, self.last_lineup(team)), self.played.get(team, 0))
            for team in self.ratings
            if self.played.get(team, 0) >= min_games
        ]
        return sorted(rows, key=lambda r: r[1], reverse=True)

    def player_leaderboard(self, min_maps: int = 20) -> list[tuple[int, float, int]]:
        """Players by rating, most experienced first past the threshold.

        The rating returned is the shrunk one — the number the model actually
        uses — so a player with 25 maps sits lower than his raw rating would
        put him, which is the point of the shrinkage.
        """
        rows = [
            (player, self.player_rating(player), self.player_maps.get(player, 0))
            for player in self.player_ratings
            if self.player_maps.get(player, 0) >= min_maps
        ]
        return sorted(rows, key=lambda r: r[1], reverse=True)

    # -- the update ----------------------------------------------------------

    def _target(self, result: MapContest) -> float:
        """What the ratings are pushed toward for one map, in [0, 1]."""
        cfg = self.config
        perf_weight = cfg.perf_weight
        perf = self._perf_share(result)
        if perf is None:
            perf_weight = 0.0
        margin = cfg.margin_weight
        if margin + perf_weight > 1.0:  # keep the weights a convex combination
            total = margin + perf_weight
            margin, perf_weight = margin / total, perf_weight / total
        win_weight = 1.0 - margin - perf_weight
        target = win_weight * result.outcome + margin * result.round_share1
        if perf_weight:
            target += perf_weight * perf
        return target

    def _perf_share(self, result: MapContest) -> Optional[float]:
        """The mean-player-rating gap, squashed into [0, 1] like a win share.

        ``tanh`` rather than a straight line because the gap is unbounded and a
        blow-out should not be able to push the target past certainty.
        """
        gap = result.perf_gap()
        if gap is None or self.config.perf_scale <= 0:
            return None
        return 0.5 + 0.5 * math.tanh(gap / self.config.perf_scale)

    def _apply_season_break(self, season: int) -> None:
        """Pull team and player ratings toward the mean at a season boundary.

        Player ratings get their own regression rate, and the reason to expect a
        different one is that the off-season shuffles *teams*, not players: an
        individual is much the same player in January as he was in November,
        while the five-man unit around him may be entirely new. So
        ``player_season_regression`` is meant to be the smaller of the two, and
        is fitted rather than assumed.
        """
        cfg = self.config
        if self._season is None:
            self._season = season
            return
        if season <= self._season:
            return
        if cfg.season_regression > 0:
            for team, rating in self.ratings.items():
                self.ratings[team] = cfg.initial + (1.0 - cfg.season_regression) * (
                    rating - cfg.initial
                )
        player_regression = (
            cfg.season_regression
            if cfg.player_season_regression is None
            else cfg.player_season_regression
        )
        if player_regression > 0:
            for player, rating in self.player_ratings.items():
                self.player_ratings[player] = cfg.initial + (1.0 - player_regression) * (
                    rating - cfg.initial
                )
        self._season = season

    def update_map(
        self,
        team1: int,
        team2: int,
        result: MapContest,
        lineup1: Sequence[int] = (),
        lineup2: Sequence[int] = (),
    ) -> None:
        """Learn one map: move both team ratings and all ten player ratings.

        The expectation is formed from the lineups that *played* the map, which
        is the right thing when learning (unlike when forecasting, where it may
        not be known). Otherwise a map won by a stand-in roster would be
        credited to the rating of the roster that was rested.
        """
        cfg = self.config
        expected1 = self.map_probability(team1, team2, lineup1, lineup2)
        error = self._target(result) - expected1

        r1, r2 = self.rating(team1), self.rating(team2)
        self.ratings[team1] = r1 + cfg.k * error
        self.ratings[team2] = r2 - cfg.k * error

        if cfg.player_k:
            for lineup, sign in ((lineup1, 1.0), (lineup2, -1.0)):
                for player in lineup:
                    current = self.player_ratings.get(player, cfg.initial)
                    self.player_ratings[player] = current + sign * cfg.player_k * error
                    self.player_maps[player] = self.player_maps.get(player, 0) + 1

        for team in (team1, team2):
            self.played_maps[team] = self.played_maps.get(team, 0) + 1

    def update_match(self, contest: Contest) -> None:
        """Learn a whole series, map by map, then record the lineups fielded."""
        self._apply_season_break(contest.season)
        for result in contest.maps:
            self.update_map(
                contest.team1,
                contest.team2,
                result,
                contest.lineup1,
                contest.lineup2,
            )
        # Record the lineups last: the continuity used while learning this match
        # must compare against the *previous* match's roster, not this one's.
        for team, lineup in ((contest.team1, contest.lineup1), (contest.team2, contest.lineup2)):
            if lineup:
                self._lineups.setdefault(team, deque(maxlen=2)).append(tuple(lineup))
            self.played[team] = self.played.get(team, 0) + 1
            self.last_date[team] = contest.date

    def fit(self, contests: Iterable[Contest]) -> "RosterElo":
        for contest in contests:
            self.update_match(contest)
        return self


# -- descriptive measures, for the write-up rather than the model -------------


def roster_churn(contests: Iterable[Contest]) -> dict:
    """How much rosters actually move between a team's consecutive matches.

    This is the sanity check that has to come before any model: if tier-1 teams
    almost never change a player, there is no signal here to find, and the whole
    idea is dead on arrival for reasons that have nothing to do with the rating.
    """
    previous: dict[int, tuple[int, ...]] = {}
    pairs = 0
    unchanged = 0
    shares: list[float] = []
    changed_slots: dict[int, int] = {}
    for contest in contests:
        for team, lineup in (
            (contest.team1, contest.lineup1),
            (contest.team2, contest.lineup2),
        ):
            if not lineup:
                continue
            before = previous.get(team)
            if before:
                shared = len(set(lineup) & set(before))
                size = max(len(before), len(lineup))
                pairs += 1
                unchanged += shared == size
                shares.append(shared / size)
                changed_slots[size - shared] = changed_slots.get(size - shared, 0) + 1
            previous[team] = tuple(lineup)
    if not pairs:
        return {"consecutive_pairs": 0}
    return {
        "consecutive_pairs": pairs,
        "unchanged": unchanged,
        "unchanged_share": round(unchanged / pairs, 3),
        "mean_continuity": round(sum(shares) / len(shares), 3),
        "changed_slots": {str(k): v for k, v in sorted(changed_slots.items())},
    }


__all__ = ["RosterElo", "RosterEloConfig", "roster_churn"]
