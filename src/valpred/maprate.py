"""Map-level ratings, and the series maths that turns them into a match probability.

### Why rate maps instead of matches

The match-level Elo in :mod:`valpred.rate` learns one bit per match: who won.
A Bo3 that went 2-1 and a Bo3 that went 2-0 are nearly the same evidence to it,
and a season of tier-1 play gives it only about 600 observations. But those
matches contain 2.3 maps each, and every map is its own contest between the
same two teams: 13-11 on Ascent is a result, 13-3 on Bind is a result. Rating
teams on *maps* multiplies the data by 2.3 without scraping anything new, and
it also lets the model use margin honestly — the map score, and inside it the
round score.

That matters because of what the match-level model got wrong. It was well
calibrated but *low resolution*: it almost never said more than 85%, while the
bookmakers routinely price a clear favourite at 93%. Resolution comes from
being able to tell teams apart, which needs observations.

### Why composing maps raises confidence

Here is the mechanism, and it is the whole reason this is the right fix.
Suppose the model thinks a team wins any single map with probability 0.65. In a
Bo3, the chance it wins the *series* — two maps before the opponent gets two —
is

    p_series = p^2 * (3 - 2p) = 0.72

A Bo5 pushes the same 0.65 to 0.77. The series format is a noise filter: it
converts a modest per-map edge into a larger per-match edge, exactly as the real
tournament does. So a map rater does not need to believe any team is
overwhelming on a single map to produce a 90% match favourite. The match-level
Elo could only ever reach 90% by learning a 400-point rating gap, which needs
far more matches than the circuit plays.

The general version, for maps whose probabilities differ, is a small dynamic
program over the series score — :func:`series_probability`.

### What composing assumes, and the knob that relaxes it

Multiplying map probabilities together assumes the maps are **independent**:
that losing map 1 tells you nothing about map 2. That is not quite true. Teams
tilt, read each other's defaults, change the protocol at the half, and a side
that was simply having a bad day is having it on both maps. Correlated maps make
a series *less* decisive than the independent calculation says, because the
favourite's edge has fewer independent chances to show up.

``correlation`` interpolates between the two extremes:

- ``0.0`` — maps independent; the full composition above.
- ``1.0`` — maps perfectly correlated; whoever wins one wins them all, so the
  series probability equals the single-map probability.

It is a tunable parameter rather than a guess, fitted on a validation window
like every other knob, which is also a cheap empirical answer to "how
independent are maps really?".

### Per-map team strength (map pools)

Teams are not equally good everywhere: rosters practise a subset of the active
pool, and veto exists precisely so they can steer toward it. ``team_map_k``
turns on a second, smaller rating per (team, map) pair — an *offset* in rating
points added to the team's global rating when that map is played.

The danger is obvious: there are ~7 active maps and a team plays maybe 40 maps
a season, so a (team, map) cell can hold two or three results, and a rating
fitted on three results is mostly noise. Two guards keep it honest:

- a much smaller learning rate than the global rating (``team_map_k``), so an
  offset needs many results to grow;
- ``team_map_decay``, which pulls every offset a little way back to zero on
  each update. This is *shrinkage* (ridge regularisation, in regression terms):
  an offset only survives if results keep renewing it, so the default state of
  the model is "this team is as good here as anywhere", and the data has to
  argue it out of that.

With offsets on, which maps get played starts to matter, and ``veto`` composes
the series out of map-specific probabilities instead of one average: each team
steers one map toward its own strength, and the decider is the pool average.
See :func:`compose_series`.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, replace
from typing import Callable, Iterable, Optional, Sequence

from .dataset import Contest, MapContest

INITIAL_RATING = 1500.0
DEFAULT_BEST_OF = 3


def win_probability(rating_a: float, rating_b: float, scale: float = 400.0) -> float:
    """Logistic of the rating gap: the chance A beats B *on one map*."""
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / scale))


# -- series maths ------------------------------------------------------------


def series_probability(p_maps: Sequence[float], best_of: int) -> float:
    """Probability of winning a Bo``best_of``, given each map's probability in order.

    A dynamic program over the series score. Start with all the probability
    mass on 0-0; for each map, split every live state into "team 1 wins this
    map" and "team 2 wins it"; stop splitting a state once someone has reached
    the wins they need. The answer is the mass that ended on a winning score.

    With every map the same ``p`` this reduces to the textbook formulas
    (``p^2 (3 - 2p)`` for a Bo3), but it also handles maps that differ, which is
    what the veto composition needs. Shorter lists are padded with their last
    value, so passing a single probability means "every map is like this one".
    """
    if best_of <= 1 or not p_maps:
        return p_maps[0] if p_maps else 0.5
    needed = best_of // 2 + 1
    probs = list(p_maps)
    while len(probs) < best_of:
        probs.append(probs[-1])

    states: dict[tuple[int, int], float] = {(0, 0): 1.0}
    for p in probs[:best_of]:
        nxt: dict[tuple[int, int], float] = {}
        for (w1, w2), mass in states.items():
            if w1 >= needed or w2 >= needed:  # series already over
                nxt[(w1, w2)] = nxt.get((w1, w2), 0.0) + mass
                continue
            nxt[(w1 + 1, w2)] = nxt.get((w1 + 1, w2), 0.0) + mass * p
            nxt[(w1, w2 + 1)] = nxt.get((w1, w2 + 1), 0.0) + mass * (1.0 - p)
        states = nxt
    return sum(mass for (w1, _), mass in states.items() if w1 >= needed)


def veto_order(best_of: int) -> list[Optional[int]]:
    """Who picks each map of a Bo``best_of``: 1, 2, or ``None`` for the decider.

    VCT vetoes alternate picks and leave the last map to whatever survives the
    bans, so a Bo3 is [team 1's pick, team 2's pick, decider] and a Bo5 is
    [1, 2, 1, 2, decider]. Which team picks *first* is decided by a coin flip or
    seeding that is not in the data, so the model treats the two symmetrically:
    each side gets the same number of picks, in order.
    """
    if best_of <= 1:
        return [None]
    return [(i % 2) + 1 for i in range(best_of - 1)] + [None]


def compose_series(
    map_probability: Callable[[Optional[str]], float],
    best_of: int,
    pool: Sequence[str] = (),
    correlation: float = 0.0,
    veto: bool = False,
    known_maps: Sequence[Optional[str]] = (),
) -> tuple[float, list[float]]:
    """Turn per-map probabilities into one match probability.

    ``map_probability`` answers "what is team 1's chance on this map?" (``None``
    meaning "an average map"). Three ways to decide which maps to compose:

    - **average** (default) — every map of the series gets the pool-average
      probability. Right when the model has no per-map opinion.
    - **veto** — team 1 picks the pool map where it is strongest, team 2 picks
      the one where team 1 is weakest, and the decider is the average of what is
      left. This is the veto's actual incentive, applied to the model's own
      per-map estimates.
    - **known_maps** — the maps really played. Only honest for a forecast made
      *after* the veto, which a Pick'ems bracket is not, so it is reported
      separately as an information upper bound, never as the headline model.

    Returns the match probability and the per-map probabilities it composed, and
    applies ``correlation`` by pulling the composed figure back toward the
    single-map average (see the module docstring).
    """
    average = map_probability(None)
    if known_maps:
        per_map = [map_probability(m) for m in known_maps]
    elif veto and len(pool) >= 3:
        ranked = sorted(pool, key=map_probability, reverse=True)  # best for team 1 first
        order = veto_order(best_of)
        picks1 = [m for m in ranked if m][: order.count(1)]
        picks2 = [m for m in reversed(ranked) if m and m not in picks1][: order.count(2)]
        rest = [m for m in pool if m not in picks1 and m not in picks2]
        decider = (
            sum(map_probability(m) for m in rest) / len(rest) if rest else average
        )
        it1, it2 = iter(picks1), iter(picks2)
        per_map = []
        for owner in order:
            if owner == 1:
                per_map.append(map_probability(next(it1)))
            elif owner == 2:
                per_map.append(map_probability(next(it2)))
            else:
                per_map.append(decider)
    else:
        per_map = [average]

    composed = series_probability(per_map, best_of)
    reference = sum(per_map) / len(per_map)
    return reference + (1.0 - correlation) * (composed - reference), per_map


# -- the map-level Elo rater -------------------------------------------------


@dataclass(frozen=True)
class MapEloConfig:
    """Knobs of the map rater. Defaults are plain, tuned values live in the CLI.

    ``k`` is smaller than a match-level K would be: there are 2.3 times as many
    updates, so the same learning rate would chase noise 2.3 times as hard.
    """

    k: float = 16.0
    scale: float = 400.0
    initial: float = INITIAL_RATING
    margin_weight: float = 0.0  # 0 counts the map winner; 1 counts the round share
    season_regression: float = 0.5
    provisional_k: Optional[float] = None
    provisional_maps: int = 0
    # Per-(team, map) offsets: 0 keeps one rating per team.
    team_map_k: float = 0.0
    team_map_decay: float = 0.02
    team_map_cap: float = 150.0
    # Series composition.
    correlation: float = 0.0
    veto: bool = False
    pool_window: int = 400  # recent maps that define the active pool
    pool_size: int = 7
    # Compose the series from the maps that were actually played. The veto
    # happens minutes before the match, so this is NOT available to a Pick'ems
    # forecast; it exists to measure how much knowing the maps would be worth,
    # and is reported as an information upper bound, never as the model.
    use_played_maps: bool = False

    def with_(self, **kwargs) -> "MapEloConfig":
        return replace(self, **kwargs)


class MapElo:
    """Replays maps in time order, keeping one rating per team (plus offsets).

    Causal by construction, like :class:`valpred.rate.EloRater`:
    :meth:`predict_match` only ever reads state that :meth:`update_match` has
    already been shown, so a walk-forward backtest over this object cannot leak
    the future.
    """

    name = "map-elo"

    def __init__(self, config: MapEloConfig | None = None) -> None:
        self.config = config or MapEloConfig()
        self.ratings: dict[int, float] = {}
        self.offsets: dict[tuple[int, str], float] = {}
        self._offset_maps: dict[int, set[str]] = {}
        self.played: dict[int, int] = {}  # matches, so --min-games means the same thing
        self.played_maps: dict[int, int] = {}
        self.last_date: dict[int, str] = {}
        self._recent_maps: deque[str] = deque(maxlen=self.config.pool_window)
        self._season: Optional[int] = None

    # -- reads ---------------------------------------------------------------

    def rating(self, team: int) -> float:
        return self.ratings.get(team, self.config.initial)

    def offset(self, team: int, map_name: Optional[str]) -> float:
        if not map_name or not self.config.team_map_k:
            return 0.0
        return self.offsets.get((team, map_name), 0.0)

    def map_rating(self, team: int, map_name: Optional[str] = None) -> float:
        """A team's strength on one map: its global rating plus the map offset."""
        return self.rating(team) + self.offset(team, map_name)

    def games(self, team: int) -> int:
        return self.played.get(team, 0)

    def map_games(self, team: int) -> int:
        return self.played_maps.get(team, 0)

    def map_pool(self) -> list[str]:
        """The maps actually in rotation, as of now.

        Riot adds and removes maps every few months, so the pool is read off the
        recent data (the last ``pool_window`` maps seen) instead of hardcoded.
        Counting only recent maps also means a retired map stops being a
        candidate pick a few weeks after it leaves.
        """
        counts = Counter(self._recent_maps)
        return [name for name, _ in counts.most_common(self.config.pool_size)]

    def map_probability(self, team_a: int, team_b: int, map_name: Optional[str] = None) -> float:
        return win_probability(
            self.map_rating(team_a, map_name),
            self.map_rating(team_b, map_name),
            self.config.scale,
        )

    def predict_match(
        self,
        contest: Contest | None = None,
        team_a: Optional[int] = None,
        team_b: Optional[int] = None,
        best_of: Optional[int] = None,
        known_maps: Sequence[Optional[str]] = (),
    ) -> float:
        """Match win probability for team 1 (or ``team_a``), composed from maps."""
        p, _ = self.explain_match(contest, team_a, team_b, best_of, known_maps)
        return p

    def explain_match(
        self,
        contest: Contest | None = None,
        team_a: Optional[int] = None,
        team_b: Optional[int] = None,
        best_of: Optional[int] = None,
        known_maps: Sequence[Optional[str]] = (),
    ) -> tuple[float, list[float]]:
        """As :meth:`predict_match`, also returning the per-map probabilities."""
        cfg = self.config
        if contest is not None:
            team_a, team_b = contest.team1, contest.team2
            best_of = best_of or contest.best_of
            if cfg.use_played_maps and not known_maps:
                known_maps = [m.map_name for m in contest.maps]
        if team_a is None or team_b is None:
            raise ValueError("give a contest or both team ids")
        return compose_series(
            lambda m: self.map_probability(team_a, team_b, m),
            best_of or DEFAULT_BEST_OF,
            pool=self.map_pool(),
            correlation=cfg.correlation,
            veto=cfg.veto,
            known_maps=known_maps,
        )

    def leaderboard(self, min_games: int = 1) -> list[tuple[int, float, int]]:
        rows = [
            (team, rating, self.played.get(team, 0))
            for team, rating in self.ratings.items()
            if self.played.get(team, 0) >= min_games
        ]
        return sorted(rows, key=lambda r: r[1], reverse=True)

    def map_profile(self, team: int) -> list[tuple[str, float]]:
        """A team's map offsets, strongest first — its map pool, as fitted."""
        rows = [(name, off) for (t, name), off in self.offsets.items() if t == team]
        return sorted(rows, key=lambda r: r[1], reverse=True)

    # -- the update ----------------------------------------------------------

    def _k_for(self, team: int) -> float:
        cfg = self.config
        if cfg.provisional_k is not None and self.map_games(team) < cfg.provisional_maps:
            return cfg.provisional_k
        return cfg.k

    def _apply_season_break(self, season: int) -> None:
        """Pull ratings *and* map offsets toward the mean at a season boundary.

        Offsets regress too: the active pool changes between seasons and so do
        the rosters that practised it, so last season's Icebox mastery is weak
        evidence about this season's.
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
            for key, off in self.offsets.items():
                self.offsets[key] = (1.0 - cfg.season_regression) * off
        self._season = season

    def update_map(self, team1: int, team2: int, result: MapContest) -> None:
        """Learn one map. The ratings move by the forecast error, as in Elo."""
        cfg = self.config
        expected1 = self.map_probability(team1, team2, result.map_name)
        actual1 = result.outcome
        if cfg.margin_weight:
            actual1 = (1.0 - cfg.margin_weight) * actual1 + cfg.margin_weight * result.round_share1
        error = actual1 - expected1

        r1, r2 = self.rating(team1), self.rating(team2)
        self.ratings[team1] = r1 + self._k_for(team1) * error
        self.ratings[team2] = r2 - self._k_for(team2) * error

        if cfg.team_map_k and result.map_name:
            for team, sign in ((team1, 1.0), (team2, -1.0)):
                # Shrinkage first, and on *every* map of this team, not only the
                # one just played: an offset should fade because its evidence is
                # getting old, which is a matter of time passing rather than of
                # that particular map coming round again.
                if cfg.team_map_decay:
                    for name in self._offset_maps.get(team, ()):
                        self.offsets[(team, name)] *= 1.0 - cfg.team_map_decay
                key = (team, result.map_name)
                off = self.offsets.get(key, 0.0) + sign * cfg.team_map_k * error
                self.offsets[key] = max(-cfg.team_map_cap, min(cfg.team_map_cap, off))
                self._offset_maps.setdefault(team, set()).add(result.map_name)

        for team in (team1, team2):
            self.played_maps[team] = self.played_maps.get(team, 0) + 1
        if result.map_name:
            self._recent_maps.append(result.map_name)

    def update_match(self, contest: Contest) -> None:
        """Learn a whole series, map by map, in the order they were played.

        A match with no map detail still counts as a match for ``--min-games``
        but teaches the ratings nothing: with no map rows there is no map-level
        observation to learn from, and inventing one from the series score would
        double-count the maps we do have.
        """
        self._apply_season_break(contest.season)
        for result in contest.maps:
            self.update_map(contest.team1, contest.team2, result)
        for team in (contest.team1, contest.team2):
            self.played[team] = self.played.get(team, 0) + 1
            self.last_date[team] = contest.date

    def fit(self, contests: Iterable[Contest]) -> "MapElo":
        for contest in contests:
            self.update_match(contest)
        return self


def map_counts(contests: Iterable[Contest]) -> Counter:
    """How often each map was played — a sanity check on the active pool."""
    counts: Counter = Counter()
    for c in contests:
        for m in c.maps:
            if m.map_name:
                counts[m.map_name] += 1
    return counts


def series_table(p: float, best_ofs: Sequence[int] = (1, 3, 5)) -> dict[str, float]:
    """The composition curve, for documentation and sanity checks."""
    return {f"bo{bo}": round(series_probability([p], bo), 4) for bo in best_ofs}


__all__ = [
    "MapElo",
    "MapEloConfig",
    "compose_series",
    "map_counts",
    "series_probability",
    "series_table",
    "veto_order",
    "win_probability",
]
