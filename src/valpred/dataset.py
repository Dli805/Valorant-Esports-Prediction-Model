"""Turning the stored matches into the time-ordered list a rating model replays.

A rating model does not read SQL rows, it replays *contests*: for each one it
needs who played, when, who won, by how much, and (for scoring) what the
betting market thought beforehand. This module is that translation layer, and
it is also where the two filters that decide what the model learns from live:

- **the season window** — matches up to and including the 2026 season, which is
  a season cut rather than a calendar cut, because the VCT 2027 Kickoff
  qualifiers were played in late 2026 (see the README);
- **the tier** — which events count as elite play. The 2022 Challengers circuit
  ran open brackets down to amateur rosters, so a rating fitted on every stored
  match would mostly be rating amateurs.

### The bookmaker prices are one-sided

A finished vlr match page publishes, per bookmaker, a single price: "$100 on
<team> returned $X at pre-match odds". Only one of the two teams is shown, and
on 99% of the stored matches it is the team that went on to win. So the data
does **not** contain a two-way market, and the bookmaker's margin cannot be
measured from it by adding the two implied probabilities up.

What it does contain is still exactly enough for the benchmark that matters: the
market's pre-match probability for a team whose result is known. Log loss and
Brier score only ever need the probability assigned to what actually happened,
so the market can be scored on these matches and compared with the model
match-for-match. What it cannot do is price a match in advance, which is why
nothing downstream treats it as a forecast of team1.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

# Event-name patterns per tier. vlr's naming changed in 2023: before that the
# top regional circuit was "Champions Tour <region> Stage 2: Challengers" with
# no year, and "Challengers" meant the main circuit; from 2023 the name carries
# the season and "Challengers" is the tier *below* the franchised leagues.
TIERS: dict[str, tuple[Optional[str], Optional[str]]] = {
    # International events plus the franchised leagues: invited teams only.
    # The franchised international circuit: VCT league play, Masters, Champions
    # and LOCK//IN. From 2023 these names all begin "VCT <season>" or
    # "Champions Tour <season>", and entry is by invitation, so the bracket is
    # 8-16 known rosters rather than an open field.
    "t1": (
        r"\bVCT \d{4}\b"
        r"|\bChampions Tour \d{4}\b"
        r"|\bValorant Masters\b"
        r"|\bValorant Champions \d{4}\b"
        r"|LOCK//IN",
        # Dropped even when the name matches above. Ascension and Challengers
        # are the tiers below the leagues, with open brackets that reach amateur
        # rosters; Game Changers is a separate player pool, so it is a separate
        # rating problem rather than more data about this one; the 2023 Champions
        # China Qualifier predates Chinese franchising and had a mixed field.
        # Last Chance Qualifiers are kept: those are league teams playing for
        # the final Champions slot, which is tier-1 play by any reading.
        r"Game Changers|Challengers|Ascension|Contenders"
        r"|Champions China Qualifier|Open Qualifier",
    ),
    # Everything the backfill stored, filters off. Useful for inspecting data,
    # not for fitting: see the note above about open brackets.
    "all": (None, None),
}

DEFAULT_TIER = "t1"
DEFAULT_MAX_SEASON = 2026


@dataclass(frozen=True)
class MapContest:
    """One map inside a series, as a map-level rating model sees it.

    ``winner`` is 1 or 2, meaning the match's team1 or team2 — the same
    numbering the parent :class:`Contest` uses, so a map rater never has to
    care which way round vlr listed the teams. ``picked_by`` is 1, 2, or
    ``None`` for the decider, which nobody picks.
    """

    map_order: int
    map_name: Optional[str]
    winner: int
    rounds1: int
    rounds2: int
    picked_by: Optional[int] = None
    # Mean vlr "Rating 2.0" of each team's five players on this map, when the
    # scoreboard was published. A performance measure rather than a result: it
    # says *how* the map was won, which the round score only hints at.
    perf1: Optional[float] = None
    perf2: Optional[float] = None

    @property
    def outcome(self) -> float:
        """1.0 if team1 won the map, 0.0 if team2 did."""
        return 1.0 if self.winner == 1 else 0.0

    @property
    def round_share1(self) -> float:
        """Team1's share of the rounds — the within-map margin, in [0, 1].

        13-3 and 13-11 are both one map in the series score, but they are not
        equally strong evidence, and this is the cheapest way to say so.
        """
        total = self.rounds1 + self.rounds2
        return 0.5 if total <= 0 else self.rounds1 / total

    def perf_gap(self) -> Optional[float]:
        """Team1's mean player rating minus team2's, or None if unpublished."""
        if self.perf1 is None or self.perf2 is None:
            return None
        return self.perf1 - self.perf2


@dataclass(frozen=True)
class Contest:
    """One match, as a rating model sees it.

    ``team1``/``team2`` are vlr team *ids*, not names, because organisations get
    re-branded mid-season while the id stays put.
    """

    match_id: int
    date: str  # "YYYY-MM-DD HH:MM:SS" UTC
    season: int
    event_id: Optional[int]
    event_name: Optional[str]
    team1: int
    team2: int
    team1_name: Optional[str]
    team2_name: Optional[str]
    score1: int
    score2: int
    best_of: Optional[int]
    # The round this match was played in, as vlr labels it: "Group Stage:
    # Opening (A)", "Playoffs: Upper Final". No rating model reads it, but it is
    # the whole input to :mod:`valpred.eventfmt`, which recovers an event's
    # format from it — the structure a bracket simulation needs.
    event_series: Optional[str] = None
    # The bookmaker price vlr published for this match, if any. vlr shows only
    # ONE side per book, so this is a price for ``market_team`` (1 or 2) and not
    # a two-way market — see ``market_probability`` and the module docstring.
    market_team: Optional[int] = None
    market_odds: Optional[float] = None
    books: int = 0
    # The individual maps of the series, in the order they were played. Empty
    # when the caller asked for matches only, or when vlr published no map
    # breakdown. A match-level model ignores this; a map-level model is fitted
    # on it, which is where the extra data comes from (2.3 maps per match).
    maps: tuple[MapContest, ...] = ()
    # The five players each team fielded, as vlr player ids, read off the
    # match's combined scoreboard. Empty when the page published no scoreboard.
    # This is the information a results-only rating cannot have: a stand-in, a
    # benched star, or a roster that changed four of five players is invisible
    # in the match result but plain here.
    lineup1: tuple[int, ...] = ()
    lineup2: tuple[int, ...] = ()

    def market_probability(self, vig: float = 0.0) -> Optional[float]:
        """The market's probability that ``market_team`` wins.

        Decimal odds of 1.80 mean a 1 stake returns 1.80, so the price implies
        1/1.80 = 0.556. That figure includes the bookmaker's margin (the
        "overround" or vig), which inflates it; with only one side published the
        margin cannot be measured from the data, so ``vig`` divides it out at an
        assumed rate. ``vig=0`` leaves the inflated number, which is the
        market's most flattering reading.
        """
        if not self.market_odds or self.market_odds <= 1:
            return None
        return (1.0 / self.market_odds) / (1.0 + vig)

    def market_outcome(self) -> Optional[float]:
        """1.0 if ``market_team`` won, 0.0 if it lost."""
        if self.market_team is None:
            return None
        return self.outcome if self.market_team == 1 else 1.0 - self.outcome

    @property
    def outcome(self) -> float:
        """1.0 if team1 won, 0.0 if team2 won. Draws are filtered out upstream."""
        return 1.0 if self.score1 > self.score2 else 0.0

    @property
    def score_share1(self) -> float:
        """Team1's share of the maps won — the margin signal, in [0, 1]."""
        total = self.score1 + self.score2
        return 0.5 if total == 0 else self.score1 / total


def _market_prices(conn: sqlite3.Connection) -> dict[int, tuple[int, float, int]]:
    """Per match: which team was priced, the mean decimal price, and how many books.

    If books disagree on which side to show (rare), the side more books priced
    wins, and the match is dropped if they split evenly — a mixed average would
    not be a price for either team.
    """
    rows = conn.execute(
        "SELECT match_id, book, team, decimal_odds FROM odds WHERE decimal_odds > 1"
    ).fetchall()
    per_match: dict[int, dict[int, list[float]]] = {}
    for r in rows:
        per_match.setdefault(r["match_id"], {}).setdefault(r["team"], []).append(
            r["decimal_odds"]
        )
    out: dict[int, tuple[int, float, int]] = {}
    for match_id, by_team in per_match.items():
        ranked = sorted(by_team.items(), key=lambda kv: len(kv[1]), reverse=True)
        if len(ranked) > 1 and len(ranked[0][1]) == len(ranked[1][1]):
            continue
        team, prices = ranked[0]
        # Average the implied probabilities, not the prices: the average of two
        # odds is not the odds of the average probability.
        mean_p = sum(1.0 / o for o in prices) / len(prices)
        out[match_id] = (team, 1.0 / mean_p, len(prices))
    return out


def _map_results(
    conn: sqlite3.Connection,
    performance: Optional[dict[tuple[int, int], tuple[float, float]]] = None,
) -> dict[int, tuple[MapContest, ...]]:
    """Per match: its decided maps, in playing order.

    Maps with no winner recorded are dropped. Those are forfeits, unplayed
    maps of a series that ended early, and the handful of old pages vlr never
    published a scoreboard for — none of them is evidence about strength.
    """
    rows = conn.execute(
        """
        SELECT match_id, map_order, map_name, winner, team1_score, team2_score, picked_by
        FROM maps
        WHERE winner IN (1, 2)
        ORDER BY match_id, map_order
        """
    ).fetchall()
    performance = performance or {}
    per_match: dict[int, list[MapContest]] = {}
    for r in rows:
        perf = performance.get((r["match_id"], r["map_order"]))
        per_match.setdefault(r["match_id"], []).append(
            MapContest(
                map_order=r["map_order"],
                map_name=r["map_name"],
                winner=r["winner"],
                rounds1=r["team1_score"] or 0,
                rounds2=r["team2_score"] or 0,
                picked_by=r["picked_by"],
                perf1=perf[0] if perf else None,
                perf2=perf[1] if perf else None,
            )
        )
    return {mid: tuple(maps) for mid, maps in per_match.items()}


def _lineups(conn: sqlite3.Connection) -> dict[int, tuple[tuple[int, ...], tuple[int, ...]]]:
    """Per match: the player ids each team fielded, from the combined scoreboard.

    ``map_order = 0`` is vlr's "All Maps" tab, so one row per player per match
    however many maps they played. Ordered by descending ACS so the list reads
    best-first, which is only cosmetic - every model treats the five as a set.
    """
    rows = conn.execute(
        """
        SELECT match_id, team, player_id
        FROM player_stats
        WHERE map_order = 0 AND player_id IS NOT NULL
        ORDER BY match_id, team, COALESCE(acs, 0) DESC
        """
    ).fetchall()
    per_match: dict[int, dict[int, list[int]]] = {}
    for r in rows:
        per_match.setdefault(r["match_id"], {}).setdefault(r["team"], []).append(
            r["player_id"]
        )
    return {
        mid: (tuple(sides.get(1, ())), tuple(sides.get(2, ())))
        for mid, sides in per_match.items()
    }


def _map_performance(conn: sqlite3.Connection) -> dict[tuple[int, int], tuple[float, float]]:
    """Per (match, map): each team's mean player rating on that map."""
    rows = conn.execute(
        """
        SELECT match_id, map_order, team, AVG(rating2) AS mean_rating, COUNT(rating2) AS n
        FROM player_stats
        WHERE map_order > 0 AND rating2 IS NOT NULL
        GROUP BY match_id, map_order, team
        """
    ).fetchall()
    per_map: dict[tuple[int, int], dict[int, float]] = {}
    for r in rows:
        if r["n"] < 3:  # a half-published scoreboard is not a team average
            continue
        per_map.setdefault((r["match_id"], r["map_order"]), {})[r["team"]] = r["mean_rating"]
    return {
        key: (sides[1], sides[2])
        for key, sides in per_map.items()
        if 1 in sides and 2 in sides
    }


def load_contests(
    db: Path | str,
    tier: str = DEFAULT_TIER,
    include: Optional[str] = None,
    exclude: Optional[str] = None,
    min_season: Optional[int] = None,
    max_season: int = DEFAULT_MAX_SEASON,
    with_maps: bool = True,
    with_players: bool = True,
) -> list[Contest]:
    """Read finished matches as a chronological list of contests.

    ``tier`` picks a pair of default event-name regexes from :data:`TIERS`;
    passing ``include`` or ``exclude`` replaces that preset entirely. Ordering is by ``scheduled_at``,
    because every rating update depends on every earlier result and on nothing
    later — the single property that makes the backtest honest.
    """
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}; choose from {sorted(TIERS)}")
    # An explicit regex replaces the tier preset outright — both halves of it —
    # so that `--include-event 'Game Changers'` is not then undone by t1's own
    # exclusion of Game Changers.
    if include is not None or exclude is not None:
        default_include, default_exclude = include, exclude
    else:
        default_include, default_exclude = TIERS[tier]
    inc = re.compile(default_include, re.I) if default_include else None
    exc = re.compile(default_exclude, re.I) if default_exclude else None

    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    try:
        market = _market_prices(conn)
        lineups = _lineups(conn) if with_players else {}
        performance = _map_performance(conn) if (with_maps and with_players) else {}
        maps = _map_results(conn, performance) if with_maps else {}
        rows = conn.execute(
            """
            SELECT match_id, scheduled_at, event_id, event_name, event_series,
                   best_of,
                   team1_id, team2_id, team1_name, team2_name,
                   team1_score, team2_score
            FROM matches
            WHERE status = 'final'
              AND scheduled_at IS NOT NULL
              AND team1_id IS NOT NULL AND team2_id IS NOT NULL
              AND team1_score IS NOT NULL AND team2_score IS NOT NULL
              AND team1_score <> team2_score
            ORDER BY scheduled_at, match_id
            """
        ).fetchall()
    finally:
        conn.close()

    contests: list[Contest] = []
    for r in rows:
        name = r["event_name"] or ""
        season = _event_season(name) or int(r["scheduled_at"][:4])
        if season > max_season or (min_season is not None and season < min_season):
            continue
        if inc is not None and not inc.search(name):
            continue
        if exc is not None and exc.search(name):
            continue
        price = market.get(r["match_id"])
        contests.append(
            Contest(
                match_id=r["match_id"],
                date=r["scheduled_at"],
                season=season,
                event_id=r["event_id"],
                event_name=r["event_name"],
                event_series=r["event_series"],
                team1=r["team1_id"],
                team2=r["team2_id"],
                team1_name=r["team1_name"],
                team2_name=r["team2_name"],
                score1=r["team1_score"],
                score2=r["team2_score"],
                best_of=r["best_of"],
                market_team=price[0] if price else None,
                market_odds=round(price[1], 4) if price else None,
                books=price[2] if price else 0,
                maps=maps.get(r["match_id"], ()),
                lineup1=lineups.get(r["match_id"], ((), ()))[0],
                lineup2=lineups.get(r["match_id"], ((), ()))[1],
            )
        )
    return contests


_SEASON_RE = re.compile(r"\b(20\d{2})\b")


def _event_season(event_name: str) -> Optional[int]:
    """The season printed in an event name, if it carries one.

    The name is the authority on which season a match belongs to, because the
    2027 Kickoff qualifiers were played in 2026. Pre-2023 names carry no year,
    and then the caller falls back to the match date.
    """
    m = _SEASON_RE.search(event_name or "")
    return int(m.group(1)) if m else None


def summarise(contests: Iterable[Contest]) -> dict:
    """Counts a human can sanity-check a training set against."""
    contests = list(contests)
    if not contests:
        return {"contests": 0}
    seasons: dict[int, int] = {}
    with_odds = 0
    n_maps = 0
    with_map_detail = 0
    with_lineups = 0
    with_perf = 0
    players: set[int] = set()
    teams: set[int] = set()
    events: set[int] = set()
    for c in contests:
        seasons[c.season] = seasons.get(c.season, 0) + 1
        with_odds += c.market_odds is not None
        n_maps += len(c.maps)
        with_map_detail += bool(c.maps)
        with_lineups += bool(c.lineup1 and c.lineup2)
        with_perf += any(m.perf_gap() is not None for m in c.maps)
        players.update(c.lineup1)
        players.update(c.lineup2)
        teams.update((c.team1, c.team2))
        if c.event_id is not None:
            events.add(c.event_id)
    return {
        "contests": len(contests),
        "first": contests[0].date,
        "last": contests[-1].date,
        "teams": len(teams),
        "events": len(events),
        "per_season": dict(sorted(seasons.items())),
        "with_market_odds": with_odds,
        "odds_coverage": round(with_odds / len(contests), 3),
        "maps": n_maps,
        "maps_per_match": round(n_maps / len(contests), 2),
        "matches_with_map_detail": with_map_detail,
        "players": len(players),
        "matches_with_lineups": with_lineups,
        "lineup_coverage": round(with_lineups / len(contests), 3),
        "matches_with_player_ratings": with_perf,
    }
