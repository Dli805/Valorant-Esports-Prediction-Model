"""Plain dataclasses for the records the pipeline produces."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class MapResult:
    """One map (vlr calls it a "game") inside a match."""

    game_id: Optional[int]
    match_id: int
    map_order: int
    map_name: str
    team1_score: Optional[int]
    team2_score: Optional[int]
    winner: Optional[int]  # 1, 2, or None (draw / not played)
    picked_by: Optional[int]  # 1, 2, or None for the decider
    duration_seconds: Optional[int] = None
    team1_ct_rounds: Optional[int] = None
    team1_t_rounds: Optional[int] = None
    team2_ct_rounds: Optional[int] = None
    team2_t_rounds: Optional[int] = None
    # vlr publishes only the two regulation halves, so overtime rounds are the
    # remainder of the final score. None when the halves are not published.
    team1_ot_rounds: Optional[int] = None
    team2_ot_rounds: Optional[int] = None
    overtime: Optional[bool] = None

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Odds:
    """Pre-match decimal odds posted by a bookmaker, as displayed on vlr."""

    match_id: int
    book: str
    team: int  # 1 or 2
    decimal_odds: float

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class PlayerStat:
    """One player's line on one scoreboard of a match.

    vlr prints a scoreboard per map *and* a combined one for the whole series.
    Both are stored, distinguished by ``map_order``: ``0`` is the series total
    (vlr's "All Maps" tab), ``1..n`` are the individual maps in playing order.
    The ``map_order == 0`` rows are the match's **lineup** - five players per
    team, which is the thing a rating built on results alone cannot see.

    ``team`` is 1 or 2, the same numbering as the parent match, so a model
    never has to care which way round vlr listed the teams.
    """

    match_id: int
    map_order: int  # 0 = the whole series, 1..n = that map
    team: int  # 1 or 2
    player_id: Optional[int]
    player_name: Optional[str]
    team_tag: Optional[str] = None  # the short tag vlr prints under the name
    agents: Optional[str] = None  # comma-separated, in the order vlr lists them
    rating2: Optional[float] = None  # vlr's own composite "Rating 2.0"
    acs: Optional[float] = None  # average combat score
    kills: Optional[int] = None
    deaths: Optional[int] = None
    assists: Optional[int] = None
    kd_diff: Optional[int] = None
    kast_pct: Optional[float] = None  # kill/assist/trade/survive %, 0-100
    adr: Optional[float] = None  # average damage per round
    hs_pct: Optional[float] = None  # headshot %, 0-100
    first_kills: Optional[int] = None
    first_deaths: Optional[int] = None
    fk_diff: Optional[int] = None

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class MatchStub:
    """A match as listed on /matches, /matches/results or an event page."""

    match_id: int
    url: str
    event_name: Optional[str] = None
    series: Optional[str] = None
    status: Optional[str] = None
    team1_name: Optional[str] = None
    team2_name: Optional[str] = None
    team1_score: Optional[int] = None
    team2_score: Optional[int] = None
    # "YYYY-MM-DD" from the date header the match is listed under, when the
    # listing publishes one. Lets a backfill drop out-of-window matches before
    # spending a request on the match page.
    date: Optional[str] = None


@dataclass
class EventStub:
    """An event (tournament) as listed on /events.

    ``event_id`` is the number in the vlr URL (/event/2470/... -> 2470); it is
    the handle every other event page is addressed by.
    """

    event_id: int
    url: str
    name: Optional[str] = None
    status: Optional[str] = None  # completed / ongoing / upcoming
    prize: Optional[str] = None
    dates: Optional[str] = None  # as printed, e.g. "Sep 12\u2014Oct 5"; no year
    region: Optional[str] = None  # flag code, e.g. "us", "eu"


@dataclass
class Match:
    """A fully parsed match page."""

    match_id: int
    url: str
    scheduled_at: Optional[str]  # "YYYY-MM-DD HH:MM:SS" UTC, as vlr publishes it
    status: Optional[str]  # final / live / upcoming
    best_of: Optional[int]
    patch: Optional[str]
    event_id: Optional[int]
    event_name: Optional[str]
    event_series: Optional[str]
    team1_id: Optional[int]
    team1_name: Optional[str]
    team2_id: Optional[int]
    team2_name: Optional[str]
    team1_score: Optional[int]
    team2_score: Optional[int]
    winner: Optional[int]  # 1, 2, or None
    veto_note: Optional[str] = None
    maps: list[MapResult] = field(default_factory=list)
    odds: list[Odds] = field(default_factory=list)
    players: list[PlayerStat] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("maps", None)
        d.pop("odds", None)
        d.pop("players", None)
        return d
