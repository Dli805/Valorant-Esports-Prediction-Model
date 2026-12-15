"""Tournament formats, and how to play one out once.

### What this module is for

Everything before it in the project answers one question: *given two teams, who
wins this series?* A Pick'ems asks a different one — *who wins the event, who
makes playoffs, who finishes top four?* — and the two are not the same question.
A team with a 70% chance against anybody has only a 12% chance of winning six in
a row, while a team that merely has to survive a group of four does much better
than its match probabilities suggest at first glance, because the format gives it
two chances.

Turning match probabilities into finish probabilities needs the one thing a
rating model knows nothing about: **the shape of the tournament**. Who plays
whom, what happens to the loser, how many maps, who advances. That shape is what
this module represents, and :func:`play` is what walks it once.

### Why a graph of slots rather than a round-by-round loop

The obvious way to code a bracket is a loop: take eight teams, pair them up,
play, keep the winners, repeat. That works for single elimination and for
nothing else. A double-elimination bracket sends *losers* somewhere, a GSL group
sends the loser of the winners' match into a decider, and a playoff bracket's
entrants are the standings of a group stage that has not happened yet.

So the representation here is a small **directed acyclic graph**. Each fixture's
two sides are not teams but :class:`Slot` objects — placeholders that say where
the team will come from:

- :class:`Entrant` — a team that is simply in the draw.
- :class:`WinnerOf` / :class:`LoserOf` — resolved once the named fixture is
  played. This is what makes a lower bracket expressible at all: a team's path
  after a defeat is part of the format, not the end of its event.
- :class:`Placed` — the *n*-th team in a named stage's standings, which is how a
  playoff bracket is fed by a group stage that has not been played yet.

Playing the tournament is then one pass in topological order: resolve each
fixture's two slots, flip the biased coin, record the result. No format-specific
control flow, and a new format is a new set of fixtures rather than new code.
That is also what lets :mod:`valpred.eventfmt` *read a format off the data*
instead of needing a hand-written catalogue of every VCT bracket.

### The two kinds of stage

Not every format is a bracket. Round-robin and Swiss groups decide advancement
from a *table*, not from a tree, so they need a different primitive:

- A :class:`Bracket` stage is a list of fixtures whose slots refer to each
  other. Elimination brackets and GSL groups are both this.
- A :class:`Table` stage plays a set of fixtures and then *sorts* the teams by
  record. Round-robin is this with a fixed fixture list; Swiss is this with
  fixtures generated as it goes, because who you play in round three depends on
  whether you are 2-0 or 0-2.

Both hand the same thing to the outside: standings, best first, so
:class:`Placed` can read either.

### How a finish is decided, without knowing the format

A bracket's finishing order is not stored anywhere; it is implied. The rule used
here is **reverse order of elimination**: a team's event ends at its last
series, and if it lost that series it was eliminated there. Teams eliminated
later finish higher, the one team that never lost its last series is the
champion, and teams eliminated in the same round genuinely *tie* — a
double-elimination bracket does not rank its two lower-round-two losers, and
pretending otherwise would invent precision the format does not have.

Two refinements make it exact. Within a tie, fewer defeats ranks higher, then
more wins: that is what separates a GSL group's winner (2-0, never eliminated)
from the team that came second through the decider (2-1, also never eliminated).

This rule is why there is no table of per-format finishing positions in this
file. Single elimination, double elimination and a GSL group all fall out of the
same three lines, and so does any bracket vlr has not run yet.

### Where the randomness is, and where it is not

:func:`play` takes a ``p`` function — "what is team A's chance of beating team B
over this many maps?" — a random number generator, and nothing else. It
deliberately does **not** know about rating uncertainty: that belongs one level
up, in :mod:`valpred.simulate`, which draws a whole rating table before each
call to :func:`play`. Keeping the two apart is what lets the same bracket code be
driven by a point-estimate model or a sampled one, and the difference between
those two is the main subject of that module.

### Tiebreaks in a table, and an honest limitation

Real organisers break a tie on map difference, then round difference, then head
to head, then a tiebreaker match. A :class:`Table` here sorts on match wins, then
map difference, then a coin flip drawn from the rng (so a seeded run stays
reproducible). Head to head is deliberately left out: doing it properly needs
circular-tie rules that differ between organisers, and the error it would fix is
small next to the error already in the match probabilities. Where a tie is broken
by chance, that chance is the honest statement — "the tiebreak rules decide this
and we are not modelling them".
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

# "What is team a's chance of beating team b over ``best_of`` maps?"
ProbFn = Callable[[int, int, int], float]

DEFAULT_BEST_OF = 3


# -- slots: where a fixture's two sides come from ----------------------------


class Slot:
    """A placeholder for a team in a fixture, resolved while the event plays."""

    def teams(self) -> tuple[int, ...]:
        """Team ids this slot could hold, for counting a stage's entrants."""
        return ()

    def depends_on(self) -> tuple[str, ...]:
        return ()


@dataclass(frozen=True)
class Entrant(Slot):
    """A team that is in the draw from the start."""

    team: int

    def teams(self) -> tuple[int, ...]:
        return (self.team,)


@dataclass(frozen=True)
class WinnerOf(Slot):
    """Whoever wins the fixture with this key."""

    fixture: str

    def depends_on(self) -> tuple[str, ...]:
        return (self.fixture,)


@dataclass(frozen=True)
class LoserOf(Slot):
    """Whoever loses the fixture with this key."""

    fixture: str

    def depends_on(self) -> tuple[str, ...]:
        return (self.fixture,)


@dataclass(frozen=True)
class Placed(Slot):
    """The ``position``-th team (1-based) in ``stage``'s final standings."""

    stage: str
    position: int


# -- fixtures and stages -----------------------------------------------------


@dataclass(frozen=True)
class Fixture:
    """One series to be played: two slots, a length, and a label.

    ``key`` is how other slots refer to it and is unique inside a tournament.
    ``label`` is the human round name, kept so output can be read next to vlr's
    own ("Playoffs: Upper Final").
    """

    key: str
    side1: Slot
    side2: Slot
    best_of: int = DEFAULT_BEST_OF
    label: str = ""

    def dependencies(self) -> tuple[str, ...]:
        return self.side1.depends_on() + self.side2.depends_on()


@dataclass(frozen=True)
class Bracket:
    """A stage whose advancement is a tree: elimination brackets and GSL groups.

    ``advance`` is how many teams the stage sends on, kept for reporting and for
    the "did they make playoffs?" question a Pick'ems asks.
    """

    name: str
    fixtures: tuple[Fixture, ...]
    advance: int = 0
    label: str = ""

    kind = "bracket"


@dataclass(frozen=True)
class Table:
    """A stage decided by a table of records: round-robin, or Swiss.

    ``fixtures`` is the fixed fixture list of a round-robin. For Swiss it is
    empty and the record rules are set instead: the pairings cannot be written
    down in advance, because who a team plays in round three depends on whether
    it is 2-0 or 0-2.

    VCT's Swiss variant has no fixed number of rounds — a team is through at
    ``swiss_wins`` victories and out at ``swiss_losses`` defeats — so
    ``swiss_rounds`` is only a safety stop.
    """

    name: str
    entrants: tuple[int, ...]
    fixtures: tuple[Fixture, ...] = ()
    best_of: int = DEFAULT_BEST_OF
    advance: int = 0
    swiss_wins: int = 0
    swiss_losses: int = 0
    swiss_rounds: int = 0
    label: str = ""

    kind = "table"


Stage = Bracket | Table


@dataclass(frozen=True)
class Tournament:
    """A whole event: ordered stages, plus the names to print.

    Stages are played in order, so a later stage's :class:`Placed` slots can read
    an earlier stage's standings.
    """

    event_id: Optional[int]
    name: str
    stages: tuple[Stage, ...]
    names: dict[int, str] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    @property
    def entrants(self) -> tuple[int, ...]:
        seen: list[int] = []
        for stage in self.stages:
            for team in stage_entrants(stage):
                if team not in seen:
                    seen.append(team)
        return tuple(seen)

    @property
    def final_stage(self) -> str:
        return self.stages[-1].name

    def stage(self, name: str) -> Stage:
        for s in self.stages:
            if s.name == name:
                return s
        raise KeyError(name)

    def fixtures(self) -> list[Fixture]:
        out: list[Fixture] = []
        for s in self.stages:
            out.extend(s.fixtures)
        return out

    def describe(self) -> dict:
        """A readable summary: what the format actually is, stage by stage."""
        out: dict = {
            "event_id": self.event_id,
            "event": self.name,
            "entrants": len(self.entrants),
            "stages": [],
        }
        for s in self.stages:
            row: dict = {
                "name": s.name,
                "kind": s.kind,
                "fixtures": len(s.fixtures),
                "advance": s.advance,
            }
            # A stage fed by an earlier one has no team ids in it, only places,
            # so count the slots: that is its size either way.
            row["teams"] = len(stage_entrants(s)) or _slot_count(s)
            if isinstance(s, Table):
                if s.swiss_wins:
                    row["format"] = f"swiss ({s.swiss_wins}-0 through, 0-{s.swiss_losses} out)"
                    row["fixtures"] = "generated as it plays"
                else:
                    row["format"] = "round-robin"
            else:
                row["rounds"] = _round_order(s)
            out["stages"].append(row)
        if self.notes:
            out["notes"] = list(self.notes)
        return out


def _slot_count(stage: Stage) -> int:
    seen = {
        side
        for f in stage.fixtures
        for side in (f.side1, f.side2)
        if not isinstance(side, (WinnerOf, LoserOf))
    }
    return len(seen)


def _round_order(stage: Bracket) -> list[str]:
    seen: list[str] = []
    for f in stage.fixtures:
        if f.label and f.label not in seen:
            seen.append(f.label)
    return seen


def stage_entrants(stage: Stage) -> tuple[int, ...]:
    if isinstance(stage, Table):
        return stage.entrants
    seen: list[int] = []
    for f in stage.fixtures:
        for side in (f.side1, f.side2):
            for team in side.teams():
                if team not in seen:
                    seen.append(team)
    return tuple(seen)


# -- results -----------------------------------------------------------------


@dataclass
class Played:
    """One simulated series."""

    key: str
    stage: str
    label: str
    team1: int
    team2: int
    best_of: int
    p1: float
    winner: int
    loser: int
    maps_w: int = 0
    maps_l: int = 0


@dataclass
class Result:
    """The outcome of one simulated tournament.

    ``order`` is the finishing order as *tie blocks*: ``[[a], [b], [c, d]]``
    means a first, b second, c and d joint third. That shape is the point — see
    the module docstring on reverse order of elimination.
    """

    order: list[list[int]]
    standings: dict[str, list[list[int]]]
    matches: list[Played]

    def placing(self) -> dict[int, tuple[int, int]]:
        """Team -> (best, worst) finishing position, 1-based."""
        out: dict[int, tuple[int, int]] = {}
        pos = 1
        for block in self.order:
            for team in block:
                out[team] = (pos, pos + len(block) - 1)
            pos += len(block)
        return out

    def champion(self) -> Optional[int]:
        if self.order and len(self.order[0]) == 1:
            return self.order[0][0]
        return None

    def flat(self) -> list[int]:
        return [t for block in self.order for t in block]


# -- playing one tournament --------------------------------------------------


@dataclass
class Record:
    """A team's running record inside one stage."""

    team: int
    wins: int = 0
    losses: int = 0
    map_diff: int = 0
    round_diff: int = 0
    last_index: int = -1
    last_label: str = ""
    last_lost: bool = False
    played: list[int] = field(default_factory=list)


def play(
    tournament: Tournament,
    p: ProbFn,
    rng: random.Random,
    maps_fn: Optional[Callable[[int, float, random.Random], tuple[int, int]]] = None,
) -> Result:
    """Play the whole event out once.

    ``p(a, b, best_of)`` is the probability that ``a`` beats ``b`` over that many
    maps. The series itself is *not* simulated map by map: the match probability
    already comes from composing maps
    (:func:`valpred.maprate.series_probability`), so flipping one coin at the
    series level gives the same distribution over winners and avoids composing
    twice. ``maps_fn`` supplies a map score, which only a table stage needs, for
    the map-difference tiebreak.
    """
    maps_fn = maps_fn or draw_maps
    winners: dict[str, int] = {}
    losers: dict[str, int] = {}
    standings: dict[str, list[list[int]]] = {}
    matches: list[Played] = []

    def resolve(slot: Slot) -> int:
        if isinstance(slot, Entrant):
            return slot.team
        if isinstance(slot, WinnerOf):
            return winners[slot.fixture]
        if isinstance(slot, LoserOf):
            return losers[slot.fixture]
        if isinstance(slot, Placed):
            flat = [t for block in standings[slot.stage] for t in block]
            return flat[slot.position - 1]
        raise TypeError(f"unknown slot {slot!r}")

    for stage in tournament.stages:
        records: dict[int, Record] = {}

        def note(played: Played) -> None:
            for team in (played.winner, played.loser):
                records.setdefault(team, Record(team=team))
            w, l = records[played.winner], records[played.loser]
            w.wins += 1
            l.losses += 1
            diff = played.maps_w - played.maps_l
            w.map_diff += diff
            l.map_diff -= diff
            w.played.append(played.loser)
            l.played.append(played.winner)
            idx = len(matches)
            w.last_index, w.last_label, w.last_lost = idx, played.label, False
            l.last_index, l.last_label, l.last_lost = idx, played.label, True
            matches.append(played)

        def run(fixture: Fixture) -> Played:
            t1, t2 = resolve(fixture.side1), resolve(fixture.side2)
            p1 = p(t1, t2, fixture.best_of)
            won = rng.random() < p1
            winner, loser = (t1, t2) if won else (t2, t1)
            winners[fixture.key] = winner
            losers[fixture.key] = loser
            maps_w, maps_l = maps_fn(fixture.best_of, p1 if won else 1 - p1, rng)
            played = Played(
                key=fixture.key,
                stage=stage.name,
                label=fixture.label,
                team1=t1,
                team2=t2,
                best_of=fixture.best_of,
                p1=p1,
                winner=winner,
                loser=loser,
                maps_w=maps_w,
                maps_l=maps_l,
            )
            note(played)
            return played

        if isinstance(stage, Table) and (stage.swiss_wins or stage.swiss_rounds):
            for team in stage.entrants:
                records.setdefault(team, Record(team=team))
            _play_swiss(stage, rng, run, records)
            standings[stage.name] = [[t] for t in table_order(records.values(), rng)]
        elif isinstance(stage, Table):
            for team in stage.entrants:
                records.setdefault(team, Record(team=team))
            for fixture in order_fixtures(stage.fixtures):
                run(fixture)
            standings[stage.name] = [[t] for t in table_order(records.values(), rng)]
        else:
            for fixture in order_fixtures(stage.fixtures):
                run(fixture)
            standings[stage.name] = elimination_order(records.values())

    order = _event_order(tournament, standings)
    return Result(order=order, standings=standings, matches=matches)


def _event_order(
    tournament: Tournament, standings: dict[str, list[list[int]]]
) -> list[list[int]]:
    """The event's finishing order: the final stage, then whoever it never saw.

    A team knocked out in the group stage finished below everyone who reached
    playoffs, and among those teams the earlier stage's own standings say who
    was closest. Working backwards through the stages gets that right without
    any per-format bookkeeping.
    """
    order: list[list[int]] = []
    seen: set[int] = set()
    for stage in reversed(tournament.stages):
        for block in standings.get(stage.name, []):
            fresh = [t for t in block if t not in seen]
            if fresh:
                order.append(fresh)
                seen.update(fresh)
    missing = [t for t in tournament.entrants if t not in seen]
    if missing:
        order.append(missing)
    return order


def order_fixtures(fixtures: Sequence[Fixture]) -> list[Fixture]:
    """Topological sort: a fixture is playable once its inputs are decided."""
    by_key = {f.key: f for f in fixtures}
    done: set[str] = set()
    out: list[Fixture] = []
    remaining = list(fixtures)
    while remaining:
        ready = [
            f
            for f in remaining
            if all(dep in done or dep not in by_key for dep in f.dependencies())
        ]
        if not ready:
            raise ValueError(
                "bracket has a cycle or a dangling reference: "
                + ", ".join(f.key for f in remaining)
            )
        for f in ready:
            out.append(f)
            done.add(f.key)
            remaining.remove(f)
    return out


def elimination_order(records) -> list[list[int]]:
    """Reverse order of elimination — a bracket's finishing order.

    See the module docstring. Teams are ordered by: not eliminated before
    eliminated, then fewer defeats, then more wins, then eliminated later before
    eliminated earlier.

    The order of those terms matters and is not arbitrary. Record comes before
    "when were you knocked out" because a team's record is the thing the bracket
    is actually measuring: in a GSL group both qualifiers end on a win, and what
    separates first (2-0) from second (2-1) is the defeat, not the calendar.
    The match index only settles teams that are identical on everything else,
    and it keeps the output deterministic.

    Teams knocked out in the *same labelled round* with the same record are then
    collapsed into one tie block, because that is what the bracket says: two
    lower-round-two losers finished 5th-6th and nothing in the format separates
    them. Grouping on the round label rather than on the match index is the
    point — two matches in the same round are different matches but the same
    finish.
    """
    rows = list(records)
    if not rows:
        return []

    def rank(r: Record) -> tuple:
        # ``last_lost`` False means the team's run ended on a win, so it was
        # never eliminated inside this stage. Those rank first.
        return (0 if r.last_lost else -1, r.losses, -r.wins, -r.last_index)

    def tie(r: Record) -> tuple:
        return (0 if r.last_lost else -1, r.losses, -r.wins, r.last_label)

    rows.sort(key=rank)
    out: list[list[int]] = []
    last: Optional[tuple] = None
    for r in rows:
        if out and tie(r) == last:
            out[-1].append(r.team)
        else:
            out.append([r.team])
        last = tie(r)
    return out


def table_order(records, rng: random.Random) -> list[int]:
    """Sort a table: wins, then map difference, then round difference, then luck.

    The coin flip stands for the tiebreak rules the model does not implement
    (see the module docstring); drawing it from the rng keeps a seeded run
    reproducible. ``round_diff`` is only populated where the real round scores
    are known — a simulated series has no rounds — so in a simulation the sort
    effectively stops at map difference.
    """
    rows = list(records)
    tiebreak = {r.team: rng.random() for r in rows}
    rows.sort(
        key=lambda r: (r.wins, r.map_diff, r.round_diff, tiebreak[r.team]), reverse=True
    )
    return [r.team for r in rows]


def draw_maps(best_of: int, p_winner: float, rng: random.Random) -> tuple[int, int]:
    """A map score for a series the simulation only knows the winner of.

    The winner takes the maps it needed; how many the loser took is drawn from
    the negative-binomial-style distribution the per-map probability implies,
    conditioned on the winner having won. It is not a model of map scores — it
    exists so "they are level on wins, who had the better map difference?" has an
    answer with roughly the right spread, which is all a tiebreak needs.
    """
    needed = best_of // 2 + 1
    if needed <= 1:
        return 1, 0
    # Invert the series composition crudely: a p_winner of 0.5 means even maps,
    # a p_winner near 1 means a sweep. This is a shape, not a fitted model, and
    # ``p_winner`` below 0.5 (the underdog won) simply means even maps.
    edge = max(0.0, min(1.0, p_winner) - 0.5)
    p_map = min(0.95, 0.5 + 0.7 * math.sqrt(edge))
    weights = []
    for lost in range(needed):
        # Ways to arrange ``lost`` defeats among the first needed+lost-1 maps.
        ways = math.comb(needed + lost - 1, lost)
        weights.append(ways * p_map**needed * (1 - p_map) ** lost)
    total = sum(weights) or 1.0
    draw = rng.random() * total
    acc = 0.0
    for lost, w in enumerate(weights):
        acc += w
        if draw <= acc:
            return needed, lost
    return needed, needed - 1


def _play_swiss(
    stage: Table,
    rng: random.Random,
    run: Callable[[Fixture], Played],
    records: dict[int, Record],
) -> None:
    """Swiss pairing: each round, teams on the same record play each other.

    The real system pairs inside a record bucket by seed and avoids rematches;
    this shuffles inside the bucket and avoids rematches where it can. The
    difference matters much less than it looks, because what a Swiss stage
    decides — who reaches three wins before three losses — depends on a team's
    record far more than on which particular 1-1 team it happened to draw.
    """
    need_w = stage.swiss_wins or 3
    need_l = stage.swiss_losses or need_w
    limit = stage.swiss_rounds or 2 * (need_w + need_l)
    for rnd in range(1, limit + 1):
        live = [r for r in records.values() if r.wins < need_w and r.losses < need_l]
        if len(live) < 2:
            break
        buckets: dict[tuple[int, int], list[Record]] = {}
        for r in live:
            buckets.setdefault((r.wins, r.losses), []).append(r)
        pool: list[Record] = []
        for key in sorted(buckets, key=lambda k: (-k[0], k[1])):
            group = buckets[key]
            rng.shuffle(group)
            pool.extend(group)
        pair_no = 0
        while len(pool) > 1:
            a = pool.pop(0)
            idx = 0
            for cand, r in enumerate(pool):
                if r.team not in a.played:
                    idx = cand
                    break
            b = pool.pop(idx)
            pair_no += 1
            run(
                Fixture(
                    key=f"{stage.name}-r{rnd}-m{pair_no}",
                    side1=Entrant(a.team),
                    side2=Entrant(b.team),
                    best_of=stage.best_of,
                    label=f"Round {rnd}",
                )
            )


# -- format builders ---------------------------------------------------------
#
# The shapes VCT actually runs, as functions, so a hand-written spec and the
# inference in :mod:`valpred.eventfmt` produce exactly the same objects.


def gsl_group(name: str, teams: Sequence[int], best_of: int = 3) -> Bracket:
    """A four-team double-elimination group: the VCT group stage's unit.

    Two opening matches; the winners meet for first place and a guaranteed slot;
    the losers meet and one is out; the loser of the winners' match plays the
    winner of the elimination match for the second slot. Every team gets at
    least two series, which is the point of the format — one bad day knocks you
    out of single elimination but not out of this.
    """
    if len(teams) != 4:
        raise ValueError(f"a GSL group needs 4 teams, got {len(teams)}")
    a, b, c, d = teams
    return Bracket(
        name=name,
        advance=2,
        fixtures=(
            Fixture(f"{name}-o1", Entrant(a), Entrant(b), best_of, "Opening"),
            Fixture(f"{name}-o2", Entrant(c), Entrant(d), best_of, "Opening"),
            Fixture(
                f"{name}-w", WinnerOf(f"{name}-o1"), WinnerOf(f"{name}-o2"), best_of, "Winner's"
            ),
            Fixture(
                f"{name}-e", LoserOf(f"{name}-o1"), LoserOf(f"{name}-o2"), best_of, "Elimination"
            ),
            Fixture(
                f"{name}-d", LoserOf(f"{name}-w"), WinnerOf(f"{name}-e"), best_of, "Decider"
            ),
        ),
    )


def round_robin(name: str, teams: Sequence[int], best_of: int = 3, advance: int = 2) -> Table:
    """Everyone plays everyone once; the table decides who goes through."""
    teams = list(teams)
    fixtures = tuple(
        Fixture(f"{name}-{a}-{b}", Entrant(a), Entrant(b), best_of, "Round robin")
        for i, a in enumerate(teams)
        for b in teams[i + 1 :]
    )
    return Table(
        name=name,
        entrants=tuple(teams),
        fixtures=fixtures,
        best_of=best_of,
        advance=advance,
    )


def swiss(
    name: str,
    teams: Sequence[int],
    wins: int = 3,
    losses: int = 3,
    best_of: int = 3,
    advance: Optional[int] = None,
) -> Table:
    """A Swiss stage: keep playing until you have ``wins`` wins or ``losses`` losses."""
    teams = list(teams)
    return Table(
        name=name,
        entrants=tuple(teams),
        best_of=best_of,
        swiss_wins=wins,
        swiss_losses=losses,
        advance=advance if advance is not None else len(teams) // 2,
    )


_ROUND_NAMES = {2: "Final", 4: "Semifinals", 8: "Quarterfinals"}


def single_elim(
    name: str,
    slots: Sequence[Slot],
    best_of: int = 3,
    final_best_of: Optional[int] = None,
) -> Bracket:
    """A single-elimination bracket over ``slots``, which need not be teams.

    Taking :class:`Slot` objects rather than team ids is what lets a playoff
    bracket be fed by group standings: ``Placed("group-a", 1)`` is a perfectly
    good side of a quarterfinal.
    """
    n = len(slots)
    if n < 2 or n & (n - 1):
        raise ValueError(f"single elimination needs a power of two, got {n}")
    fixtures: list[Fixture] = []
    current = list(slots)
    rnd = 0
    while len(current) > 1:
        rnd += 1
        label = _ROUND_NAMES.get(len(current), f"Round of {len(current)}")
        nxt: list[Slot] = []
        for i in range(0, len(current), 2):
            key = f"{name}-r{rnd}-{i // 2 + 1}"
            bo = final_best_of if (len(current) == 2 and final_best_of) else best_of
            fixtures.append(Fixture(key, current[i], current[i + 1], bo, label))
            nxt.append(WinnerOf(key))
        current = nxt
    return Bracket(name=name, fixtures=tuple(fixtures), advance=1)


def double_elim(
    name: str,
    slots: Sequence[Slot],
    best_of: int = 3,
    final_best_of: Optional[int] = None,
) -> Bracket:
    """A standard double-elimination bracket: lose twice and you are out.

    The wiring is the conventional one. The upper bracket is a single
    elimination tree; each upper round's losers drop into the lower bracket,
    where they meet the survivors of the previous lower round. The grand final
    is the upper winner against whoever came through the lower side.
    """
    n = len(slots)
    if n < 2 or n & (n - 1):
        raise ValueError(f"double elimination needs a power of two, got {n}")
    fixtures: list[Fixture] = []
    upper = list(slots)
    upper_rounds: list[list[str]] = []
    rnd = 0
    while len(upper) > 1:
        rnd += 1
        label = (
            "Upper Final"
            if len(upper) == 2
            else f"Upper {_ROUND_NAMES.get(len(upper), f'Round of {len(upper)}')}"
        )
        keys, nxt = [], []
        for i in range(0, len(upper), 2):
            key = f"{name}-u{rnd}-{i // 2 + 1}"
            fixtures.append(Fixture(key, upper[i], upper[i + 1], best_of, label))
            keys.append(key)
            nxt.append(WinnerOf(key))
        upper_rounds.append(keys)
        upper = nxt
    upper_final = upper_rounds[-1][0]

    # Lower bracket: start with the first upper round's losers paired off, then
    # alternate "survivors vs the next upper round's losers" and "survivors
    # against each other", which is how a real lower bracket keeps its size
    # halving in step with the upper one.
    lower: list[Slot] = [LoserOf(k) for k in upper_rounds[0]]
    lr = 0
    # Every upper round *except the final* drops its losers into the lower
    # bracket here. The upper final's loser is held back deliberately: it enters
    # at the Lower Final, which is the whole shape of a double-elimination
    # bracket, and dropping it in earlier would let it be eliminated twice.
    for drop in upper_rounds[1:-1]:
        lr += 1
        keys = []
        for i in range(0, len(lower), 2):
            key = f"{name}-l{lr}-{i // 2 + 1}"
            fixtures.append(Fixture(key, lower[i], lower[i + 1], best_of, f"Lower Round {lr}"))
            keys.append(key)
        survivors: list[Slot] = [WinnerOf(k) for k in keys]
        lr += 1
        keys = []
        # Pair the survivors against the dropping teams in reverse, the usual
        # convention for keeping teams from the same upper match apart.
        for i, (surv, dropped) in enumerate(zip(survivors, reversed(drop))):
            key = f"{name}-l{lr}-{i + 1}"
            fixtures.append(Fixture(key, surv, LoserOf(dropped), best_of, f"Lower Round {lr}"))
            keys.append(key)
        lower = [WinnerOf(k) for k in keys]
    while len(lower) > 1:
        lr += 1
        keys = []
        for i in range(0, len(lower), 2):
            key = f"{name}-l{lr}-{i // 2 + 1}"
            fixtures.append(Fixture(key, lower[i], lower[i + 1], best_of, f"Lower Round {lr}"))
            keys.append(key)
        lower = [WinnerOf(k) for k in keys]
    lower_final = f"{name}-lf"
    fixtures.append(Fixture(lower_final, lower[0], LoserOf(upper_final), best_of, "Lower Final"))
    fixtures.append(
        Fixture(
            f"{name}-gf",
            WinnerOf(upper_final),
            WinnerOf(lower_final),
            final_best_of or best_of,
            "Grand Final",
        )
    )
    return Bracket(name=name, fixtures=tuple(fixtures), advance=1)


__all__ = [
    "Bracket",
    "Entrant",
    "Fixture",
    "LoserOf",
    "Placed",
    "Played",
    "Record",
    "Result",
    "Slot",
    "Stage",
    "Table",
    "Tournament",
    "WinnerOf",
    "double_elim",
    "draw_maps",
    "elimination_order",
    "gsl_group",
    "order_fixtures",
    "play",
    "round_robin",
    "single_elim",
    "stage_entrants",
    "swiss",
    "table_order",
]
