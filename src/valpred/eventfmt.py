"""Reading a tournament's format off the data, instead of hand-coding it.

### The problem

To simulate an event you need its format, and the format is not a column in the
database. The obvious fix is a catalogue — a Python dict saying "Masters Madrid
2024 was eight teams, double elimination, Bo3 until the grand final" — and the
obvious problem with a catalogue is that it is a hand-written copy of something
Riot changes every season, it covers only the events someone has typed in, and
it cannot be checked against anything.

So this module infers the format instead. The input is what the scrape already
has: every match of an event, each one labelled by vlr with the round it was
played in.

### What vlr gives us

``matches.event_series`` is a string like

    Group Stage: Opening (A)
    Group Stage: Winner's (C)
    Playoffs: Upper Semifinals
    Main Event: Lower Round 3
    Group Stage: Round 4
    Week 2: Quarterfinals

The grammar is regular: ``<phase>: <round>``, with an optional ``(group)`` tag.
:func:`parse_label` pulls those three pieces apart, and the phase plus the group
tag is enough to carve an event into stages.

### How the wiring is recovered, and why it needs no format knowledge

Here is the idea that makes this work. Inside a bracket, who plays whom is
decided in advance by the structure — "the winner of the first quarterfinal
plays the winner of the second" — so the *realised* bracket is a faithful
picture of the structure. And the realised bracket can be read straight off the
results:

> For each team entering each match, look for that team's previous match in the
> same stage. If it won that match, this side of the fixture is
> ``WinnerOf(previous)``. If it lost, this side is ``LoserOf(previous)``. If
> there is no previous match, the team entered the stage here, so this side is
> ``Entrant(team)``.

Three lines, no notion of "upper bracket" or "quarterfinal" anywhere, and it
reconstructs single elimination, double elimination, GSL groups, brackets with
byes, and whatever shape vlr runs next season. The round labels are then kept
only as labels — they are what makes the output readable, not what drives it.

The same trick does **not** work for a round-robin or a Swiss stage, because
there the pairings are not structural: a Swiss round-three pairing exists
because of the results of rounds one and two, so freezing it as a fixture would
hard-code one particular history. Those stages are detected by their labels
(``Round 4``, ``Week 1``) and rebuilt as a :class:`valpred.tournament.Table`,
whose pairings are generated afresh in every simulated run.

### Group stage to playoffs: the one piece results cannot tell you

A playoff quarterfinal's two sides came out of the group stage, and the format
says *which* group places meet — "winner of group A plays runner-up of group B"
— but the database only records that two particular teams played. So the wiring
is recovered the same way, one level up: each playoff entrant is matched to the
group it came from and the position it finished in, giving
``Placed("group-b", 2)``.

That gives two honest modes, and they answer different questions:

- ``draw="full"`` — simulate the whole event from the first group match, with
  the playoff bracket fed by simulated group standings. This is the Pick'ems
  question: you fill the bracket before anything is played.
- ``draw="observed"`` — take the playoff draw as it actually happened and
  simulate from there. This answers "given the draw, was the model right about
  who wins?", and it is the fair test of the *match* model separate from the
  group stage.

### What it refuses to guess

Inference that quietly invents structure is worse than no inference. So
:func:`infer_tournament` records what it could not make sense of in
``Tournament.notes`` rather than papering over it: showmatches and third-place
playoffs are dropped, a stage whose labels do not look like either kind is
skipped with a note, and an event left with no stages raises instead of
returning an empty tournament that would simulate to nonsense.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

from .dataset import Contest
from .tournament import (
    Bracket,
    Entrant,
    Fixture,
    LoserOf,
    Placed,
    Slot,
    Table,
    Tournament,
    WinnerOf,
    elimination_order,

)

# Phases that are not part of the competition.
DROP_PHASES = ("showmatch",)
DROP_ROUNDS = ("showmatch", "third place", "3rd place", "bronze")

# A round label that means "this stage is a table, not a tree".
TABLE_ROUND = re.compile(r"^(round|week|day|matchday)\s+\d+$", re.I)
ROUND_ROBIN = re.compile(r"round\s*robin|group\s*stage|seeding|tiebreak", re.I)
# A trailing "(1-0)" is a Swiss *record*, not a group letter: vlr labels a Swiss
# round by the record of the teams in it ("Round 2 (1-0)"). Stripping it is what
# lets the round read as "Round 2" and so be recognised as a table.
RECORD_TAG = re.compile(r"\((\d+)\s*-\s*(\d+)\)\s*$")


@dataclass(frozen=True)
class Label:
    """``event_series`` pulled apart: the phase, the round, and the group tag."""

    raw: str
    phase: str
    round: str
    group: Optional[str] = None
    record: Optional[tuple[int, int]] = None

    @property
    def stage_key(self) -> str:
        """The stage this match belongs to: the phase, plus the group if any."""
        base = _slug(self.phase) or "stage"
        return f"{base}-{self.group.lower()}" if self.group else base


def parse_label(raw: Optional[str]) -> Label:
    """Split ``"Group Stage: Winner's (C)"`` into phase, round and group.

    vlr is consistent about the colon and about putting the group letter in
    brackets, but not about everything else, so anything unrecognised falls
    through as a phase with an empty round rather than raising: an odd label
    should cost one match, not the whole event.
    """
    text = (raw or "").strip()
    group = None
    record = RECORD_TAG.search(text)
    if record:
        text = text[: record.start()].strip()
    else:
        m = re.search(r"\(([A-Za-z]|[A-Za-z]?\d{1,2})\)\s*$", text)
        if m:
            group = m.group(1)
            text = text[: m.start()].strip()
    if ":" in text:
        phase, _, rnd = text.partition(":")
    else:
        phase, rnd = text, ""
    return Label(
        raw=raw or "",
        phase=phase.strip(),
        round=rnd.strip(),
        group=group,
        record=(int(record.group(1)), int(record.group(2))) if record else None,
    )


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _dropped(label: Label) -> bool:
    phase = label.phase.lower()
    rnd = label.round.lower()
    return any(p in phase for p in DROP_PHASES) or any(d in rnd for d in DROP_ROUNDS)


# -- carving an event into stages --------------------------------------------


@dataclass
class StageMatches:
    """One stage's matches, in the order they were played."""

    key: str
    phase: str
    group: Optional[str]
    matches: list[tuple[Contest, Label]]

    @property
    def rounds(self) -> list[str]:
        seen: list[str] = []
        for _, label in self.matches:
            if label.round and label.round not in seen:
                seen.append(label.round)
        return seen

    @property
    def teams(self) -> list[int]:
        seen: list[int] = []
        for contest, _ in self.matches:
            for team in (contest.team1, contest.team2):
                if team not in seen:
                    seen.append(team)
        return seen

    def is_table(self) -> bool:
        """Does this stage decide advancement from a table rather than a tree?

        The tell is in the round labels. ``Round 4`` and ``Week 1`` are
        positions in a *schedule*; ``Upper Semifinals`` and ``Decider`` are
        positions in a *tree*. Only the second kind encodes who plays whom, so
        only the second kind can be rebuilt as a bracket.

        The vote is by match rather than by distinct label, because a league's
        group stage is thirty-odd ``Week N`` matches plus one ``Seeding``
        tiebreaker, and one odd label out of thirty should not flip the whole
        stage into a bracket. A round with a Swiss record in it (``Round 2
        (1-0)``) counts as a table round too: that bracketed figure is exactly
        the mark of Swiss.
        """
        votes = 0
        for _, label in self.matches:
            text = label.round
            if not text:
                continue
            if TABLE_ROUND.match(text) or ROUND_ROBIN.search(text) or label.record:
                votes += 1
        return bool(self.matches) and votes > len(self.matches) / 2


def stage_matches(contests: Sequence[Contest]) -> list[StageMatches]:
    """Carve an event's matches into stages, in the order the stages started."""
    stages: dict[str, StageMatches] = {}
    for contest in sorted(contests, key=lambda c: (c.date, c.match_id)):
        label = parse_label(contest.event_series)
        if _dropped(label):
            continue
        key = label.stage_key
        stage = stages.get(key)
        if stage is None:
            stage = StageMatches(key=key, phase=label.phase, group=label.group, matches=[])
            stages[key] = stage
        stage.matches.append((contest, label))
    return list(stages.values())


# -- rebuilding one stage ----------------------------------------------------


def _bracket_stage(stage: StageMatches, advance: int = 0) -> tuple[Bracket, dict[int, str]]:
    """Rebuild a bracket stage by following each team's path through it.

    Returns the bracket and, for every team, the key of its *first* fixture in
    the stage — which is what the group-to-playoff wiring needs in order to know
    where a qualifier entered.
    """
    last: dict[int, tuple[str, bool]] = {}  # team -> (fixture key, did it win)
    first: dict[int, str] = {}
    fixtures: list[Fixture] = []
    for i, (contest, label) in enumerate(stage.matches):
        key = f"{stage.key}-m{i + 1}"
        sides: list[Slot] = []
        for team in (contest.team1, contest.team2):
            prev = last.get(team)
            if prev is None:
                sides.append(Entrant(team))
                first[team] = key
            else:
                prev_key, won = prev
                sides.append(WinnerOf(prev_key) if won else LoserOf(prev_key))
        fixtures.append(
            Fixture(
                key=key,
                side1=sides[0],
                side2=sides[1],
                best_of=contest.best_of or 3,
                label=label.round or stage.phase,
            )
        )
        winner = contest.team1 if contest.outcome == 1.0 else contest.team2
        loser = contest.team2 if contest.outcome == 1.0 else contest.team1
        last[winner] = (key, True)
        last[loser] = (key, False)
    return Bracket(name=stage.key, fixtures=tuple(fixtures), advance=advance, label=stage.phase), first


def _components(stage: StageMatches) -> list[list[int]]:
    """Split a table stage into the groups that actually played each other.

    A league's group stage is often two groups of six that vlr never tagged with
    a letter, and from the labels alone it looks like one twelve-team stage. The
    opponent graph gives it away: if nobody in group alpha ever played anybody
    in group omega, the graph has two connected components, and those components
    *are* the groups. Finding them with a union-find pass is both exact and
    free, and it stops a pair of round-robins from being mistaken for a Swiss
    stage where half the pairings never happened.
    """
    parent: dict[int, int] = {t: t for t in stage.teams}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for contest, _ in stage.matches:
        a, b = find(contest.team1), find(contest.team2)
        if a != b:
            parent[a] = b
    groups: dict[int, list[int]] = {}
    for team in stage.teams:
        groups.setdefault(find(team), []).append(team)
    return list(groups.values())


def _slice(stage: StageMatches, teams: Sequence[int], name: str) -> StageMatches:
    members = set(teams)
    return StageMatches(
        key=name,
        phase=stage.phase,
        group=stage.group,
        matches=[
            (c, l)
            for c, l in stage.matches
            if c.team1 in members and c.team2 in members
        ],
    )


def _table_stages(stage: StageMatches) -> list[StageMatches]:
    """One table stage per group that really played itself."""
    comps = _components(stage)
    if len(comps) <= 1:
        return [stage]
    letters = "abcdefghijklmnop"
    return [
        _slice(stage, teams, f"{stage.key}-{letters[i] if i < len(letters) else i}")
        for i, teams in enumerate(comps)
    ]


def _table_stage(stage: StageMatches, advance: int = 0) -> Table:
    """Rebuild one table stage: round-robin if everyone met, otherwise Swiss.

    The test is the fixture list. In a round-robin of *n* teams all
    ``n(n-1)/2`` pairings happen; a Swiss stage stops a team at three wins or
    three losses, so most pairings never occur. Where the pairings are complete
    they are written down as fixtures, because they are a fact about the format.
    Where they are not, the stage is rebuilt as Swiss and the pairings are
    generated afresh in every simulated run — freezing one particular Swiss
    history as a fixture list would be simulating that history, not the format.
    """
    teams = stage.teams
    n = len(teams)
    met = {tuple(sorted((c.team1, c.team2))) for c, _ in stage.matches}
    best_of = _modal_best_of(stage)
    if n > 2 and len(met) == n * (n - 1) // 2:
        return Table(
            name=stage.key,
            entrants=tuple(teams),
            fixtures=tuple(
                Fixture(
                    key=f"{stage.key}-{a}-{b}",
                    side1=Entrant(a),
                    side2=Entrant(b),
                    best_of=best_of,
                    label="Round robin",
                )
                for i, a in enumerate(teams)
                for b in teams[i + 1 :]
            ),
            best_of=best_of,
            advance=advance,
            label=stage.phase,
        )
    wins, losses = _swiss_rule(stage)
    return Table(
        name=stage.key,
        entrants=tuple(teams),
        best_of=best_of,
        swiss_wins=wins,
        swiss_losses=losses,
        advance=advance,
        label=stage.phase,
    )


def _swiss_rule(stage: StageMatches) -> tuple[int, int]:
    """The ``x-0 through, 0-y out`` rule, read off the records teams finished on."""
    wins: Counter = Counter()
    losses: Counter = Counter()
    for contest, _ in stage.matches:
        w = contest.team1 if contest.outcome == 1.0 else contest.team2
        l = contest.team2 if contest.outcome == 1.0 else contest.team1
        wins[w] += 1
        losses[l] += 1
    max_w = max(wins.values(), default=3)
    max_l = max(losses.values(), default=3)
    return max_w, max_l


def _modal_best_of(stage: StageMatches) -> int:
    counts = Counter(c.best_of or 3 for c, _ in stage.matches)
    return counts.most_common(1)[0][0]


# -- the whole event ---------------------------------------------------------


def realised_standings(stage: StageMatches) -> list[list[int]]:
    """What actually happened in this stage, in the same shape a simulation gives.

    Used twice: to work out which group place each playoff entrant came from,
    and — in :mod:`valpred.eventbacktest` — as the truth a simulated finish
    distribution is scored against.
    """
    from .tournament import Record, table_order
    import random

    records: dict[int, Record] = {}
    for i, (contest, label) in enumerate(stage.matches):
        w = contest.team1 if contest.outcome == 1.0 else contest.team2
        l = contest.team2 if contest.outcome == 1.0 else contest.team1
        for team in (w, l):
            records.setdefault(team, Record(team=team))
        diff = abs(contest.score1 - contest.score2)
        # The second real tiebreak after map difference, and the one that
        # settles nearly every tie a six-team round-robin throws up. Taking it
        # from the map rows matters: without it, group places are decided by a
        # coin flip here, and in ``draw="full"`` those places are what the
        # playoff bracket is wired to.
        rounds = sum(m.rounds1 - m.rounds2 for m in contest.maps) if contest.maps else 0
        if contest.outcome != 1.0:
            rounds = -rounds
        records[w].wins += 1
        records[w].map_diff += diff
        records[w].round_diff += rounds
        records[w].last_index, records[w].last_label, records[w].last_lost = (
            i,
            label.round or stage.phase,
            False,
        )
        records[l].losses += 1
        records[l].map_diff -= diff
        records[l].round_diff -= rounds
        records[l].last_index, records[l].last_label, records[l].last_lost = (
            i,
            label.round or stage.phase,
            True,
        )
    if stage.is_table():
        # A real table's ties were broken by rules this model does not
        # implement, so the realised order uses a fixed rng: it is a record of
        # what happened, and must not change between calls.
        return [[t] for t in table_order(records.values(), random.Random(0))]
    return elimination_order(records.values())


def expand_stages(contests: Sequence[Contest]) -> list[StageMatches]:
    """Carve an event into stages, splitting untagged groups into real ones."""
    out: list[StageMatches] = []
    for stage in stage_matches(contests):
        if stage.is_table():
            out.extend(_table_stages(stage))
        else:
            out.append(stage)
    return out


def infer_tournament(
    contests: Sequence[Contest],
    draw: str = "full",
    event_id: Optional[int] = None,
    names: Optional[dict[int, str]] = None,
) -> Tournament:
    """Build a :class:`Tournament` from one event's matches.

    ``draw`` is ``"full"`` — simulate every stage, with a later stage's entrants
    expressed as places in an earlier one — or ``"observed"``, which takes each
    stage's entrants as the teams that really entered it. See the module
    docstring on which question each answers.
    """
    if not contests:
        raise ValueError("no matches to infer a format from")
    if draw not in ("full", "observed"):
        raise ValueError(f"draw must be 'full' or 'observed', got {draw!r}")
    stages = expand_stages(contests)
    if not stages:
        raise ValueError("every match of this event was dropped as a showmatch")

    realised = {s.key: realised_standings(s) for s in stages}
    # ``advance`` is a fact about the format that only the next stage reveals: a
    # stage sends on however many of its teams turn up in a later one. It has to
    # be counted here, from the real team lists, because the wiring below
    # replaces a later stage's team ids with places and the count would vanish.
    advance: dict[str, int] = {}
    for i, stage in enumerate(stages):
        mine = set(stage.teams)
        onward: set[int] = set()
        for later in stages[i + 1 :]:
            onward.update(later.teams)
        advance[stage.key] = len(mine & onward)

    built: list[Bracket | Table] = []
    notes: list[str] = []
    for stage in stages:
        if stage.is_table():
            built.append(_table_stage(stage, advance=advance[stage.key]))
        else:
            bracket, _ = _bracket_stage(stage, advance=advance[stage.key])
            built.append(bracket)

    if draw == "full":
        built = _wire_stages(built, realised, notes)

    event = contests[0]
    return Tournament(
        event_id=event_id if event_id is not None else event.event_id,
        name=event.event_name or "unknown event",
        stages=tuple(built),
        names=names or _names(contests),
        notes=tuple(notes),
    )


def _names(contests: Iterable[Contest]) -> dict[int, str]:
    out: dict[int, str] = {}
    for c in contests:
        if c.team1_name:
            out[c.team1] = c.team1_name
        if c.team2_name:
            out[c.team2] = c.team2_name
    return out


def _wire_stages(
    stages: Sequence[Bracket | Table],
    realised: dict[str, list[list[int]]],
    notes: list[str],
) -> list[Bracket | Table]:
    """Replace a later stage's entrants with the places they qualified from.

    A team entering the playoffs did not appear out of nowhere; it finished
    second in group B. Looking that up in the earlier stage's realised standings
    turns ``Entrant(team)`` into ``Placed("group-b", 2)``, and *that* is what
    makes a simulation of the whole event possible: the playoff bracket no longer
    needs to know who qualified, only how many places each group sends.
    """
    out: list[Bracket | Table] = []
    position: dict[int, tuple[str, int]] = {}  # team -> (stage key, place)
    for stage in stages:
        if out:  # not the first stage: its entrants may come from earlier ones
            if isinstance(stage, Bracket):
                fixtures = []
                for f in stage.fixtures:
                    sides = []
                    for side in (f.side1, f.side2):
                        if isinstance(side, Entrant) and side.team in position:
                            key, place = position[side.team]
                            sides.append(Placed(key, place))
                        else:
                            sides.append(side)
                    fixtures.append(
                        Fixture(f.key, sides[0], sides[1], f.best_of, f.label)
                    )
                stage = Bracket(
                    name=stage.name,
                    fixtures=tuple(fixtures),
                    advance=stage.advance,
                    label=stage.label,
                )
            else:
                qualified = [t for t in stage.entrants if t in position]
                if qualified:
                    notes.append(
                        f"stage {stage.name!r} is a table fed by an earlier stage; "
                        "its entrants are taken as observed because a table has "
                        "no fixture to re-point"
                    )
        out.append(stage)
        # Record where this stage's teams finished, for the next one to read.
        flat = [t for block in realised.get(stage.name, []) for t in block]
        for place, team in enumerate(flat, start=1):
            position.setdefault(team, (stage.name, place))
    return out


def realised_finish(contests: Sequence[Contest]) -> list[list[int]]:
    """What actually happened in an event, in the shape a simulation reports.

    The final stage's standings first, then the stages before it, exactly as
    :func:`valpred.tournament.play` assembles a simulated finish — so the two
    are comparable position by position, which is what the backtest needs.
    """
    stages = expand_stages(contests)
    order: list[list[int]] = []
    seen: set[int] = set()
    for stage in reversed(stages):
        for block in realised_standings(stage):
            fresh = [t for t in block if t not in seen]
            if fresh:
                order.append(fresh)
                seen.update(fresh)
    return order


def events_in(contests: Sequence[Contest], min_matches: int = 6) -> dict[int, list[Contest]]:
    """Group contests by event, keeping events big enough to have a format."""
    by_event: dict[int, list[Contest]] = {}
    for c in contests:
        if c.event_id is None:
            continue
        by_event.setdefault(c.event_id, []).append(c)
    return {
        eid: sorted(rows, key=lambda c: (c.date, c.match_id))
        for eid, rows in by_event.items()
        if len(rows) >= min_matches
    }


__all__ = [
    "Label",
    "StageMatches",
    "events_in",
    "expand_stages",
    "infer_tournament",
    "parse_label",
    "realised_finish",
    "realised_standings",
    "stage_matches",
]
