"""Reading an *unplayed* bracket off vlr's published bracket page.

### Why this module has to exist

:mod:`valpred.eventfmt` recovers a format from results: for each team, find its
previous match in the stage, and the fact that it won or lost says whether this
side of the fixture is ``WinnerOf`` or ``LoserOf``. That is exact, needs no
catalogue of formats — and needs the event to have been played.

A Pick'ems is filled in *before* the event. Every fixture past the opening round
reads ``TBD vs TBD``, there is no previous match to look up, and the results
trick has nothing to work with. So the wiring has to come from somewhere else,
and vlr publishes it: the event's bracket page draws the whole tree, with each
fixture's slots labelled either by a team, or by ``Loser of 8``, or left blank
because the bracket line itself says where that side comes from.

This module reads that page. It is not a second format inference — it is the
same ``Entrant`` / ``WinnerOf`` / ``LoserOf`` wiring, taken from the published
draw instead of from history, and it is checked against the history version on
events that have both (see :func:`check_against_results`).

### What the page gives, and what has to be worked out

Each fixture is a ``bk-cell`` with three things that matter:

- ``data-key`` — three digits, ``<round><position><bracket>``. The last one
  separates the upper, middle and lower trees of a VCT bracket.
- ``data-col`` and a pixel ``top`` — where the cell sits in the drawing. The
  column *is* the round, and ``top`` is the vertical order inside it, which is
  how a reader knows which two cells feed the next one.
- Its two slots, each either a real team (with ``data-team-id``), or a
  placeholder reading ``Loser of 12``, or empty.

``Loser of N`` is explicit, and ``N`` is the small number vlr prints on each
cell, so a loser feed is read off directly. A **winner** feed is never written
down, because the bracket line draws it, so it is recovered the way the eye
recovers it:

> Inside one tree, take the cells of the previous round in top-to-bottom order.
> Their winners fill the blank slots of this round's cells, also in top-to-bottom
> order.

That rule rebuilds a whole upper/middle/lower tree with no knowledge of what
those words mean. It leaves exactly one kind of gap: a fixture fed from *another*
tree, which is the grand final of a double- or triple-elimination bracket. Those
are resolved last, and the only candidates are cells whose winner nothing else
has claimed — the end of each other tree. The nearest one vertically is taken,
which is what the drawing means by joining them.

### Why bother being careful instead of hard-coding the format

Because the rule above is testable and a hard-coded VCT Kickoff bracket is not.
:func:`check_against_results` takes a *finished* event, builds the bracket from
its page, then feeds the real winners and losers through the wiring and asks
whether every fixture ends up with the two teams that really played it. That is
a direct check of the thing we depend on, on dozens of events, and it is the
reason the forecast can be trusted to be forecasting the right tournament.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

from .dataset import Contest
from .tournament import (
    DEFAULT_BEST_OF,
    Bracket,
    Entrant,
    Fixture,
    LoserOf,
    Slot,
    Tournament,
    WinnerOf,
)

CELL = re.compile(
    r'<div class="bk-cell[^"]*"\s+data-key="(?P<key>[^"]+)"\s+data-col="(?P<col>\d+)"'
    r'\s+style="left:\s*(?P<left>-?\d+)px;\s*top:\s*(?P<top>-?\d+)px(?P<body>.*?)'
    r'(?=<div class="bk-cell|<div class="bk-label|\Z)',
    re.S,
)
NUM = re.compile(r'bk-num">(\d+)<')
HREF = re.compile(r'href="/(\d+)/')
TEAM = re.compile(
    r'<div class="bk-team[^"]*"[^>]*data-team-id="(?P<tid>\d*)">.*?'
    r'<div class="bk-team-name[^"]*">.*?<span>(?P<name>[^<]*)</span>',
    re.S,
)
LOSER_OF = re.compile(r"^\s*loser of\s+(\d+)\s*$", re.I)


@dataclass
class Cell:
    """One fixture as the bracket page draws it."""

    key: str
    col: int
    top: int
    match_id: Optional[int]
    number: Optional[int]  # the small number vlr prints, which "Loser of N" uses
    slots: list[tuple[Optional[int], str]] = field(default_factory=list)

    @property
    def tree(self) -> str:
        """Which of the event's trees this cell belongs to (upper/middle/lower).

        The last character of vlr's key, kept as a label rather than interpreted:
        the wiring only needs to know that two cells are in the *same* tree.
        """
        return self.key[-1]


def parse_bracket(html: str) -> list[Cell]:
    """Every fixture cell on an event's bracket page, in document order."""
    cells: list[Cell] = []
    for m in CELL.finditer(html):
        key = m.group("key")
        if key.startswith("q"):
            # A "Qualified" marker, not a fixture: it shows who came out of the
            # tree, and in a format where a third team qualifies without playing
            # a final it is the only thing on the page that says so.
            continue
        body = m.group("body")
        href = HREF.search(body)
        num = NUM.search(body)
        slots: list[tuple[Optional[int], str]] = []
        for t in TEAM.finditer(body):
            tid = t.group("tid")
            slots.append((int(tid) if tid else None, t.group("name").strip()))
        cells.append(
            Cell(
                key=key,
                col=int(m.group("col")),
                top=int(m.group("top")),
                match_id=int(href.group(1)) if href else None,
                number=int(num.group(1)) if num else None,
                slots=slots[:2],
            )
        )
    return cells


def _wire(
    cells: Sequence[Cell],
    loser_feeds: Optional[dict[tuple[str, int], str]] = None,
) -> tuple[dict[str, list[Slot]], list[str]]:
    """Turn the drawn cells into slots: the heart of this module.

    Returns a slot pair per cell key, plus notes on anything it had to resolve
    across trees.
    """
    notes: list[str] = []
    duplicates = sorted({c.key for c in cells if [x.key for x in cells].count(c.key) > 1})
    if duplicates:
        # Some old qualifier pages draw two cells with the same key, and the key
        # is what every slot refers to. Nothing sensible can be built from that,
        # and quietly wiring it to the wrong fixture would be worse than saying
        # so: a bracket inferred wrongly simulates a tournament that never
        # existed.
        raise ValueError(
            "this page draws more than one cell with the same key "
            f"({', '.join(duplicates)}), so its wiring cannot be read"
        )
    by_number = {c.number: c for c in cells if c.number is not None}
    slots: dict[str, list[Slot]] = {}
    pending: list[tuple[str, int]] = []  # (cell key, slot index) still unfed
    consumed: set[str] = set()  # cells whose winner already feeds something
    unknown = [0]  # ids for entrants the draw has not named yet, counting down

    trees: dict[str, list[Cell]] = {}
    for c in cells:
        trees.setdefault(c.tree, []).append(c)

    for tree, members in trees.items():
        cols = sorted({c.col for c in members})
        for i, col in enumerate(cols):
            here = sorted([c for c in members if c.col == col], key=lambda c: c.top)
            previous = (
                sorted([c for c in members if c.col == cols[i - 1]], key=lambda c: c.top)
                if i
                else []
            )
            queue = list(previous)
            for cell in here:
                mine: list[Slot] = []
                for idx, (tid, name) in enumerate(cell.slots):
                    override = (loser_feeds or {}).get((cell.key, idx))
                    loser = LOSER_OF.match(name)
                    if override is not None:
                        # Used by the self-check: a loser feed supplied from
                        # outside, standing in for the "Loser of N" that vlr
                        # prints only while the slot is still empty.
                        mine.append(LoserOf(override))
                    elif loser:
                        source = by_number.get(int(loser.group(1)))
                        if source is None:
                            raise ValueError(
                                f"{cell.key} says 'Loser of {loser.group(1)}' but the page "
                                "has no cell with that number"
                            )
                        mine.append(LoserOf(source.key))
                    elif tid:
                        mine.append(Entrant(int(tid)))
                    elif queue:
                        feeder = queue.pop(0)
                        consumed.add(feeder.key)
                        mine.append(WinnerOf(feeder.key))
                    elif not previous:
                        # The first round of a tree, with nobody in this side
                        # yet: an entrant the draw has not produced, such as the
                        # winner of a qualifier that is still being played. It
                        # is a real competitor, so it gets a placeholder id and
                        # the model's opening rating, which is the honest prior
                        # for a team nothing is known about.
                        unknown[0] -= 1
                        mine.append(Entrant(unknown[0]))
                    else:
                        mine.append(Entrant(0))  # placeholder, replaced below
                        pending.append((cell.key, idx))
                slots[cell.key] = mine

    # Anything still unfed is a join between trees — in practice a grand final.
    # The only cells that can feed it are the ones nothing else has claimed, i.e.
    # the end of another tree; the nearest one vertically is the one the drawing
    # joins.
    index = {c.key: c for c in cells}
    for key, idx in pending:
        cell = index[key]
        # A candidate is any cell whose winner nothing has claimed, as long as it
        # cannot depend on this one: another tree always qualifies, and this tree
        # only in an earlier round. The grand final of an eight-team double
        # elimination sits in the *same* column as the lower final it is fed by,
        # so a stricter "strictly to the left" rule would find nothing.
        free = [
            c
            for c in cells
            if c.key not in consumed
            and c.key != key
            and (c.tree != cell.tree or c.col < cell.col)
        ]
        if not free:
            raise ValueError(f"{key} has a side nothing feeds and no free tree end")
        feeder = min(free, key=lambda c: abs(c.top - cell.top))
        consumed.add(feeder.key)
        slots[key][idx] = WinnerOf(feeder.key)
        notes.append(
            f"{key} side {idx + 1} joined to the winner of {feeder.key} "
            "(a join between trees, which the page draws but does not write)"
        )
    return slots, notes


def published_tournament(
    html: str,
    event_id: Optional[int] = None,
    name: str = "",
    contests: Sequence[Contest] = (),
    best_of: Optional[dict[int, int]] = None,
    labels: Optional[dict[int, str]] = None,
) -> Tournament:
    """Build a :class:`Tournament` from the published bracket page.

    ``best_of`` and ``labels`` come from the database, keyed by vlr match id:
    the bracket page does not print the series length or the round name against
    a fixture, and the match list does.
    """
    cells = parse_bracket(html)
    if not cells:
        raise ValueError("no bracket cells on this page: the event has no published tree")
    wiring, notes = _wire(cells)
    names = {c.team1: c.team1_name for c in contests if c.team1_name}
    names.update({c.team2: c.team2_name for c in contests if c.team2_name})
    for c in cells:
        for tid, label in c.slots:
            if tid and label:
                names[tid] = label

    fixtures = []
    for cell in sorted(cells, key=lambda c: (c.col, c.top)):
        side1, side2 = wiring[cell.key]
        fixtures.append(
            Fixture(
                key=cell.key,
                side1=side1,
                side2=side2,
                best_of=(best_of or {}).get(cell.match_id or -1, DEFAULT_BEST_OF),
                label=(labels or {}).get(cell.match_id or -1, "") or f"round {cell.col + 1}",
            )
        )
    stage = Bracket(name="bracket", fixtures=tuple(fixtures), advance=0, label=name)
    return Tournament(
        event_id=event_id,
        name=name or "unknown event",
        stages=(stage,),
        names=names,
        notes=tuple(notes),
    )


def match_ids(html: str) -> dict[str, Optional[int]]:
    """Fixture key -> vlr match id, so a forecast can be printed against the schedule."""
    return {c.key: c.match_id for c in parse_bracket(html)}


def wiring_from_results(
    cells: Sequence[Cell], contests: Sequence[Contest]
) -> dict[str, list[Slot]]:
    """The same wiring, recovered from results — :mod:`valpred.eventfmt`'s rule.

    For each team entering each fixture, look up its previous fixture *on this
    page*: it is in this one because it won that one, or because it lost it, or
    it is entering the bracket here. Restricting the lookup to the page's own
    cells is what makes this work for an event with a group stage in front of
    the bracket.
    """
    key_of = {c.match_id: c.key for c in cells if c.match_id}
    rows = sorted(
        (c for c in contests if c.match_id in key_of),
        key=lambda c: (c.date, c.match_id),
    )
    last: dict[int, tuple[str, bool]] = {}
    out: dict[str, list[Slot]] = {}
    for row in rows:
        key = key_of[row.match_id]
        sides: list[Slot] = []
        for team in (row.team1, row.team2):
            previous = last.get(team)
            if previous is None:
                sides.append(Entrant(team))
            else:
                source, won = previous
                sides.append(WinnerOf(source) if won else LoserOf(source))
        out[key] = sides
        if row.score1 == row.score2:
            continue
        won_by_1 = row.score1 > row.score2
        winner = row.team1 if won_by_1 else row.team2
        loser = row.team2 if won_by_1 else row.team1
        last[winner] = (key, True)
        last[loser] = (key, False)
    return out


def check_against_results(html: str, contests: Sequence[Contest]) -> dict:
    """Does the page rule reproduce the wiring the results prove?

    This is the test the forecast rests on, and it needs one piece of care.
    While a bracket still has empty slots vlr prints ``Loser of 8`` in them; once
    the event is over it prints the team, so a finished page says nothing about
    where anybody came from, and checking the reader against it would be
    checking nothing at all.

    So the finished page is put back into the state it was in before the event:
    every slot the results say was a winner or loser feed is blanked, and the
    loser feeds — the part vlr writes down rather than draws — are handed back.
    What is then tested is precisely the part this module infers: the winner
    feeds taken from the drawing, and the joins between trees. The answer has to
    agree with the results wiring fixture for fixture.
    """
    cells = parse_bracket(html)
    truth = wiring_from_results(cells, contests)
    if not truth:
        return {"fixtures": len(cells), "checked": 0, "agreed": 0, "problems": []}

    blanked: list[Cell] = []
    losers: dict[tuple[str, int], str] = {}
    for cell in cells:
        slots = list(cell.slots)
        known = truth.get(cell.key)
        if known:
            for idx, slot in enumerate(known):
                if idx >= len(slots):
                    continue
                if isinstance(slot, LoserOf):
                    losers[(cell.key, idx)] = slot.fixture
                    slots[idx] = (None, "")
                elif isinstance(slot, WinnerOf):
                    slots[idx] = (None, "")
        blanked.append(
            Cell(
                key=cell.key,
                col=cell.col,
                top=cell.top,
                match_id=cell.match_id,
                number=cell.number,
                slots=slots,
            )
        )

    try:
        wiring, _ = _wire(blanked, loser_feeds=losers)
    except ValueError as exc:
        return {
            "fixtures": len(cells),
            "checked": 0,
            "agreed": 0,
            "problems": [f"could not wire: {exc}"],
        }

    checked = agreed = 0
    problems: list[str] = []
    for cell in sorted(cells, key=lambda c: (c.col, c.top)):
        known = truth.get(cell.key)
        if not known:
            continue
        got = wiring.get(cell.key, [])
        for idx, want in enumerate(known):
            if not isinstance(want, WinnerOf) or idx >= len(got):
                continue  # only the inferred part is under test
            checked += 1
            if got[idx] == want:
                agreed += 1
            else:
                problems.append(f"{cell.key} side {idx + 1}: read {got[idx]}, results say {want}")
    return {
        "fixtures": len(cells),
        "checked": checked,
        "agreed": agreed,
        "problems": problems,
    }
