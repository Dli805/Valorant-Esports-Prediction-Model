"""Tests for reading an unplayed bracket off vlr's published tree.

The forecast rests on this wiring being right, and the evidence that it is
right comes from events that have been played: resolve every slot with the real
winners and losers and check each fixture ends up with the teams that really
played it. One such event is kept here as a fixture (the 2026 Pacific Kickoff,
the same 30-fixture triple bracket the 2027 one uses), alongside small
hand-written pages for the edge cases.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from valpred.bracketpage import (
    check_against_results,
    parse_bracket,
    published_tournament,
)
from valpred.dataset import Contest
from valpred.tournament import Entrant, LoserOf, WinnerOf

FIXTURE = Path(__file__).parent / "fixtures" / "event_bracket_2683.html"


def cell(key, col, top, number=None, match=None, sides=(("", ""), ("", ""))):
    """One bracket cell in the shape vlr draws it."""
    num = f'<div class="bk-num">{number}</div>' if number is not None else ""
    href = f'href="/{match}/x"' if match else ""
    teams = "".join(
        f'<div class="bk-team mod-first" data-curr-pos="0" data-team-id="{tid}">'
        f'<div class="bk-team-name"><img src="x"><span>{name}</span></div>'
        f'<div class="bk-team-score"></div></div>'
        for tid, name in sides
    )
    return (
        f'<div class="bk-cell" data-key="{key}" data-col="{col}" '
        f'style="left: {175 * col + 8}px; top: {top}px; width: 144px;">{num}'
        f'<a class="bk-item" {href}>{teams}</a></div>'
    )


def page(*cells: str) -> str:
    return '<div class="bracket">' + "".join(cells) + "</div>"


def test_a_two_round_tree_wires_winners_by_vertical_order():
    html = page(
        cell("111", 0, 0, number=1, match=1, sides=((10, "A"), (11, "B"))),
        cell("121", 0, 100, number=2, match=2, sides=((12, "C"), (13, "D"))),
        cell("211", 1, 50, number=3, match=3),
    )
    final = published_tournament(html).fixtures()[-1]
    assert final.side1 == WinnerOf("111")
    assert final.side2 == WinnerOf("121")


def test_loser_of_is_read_from_the_placeholder_text():
    html = page(
        cell("111", 0, 0, number=1, match=1, sides=((10, "A"), (11, "B"))),
        cell("121", 0, 100, number=2, match=2, sides=((12, "C"), (13, "D"))),
        cell("112", 0, 300, number=9, match=9, sides=(("", "Loser of 1"), ("", "Loser of 2"))),
    )
    lower = [f for f in published_tournament(html).fixtures() if f.key == "112"][0]
    assert lower.side1 == LoserOf("111")
    assert lower.side2 == LoserOf("121")


def test_an_unfilled_first_round_side_becomes_an_unrated_entrant():
    """A qualifier that has not finished is a competitor, not a missing side."""
    html = page(cell("111", 0, 0, number=1, match=1, sides=(("", ""), (11, "B"))))
    fixture = published_tournament(html).fixtures()[0]
    assert isinstance(fixture.side1, Entrant) and fixture.side1.team < 0
    assert fixture.side2 == Entrant(11)


def test_a_grand_final_is_joined_to_the_other_tree_and_the_join_is_noted():
    html = page(
        # upper tree: one semi, then a final, then the grand final two columns on
        cell("111", 0, 0, number=1, match=1, sides=((10, "A"), (11, "B"))),
        cell("211", 1, 0, number=2, match=2, sides=((12, "C"), ("", ""))),
        cell("311", 3, 0, number=3, match=3),
        # a second tree, ending below it
        cell("112", 0, 300, number=4, match=4, sides=((13, "D"), (14, "E"))),
        cell("212", 1, 300, number=5, match=5, sides=(("", "Loser of 1"), ("", ""))),
    )
    tournament = published_tournament(html)
    grand = [f for f in tournament.fixtures() if f.key == "311"][0]
    assert grand.side1 == WinnerOf("211")
    assert grand.side2 == WinnerOf("212")
    assert any("311" in note for note in tournament.notes)


def test_loser_of_a_number_the_page_does_not_have_is_an_error():
    html = page(cell("111", 0, 0, number=1, match=1, sides=(("", "Loser of 77"), (11, "B"))))
    with pytest.raises(ValueError, match="Loser of 77"):
        published_tournament(html)


def test_an_empty_page_is_an_error_rather_than_an_empty_bracket():
    with pytest.raises(ValueError, match="no bracket cells"):
        published_tournament("<html></html>")


# -- the real thing ----------------------------------------------------------


def contest(match_id, t1, t2, s1, s2, series="Main Event: Upper Round 1", day=10):
    return Contest(
        match_id=match_id,
        date=f"2026-01-{day:02d} 12:00:00",
        season=2026,
        event_id=2683,
        event_name="VCT 2026: Pacific Kickoff",
        event_series=series,
        team1=t1,
        team2=t2,
        team1_name=str(t1),
        team2_name=str(t2),
        score1=s1,
        score2=s2,
        best_of=3,
    )


def test_the_published_tree_of_a_real_event_parses_into_thirty_fixtures():
    cells = parse_bracket(FIXTURE.read_text(encoding="utf-8"))
    assert len(cells) == 30
    assert {c.tree for c in cells} == {"1", "2", "3"}
    # Every cell links to a match. A finished page prints no fixture numbers:
    # vlr shows them only while there are still "Loser of N" slots to point at,
    # which is why the self-check below has to hand the loser feeds back in.
    assert all(c.match_id for c in cells)
    assert not [c.number for c in cells if c.number is not None]


def test_with_no_results_nothing_is_checked_rather_than_everything_agreeing():
    html = FIXTURE.read_text(encoding="utf-8")
    assert len(published_tournament(html).fixtures()) == 30
    res = check_against_results(html, [])
    assert res["fixtures"] == 30
    assert res["checked"] == 0
    assert res["problems"] == []


def test_two_cells_with_one_key_are_refused_rather_than_guessed():
    html = page(
        cell("111", 0, 0, number=1, match=1, sides=((10, "A"), (11, "B"))),
        cell("111", 0, 100, number=2, match=2, sides=((12, "C"), (13, "D"))),
    )
    with pytest.raises(ValueError, match="same key"):
        published_tournament(html)


def test_the_self_check_rebuilds_a_played_page_and_agrees_with_it():
    """The real check, on a bracket small enough to read by eye.

    Four teams, double elimination: 10 beats 11 and 12 beats 13 in the upper
    round, the losers meet in the lower round, and the grand final joins the two
    trees. A finished page names every team in every slot, so the check blanks
    the ones the results say were feeds and asks the reader to put them back.
    """
    html = page(
        cell("111", 0, 0, match=1, sides=((10, "A"), (11, "B"))),
        cell("121", 0, 100, match=2, sides=((12, "C"), (13, "D"))),
        cell("211", 1, 50, match=3, sides=((10, "A"), (12, "C"))),
        cell("112", 0, 300, match=4, sides=((11, "B"), (13, "D"))),
        cell("212", 1, 300, match=5, sides=((12, "C"), (11, "B"))),
        cell("311", 2, 150, match=6, sides=((10, "A"), (12, "C"))),
    )
    results = [
        contest(1, 10, 11, 2, 0, day=10),
        contest(2, 12, 13, 2, 1, day=10),
        contest(3, 10, 12, 2, 0, series="Main Event: Upper Final", day=12),
        contest(4, 11, 13, 2, 0, series="Main Event: Lower Round 1", day=11),
        contest(5, 12, 11, 2, 1, series="Main Event: Lower Final", day=13),
        contest(6, 10, 12, 3, 1, series="Main Event: Grand Final", day=14),
    ]
    res = check_against_results(html, results)
    assert res["problems"] == []
    assert res["checked"] >= 4
    assert res["agreed"] == res["checked"]
