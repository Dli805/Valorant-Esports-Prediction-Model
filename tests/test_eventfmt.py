"""Tests for reading a tournament format off the match data."""

from __future__ import annotations

import pytest

from valpred.dataset import Contest, MapContest
from valpred.eventfmt import (
    expand_stages,
    infer_tournament,
    parse_label,
    realised_finish,
    realised_standings,
    stage_matches,
)
from valpred.tournament import Entrant, LoserOf, Placed, Table, WinnerOf

NAMES = {i: f"T{i}" for i in range(1, 33)}


def contest(mid, series, t1, t2, s1, s2, day=1, best_of=3, rounds=(13, 8)):
    """One finished match, with just enough on it for the inference to work."""
    maps = tuple(
        MapContest(
            map_order=i + 1,
            map_name=["Ascent", "Bind", "Haven"][i],
            winner=1 if i < s1 else 2,
            rounds1=rounds[0] if i < s1 else rounds[1],
            rounds2=rounds[1] if i < s1 else rounds[0],
        )
        for i in range(s1 + s2)
    )
    return Contest(
        match_id=mid,
        date=f"2025-03-{day:02d} 12:00:00",
        season=2025,
        event_id=99,
        event_name="VCT 2025: Test Stage",
        event_series=series,
        team1=t1,
        team2=t2,
        team1_name=NAMES[t1],
        team2_name=NAMES[t2],
        score1=s1,
        score2=s2,
        best_of=best_of,
        maps=maps,
    )


# -- label parsing -----------------------------------------------------------


@pytest.mark.parametrize(
    "raw,phase,rnd,group",
    [
        ("Group Stage: Opening (A)", "Group Stage", "Opening", "A"),
        ("Group Stage: Winner's (C)", "Group Stage", "Winner's", "C"),
        ("Playoffs: Upper Semifinals", "Playoffs", "Upper Semifinals", None),
        ("Main Event: Lower Round 3", "Main Event", "Lower Round 3", None),
        ("Week 2: Quarterfinals", "Week 2", "Quarterfinals", None),
        ("Grand Final", "Grand Final", "", None),
    ],
)
def test_parse_label(raw, phase, rnd, group):
    label = parse_label(raw)
    assert (label.phase, label.round, label.group) == (phase, rnd, group)


def test_a_swiss_record_is_not_a_group_letter():
    """``Round 2 (1-0)`` is a Swiss record, and must not be read as group "1-0"."""
    label = parse_label("Swiss Stage: Round 2 (1-0)")
    assert label.group is None
    assert label.record == (1, 0)
    assert label.round == "Round 2"


def test_parse_label_survives_nonsense():
    label = parse_label(None)
    assert label.phase == "" and label.round == ""


# -- carving into stages -----------------------------------------------------


def test_group_letters_become_separate_stages():
    rows = [
        contest(1, "Group Stage: Opening (A)", 1, 2, 2, 0),
        contest(2, "Group Stage: Opening (B)", 5, 6, 2, 1),
        contest(3, "Playoffs: Grand Final", 1, 5, 2, 0, day=5),
    ]
    keys = [s.key for s in stage_matches(rows)]
    assert keys == ["group-stage-a", "group-stage-b", "playoffs"]


def test_showmatches_are_dropped():
    rows = [
        contest(1, "Showmatch: Main Event", 1, 2, 2, 0),
        contest(2, "Playoffs: Grand Final", 3, 4, 2, 0),
    ]
    assert [s.key for s in stage_matches(rows)] == ["playoffs"]


# -- bracket reconstruction --------------------------------------------------


def gsl_rows():
    """A real GSL group, played out: 1 and 2 go through, 4 goes out first."""
    return [
        contest(1, "Group Stage: Opening (A)", 1, 3, 2, 0, day=1),
        contest(2, "Group Stage: Opening (A)", 2, 4, 2, 1, day=1),
        contest(3, "Group Stage: Winner's (A)", 1, 2, 2, 1, day=2),
        contest(4, "Group Stage: Elimination (A)", 3, 4, 2, 0, day=2),
        contest(5, "Group Stage: Decider (A)", 2, 3, 2, 0, day=3),
    ]


def test_a_bracket_is_rewired_from_who_played_whom():
    t = infer_tournament(gsl_rows(), draw="observed")
    stage = t.stages[0]
    by_key = {f.key: f for f in stage.fixtures}
    # The Winner's match is between the two opening winners, and the model knows
    # that structurally rather than by name.
    winners = by_key["group-stage-a-m3"]
    assert isinstance(winners.side1, WinnerOf)
    assert isinstance(winners.side2, WinnerOf)
    # The elimination match is between the two opening losers.
    elim = by_key["group-stage-a-m4"]
    assert isinstance(elim.side1, LoserOf)
    assert isinstance(elim.side2, LoserOf)
    # The decider takes one of each.
    decider = by_key["group-stage-a-m5"]
    assert {type(decider.side1), type(decider.side2)} == {LoserOf, WinnerOf}


def test_realised_standings_of_a_group_match_the_result():
    stage = stage_matches(gsl_rows())[0]
    order = realised_standings(stage)
    assert order[0] == [1]  # won the Winner's match, 2-0
    assert order[1] == [2]  # came second through the decider, 2-1
    assert order[2] == [3]
    assert order[3] == [4]  # out in the elimination match


def test_only_the_first_appearance_is_an_entrant():
    t = infer_tournament(gsl_rows(), draw="observed")
    entrants = [
        side
        for f in t.stages[0].fixtures
        for side in (f.side1, f.side2)
        if isinstance(side, Entrant)
    ]
    assert len(entrants) == 4


# -- tables ------------------------------------------------------------------


def round_robin_rows(teams, offset=0, group=""):
    rows, mid = [], 100 + offset
    day = 1
    for i, a in enumerate(teams):
        for b in teams[i + 1 :]:
            mid += 1
            day = min(28, day + 1)
            rows.append(
                contest(mid, f"Group Stage: Week {day // 7 + 1}{group}", a, b, 2, 0, day=day)
            )
    return rows


def test_a_complete_round_robin_is_recognised_as_one():
    rows = round_robin_rows([1, 2, 3, 4])
    t = infer_tournament(rows, draw="observed")
    stage = t.stages[0]
    assert isinstance(stage, Table)
    assert not stage.swiss_wins
    assert len(stage.fixtures) == 6


def test_two_untagged_groups_are_split_by_who_played_whom():
    """vlr sometimes labels two separate groups identically; the pairings say."""
    rows = round_robin_rows([1, 2, 3, 4]) + round_robin_rows([5, 6, 7, 8], offset=50)
    stages = expand_stages(rows)
    assert len(stages) == 2
    assert {tuple(sorted(s.teams)) for s in stages} == {(1, 2, 3, 4), (5, 6, 7, 8)}


def test_a_seeding_tiebreaker_does_not_turn_a_group_into_a_bracket():
    rows = round_robin_rows([1, 2, 3, 4]) + [
        contest(999, "Group Stage: Seeding", 2, 3, 2, 0, day=28)
    ]
    stages = expand_stages(rows)
    assert all(s.is_table() for s in stages)


def test_an_incomplete_table_is_read_as_swiss():
    rows = [
        contest(1, "Swiss Stage: Round 1", 1, 2, 2, 0, day=1),
        contest(2, "Swiss Stage: Round 1", 3, 4, 2, 0, day=1),
        contest(3, "Swiss Stage: Round 2 (1-0)", 1, 3, 2, 0, day=2),
        contest(4, "Swiss Stage: Round 2 (0-1)", 2, 4, 2, 0, day=2),
    ]
    t = infer_tournament(rows, draw="observed")
    stage = t.stages[0]
    assert isinstance(stage, Table)
    assert stage.swiss_wins == 2 and stage.swiss_losses == 2


# -- wiring a playoff bracket to a group stage -------------------------------


def two_stage_rows():
    rows = gsl_rows()
    rows += [
        contest(10, "Group Stage: Opening (B)", 5, 7, 2, 0, day=1),
        contest(11, "Group Stage: Opening (B)", 6, 8, 2, 0, day=1),
        contest(12, "Group Stage: Winner's (B)", 5, 6, 2, 0, day=2),
        contest(13, "Group Stage: Elimination (B)", 7, 8, 2, 0, day=2),
        contest(14, "Group Stage: Decider (B)", 6, 7, 2, 0, day=3),
    ]
    rows += [
        contest(20, "Playoffs: Semifinals", 1, 6, 2, 0, day=6),
        contest(21, "Playoffs: Semifinals", 5, 2, 2, 1, day=6),
        contest(22, "Playoffs: Grand Final", 1, 5, 2, 1, day=7),
    ]
    return rows


def test_full_draw_turns_playoff_entrants_into_group_places():
    t = infer_tournament(two_stage_rows(), draw="full")
    playoffs = t.stages[-1]
    first_round = [f for f in playoffs.fixtures if f.label == "Semifinals"]
    slots = [side for f in first_round for side in (f.side1, f.side2)]
    assert all(isinstance(s, Placed) for s in slots), slots
    # Group winners meet group runners-up, which is what the real draw did.
    assert {(s.stage, s.position) for s in slots} == {
        ("group-stage-a", 1),
        ("group-stage-a", 2),
        ("group-stage-b", 1),
        ("group-stage-b", 2),
    }


def test_observed_draw_keeps_the_teams_that_really_qualified():
    t = infer_tournament(two_stage_rows(), draw="observed")
    playoffs = t.stages[-1]
    slots = [
        side
        for f in playoffs.fixtures
        for side in (f.side1, f.side2)
        if isinstance(side, Entrant)
    ]
    assert {s.team for s in slots} == {1, 2, 5, 6}


def test_advance_counts_the_teams_that_went_on():
    t = infer_tournament(two_stage_rows(), draw="full")
    assert t.stage("group-stage-a").advance == 2
    assert t.stage("group-stage-b").advance == 2
    assert t.stages[-1].advance == 0


def test_realised_finish_puts_the_champion_first():
    order = realised_finish(two_stage_rows())
    assert order[0] == [1]
    assert order[1] == [5]
    assert 3 in [t for block in order for t in block]


def test_a_simulatable_tournament_comes_out_of_the_inference():
    import random

    from valpred.tournament import play

    t = infer_tournament(two_stage_rows(), draw="full")
    result = play(t, lambda a, b, bo: 0.5, random.Random(0))
    assert result.champion() is not None
    assert len(result.placing()) == 8


def test_an_empty_event_is_refused_rather_than_simulated():
    with pytest.raises(ValueError):
        infer_tournament([])


def test_a_bad_draw_mode_is_refused():
    with pytest.raises(ValueError, match="draw must be"):
        infer_tournament(gsl_rows(), draw="sideways")


def test_round_difference_breaks_a_group_tie_before_a_coin_flip():
    """Two teams level on wins and maps are separated by rounds, not by luck."""
    rows = [
        contest(1, "Group Stage: Week 1", 1, 3, 2, 0, day=1, rounds=(13, 2)),
        contest(2, "Group Stage: Week 1", 2, 3, 2, 0, day=2, rounds=(13, 11)),
        contest(3, "Group Stage: Week 2", 1, 2, 0, 2, day=8, rounds=(13, 11)),
    ]
    stage = stage_matches(rows)[0]
    order = [block[0] for block in realised_standings(stage)]
    # Team 2 won both of its matches, so it is first; team 1 beat 3 by a far
    # wider margin than team 2 did, which is what puts it second.
    assert order[0] == 2
    assert order[1] == 1
