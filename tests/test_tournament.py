"""Tests for the bracket structures and for playing one out."""

from __future__ import annotations

import random

import pytest

from valpred.tournament import (
    Bracket,
    Entrant,
    Fixture,
    LoserOf,
    Placed,
    Record,
    Table,
    Tournament,
    WinnerOf,
    double_elim,
    draw_maps,
    elimination_order,
    gsl_group,
    order_fixtures,
    play,
    round_robin,
    single_elim,
    swiss,
)


def always(favourite: int):
    """A probability function where ``favourite`` and then lower ids always win."""

    def p(a: int, b: int, best_of: int) -> float:
        if a == favourite:
            return 1.0
        if b == favourite:
            return 0.0
        return 1.0 if a < b else 0.0

    return p


def rating_based(ratings: dict[int, float]):
    def p(a: int, b: int, best_of: int) -> float:
        return 1.0 / (1.0 + 10.0 ** ((ratings[b] - ratings[a]) / 400.0))

    return p


# -- slots and ordering ------------------------------------------------------


def test_topological_sort_respects_dependencies():
    fixtures = [
        Fixture("final", WinnerOf("a"), WinnerOf("b")),
        Fixture("a", Entrant(1), Entrant(2)),
        Fixture("b", Entrant(3), Entrant(4)),
    ]
    keys = [f.key for f in order_fixtures(fixtures)]
    assert keys.index("final") > keys.index("a")
    assert keys.index("final") > keys.index("b")


def test_cycle_is_an_error_not_a_hang():
    fixtures = [
        Fixture("x", WinnerOf("y"), Entrant(1)),
        Fixture("y", WinnerOf("x"), Entrant(2)),
    ]
    with pytest.raises(ValueError, match="cycle"):
        order_fixtures(fixtures)


# -- single elimination ------------------------------------------------------


def test_single_elim_shape():
    stage = single_elim("se", [Entrant(i) for i in range(1, 9)])
    assert len(stage.fixtures) == 7
    labels = {f.label for f in stage.fixtures}
    assert labels == {"Quarterfinals", "Semifinals", "Final"}


def test_single_elim_needs_a_power_of_two():
    with pytest.raises(ValueError, match="power of two"):
        single_elim("se", [Entrant(i) for i in range(6)])


def test_the_certain_favourite_wins_every_time():
    t = Tournament(None, "test", (single_elim("se", [Entrant(i) for i in range(1, 9)]),))
    result = play(t, always(7), random.Random(0))
    assert result.champion() == 7
    assert result.placing()[7] == (1, 1)


# -- GSL groups --------------------------------------------------------------


def test_gsl_group_gives_everyone_two_series():
    t = Tournament(None, "g", (gsl_group("A", [1, 2, 3, 4]),))
    result = play(t, always(1), random.Random(0))
    counts: dict[int, int] = {}
    for m in result.matches:
        for team in (m.team1, m.team2):
            counts[team] = counts.get(team, 0) + 1
    assert min(counts.values()) >= 2


def test_gsl_group_separates_its_two_qualifiers():
    """1st and 2nd both survive the group, but 2-0 outranks 2-1.

    Both qualifiers end the group on a win, so reverse-order-of-elimination
    alone cannot separate them; the losses tiebreak must.
    """
    t = Tournament(None, "g", (gsl_group("A", [1, 2, 3, 4]),))
    result = play(t, rating_based({1: 1700, 2: 1600, 3: 1500, 4: 1400}), random.Random(3))
    standings = result.standings["A"]
    assert all(len(block) == 1 for block in standings[:2]), standings
    assert len(standings) == 4


def test_gsl_group_needs_four_teams():
    with pytest.raises(ValueError, match="4 teams"):
        gsl_group("A", [1, 2, 3])


# -- double elimination -----------------------------------------------------


def test_double_elim_shape_and_second_chances():
    stage = double_elim("de", [Entrant(i) for i in range(1, 9)])
    # 8-team double elimination: 7 upper-side matches' worth of teams, and a
    # lower bracket that gives every first-round loser another game.
    assert len(stage.fixtures) == 14
    assert any(f.label == "Grand Final" for f in stage.fixtures)
    assert any(isinstance(f.side1, LoserOf) or isinstance(f.side2, LoserOf)
               for f in stage.fixtures)


def test_double_elim_loser_of_the_first_round_can_still_win():
    stage = double_elim("de", [Entrant(i) for i in range(1, 9)])
    t = Tournament(None, "de", (stage,))
    # Team 8 loses nothing: make it beat everyone *except* in its first match.
    seen = {"first": True}

    def p(a: int, b: int, best_of: int) -> float:
        if 8 in (a, b) and seen["first"]:
            seen["first"] = False
            return 0.0 if a == 8 else 1.0
        if a == 8:
            return 1.0
        if b == 8:
            return 0.0
        return 1.0 if a < b else 0.0

    result = play(t, p, random.Random(0))
    assert result.champion() == 8


def test_double_elim_rankings_tie_within_a_round():
    stage = double_elim("de", [Entrant(i) for i in range(1, 9)])
    t = Tournament(None, "de", (stage,))
    result = play(t, rating_based({i: 1500 + (8 - i) * 60 for i in range(1, 9)}), random.Random(1))
    # Somebody won, and at least one pair of teams went out in the same round.
    assert result.champion() is not None
    assert any(len(block) > 1 for block in result.order)


# -- tables ------------------------------------------------------------------


def test_round_robin_plays_every_pairing_once():
    stage = round_robin("rr", [1, 2, 3, 4, 5])
    assert len(stage.fixtures) == 10
    t = Tournament(None, "rr", (stage,))
    result = play(t, always(1), random.Random(0))
    assert len(result.matches) == 10
    assert result.standings["rr"][0] == [1]


def test_round_robin_table_has_no_ties():
    stage = round_robin("rr", [1, 2, 3, 4])
    t = Tournament(None, "rr", (stage,))
    result = play(t, rating_based({i: 1500 for i in range(1, 5)}), random.Random(7))
    assert all(len(block) == 1 for block in result.standings["rr"])


def test_swiss_stops_each_team_at_the_record_rule():
    stage = swiss("sw", list(range(1, 17)), wins=3, losses=3)
    t = Tournament(None, "sw", (stage,))
    result = play(t, rating_based({i: 1500 for i in range(1, 17)}), random.Random(2))
    played: dict[int, int] = {}
    wins: dict[int, int] = {}
    losses: dict[int, int] = {}
    for m in result.matches:
        for team in (m.team1, m.team2):
            played[team] = played.get(team, 0) + 1
        wins[m.winner] = wins.get(m.winner, 0) + 1
        losses[m.loser] = losses.get(m.loser, 0) + 1
    assert max(wins.values()) == 3
    assert max(losses.values()) == 3
    # Nobody keeps playing once they are 3-0 or 0-3, so five series is the cap.
    assert max(played.values()) <= 5


def test_swiss_pairs_by_record_not_at_random():
    """A 1-0 team should meet another 1-0 team in round two, not a 0-1 one."""
    stage = swiss("sw", list(range(1, 9)), wins=3, losses=3)
    t = Tournament(None, "sw", (stage,))
    result = play(t, rating_based({i: 1500 for i in range(1, 9)}), random.Random(5))
    wins: dict[int, int] = {}
    losses: dict[int, int] = {}
    for m in result.matches:
        if m.label == "Round 2":
            w1 = wins.get(m.team1, 0), losses.get(m.team1, 0)
            w2 = wins.get(m.team2, 0), losses.get(m.team2, 0)
            assert w1 == w2, (m.team1, w1, m.team2, w2)
        wins[m.winner] = wins.get(m.winner, 0) + 1
        losses[m.loser] = losses.get(m.loser, 0) + 1


# -- multi-stage events ------------------------------------------------------


def test_placed_slots_read_an_earlier_stage():
    groups = (
        gsl_group("ga", [1, 2, 3, 4]),
        gsl_group("gb", [5, 6, 7, 8]),
    )
    playoffs = single_elim(
        "po",
        [Placed("ga", 1), Placed("gb", 2), Placed("gb", 1), Placed("ga", 2)],
    )
    t = Tournament(None, "two-stage", groups + (playoffs,))
    result = play(t, rating_based({i: 1500 + (8 - i) * 40 for i in range(1, 9)}), random.Random(0))
    champion = result.champion()
    # Whoever won must have come through a group: the playoff bracket has no
    # entrants of its own.
    through = {b[0] for b in [result.standings["ga"][0], result.standings["gb"][0]]} | {
        result.standings["ga"][1][0],
        result.standings["gb"][1][0],
    }
    assert champion in through


def test_group_stage_losers_finish_below_everyone_in_the_playoffs():
    groups = (gsl_group("ga", [1, 2, 3, 4]), gsl_group("gb", [5, 6, 7, 8]))
    playoffs = single_elim(
        "po", [Placed("ga", 1), Placed("gb", 2), Placed("gb", 1), Placed("ga", 2)]
    )
    t = Tournament(None, "two-stage", groups + (playoffs,))
    result = play(t, rating_based({i: 1500 for i in range(1, 9)}), random.Random(11))
    placing = result.placing()
    playoff_teams = {t for b in result.standings["po"] for t in b}
    for team, (best, _) in placing.items():
        if team not in playoff_teams:
            assert best > len(playoff_teams)


# -- the finishing rule ------------------------------------------------------


def test_elimination_order_puts_the_survivor_first():
    records = [
        Record(team=1, wins=3, losses=0, last_index=5, last_label="Final", last_lost=False),
        Record(team=2, wins=2, losses=1, last_index=5, last_label="Final", last_lost=True),
        Record(team=3, wins=1, losses=1, last_index=3, last_label="Semifinals", last_lost=True),
        Record(team=4, wins=1, losses=1, last_index=2, last_label="Semifinals", last_lost=True),
    ]
    order = elimination_order(records)
    assert order[0] == [1]
    assert order[1] == [2]
    # Both semifinal losers went out in the same round with the same record, so
    # the bracket did not separate them and nor does this.
    assert sorted(order[2]) == [3, 4]


def test_placing_reports_a_range_for_a_tie():
    records = [
        Record(team=1, wins=2, losses=0, last_index=3, last_label="Final", last_lost=False),
        Record(team=2, wins=1, losses=1, last_index=3, last_label="Final", last_lost=True),
        Record(team=3, wins=0, losses=1, last_index=1, last_label="Semifinals", last_lost=True),
        Record(team=4, wins=0, losses=1, last_index=0, last_label="Semifinals", last_lost=True),
    ]
    stage = Bracket(name="s", fixtures=())
    t = Tournament(None, "x", (stage,))
    result = type("R", (), {})()
    from valpred.tournament import Result

    result = Result(order=elimination_order(records), standings={}, matches=[])
    placing = result.placing()
    assert placing[1] == (1, 1)
    assert placing[3] == (3, 4)
    assert placing[4] == (3, 4)


# -- the map-score draw ------------------------------------------------------


def test_draw_maps_gives_the_winner_what_it_needed():
    rng = random.Random(0)
    for best_of in (1, 3, 5):
        for _ in range(50):
            w, l = draw_maps(best_of, 0.7, rng)
            assert w == best_of // 2 + 1
            assert 0 <= l < w


def test_draw_maps_handles_an_upset_probability_below_half():
    rng = random.Random(0)
    w, l = draw_maps(3, 0.2, rng)
    assert w == 2 and 0 <= l <= 1


def test_a_sweep_is_likelier_for_a_bigger_favourite():
    rng = random.Random(1)
    sweeps = {}
    for p in (0.55, 0.95):
        sweeps[p] = sum(draw_maps(3, p, rng)[1] == 0 for _ in range(2000)) / 2000
    assert sweeps[0.95] > sweeps[0.55]


# -- reproducibility ---------------------------------------------------------


def test_the_same_seed_gives_the_same_tournament():
    stage = double_elim("de", [Entrant(i) for i in range(1, 9)])
    t = Tournament(None, "de", (stage,))
    p = rating_based({i: 1500 + (8 - i) * 30 for i in range(1, 9)})
    a = play(t, p, random.Random(42))
    b = play(t, p, random.Random(42))
    assert a.order == b.order


def test_a_table_stage_counts_every_entrant_even_one_that_never_played():
    stage = Table(name="t", entrants=(1, 2, 3), fixtures=(Fixture("t-1", Entrant(1), Entrant(2)),))
    t = Tournament(None, "x", (stage,))
    result = play(t, always(1), random.Random(0))
    assert sorted(result.placing()) == [1, 2, 3]
