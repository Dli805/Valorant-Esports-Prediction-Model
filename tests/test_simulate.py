"""Tests for the Monte Carlo simulation and for propagating rating uncertainty."""

from __future__ import annotations

import math

import pytest

from valpred.simulate import (
    DEFAULT_RATING_SD,
    compare_sampling,
    draw_ratings,
    match_probability_shift,
    simulate_event,
    team_sd,
)
from valpred.tournament import (
    Entrant,
    Placed,
    Tournament,
    double_elim,
    gsl_group,
    single_elim,
    swiss,
)


class FakeElo:
    """A rating table with no uncertainty of its own, like the real MapElo."""

    name = "fake-elo"

    class Config:
        scale = 400.0
        correlation = 0.0
        initial = 1500.0

    def __init__(self, ratings: dict[int, float], games: int = 40) -> None:
        self.ratings = dict(ratings)
        self.config = FakeElo.Config()
        self._games = games

    def rating(self, team: int) -> float:
        return self.ratings.get(team, 1500.0)

    def games(self, team: int) -> int:
        return self._games

    def fit(self, contests):
        return self


class FakeGlicko(FakeElo):
    """A rating table that knows its own uncertainty, like GlickoMapRater."""

    name = "fake-glicko"

    def __init__(self, ratings, rds) -> None:
        super().__init__(ratings)
        self.rds = dict(rds)

    def rd(self, team: int, as_of=None) -> float:
        return self.rds.get(team, 100.0)


def eight(spread: float = 60.0) -> dict[int, float]:
    return {i: 1500.0 + (8 - i) * spread for i in range(1, 9)}


def bracket(stage=None) -> Tournament:
    stage = stage or single_elim("se", [Entrant(i) for i in range(1, 9)])
    return Tournament(None, "test", (stage,), names={i: f"T{i}" for i in range(1, 9)})


# -- where the spread comes from --------------------------------------------


def test_glicko_supplies_its_own_rating_sd():
    model = FakeGlicko(eight(), {1: 40.0, 2: 150.0})
    assert team_sd(model, 1) == 40.0
    assert team_sd(model, 2) == 150.0


def test_elo_gets_a_spread_that_shrinks_with_experience():
    """A standard error falls with the square root of the sample size."""
    few = team_sd(FakeElo(eight(), games=5), 1, rating_sd=30.0, ref_games=20.0)
    many = team_sd(FakeElo(eight(), games=80), 1, rating_sd=30.0, ref_games=20.0)
    assert few == pytest.approx(30.0 * math.sqrt(20 / 5))
    assert many == pytest.approx(30.0 * math.sqrt(20 / 80))
    assert few > many


def test_a_draw_perturbs_every_team_and_a_point_estimate_perturbs_none():
    import random

    model = FakeElo(eight())
    teams = list(range(1, 9))
    drawn = draw_ratings(model, teams, random.Random(0), sample=True)
    point = draw_ratings(model, teams, random.Random(0), sample=False)
    assert all(off != 0.0 for off in drawn.offsets.values())
    assert point.offsets == {}
    assert point.rating(1) == model.rating(1)


def test_the_draw_is_held_fixed_across_the_whole_run():
    """One rating per team per run, not per match: the correlation that matters."""
    import random

    model = FakeElo(eight())
    drawn = draw_ratings(model, list(range(1, 9)), random.Random(0))
    first = drawn.map_probability(1, 2)
    for _ in range(10):
        assert drawn.map_probability(1, 2) == first


def test_the_sampled_probability_is_the_sharp_logistic_not_the_flattened_one():
    """Sampling a Glicko rd must not also flatten the curve for that same rd.

    Doing both counts the same uncertainty twice. The draw's probability should
    therefore match the plain logistic of the sampled gap.
    """
    import random

    from valpred.maprate import win_probability

    model = FakeGlicko({1: 1600.0, 2: 1500.0}, {1: 120.0, 2: 120.0})
    drawn = draw_ratings(model, [1, 2], random.Random(3))
    expected = win_probability(drawn.rating(1), drawn.rating(2), 400.0)
    assert drawn.map_probability(1, 2) == pytest.approx(expected)
    # And it is sharper than Glicko's own uncertainty-aware number would be.
    from valpred.glicko import expected_score

    flattened = expected_score(drawn.rating(1), drawn.rating(2), math.hypot(120.0, 120.0), 400.0)
    assert abs(drawn.map_probability(1, 2) - 0.5) > abs(flattened - 0.5)


# -- the forecast ------------------------------------------------------------


def test_the_title_probabilities_sum_to_one():
    forecast = simulate_event(bracket(), FakeElo(eight()), runs=2000, seed=1)
    assert sum(r.champion for r in forecast.teams) == pytest.approx(1.0, abs=1e-9)


def test_a_certain_favourite_wins_every_run():
    model = FakeElo({1: 4000.0, **{i: 1500.0 for i in range(2, 9)}})
    forecast = simulate_event(bracket(), model, runs=500, seed=0, sample=False)
    assert forecast.probability(1) == 1.0


def test_the_better_team_is_the_favourite():
    forecast = simulate_event(bracket(), FakeElo(eight()), runs=4000, seed=2)
    ranked = forecast.ranked()
    assert ranked[0].team == 1
    assert ranked[0].champion > ranked[-1].champion


def test_mean_place_tracks_rating():
    forecast = simulate_event(bracket(), FakeElo(eight()), runs=4000, seed=2)
    by_team = {r.team: r.mean_place for r in forecast.teams}
    assert by_team[1] < by_team[8]


def test_the_same_seed_gives_the_same_forecast():
    a = simulate_event(bracket(), FakeElo(eight()), runs=500, seed=7)
    b = simulate_event(bracket(), FakeElo(eight()), runs=500, seed=7)
    assert [r.champion for r in a.ranked()] == [r.champion for r in b.ranked()]


def test_a_gsl_group_makes_advancing_easier_than_a_single_knockout():
    """The point of a group of four: one bad day does not end your event."""
    ratings = {i: 1500.0 + (4 - i) * 50 for i in range(1, 5)}
    group = Tournament(
        None,
        "g",
        (gsl_group("A", [1, 2, 3, 4]), single_elim("f", [Placed("A", 1), Placed("A", 2)])),
        names={i: f"T{i}" for i in range(1, 5)},
    )
    forecast = simulate_event(group, FakeElo(ratings), runs=4000, seed=0, sample=False)
    advanced = {r.team: r.advanced for r in forecast.teams}
    # Two of four go through, so the average is a half, and the weakest team
    # still gets through a meaningful share of the time.
    assert sum(advanced.values()) == pytest.approx(2.0, abs=0.05)
    assert advanced[4] > 0.1


def test_a_double_elimination_bracket_is_kinder_to_the_favourite_than_single():
    """More chances to recover is worth more to the better team."""
    ratings = eight(spread=70)
    single = simulate_event(bracket(), FakeElo(ratings), runs=6000, seed=4, sample=False)
    double = simulate_event(
        bracket(double_elim("de", [Entrant(i) for i in range(1, 9)])),
        FakeElo(ratings),
        runs=6000,
        seed=4,
        sample=False,
    )
    assert double.probability(1) > single.probability(1)


# -- the experiment the module exists for ------------------------------------


def test_sampling_barely_moves_a_single_match():
    """Effect (1): the marginals shift a little way toward even, and no more."""
    shift = match_probability_shift(
        FakeElo(eight()), list(range(1, 9)), draws=600, seed=0, rating_sd=30.0
    )
    assert shift["mean_shift_toward_even"] > 0
    assert shift["max_abs_shift"] < 0.1


def test_sampling_moves_the_tournament_much_more_than_any_match():
    """Effect (2): the joint distribution is where propagating uncertainty bites.

    With a rating spread comparable to the posterior spread, drawing the ratings
    flattens the title race far more than it flattens any one match — which is
    the finding the whole module is built to make visible.
    """
    model = FakeElo(eight(spread=50))
    teams = list(range(1, 9))
    per_match = match_probability_shift(model, teams, draws=600, seed=0, rating_sd=40.0)
    comparison = compare_sampling(bracket(), model, runs=6000, seed=0, rating_sd=40.0)
    title = comparison["favourite_p_champion"]
    moved = abs(title["sampled"] - title["point_estimate"])
    assert moved > 3 * per_match["mean_abs_shift"]


def test_sampling_leaves_the_title_race_more_open():
    model = FakeElo(eight(spread=50))
    comparison = compare_sampling(bracket(), model, runs=6000, seed=0, rating_sd=40.0)
    entropy = comparison["title_entropy_bits"]
    assert entropy["sampled"] > entropy["point_estimate"]
    assert comparison["favourite_p_champion"]["sampled"] < (
        comparison["favourite_p_champion"]["point_estimate"]
    )


def test_a_tiny_posterior_spread_changes_almost_nothing():
    """The size of the effect is the size of the uncertainty, not a constant."""
    model = FakeElo(eight(spread=60))
    comparison = compare_sampling(bracket(), model, runs=6000, seed=0, rating_sd=0.5)
    title = comparison["favourite_p_champion"]
    assert abs(title["sampled"] - title["point_estimate"]) < 0.02


def test_glicko_needs_no_rating_sd_flag():
    """Its rd is the spread, so the flag is ignored rather than added to."""
    model = FakeGlicko(eight(), {i: 80.0 for i in range(1, 9)})
    a = simulate_event(bracket(), model, runs=2000, seed=0, rating_sd=1.0)
    b = simulate_event(bracket(), model, runs=2000, seed=0, rating_sd=500.0)
    assert a.probability(1) == b.probability(1)


# -- Swiss, and multi-stage reporting ---------------------------------------


def test_a_swiss_stage_simulates_and_advances_about_half_the_field():
    teams = list(range(1, 17))
    t = Tournament(
        None,
        "sw",
        (
            swiss("sw", teams, wins=3, losses=3, advance=8),
            single_elim("po", [Placed("sw", i) for i in range(1, 9)]),
        ),
        names={i: f"T{i}" for i in teams},
    )
    forecast = simulate_event(
        t, FakeElo({i: 1500.0 + (16 - i) * 15 for i in teams}), runs=1500, seed=0
    )
    assert sum(r.champion for r in forecast.teams) == pytest.approx(1.0, abs=1e-9)
    advanced = sum(r.advanced for r in forecast.teams)
    assert 7.0 <= advanced <= 9.0


def test_a_single_stage_event_reports_everyone_as_advanced():
    forecast = simulate_event(bracket(), FakeElo(eight()), runs=200, seed=0)
    assert all(r.advanced == 1.0 for r in forecast.teams)


def test_the_default_rating_sd_is_set_from_glickos_measurement():
    """Not a round guess: see docs/map-modelling.md on the 24-40 point range."""
    assert 20.0 <= DEFAULT_RATING_SD <= 45.0
