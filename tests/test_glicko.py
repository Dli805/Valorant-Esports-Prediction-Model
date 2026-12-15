"""Tests for the Glicko map rater: what the uncertainty term actually buys."""

import pytest

from valpred.glicko import GlickoConfig, GlickoMapRater, expected_score
from valpred.maprate import win_probability
from tests.test_maprate import contest, maps


def test_uncertainty_flattens_the_forecast():
    # The same rating gap means less when the opponent is barely measured.
    confident = expected_score(1700, 1500, rd_opp=30)
    unsure = expected_score(1700, 1500, rd_opp=350)
    assert confident > unsure > 0.5
    # With no uncertainty at all it is just Elo.
    assert expected_score(1700, 1500, rd_opp=0.0) == pytest.approx(
        win_probability(1700, 1500), abs=1e-9
    )


def test_playing_shrinks_uncertainty():
    rater = GlickoMapRater()
    assert rater.rd(1) == pytest.approx(350.0)
    rater.fit([contest(1, 2, maps((1, 13, 7), (1, 13, 9)), date=f"2024-01-0{i+1} 00:00:00")
               for i in range(6)])
    assert rater.rd(1) < 200.0
    assert rater.rd(1) >= rater.config.min_rd


def test_idleness_grows_uncertainty_like_a_random_walk():
    rater = GlickoMapRater(GlickoConfig(c=3.0))
    rater.fit([contest(1, 2, maps((1, 13, 7), (1, 13, 9)), date="2024-01-01 00:00:00")])
    fresh = rater.rd(1, as_of="2024-01-02 00:00:00")
    month = rater.rd(1, as_of="2024-02-01 00:00:00")
    four_months = rater.rd(1, as_of="2024-05-01 00:00:00")
    assert fresh < month < four_months <= rater.config.max_rd
    # sqrt shape: four months adds about twice what one month adds, not four times.
    assert (four_months - fresh) < 4 * (month - fresh)


def test_the_learning_rate_is_derived_not_set():
    # An unknown team's rating moves much further on one result than a
    # well-measured team's does. Elo would move both by the same K.
    new = GlickoMapRater()
    new.update_map(1, 2, maps((1, 13, 7))[0])
    big_move = new.rating(1) - 1500.0

    known = GlickoMapRater()
    known.fit([contest(1, 2, maps((1, 13, 7), (2, 7, 13)), date=f"2024-01-{i+1:02d} 00:00:00")
               for i in range(25)])
    before = known.rating(1)
    known.update_map(1, 2, maps((1, 13, 7))[0])
    small_move = abs(known.rating(1) - before)
    assert small_move < big_move


def test_ratings_still_sort_the_teams():
    rater = GlickoMapRater()
    for i in range(30):
        rater.fit([contest(1, 2, maps((1, 13, 6), (1, 13, 8)), date=f"2024-03-{i % 28 + 1:02d} 00:00:00")])
    assert rater.rating(1) > 1500 > rater.rating(2)
    assert rater.predict_match(team_a=1, team_b=2, best_of=3) > rater.map_probability(1, 2) > 0.5


def test_a_season_break_makes_the_model_less_sure():
    rater = GlickoMapRater(GlickoConfig(season_rd_bump=100.0))
    rater.fit([contest(1, 2, maps((1, 13, 7), (1, 13, 9)), date=f"2024-01-{i+1:02d} 00:00:00")
               for i in range(10)])
    settled = rater.rds[1]
    rater.update_match(contest(1, 3, (), date="2025-01-15 00:00:00", season=2025))
    assert rater.rds[1] > settled


def test_two_unknowns_are_close_to_a_coinflip():
    rater = GlickoMapRater()
    rater.ratings = {1: 1800.0, 2: 1500.0}  # a big gap, but nothing observed
    assert rater.map_probability(1, 2) < win_probability(1800, 1500)
    assert rater.map_probability(1, 2) < 0.75
