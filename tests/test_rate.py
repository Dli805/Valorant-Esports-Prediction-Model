"""Tests for the Elo rater: the update rule, its knobs, and that it learns."""

import math
import random

import pytest

from valpred.dataset import Contest
from valpred.rate import EloConfig, EloRater, win_probability


def contest(team1, team2, score1, score2, date="2024-01-01 00:00:00", season=2024, mid=None):
    return Contest(
        match_id=mid if mid is not None else hash((team1, team2, date)) % 10**6,
        date=date,
        season=season,
        event_id=1,
        event_name="Champions Tour 2024: Test League",
        team1=team1,
        team2=team2,
        team1_name=f"T{team1}",
        team2_name=f"T{team2}",
        score1=score1,
        score2=score2,
        best_of=3,
    )


def test_equal_ratings_are_a_coinflip():
    assert win_probability(1500, 1500) == pytest.approx(0.5)


def test_scale_sets_the_odds_of_a_gap():
    # The conventional 400 means a 400-point lead is a 10:1 favourite.
    assert win_probability(1900, 1500, scale=400) == pytest.approx(10 / 11, abs=1e-6)
    # A smaller scale makes the same gap more decisive.
    assert win_probability(1900, 1500, scale=200) > win_probability(1900, 1500, scale=400)


def test_update_is_zero_sum_and_moves_toward_the_winner():
    rater = EloRater(EloConfig(k=24))
    rater.update(contest(1, 2, 2, 0))
    assert rater.rating(1) == pytest.approx(1512.0)  # 24 * (1 - 0.5)
    assert rater.rating(2) == pytest.approx(1488.0)
    assert rater.rating(1) + rater.rating(2) == pytest.approx(3000.0)


def test_a_surprise_moves_ratings_more_than_an_expected_result():
    expected = EloRater(EloConfig(k=24))
    expected.ratings = {1: 1900.0, 2: 1500.0}
    expected.update(contest(1, 2, 2, 0))  # heavy favourite wins
    small = expected.rating(1) - 1900.0

    surprise = EloRater(EloConfig(k=24))
    surprise.ratings = {1: 1900.0, 2: 1500.0}
    surprise.update(contest(1, 2, 0, 2))  # heavy favourite loses
    big = abs(surprise.rating(1) - 1900.0)

    assert small < 2.5 < big
    assert big == pytest.approx(24 * (10 / 11), abs=1e-6)


def test_k_is_the_learning_rate():
    slow, fast = EloRater(EloConfig(k=8)), EloRater(EloConfig(k=64))
    for rater in (slow, fast):
        rater.update(contest(1, 2, 2, 0))
    assert fast.rating(1) - 1500 == pytest.approx(8 * (slow.rating(1) - 1500))


def test_provisional_k_only_applies_to_inexperienced_teams():
    rater = EloRater(EloConfig(k=10, provisional_k=40, provisional_matches=2))
    rater.update(contest(1, 2, 2, 0))
    # Both teams were new, so both moved at the provisional rate.
    assert rater.rating(1) == pytest.approx(1520.0)
    rater.played[1] = 5  # team 1 is now experienced, team 2 is not
    before1, before2 = rater.rating(1), rater.rating(2)
    rater.update(contest(1, 2, 2, 0))
    assert abs(rater.rating(1) - before1) < abs(rater.rating(2) - before2)


def test_margin_weight_rewards_a_clean_sweep_more_than_a_close_series():
    sweep = EloRater(EloConfig(k=24, margin_weight=1.0))
    close = EloRater(EloConfig(k=24, margin_weight=1.0))
    sweep.update(contest(1, 2, 2, 0))
    close.update(contest(1, 2, 2, 1))
    assert sweep.rating(1) > close.rating(1)
    assert close.rating(1) == pytest.approx(1500 + 24 * (2 / 3 - 0.5))
    # With the default weight of 0 the two results are identical evidence.
    plain_sweep, plain_close = EloRater(EloConfig(k=24)), EloRater(EloConfig(k=24))
    plain_sweep.update(contest(1, 2, 2, 0))
    plain_close.update(contest(1, 2, 2, 1))
    assert plain_sweep.rating(1) == plain_close.rating(1)


def test_season_regression_pulls_ratings_to_the_mean_once_per_break():
    rater = EloRater(EloConfig(k=24, season_regression=0.5))
    rater.update(contest(1, 2, 2, 0, season=2024))
    lead = rater.rating(1) - 1500
    rater.update(contest(3, 4, 2, 0, season=2025, date="2025-01-01 00:00:00"))
    assert rater.rating(1) - 1500 == pytest.approx(lead * 0.5)
    # A second match in the same season must not regress again.
    rater.update(contest(5, 6, 2, 0, season=2025, date="2025-02-01 00:00:00"))
    assert rater.rating(1) - 1500 == pytest.approx(lead * 0.5)


def test_no_regression_without_the_knob():
    rater = EloRater(EloConfig(k=24))
    rater.update(contest(1, 2, 2, 0, season=2024))
    lead = rater.rating(1) - 1500
    rater.update(contest(3, 4, 2, 0, season=2025, date="2025-01-01 00:00:00"))
    assert rater.rating(1) - 1500 == pytest.approx(lead)


def test_leaderboard_is_ordered_and_respects_min_games():
    rater = EloRater(EloConfig(k=32))
    for i in range(6):
        rater.update(contest(1, 2, 2, 0, date=f"2024-01-0{i+1} 00:00:00"))
    rater.update(contest(3, 4, 2, 0, date="2024-02-01 00:00:00"))
    board = rater.leaderboard(min_games=5)
    assert [team for team, _, _ in board] == [1, 2]
    assert board[0][1] > board[1][1]


def test_elo_recovers_a_known_strength_ordering():
    """Simulate from true strengths and check the ratings find the order.

    This is the end-to-end claim the model rests on: if teams really do differ
    in strength, replaying their results must rank them, and the fitted
    probabilities must beat a coinflip on log loss.
    """
    rng = random.Random(7)
    true = {i: 1500 + 150 * (i - 2) for i in range(5)}  # 1200 .. 1800
    rater = EloRater(EloConfig(k=24, provisional_k=48, provisional_matches=5))
    loss = n = 0.0
    for match in range(4000):
        a, b = rng.sample(list(true), 2)
        p_true = win_probability(true[a], true[b])
        a_wins = rng.random() < p_true
        if match > 500:  # after burn-in, score the forecast before learning it
            p = rater.predict(a, b)
            outcome = 1.0 if a_wins else 0.0
            loss -= outcome * math.log(p) + (1 - outcome) * math.log(1 - p)
            n += 1
        rater.update(contest(a, b, 2, 0) if a_wins else contest(a, b, 0, 2))

    order = [team for team, _, _ in rater.leaderboard()]
    assert order == [4, 3, 2, 1, 0]
    assert loss / n < math.log(2)  # better than always saying 50%
    # Ratings should land within a few K of the truth, not merely in order.
    for team, rating in rater.ratings.items():
        assert abs(rating - true[team]) < 120
