"""Tests for the walk-forward loop, the scoring rules, and the odds comparison."""

import math
import random

import pytest

from valpred.backtest import (
    calibration,
    compare,
    compare_models,
    score,
    tune,
    tune_grid,
    walk_forward,
)
from valpred.dataset import Contest
from valpred.rate import EloConfig, EloRater, win_probability


def contest(mid, team1, team2, s1, s2, date, season=2024, odds=None, odds_team=1):
    return Contest(
        match_id=mid,
        date=date,
        season=season,
        event_id=1,
        event_name="Champions Tour 2024: Test League",
        team1=team1,
        team2=team2,
        team1_name=f"T{team1}",
        team2_name=f"T{team2}",
        score1=s1,
        score2=s2,
        best_of=3,
        market_team=odds_team if odds is not None else None,
        market_odds=odds,
        books=1 if odds is not None else 0,
    )


# -- scoring rules -----------------------------------------------------------


def test_always_fifty_fifty_is_the_textbook_baseline():
    s = score([(0.5, 1.0), (0.5, 0.0), (0.5, 1.0)])
    assert s.log_loss == pytest.approx(math.log(2))
    assert s.brier == pytest.approx(0.25)


def test_a_perfect_forecaster_scores_about_zero():
    s = score([(0.999999, 1.0), (0.000001, 0.0)])
    assert s.log_loss < 1e-5
    assert s.brier < 1e-9
    assert s.accuracy == 1.0


def test_log_loss_punishes_confident_mistakes_far_harder_than_brier():
    timid = score([(0.55, 0.0)])
    bold = score([(0.99, 0.0)])
    assert bold.log_loss / timid.log_loss > 5
    assert bold.brier / timid.brier < 4  # Brier is capped at 1 per forecast


def test_both_rules_prefer_the_honest_forecast():
    """A proper scoring rule is minimised by stating what you actually believe."""
    rng = random.Random(3)
    truth = 0.7
    outcomes = [1.0 if rng.random() < truth else 0.0 for _ in range(20000)]
    honest = score([(truth, o) for o in outcomes])
    shaded_flat = score([(0.5, o) for o in outcomes])
    shaded_bold = score([(0.95, o) for o in outcomes])
    assert honest.log_loss < shaded_flat.log_loss
    assert honest.log_loss < shaded_bold.log_loss
    assert honest.brier < shaded_flat.brier
    assert honest.brier < shaded_bold.brier


def test_score_of_nothing_is_none():
    assert score([]) is None


def test_extreme_probabilities_do_not_blow_up():
    assert math.isfinite(score([(0.0, 1.0)]).log_loss)
    assert math.isfinite(score([(1.0, 0.0)]).log_loss)


# -- the walk-forward loop ---------------------------------------------------


def test_the_forecast_uses_only_earlier_matches():
    """The anti-leakage property: predict first, learn second."""
    contests = [
        contest(1, 10, 20, 2, 0, "2024-01-01 00:00:00"),
        contest(2, 10, 20, 2, 0, "2024-02-01 00:00:00"),
    ]
    preds, rater = walk_forward(contests, EloConfig(k=24), min_games=0)
    # First forecast is made with both teams unrated, so it must be exactly 0.5.
    assert preds[0].model_p1 == pytest.approx(0.5)
    # Second is made after one win, so it must equal the rating gap after match 1
    # — not after match 2, which had not happened yet.
    after_one = EloRater(EloConfig(k=24))
    after_one.update(contests[0])
    assert preds[1].model_p1 == pytest.approx(after_one.predict(10, 20))
    assert rater.games(10) == 2  # the rater still learned every result


def test_eval_from_is_burn_in_not_a_filter_on_learning():
    contests = [
        contest(i, 10, 20, 2, 0, f"2024-01-{i:02d} 00:00:00") for i in range(1, 11)
    ] + [contest(99, 10, 20, 2, 0, "2025-06-01 00:00:00", season=2025)]
    preds, rater = walk_forward(contests, EloConfig(k=24), eval_from="2025-01-01", min_games=0)
    assert [p.match_id for p in preds] == [99]
    # Team 10 won ten matches before the window, and the forecast knows it.
    assert preds[0].model_p1 > 0.7
    assert rater.games(10) == 11


def test_eval_to_closes_the_window():
    contests = [contest(i, 10, 20, 2, 0, f"2024-0{i}-01 00:00:00") for i in range(1, 6)]
    preds, _ = walk_forward(contests, eval_from="2024-02-01", eval_to="2024-04-01", min_games=0)
    assert [p.match_id for p in preds] == [2, 3]


def test_min_games_excludes_unrated_teams_from_the_scores_only():
    contests = [contest(i, 10, 20, 2, 0, f"2024-01-{i:02d} 00:00:00") for i in range(1, 8)]
    contests.append(contest(50, 10, 77, 2, 0, "2024-02-01 00:00:00"))  # 77 is brand new
    preds, rater = walk_forward(contests, min_games=5, eval_from="2024-01-01")
    assert 50 not in [p.match_id for p in preds]
    assert rater.games(77) == 1  # but the match still moved the ratings


# -- comparing against the market -------------------------------------------


def test_market_is_scored_only_where_it_priced_the_match():
    contests = [contest(i, 10, 20, 2, 0, f"2024-01-{i:02d} 00:00:00") for i in range(1, 7)]
    contests += [
        contest(20, 10, 20, 2, 0, "2024-03-01 00:00:00", odds=1.25, odds_team=1),
        contest(21, 10, 20, 0, 2, "2024-03-02 00:00:00"),
    ]
    preds, _ = walk_forward(contests, eval_from="2024-03-01", min_games=5, vig=0.05)
    out = compare(preds)
    assert out["model_all"]["n"] == 2
    assert out["model_overlap"]["n"] == 1
    assert out["market"]["n"] == 1
    assert out["odds_coverage"] == 0.5
    assert out["coinflip"]["log_loss"] == pytest.approx(math.log(2), abs=1e-4)
    assert "model_minus_market" in out and "blend" in out
    # 1/1.25 = 0.80 posted; the assumed 5% margin pulls it to 0.762.
    assert out["market_no_vig"]["mean_forecast"] == pytest.approx(0.80, abs=1e-3)
    assert out["market"]["mean_forecast"] == pytest.approx(0.80 / 1.05, abs=1e-3)
    # Removing the margin can only make the market look worse, never better.
    assert out["market"]["log_loss"] >= out["market_no_vig"]["log_loss"]
    # The blend table must end at the two pure forecasts.
    assert out["blend"]["0.00"]["log_loss"] == pytest.approx(out["market"]["log_loss"])
    assert out["blend"]["1.00"]["log_loss"] == pytest.approx(out["model_overlap"]["log_loss"])


def test_the_market_is_scored_on_the_side_it_priced():
    """vlr usually prints the winner's price; the loser's must score badly."""
    contests = [contest(i, 10, 20, 2, 0, f"2024-01-{i:02d} 00:00:00") for i in range(1, 7)]
    winner_priced = contests + [
        contest(30, 10, 20, 2, 0, "2024-03-01 00:00:00", odds=1.25, odds_team=1)
    ]
    loser_priced = contests + [
        contest(31, 10, 20, 2, 0, "2024-03-01 00:00:00", odds=1.25, odds_team=2)
    ]
    won, _ = walk_forward(winner_priced, eval_from="2024-03-01", min_games=5)
    lost, _ = walk_forward(loser_priced, eval_from="2024-03-01", min_games=5)
    assert won[0].market_outcome == 1.0 and lost[0].market_outcome == 0.0
    assert compare(won)["market"]["log_loss"] < compare(lost)["market"]["log_loss"]
    # The model's own score cannot depend on which side the bookmaker showed.
    assert compare(won)["model_overlap"]["log_loss"] == pytest.approx(
        compare(lost)["model_overlap"]["log_loss"]
    )


def test_compare_without_any_odds_omits_the_market_rows():
    contests = [contest(i, 10, 20, 2, 0, f"2024-01-{i:02d} 00:00:00") for i in range(1, 9)]
    preds, _ = walk_forward(contests, eval_from="2024-01-01", min_games=0)
    out = compare(preds)
    assert out["market"] is None
    assert out["market_no_vig"] is None
    assert "model_minus_market" not in out


def test_calibration_folds_onto_the_favourite_and_counts_hits():
    preds, _ = walk_forward(
        [
            contest(1, 10, 20, 2, 0, "2024-01-01 00:00:00"),
            contest(2, 20, 10, 0, 2, "2024-01-02 00:00:00"),
        ],
        min_games=0,
    )
    table = calibration(preds, bins=10)
    assert sum(b["n"] for b in table) == 2
    # Both forecasts were 0.5-ish, so they land in the first bucket either way.
    assert table[0]["n"] == 2


# -- tuning ------------------------------------------------------------------


def test_tune_ranks_settings_by_log_loss_and_finds_a_sane_k():
    """On data generated from fixed strengths, tuning should not pick a wild K."""
    rng = random.Random(11)
    true = {i: 1500 + 120 * (i - 2) for i in range(5)}
    contests = []
    for n in range(1500):
        a, b = rng.sample(list(true), 2)
        a_wins = rng.random() < win_probability(true[a], true[b])
        contests.append(
            contest(
                n,
                a,
                b,
                2 if a_wins else 0,
                0 if a_wins else 2,
                f"2024-{1 + n % 12:02d}-{1 + n % 28:02d} 00:00:00",
            )
        )
    contests.sort(key=lambda c: c.date)
    results = tune(
        contests,
        eval_from="2024-04-01",
        grid={"k": (4.0, 24.0, 200.0), "scale": (400.0,)},
        min_games=5,
    )
    assert results == sorted(results, key=lambda r: r["log_loss"])
    assert results[0]["k"] in (4.0, 24.0)
    assert results[-1]["k"] == 200.0  # a runaway learning rate scores worst


# -- the map-level models in the same harness --------------------------------


def test_a_map_model_is_walked_forward_the_same_way():
    """The backtest only needs predict_match/update_match, so any rater fits."""
    from valpred.dataset import MapContest
    from valpred.maprate import MapElo, MapEloConfig

    def series(mid, date, winner):
        wins = 2 if winner == 1 else 0
        return Contest(
            match_id=mid,
            date=date,
            season=2025,
            event_id=1,
            event_name="Champions Tour 2025: Test",
            team1=1,
            team2=2,
            team1_name="A",
            team2_name="B",
            score1=wins,
            score2=2 - wins,
            best_of=3,
            maps=tuple(
                MapContest(map_order=i + 1, map_name="Ascent", winner=winner, rounds1=13, rounds2=7)
                for i in range(2)
            ),
        )

    contests = [series(i, f"2025-01-{i + 1:02d} 10:00:00", 1) for i in range(20)]
    preds, model = walk_forward(
        contests, model=MapElo(MapEloConfig(k=20)), eval_from="2025-01-11 00:00:00", min_games=5
    )
    assert preds and all(p.date >= "2025-01-11" for p in preds)
    # Team 1 won every map, so the forecasts must rise over the window and the
    # series probability must sit above the per-map one.
    assert preds[-1].model_p1 > preds[0].model_p1 > 0.5
    assert preds[-1].model_p1 > model.map_probability(1, 2)


def test_compare_models_scores_them_on_the_same_matches():
    from valpred.maprate import MapElo
    from valpred.rate import EloRater

    random.seed(7)
    contests = []
    for i in range(120):
        strong_wins = random.random() < 0.75
        contests.append(
            Contest(
                match_id=i,
                date=f"2025-{i // 28 + 1:02d}-{i % 28 + 1:02d} 10:00:00",
                season=2025,
                event_id=1,
                event_name="Champions Tour 2025: Test",
                team1=1,
                team2=2,
                team1_name="A",
                team2_name="B",
                score1=2 if strong_wins else 0,
                score2=0 if strong_wins else 2,
                best_of=3,
                maps=(),
            )
        )
    out = compare_models(
        contests,
        {"match-elo": EloRater, "map-elo": MapElo},
        eval_from="2025-02-01 00:00:00",
        min_games=5,
    )
    n = out["scored"]
    assert n > 0
    assert out["models"]["match-elo"]["model_all"]["n"] == n
    assert out["models"]["map-elo"]["model_all"]["n"] == n


def test_tune_grid_works_for_any_model_and_ranks_by_log_loss():
    from valpred.maprate import MapElo, MapEloConfig

    random.seed(11)
    contests = [
        contest(i, 1, 2, 2, 0, f"2025-{i // 28 + 1:02d}-{i % 28 + 1:02d} 10:00:00", season=2025)
        for i in range(60)
    ]
    rows = tune_grid(
        contests,
        lambda **params: MapElo(MapEloConfig(**params)),
        {"k": (8.0, 24.0), "correlation": (0.0, 1.0)},
        eval_from="2025-02-01 00:00:00",
        min_games=5,
    )
    assert len(rows) == 4
    assert rows == sorted(rows, key=lambda r: r["log_loss"])
    assert set(rows[0]) >= {"k", "correlation", "n", "log_loss", "brier", "accuracy"}
