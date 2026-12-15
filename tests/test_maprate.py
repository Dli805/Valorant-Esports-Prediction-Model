"""Tests for the map-level rater: the series maths, the update, and the offsets."""

import pytest

from valpred.dataset import Contest, MapContest
from valpred.maprate import (
    MapElo,
    MapEloConfig,
    compose_series,
    series_probability,
    veto_order,
    win_probability,
)


def maps(*specs, picks=None):
    """``maps((1, 13, 7), (2, 9, 13))`` — (winner, rounds1, rounds2) per map."""
    out = []
    for i, (winner, r1, r2) in enumerate(specs):
        out.append(
            MapContest(
                map_order=i + 1,
                map_name=(picks or ["Ascent", "Bind", "Haven", "Lotus", "Split"])[i],
                winner=winner,
                rounds1=r1,
                rounds2=r2,
            )
        )
    return tuple(out)


def contest(team1, team2, map_results, date="2024-01-01 00:00:00", season=2024, best_of=3):
    wins1 = sum(1 for m in map_results if m.winner == 1)
    wins2 = len(map_results) - wins1
    return Contest(
        match_id=abs(hash((team1, team2, date))) % 10**6,
        date=date,
        season=season,
        event_id=1,
        event_name="Champions Tour 2024: Test League",
        team1=team1,
        team2=team2,
        team1_name=f"T{team1}",
        team2_name=f"T{team2}",
        score1=wins1,
        score2=wins2,
        best_of=best_of,
        maps=map_results,
    )


# -- series composition ------------------------------------------------------


def test_a_coinflip_map_is_a_coinflip_series():
    for bo in (1, 3, 5):
        assert series_probability([0.5], bo) == pytest.approx(0.5)


def test_the_series_amplifies_a_map_edge():
    # The whole reason to rate maps: a best-of filters noise, so a modest
    # per-map edge becomes a bigger per-match edge, and more so in a Bo5.
    p = 0.65
    assert series_probability([p], 1) == pytest.approx(p)
    assert series_probability([p], 3) == pytest.approx(p**2 * (3 - 2 * p))
    assert series_probability([p], 1) < series_probability([p], 3) < series_probability([p], 5)


def test_composition_matches_the_closed_form_bo5():
    p = 0.6
    closed = p**3 * (1 + 3 * (1 - p) + 6 * (1 - p) ** 2)
    assert series_probability([p], 5) == pytest.approx(closed)


def test_an_underdog_is_amplified_downward_too():
    assert series_probability([0.35], 3) < 0.35


def test_heterogeneous_maps_beat_their_average_when_order_matters():
    # Two maps the favourite is strong on and one it is weak on is better than
    # three average maps of the same mean, because only two wins are needed.
    hetero = series_probability([0.8, 0.8, 0.2], 3)
    homo = series_probability([0.6], 3)
    assert hetero > homo


def test_correlation_one_collapses_the_series_to_a_single_map():
    p, _ = compose_series(lambda m: 0.65, best_of=3, correlation=1.0)
    assert p == pytest.approx(0.65)


def test_correlation_sits_between_the_two_extremes():
    independent, _ = compose_series(lambda m: 0.65, best_of=3, correlation=0.0)
    half, _ = compose_series(lambda m: 0.65, best_of=3, correlation=0.5)
    assert 0.65 < half < independent


def test_veto_gives_each_side_a_pick_and_leaves_a_decider():
    assert veto_order(3) == [1, 2, None]
    assert veto_order(5) == [1, 2, 1, 2, None]
    assert veto_order(1) == [None]


def test_veto_composition_steers_each_pick_to_its_owner():
    # Team 1 is strong on Ascent, weak on Bind, average elsewhere.
    edge = {"Ascent": 0.8, "Bind": 0.3, "Haven": 0.55, "Lotus": 0.55, None: 0.55}
    p, per_map = compose_series(
        lambda m: edge.get(m, 0.55),
        best_of=3,
        pool=["Ascent", "Bind", "Haven", "Lotus"],
        veto=True,
    )
    assert per_map[0] == pytest.approx(0.8)  # team 1 picked its best map
    assert per_map[1] == pytest.approx(0.3)  # team 2 picked team 1's worst
    assert per_map[2] == pytest.approx(0.55)  # decider: the rest of the pool
    assert p == pytest.approx(series_probability([0.8, 0.3, 0.55], 3))


def test_known_maps_override_the_pool():
    _, per_map = compose_series(
        lambda m: {"Ascent": 0.9}.get(m, 0.4),
        best_of=3,
        pool=["Bind", "Haven", "Lotus"],
        known_maps=["Ascent", "Ascent", "Ascent"],
    )
    assert per_map == [pytest.approx(0.9)] * 3


# -- the map-level update ----------------------------------------------------


def test_a_map_moves_the_ratings_like_elo():
    rater = MapElo(MapEloConfig(k=16))
    rater.update_map(1, 2, maps((1, 13, 7))[0])
    assert rater.rating(1) == pytest.approx(1508.0)  # 16 * (1 - 0.5)
    assert rater.rating(2) == pytest.approx(1492.0)


def test_a_sweep_teaches_more_than_a_three_map_win():
    sweep = MapElo(MapEloConfig(k=16)).fit([contest(1, 2, maps((1, 13, 5), (1, 13, 6)))])
    grind = MapElo(MapEloConfig(k=16)).fit(
        [contest(1, 2, maps((1, 13, 11), (2, 10, 13), (1, 13, 11)))]
    )
    assert sweep.rating(1) > grind.rating(1)
    # ... and the grind still counts as a win for the right team.
    assert grind.rating(1) > 1500 > grind.rating(2)


def test_round_margin_weight_separates_a_blowout_from_a_squeaker():
    blowout = MapElo(MapEloConfig(k=16, margin_weight=1.0))
    blowout.update_map(1, 2, maps((1, 13, 2))[0])
    close = MapElo(MapEloConfig(k=16, margin_weight=1.0))
    close.update_map(1, 2, maps((1, 13, 11))[0])
    assert blowout.rating(1) > close.rating(1) > 1500


def test_matches_count_even_when_vlr_published_no_maps():
    # ``--min-games`` is in matches, so a match with no map rows still counts
    # as experience, but it must not move the ratings.
    rater = MapElo().fit([contest(1, 2, ())])
    assert rater.games(1) == 1
    assert rater.map_games(1) == 0
    assert rater.rating(1) == pytest.approx(1500.0)


def test_map_offsets_are_off_unless_asked_for():
    rater = MapElo(MapEloConfig(team_map_k=0.0)).fit([contest(1, 2, maps((1, 13, 4), (1, 13, 6)))])
    assert rater.map_profile(1) == []
    assert rater.map_rating(1, "Ascent") == rater.rating(1)


def test_map_offsets_learn_a_team_map_pool():
    cfg = MapEloConfig(k=16, team_map_k=6.0, team_map_decay=0.0)
    rater = MapElo(cfg)
    ascent = MapContest(map_order=1, map_name="Ascent", winner=1, rounds1=13, rounds2=5)
    bind = MapContest(map_order=1, map_name="Bind", winner=2, rounds1=5, rounds2=13)
    for _ in range(8):
        rater.update_map(1, 2, ascent)
        rater.update_map(1, 2, bind)
    profile = dict(rater.map_profile(1))
    assert profile["Ascent"] > 0 > profile["Bind"]
    # Which shows up in the probabilities: strong where it is strong.
    assert rater.map_probability(1, 2, "Ascent") > rater.map_probability(1, 2, "Bind")


def test_offset_decay_shrinks_an_unrenewed_offset():
    cfg = MapEloConfig(k=16, team_map_k=6.0, team_map_decay=0.25)
    rater = MapElo(cfg)
    ascent = MapContest(map_order=1, map_name="Ascent", winner=1, rounds1=13, rounds2=5)
    for _ in range(5):
        rater.update_map(1, 2, ascent)
    learned = dict(rater.map_profile(1))["Ascent"]
    # Now results on another map only: Ascent's offset has to fade, because
    # nothing is renewing the evidence for it.
    bind = MapContest(map_order=1, map_name="Bind", winner=1, rounds1=13, rounds2=5)
    for _ in range(10):
        rater.update_map(1, 2, bind)
        rater.update_map(2, 1, bind)  # keep the global ratings roughly level
    assert 0 < dict(rater.map_profile(1))["Ascent"] < learned


def test_offsets_are_capped():
    cfg = MapEloConfig(k=0.0, team_map_k=50.0, team_map_decay=0.0, team_map_cap=40.0)
    rater = MapElo(cfg)
    ascent = MapContest(map_order=1, map_name="Ascent", winner=1, rounds1=13, rounds2=0)
    for _ in range(20):
        rater.update_map(1, 2, ascent)
    assert dict(rater.map_profile(1))["Ascent"] == pytest.approx(40.0)


def test_the_pool_is_read_off_recent_maps():
    rater = MapElo(MapEloConfig(pool_size=2))
    for name in ["Ascent"] * 5 + ["Bind"] * 4 + ["Haven"]:
        rater.update_map(
            1, 2, MapContest(map_order=1, map_name=name, winner=1, rounds1=13, rounds2=5)
        )
    assert rater.map_pool() == ["Ascent", "Bind"]


def test_season_break_regresses_ratings_and_offsets():
    cfg = MapEloConfig(k=24, team_map_k=8.0, team_map_decay=0.0, season_regression=0.5)
    rater = MapElo(cfg)
    rater.fit([contest(1, 2, maps((1, 13, 3), (1, 13, 4)), date="2024-06-01 00:00:00")])
    before, off_before = rater.rating(1), dict(rater.map_profile(1))["Ascent"]
    rater.update_match(contest(1, 3, (), date="2025-02-01 00:00:00", season=2025))
    assert rater.rating(1) == pytest.approx(1500 + 0.5 * (before - 1500))
    assert dict(rater.map_profile(1))["Ascent"] == pytest.approx(0.5 * off_before)


def test_a_better_team_ends_up_rated_higher_and_the_series_is_confident():
    # 1 beats 2 steadily; the series probability should end well clear of the
    # single-map one, which is the resolution the match-level model lacked.
    rater = MapElo(MapEloConfig(k=20))
    for i in range(40):
        rater.update_match(
            contest(1, 2, maps((1, 13, 8), (1, 13, 9)), date=f"2024-01-{i % 28 + 1:02d} 00:00:00")
        )
    p_map = rater.map_probability(1, 2)
    p_series = rater.predict_match(team_a=1, team_b=2, best_of=3)
    assert 0.5 < p_map < p_series
    assert win_probability(rater.rating(1), rater.rating(2)) == pytest.approx(p_map)


def test_predict_match_needs_teams_or_a_contest():
    with pytest.raises(ValueError):
        MapElo().predict_match()
