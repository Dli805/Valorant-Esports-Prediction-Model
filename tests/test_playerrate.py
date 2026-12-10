"""Tests for the roster-aware rater: the blend, the shrinkage, and causality."""

import pytest

from valpred.dataset import Contest, MapContest
from valpred.maprate import MapElo, MapEloConfig
from valpred.playerrate import RosterElo, RosterEloConfig, roster_churn


def maps(*specs):
    """``maps((1, 13, 7), (2, 9, 13))`` — (winner, rounds1, rounds2) per map."""
    return tuple(
        MapContest(
            map_order=i + 1,
            map_name=["Ascent", "Bind", "Haven", "Lotus", "Split"][i],
            winner=winner,
            rounds1=r1,
            rounds2=r2,
        )
        for i, (winner, r1, r2) in enumerate(specs)
    )


def contest(
    team1,
    team2,
    map_results,
    lineup1=(),
    lineup2=(),
    date="2024-01-01 00:00:00",
    season=2024,
    best_of=3,
):
    wins1 = sum(1 for m in map_results if m.winner == 1)
    return Contest(
        match_id=abs(hash((team1, team2, date, lineup1))) % 10**6,
        date=date,
        season=season,
        event_id=1,
        event_name="Champions Tour 2024: Test League",
        team1=team1,
        team2=team2,
        team1_name=f"T{team1}",
        team2_name=f"T{team2}",
        score1=wins1,
        score2=len(map_results) - wins1,
        best_of=best_of,
        maps=map_results,
        lineup1=tuple(lineup1),
        lineup2=tuple(lineup2),
    )


def roster(team, n=5):
    """Five player ids that belong to one team, e.g. team 2 -> 201..205."""
    return tuple(team * 100 + i for i in range(1, n + 1))


# -- the controlled baseline -------------------------------------------------


def test_with_the_roster_parts_off_it_is_the_map_rater():
    """player_weight 0 and perf_weight 0 must reproduce MapElo exactly.

    This is what makes every later comparison a controlled one: the roster
    model's only difference from the baseline is the knobs under test.
    """
    settings = dict(k=20.0, scale=300.0, margin_weight=0.5, season_regression=0.5)
    roster_model = RosterElo(RosterEloConfig(**settings))
    map_model = MapElo(MapEloConfig(**settings))
    games = [
        contest(1, 2, maps((1, 13, 7), (2, 9, 13), (1, 13, 11)), roster(1), roster(2)),
        contest(2, 3, maps((1, 13, 4), (1, 13, 8)), roster(2), roster(3)),
        contest(3, 1, maps((2, 10, 13), (1, 13, 9), (2, 7, 13)), roster(3), roster(1)),
    ]
    for game in games:
        assert roster_model.predict_match(game) == pytest.approx(
            map_model.predict_match(game), abs=1e-12
        )
        roster_model.update_match(game)
        map_model.update_match(game)
    for team in (1, 2, 3):
        assert roster_model.rating(team) == pytest.approx(map_model.rating(team))


# -- player ratings ----------------------------------------------------------


def test_the_lineup_moves_every_players_rating():
    model = RosterElo(RosterEloConfig(player_weight=1.0, player_k=20.0))
    model.update_match(contest(1, 2, maps((1, 13, 3), (1, 13, 5)), roster(1), roster(2)))
    winners = [model.player_ratings[p] for p in roster(1)]
    losers = [model.player_ratings[p] for p in roster(2)]
    assert all(r > 1500 for r in winners)
    assert all(r < 1500 for r in losers)
    # Elo is zero sum: what the winners gained the losers lost.
    assert sum(winners) + sum(losers) == pytest.approx(10 * 1500)


def test_a_rating_travels_with_the_player():
    """The point of the whole module: a transfer changes a team before it plays.

    Team 1's five players beat everyone for a season. Then one of them is
    signed by team 9, which has never played. A pure player rating must make
    team 9 a favourite over an average team; a team rating cannot know anything
    about team 9 at all.
    """
    model = RosterElo(RosterEloConfig(player_weight=1.0, player_k=24.0, player_prior_maps=5.0))
    for i in range(20):
        model.update_match(
            contest(
                1,
                2,
                maps((1, 13, 4), (1, 13, 6)),
                roster(1),
                roster(2),
                date=f"2024-02-{i + 1:02d} 00:00:00",
            )
        )
    star = roster(1)[0]
    assert model.player_rating(star) > 1550

    # Team 9 fields the star plus four debutants; team 3 is a blank slate.
    newcomers = (901, 902, 903, 904)
    model.note_lineup(9, (star,) + newcomers)
    model.note_lineup(3, roster(3))
    p = model.map_probability(9, 3, (star,) + newcomers, roster(3))
    assert p > 0.5


def test_an_inexperienced_player_is_shrunk_toward_average():
    model = RosterElo(RosterEloConfig(player_weight=1.0, player_k=50.0, player_prior_maps=20.0))
    model.update_match(contest(1, 2, maps((1, 13, 1),), roster(1), roster(2)))
    rookie = roster(1)[0]
    raw = model.player_ratings[rookie]
    assert raw > 1500
    # One map of evidence: the rating the model uses is much closer to average.
    assert 1500 < model.player_rating(rookie) < raw
    assert model.player_rating(rookie) - 1500 < 0.1 * (raw - 1500)


def test_player_weight_interpolates_between_team_and_lineup():
    """At 0 only the badge counts, at 1 only the five players, in between a mix."""
    probabilities = []
    for weight in (0.0, 0.5, 1.0):
        model = RosterElo(RosterEloConfig(player_weight=weight, player_prior_maps=0.0))
        model.ratings[1] = 1600.0
        model.ratings[2] = 1500.0
        for p in roster(1):
            model.player_ratings[p] = 1500.0
        for p in roster(2):
            model.player_ratings[p] = 1600.0
        probabilities.append(model.map_probability(1, 2, roster(1), roster(2)))
    # The team rating favours team 1, the players favour team 2, so the
    # probability must fall as the weight moves from the badge to the roster.
    assert probabilities[0] > 0.5 > probabilities[2]
    assert probabilities[0] > probabilities[1] > probabilities[2]


# -- roster continuity -------------------------------------------------------


def test_continuity_counts_the_shared_slots():
    model = RosterElo()
    assert model.continuity(1, roster(1)) == 1.0  # nothing on record yet
    model.update_match(contest(1, 2, maps((1, 13, 5),), roster(1), roster(2)))
    assert model.continuity(1, roster(1)) == 1.0
    changed = roster(1)[:3] + (191, 192)
    assert model.continuity(1, changed) == pytest.approx(0.6)


def test_continuity_shrink_discounts_a_stale_rating():
    model = RosterElo(RosterEloConfig(continuity_shrink=1.0, use_known_lineup=True))
    model.ratings[1] = 1800.0
    model.update_match(contest(1, 2, maps((1, 13, 5),), roster(1), roster(2)))
    assert model.strength(1, roster(1)) == pytest.approx(model.rating(1))
    # A brand new five keeps none of the rating that was earned without them.
    assert model.strength(1, (191, 192, 193, 194, 195)) == pytest.approx(1500.0)


# -- what a forecast is allowed to know --------------------------------------


def test_by_default_a_forecast_uses_the_last_seen_lineup():
    """The usable model cannot read today's lineup; the upper bound can."""
    unaware = RosterElo(RosterEloConfig(player_weight=1.0, player_prior_maps=0.0))
    aware = RosterElo(RosterEloConfig(player_weight=1.0, player_prior_maps=0.0,
                                      use_known_lineup=True))
    for model in (unaware, aware):
        model.update_match(contest(1, 2, maps((1, 13, 5),), roster(1), roster(2)))
        for p in roster(1):
            model.player_ratings[p] = 1500.0
    # Today team 1 benches all five and fields a weak stand-in roster.
    stand_ins = (191, 192, 193, 194, 195)
    for model in (unaware, aware):
        for p in stand_ins:
            model.player_ratings[p] = 1200.0
            model.player_maps[p] = 100
    today = contest(1, 2, maps((2, 5, 13),), stand_ins, roster(2),
                    date="2024-03-01 00:00:00")
    assert aware.predict_match(today) < unaware.predict_match(today)


def test_predictions_only_read_the_past():
    """Causality: the forecast must not change if a later match is withheld."""
    games = [
        contest(1, 2, maps((1, 13, 7), (1, 13, 9)), roster(1), roster(2),
                date="2024-01-01 00:00:00"),
        contest(1, 2, maps((2, 8, 13), (2, 4, 13)), roster(1), roster(2),
                date="2024-02-01 00:00:00"),
    ]
    config = RosterEloConfig(player_weight=0.5, perf_weight=0.3)
    seen_all = RosterElo(config)
    seen_one = RosterElo(config)
    seen_all.update_match(games[0])
    seen_one.update_match(games[0])
    seen_all.update_match(games[1])
    assert seen_one.predict_match(games[1]) != seen_all.predict_match(games[1])
    # and the forecast made before the second match used only the first
    assert seen_one.rating(1) == pytest.approx(RosterElo(config).fit([games[0]]).rating(1))


# -- performance in the target ----------------------------------------------


def test_performance_gap_pushes_the_target_past_the_result():
    """A map won while being out-fragged is weaker evidence than one won on top."""
    on_top = MapContest(map_order=1, map_name="Ascent", winner=1, rounds1=13, rounds2=11,
                        perf1=1.3, perf2=0.8)
    out_fragged = MapContest(map_order=1, map_name="Ascent", winner=1, rounds1=13,
                             rounds2=11, perf1=0.8, perf2=1.3)
    model = RosterElo(RosterEloConfig(perf_weight=0.4, margin_weight=0.0))
    assert model._target(on_top) > model._target(out_fragged)
    # With no scoreboard published the target falls back to the result alone.
    no_stats = MapContest(map_order=1, map_name="Ascent", winner=1, rounds1=13, rounds2=11)
    assert model._target(no_stats) == pytest.approx(1.0)


# -- the descriptive check ---------------------------------------------------


def test_roster_churn_counts_the_changed_slots():
    games = [
        contest(1, 2, maps((1, 13, 5),), roster(1), roster(2), date="2024-01-01 00:00:00"),
        contest(1, 2, maps((1, 13, 5),), roster(1), roster(2), date="2024-01-08 00:00:00"),
        contest(1, 2, maps((1, 13, 5),), roster(1)[:4] + (199,), roster(2),
                date="2024-01-15 00:00:00"),
    ]
    out = roster_churn(games)
    assert out["consecutive_pairs"] == 4  # two teams x two repeat appearances
    assert out["unchanged"] == 3
    assert out["changed_slots"] == {"0": 3, "1": 1}
    assert out["mean_continuity"] == pytest.approx((1 + 1 + 1 + 0.8) / 4)
