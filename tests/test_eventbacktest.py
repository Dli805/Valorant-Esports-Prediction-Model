"""Tests for replaying past events and scoring a finish distribution."""

from __future__ import annotations

import math

import pytest

from valpred.eventbacktest import (
    MARKERS,
    champion_scores,
    compare_variants,
    marker_scores,
    replay_events,
    rps_scores,
    summarise_replay,
)
from valpred.maprate import MapElo, MapEloConfig

from test_eventfmt import contest, two_stage_rows  # noqa: F401


def league(seasons=(2024, 2025), teams=8, per_season=140):
    """A synthetic circuit: enough history to rate, then events to replay.

    Team ids are ordered by strength (1 strongest), and results follow that
    order with enough upsets to keep the ratings from running away.
    """
    rows = []
    mid = 1
    for season in seasons:
        for i in range(per_season):
            a = 1 + (i % teams)
            b = 1 + ((i // teams + 1 + i) % teams)
            if a == b:
                b = 1 + (b % teams)
            # The stronger id wins four times in five.
            strong, weak = (a, b) if a < b else (b, a)
            if i % 5 == 0:
                winner, loser = weak, strong
            else:
                winner, loser = strong, weak
            day = 1 + (i % 28)
            month = 1 + (i // 28) % 9
            rows.append(
                _match(
                    mid,
                    f"{season}-{month:02d}-{day:02d} 12:00:00",
                    season,
                    1000 + season,
                    f"VCT {season}: League",
                    "Group Stage: Week 1",
                    winner,
                    loser,
                )
            )
            mid += 1
    return rows, mid


def _match(mid, date, season, event_id, event_name, series, winner, loser):
    from valpred.dataset import Contest, MapContest

    return Contest(
        match_id=mid,
        date=date,
        season=season,
        event_id=event_id,
        event_name=event_name,
        event_series=series,
        team1=winner,
        team2=loser,
        team1_name=f"T{winner}",
        team2_name=f"T{loser}",
        score1=2,
        score2=0,
        best_of=3,
        maps=(
            MapContest(map_order=1, map_name="Ascent", winner=1, rounds1=13, rounds2=7),
            MapContest(map_order=2, map_name="Bind", winner=1, rounds1=13, rounds2=9),
        ),
    )


def playoff_event(mid, season, event_id, strong_first=True):
    """An eight-team single-elimination event, won by the strongest entrant."""
    rows = []
    name = f"VCT {season}: Playoff Cup"
    pairs = [(1, 8), (4, 5), (2, 7), (3, 6)]
    for i, (a, b) in enumerate(pairs):
        rows.append(
            _match(
                mid,
                f"{season}-11-0{i + 1} 12:00:00",
                season,
                event_id,
                name,
                "Playoffs: Quarterfinals",
                a if strong_first else b,
                b if strong_first else a,
            )
        )
        mid += 1
    semis = [(1, 4), (2, 3)] if strong_first else [(8, 5), (7, 6)]
    for i, (a, b) in enumerate(semis):
        rows.append(
            _match(
                mid,
                f"{season}-11-1{i} 12:00:00",
                season,
                event_id,
                name,
                "Playoffs: Semifinals",
                a,
                b,
            )
        )
        mid += 1
    final = (1, 2) if strong_first else (8, 7)
    rows.append(
        _match(
            mid,
            f"{season}-11-20 12:00:00",
            season,
            event_id,
            name,
            "Playoffs: Grand Final",
            final[0],
            final[1],
        )
    )
    return rows, mid + 1


def build():
    return MapElo(MapEloConfig(k=20.0, scale=300.0, margin_weight=0.5, season_regression=0.5))


@pytest.fixture(scope="module")
def replayed():
    history, mid = league()
    event, mid = playoff_event(mid, 2025, 5001)
    contests = sorted(history + event, key=lambda c: (c.date, c.match_id))
    return replay_events(
        contests,
        build,
        eval_from="2025-10-01",
        runs=1200,
        min_history=50,
        min_matches=7,
    )


# -- the replay --------------------------------------------------------------


def test_an_event_is_replayed_and_the_champion_recorded(replayed):
    assert len(replayed) == 1
    outcome = replayed[0]
    assert outcome.champion == 1
    assert outcome.entrants == 8


def test_the_ratings_see_nothing_from_inside_the_event(replayed):
    """The freeze is the whole point: ratings stop at the event's first match."""
    outcome = replayed[0]
    assert outcome.history > 50
    assert outcome.first_date.startswith("2025-11")


def test_the_favourite_comes_from_the_ratings_and_the_bracket_together(replayed):
    """Rating decides who is strong; the bracket decides whose path is easy.

    The two best-rated teams here are within three rating points of each other,
    and which of them the simulation makes favourite is settled by the draw —
    which is the simulator doing its job. So the test asks for the pair, not for
    an order inside it, and separately asks that strength still tells: a better
    rating must mean a better expected finish.
    """
    forecast = replayed[0].forecast
    top_two_forecast = {r.team for r in forecast.ranked()[:2]}
    top_two_rated = {r.team for r in sorted(forecast.teams, key=lambda r: -r.rating)[:2]}
    assert top_two_forecast == top_two_rated
    assert forecast.ranked()[0].champion > 1 / 8
    by_rating = sorted(forecast.teams, key=lambda r: -r.rating)
    assert by_rating[0].mean_place < by_rating[-1].mean_place


def test_an_event_with_no_history_is_skipped():
    history, mid = league(seasons=(2025,), per_season=20)
    event, mid = playoff_event(mid, 2025, 5002)
    contests = sorted(history + event, key=lambda c: (c.date, c.match_id))
    assert replay_events(contests, build, eval_from="2025-01-01", min_history=500, min_matches=7) == []


def test_an_unfinished_event_is_skipped_rather_than_scored():
    """No single champion means nothing to score, and a note rather than a guess.

    This bracket stops after the semifinals, so two teams are still unbeaten and
    the finishing order has a two-team tie at the top. There is no champion to
    score the forecast against, and inventing one would put a coin flip into the
    headline number.
    """
    history, mid = league()
    rows = []
    for i, (a, b) in enumerate([(1, 8), (4, 5), (2, 7), (3, 6)]):
        rows.append(
            _match(
                mid + i,
                f"2025-11-0{i + 1} 12:00:00",
                2025,
                5003,
                "VCT 2025: Half Played",
                "Playoffs: Quarterfinals",
                a,
                b,
            )
        )
    for i, (a, b) in enumerate([(1, 4), (2, 3)]):
        rows.append(
            _match(
                mid + 10 + i,
                f"2025-11-1{i} 12:00:00",
                2025,
                5003,
                "VCT 2025: Half Played",
                "Playoffs: Semifinals",
                a,
                b,
            )
        )
    notes: list[str] = []
    out = replay_events(
        sorted(history + rows, key=lambda c: (c.date, c.match_id)),
        build,
        eval_from="2025-10-01",
        runs=200,
        min_history=50,
        min_matches=6,
        on_event=notes.append,
    )
    assert out == []
    assert any("no single champion" in n for n in notes)


# -- the scores --------------------------------------------------------------


def test_champion_log_loss_beats_the_uniform_baseline(replayed):
    s = champion_scores(replayed)
    assert s["log_loss"] < s["uniform_log_loss"]
    assert s["skill_vs_uniform"] > 0
    assert s["uniform_log_loss"] == pytest.approx(math.log(8), abs=1e-4)


def test_champion_brier_is_a_probability_so_it_is_bounded(replayed):
    s = champion_scores(replayed)
    assert 0.0 <= s["brier"] <= 2.0


def test_rps_beats_uniform_and_is_bounded(replayed):
    s = rps_scores(replayed)
    assert 0.0 <= s["rps"] <= 1.0
    assert s["rps"] < s["uniform_rps"]
    assert s["team_events"] == 8


def test_rps_punishes_a_near_miss_less_than_a_far_one():
    """The reason RPS is here rather than a plain log score on the exact place."""
    from valpred.eventbacktest import _rps

    close = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # certain of 3rd
    far = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # certain of 1st
    assert _rps(close, 4, 8) < _rps(far, 4, 8)


def test_rps_is_zero_for_a_perfect_forecast():
    from valpred.eventbacktest import _rps

    dist = [0.0] * 8
    dist[2] = 1.0
    assert _rps(dist, 3, 8) == pytest.approx(0.0)


def test_every_marker_is_scored_and_pooled_over_teams(replayed):
    scores = marker_scores(replayed)
    assert set(scores) <= set(MARKERS)
    assert "champion" in scores and "top4" in scores
    # Pooling is what gives this power: one event, eight team-rows.
    assert scores["champion"]["n"] == 8
    assert 0.0 < scores["champion"]["base_rate"] < 1.0


def test_the_marker_calibration_table_is_not_folded_onto_the_favourite(replayed):
    """A 20% claim must be reported as 20%, not as an 80% claim about the rest."""
    table = marker_scores(replayed, bins=5)["top4"]["calibration"]
    assert [row["bin"] for row in table] == [
        "0.00-0.20",
        "0.20-0.40",
        "0.40-0.60",
        "0.60-0.80",
        "0.80-1.00",
    ]
    assert sum(row["n"] for row in table) == 8


def test_advanced_is_not_scored_for_a_single_stage_event(replayed):
    """A team that never had to qualify was not asked that question."""
    scores = marker_scores(replayed)
    assert "advanced" not in scores


def test_summarise_gives_all_three_families(replayed):
    out = summarise_replay(replayed)
    assert set(out) == {"champion", "places", "markers"}


def test_empty_input_scores_to_nothing_rather_than_crashing():
    assert champion_scores([]) == {}
    assert rps_scores([]) == {}
    assert marker_scores([]) == {}


# -- the controlled comparison ----------------------------------------------


def test_compare_variants_runs_every_variant_on_the_same_events():
    history, mid = league()
    event, mid = playoff_event(mid, 2025, 5004)
    contests = sorted(history + event, key=lambda c: (c.date, c.match_id))
    out = compare_variants(
        contests, build, eval_from="2025-10-01", runs=600, min_history=50, min_matches=7
    )
    assert set(out["variants"]) == {
        "sampled",
        "point",
        "match-uncertainty",
        "format-only",
    }
    for label, scores in out["variants"].items():
        assert scores["champion"]["events"] == 1, label


def test_the_format_only_baseline_knows_nothing_about_teams():
    """Every team identical, so a symmetric bracket must give everyone 1/n."""
    history, mid = league()
    event, mid = playoff_event(mid, 2025, 5005)
    contests = sorted(history + event, key=lambda c: (c.date, c.match_id))
    out = replay_events(
        contests,
        build,
        eval_from="2025-10-01",
        runs=4000,
        min_history=50,
        min_matches=7,
        equal_ratings=True,
    )
    chances = [r.champion for r in out[0].forecast.teams]
    assert max(chances) - min(chances) < 0.03
    assert sum(chances) == pytest.approx(1.0, abs=1e-9)


def test_the_rated_model_beats_the_format_only_baseline():
    history, mid = league()
    event, mid = playoff_event(mid, 2025, 5006)
    contests = sorted(history + event, key=lambda c: (c.date, c.match_id))
    out = compare_variants(
        contests, build, eval_from="2025-10-01", runs=4000, min_history=50, min_matches=7
    )
    rated = out["variants"]["sampled"]["champion"]["log_loss"]
    flat = out["variants"]["format-only"]["champion"]["log_loss"]
    assert rated < flat
