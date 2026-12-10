"""Tests for the training-set layer: the season cut, the tier cut, and the odds."""

import sqlite3

import pytest

from valpred.dataset import load_contests, summarise
from valpred.store import Store

T1 = "Champions Tour 2025: EMEA League"


def build_db(path, rows, odds=()):
    store = Store(path)
    store.close()
    conn = sqlite3.connect(path)
    for r in rows:
        conn.execute(
            "INSERT INTO matches (match_id, scheduled_at, status, best_of, event_id, "
            "event_name, team1_id, team2_id, team1_name, team2_name, team1_score, "
            "team2_score, winner) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            r,
        )
    for o in odds:
        conn.execute(
            "INSERT INTO odds (match_id, book, team, decimal_odds) VALUES (?,?,?,?)", o
        )
    conn.commit()
    conn.close()
    return path


def row(mid, date, event, s1=2, s2=0, status="final", t1=10, t2=20):
    return (mid, date, status, 3, 1, event, t1, t2, "Alpha", "Beta", s1, s2,
            1 if s1 > s2 else 2)


def test_market_price_averages_implied_probabilities_across_books(tmp_path):
    """vlr shows one side per book, so the prices are averaged on that side."""
    db = build_db(
        tmp_path / "a.sqlite",
        [row(1, "2025-05-01 10:00:00", T1)],
        odds=[(1, "bookA", 1, 1.50), (1, "bookB", 1, 2.00)],
    )
    (contest,) = load_contests(db)
    assert contest.books == 2
    assert contest.market_team == 1
    # Mean implied probability is (1/1.5 + 1/2.0)/2 = 0.5833, i.e. odds of 1.714
    assert contest.market_probability() == pytest.approx(0.58333, abs=1e-5)
    assert contest.market_odds == pytest.approx(1.7143, abs=1e-4)
    # Dividing by an assumed margin brings it below the posted price.
    assert contest.market_probability(vig=0.05) == pytest.approx(0.58333 / 1.05, abs=1e-5)
    assert contest.market_outcome() == 1.0  # team 1 won this fixture


def test_market_outcome_follows_the_priced_team(tmp_path):
    db = build_db(
        tmp_path / "a2.sqlite",
        [row(1, "2025-05-01 10:00:00", T1, s1=2, s2=0)],
        odds=[(1, "bookA", 2, 3.00)],
    )
    (contest,) = load_contests(db)
    assert contest.market_team == 2
    assert contest.market_outcome() == 0.0  # the priced team lost
    assert contest.market_probability() == pytest.approx(1 / 3)


def test_a_match_whose_books_disagree_on_the_side_is_dropped(tmp_path):
    db = build_db(
        tmp_path / "a3.sqlite",
        [row(1, "2025-05-01 10:00:00", T1)],
        odds=[(1, "bookA", 1, 1.50), (1, "bookB", 2, 2.50)],
    )
    (contest,) = load_contests(db)
    assert contest.market_odds is None
    assert contest.market_probability() is None
    assert contest.market_outcome() is None


def test_nonsense_prices_are_not_turned_into_probabilities(tmp_path):
    db = build_db(
        tmp_path / "a4.sqlite",
        [row(1, "2025-05-01 10:00:00", T1), row(2, "2025-05-02 10:00:00", T1)],
        odds=[(1, "bookA", 1, 1.0), (2, "bookA", 1, 0.0)],
    )
    assert all(c.market_odds is None for c in load_contests(db))


def test_unfinished_and_drawn_matches_are_dropped(tmp_path):
    db = build_db(
        tmp_path / "b.sqlite",
        [
            row(1, "2025-05-01 10:00:00", T1),
            row(2, "2025-05-02 10:00:00", T1, status="upcoming", s1=0, s2=0),
            row(3, "2025-05-03 10:00:00", T1, s1=1, s2=1),
        ],
    )
    assert [c.match_id for c in load_contests(db)] == [1]


def test_season_comes_from_the_event_name_not_the_date(tmp_path):
    """The 2027 Kickoff qualifiers were played in late 2026 and must stay out."""
    db = build_db(
        tmp_path / "c.sqlite",
        [
            row(1, "2026-09-01 10:00:00", "Champions Tour 2026: EMEA League"),
            row(2, "2026-11-20 10:00:00", "VCT 2027: EMEA Kickoff"),
        ],
    )
    kept = load_contests(db, max_season=2026)
    assert [c.match_id for c in kept] == [1]
    assert kept[0].season == 2026
    # Widening the window lets the later season back in.
    assert len(load_contests(db, max_season=2027)) == 2


def test_tier_one_excludes_open_bracket_events(tmp_path):
    db = build_db(
        tmp_path / "d.sqlite",
        [
            row(1, "2025-05-01 10:00:00", "Champions Tour 2025: Masters Toronto"),
            row(2, "2025-05-02 10:00:00", "Valorant Champions 2025"),
            row(3, "2025-05-03 10:00:00", "Challengers 2025 North America: Split 2"),
            row(4, "2025-05-04 10:00:00", "Game Changers 2025 EMEA"),
            row(5, "2025-05-05 10:00:00", "Champions Tour 2025: Pacific League"),
        ],
    )
    assert [c.match_id for c in load_contests(db, tier="t1")] == [1, 2, 5]
    assert len(load_contests(db, tier="all")) == 5
    # Explicit regexes override the tier presets.
    assert [c.match_id for c in load_contests(db, include="Game Changers")] == [4]


def test_contests_come_back_in_time_order(tmp_path):
    db = build_db(
        tmp_path / "e.sqlite",
        [
            row(3, "2025-05-03 10:00:00", T1),
            row(1, "2025-05-01 10:00:00", T1),
            row(2, "2025-05-02 10:00:00", T1),
        ],
    )
    assert [c.match_id for c in load_contests(db)] == [1, 2, 3]


def test_outcome_and_score_share(tmp_path):
    db = build_db(
        tmp_path / "f.sqlite",
        [row(1, "2025-05-01 10:00:00", T1, s1=2, s2=1), row(2, "2025-05-02 10:00:00", T1, s1=0, s2=2)],
    )
    a, b = load_contests(db)
    assert (a.outcome, b.outcome) == (1.0, 0.0)
    assert a.score_share1 == pytest.approx(2 / 3)
    assert b.score_share1 == pytest.approx(0.0)


def test_summarise_reports_coverage(tmp_path):
    db = build_db(
        tmp_path / "g.sqlite",
        [row(1, "2025-05-01 10:00:00", T1), row(2, "2026-05-01 10:00:00", "Champions Tour 2026: EMEA League")],
        odds=[(1, "bookA", 1, 1.5)],
    )
    s = summarise(load_contests(db))
    assert s["contests"] == 2
    assert s["per_season"] == {2025: 1, 2026: 1}
    assert s["with_market_odds"] == 1
    assert s["odds_coverage"] == 0.5
    assert summarise([]) == {"contests": 0}


def test_unknown_tier_is_an_error(tmp_path):
    db = build_db(tmp_path / "h.sqlite", [row(1, "2025-05-01 10:00:00", T1)])
    with pytest.raises(ValueError):
        load_contests(db, tier="tier-one")


# -- map detail --------------------------------------------------------------


def add_maps(path, rows):
    """rows: (match_id, order, name, winner, rounds1, rounds2, picked_by)."""
    conn = sqlite3.connect(path)
    for r in rows:
        conn.execute(
            "INSERT INTO maps (match_id, map_order, map_name, winner, team1_score, "
            "team2_score, picked_by) VALUES (?,?,?,?,?,?,?)",
            r,
        )
    conn.commit()
    conn.close()
    return path


def test_maps_load_in_order_with_the_match_team_numbering(tmp_path):
    db = build_db(tmp_path / "m.sqlite", [row(1, "2025-05-01 10:00:00", T1, s1=2, s2=1)])
    add_maps(
        db,
        [
            (1, 2, "Bind", 2, 9, 13, 2),
            (1, 1, "Ascent", 1, 13, 7, 1),
            (1, 3, "Haven", 1, 13, 11, None),
        ],
    )
    (contest,) = load_contests(db)
    assert [m.map_name for m in contest.maps] == ["Ascent", "Bind", "Haven"]
    assert [m.outcome for m in contest.maps] == [1.0, 0.0, 1.0]
    assert contest.maps[0].round_share1 == pytest.approx(13 / 20)
    assert contest.maps[2].picked_by is None  # the decider is nobody's pick


def test_maps_without_a_winner_are_dropped(tmp_path):
    """Forfeits and unplayed maps are not evidence about strength."""
    db = build_db(tmp_path / "m2.sqlite", [row(1, "2025-05-01 10:00:00", T1)])
    add_maps(db, [(1, 1, "Ascent", 1, 13, 7, 1), (1, 2, "Bind", None, None, None, 2)])
    (contest,) = load_contests(db)
    assert len(contest.maps) == 1


def test_with_maps_false_skips_the_map_query(tmp_path):
    db = build_db(tmp_path / "m3.sqlite", [row(1, "2025-05-01 10:00:00", T1)])
    add_maps(db, [(1, 1, "Ascent", 1, 13, 7, 1)])
    (contest,) = load_contests(db, with_maps=False)
    assert contest.maps == ()


def test_summary_counts_maps_per_match(tmp_path):
    db = build_db(
        tmp_path / "m4.sqlite",
        [row(1, "2025-05-01 10:00:00", T1), row(2, "2025-05-02 10:00:00", T1)],
    )
    add_maps(db, [(1, 1, "Ascent", 1, 13, 7, 1), (1, 2, "Bind", 1, 13, 9, 2)])
    s = summarise(load_contests(db))
    assert s["maps"] == 2
    assert s["maps_per_match"] == 1.0
    assert s["matches_with_map_detail"] == 1


# -- lineups and per-map player ratings --------------------------------------


def add_players(db, rows):
    """``rows``: (match_id, map_order, team, player_id, rating2, acs)."""
    conn = sqlite3.connect(db)
    for mid, order, team, player, rating2, acs in rows:
        conn.execute(
            "INSERT INTO player_stats (match_id, map_order, team, player_id, "
            "player_name, rating2, acs) VALUES (?,?,?,?,?,?,?)",
            (mid, order, team, player, f"p{player}", rating2, acs),
        )
    conn.commit()
    conn.close()


def lineup_rows(mid, order, team, base, rating2=1.0):
    return [(mid, order, team, base + i, rating2, 200.0) for i in range(5)]


def test_lineups_come_from_the_combined_scoreboard(tmp_path):
    db = build_db(tmp_path / "l.sqlite", [row(1, "2025-05-01 10:00:00", T1)])
    add_players(
        db,
        lineup_rows(1, 0, 1, 100) + lineup_rows(1, 0, 2, 200)
        # a map-level row for a player who is not on the combined tab must not
        # leak into the lineup
        + [(1, 1, 1, 999, 1.0, 200.0)],
    )
    (contest,) = load_contests(db)
    assert contest.lineup1 == tuple(range(100, 105))
    assert contest.lineup2 == tuple(range(200, 205))
    assert summarise([contest])["lineup_coverage"] == 1.0


def test_per_map_performance_is_each_teams_mean_player_rating(tmp_path):
    db = build_db(tmp_path / "p.sqlite", [row(1, "2025-05-01 10:00:00", T1)])
    conn = sqlite3.connect(db)
    conn.execute(
        "INSERT INTO maps (match_id, map_order, map_name, team1_score, team2_score, "
        "winner) VALUES (1, 1, 'Ascent', 13, 9, 1)"
    )
    conn.commit()
    conn.close()
    add_players(
        db,
        lineup_rows(1, 0, 1, 100) + lineup_rows(1, 0, 2, 200)
        + lineup_rows(1, 1, 1, 100, rating2=1.2) + lineup_rows(1, 1, 2, 200, rating2=0.8),
    )
    (contest,) = load_contests(db)
    (map_result,) = contest.maps
    assert map_result.perf1 == pytest.approx(1.2)
    assert map_result.perf2 == pytest.approx(0.8)
    assert map_result.perf_gap() == pytest.approx(0.4)


def test_a_match_with_no_scoreboard_has_no_lineup_and_no_performance(tmp_path):
    db = build_db(tmp_path / "n.sqlite", [row(1, "2025-05-01 10:00:00", T1)])
    (contest,) = load_contests(db)
    assert contest.lineup1 == () and contest.lineup2 == ()
    assert summarise([contest])["lineup_coverage"] == 0.0
