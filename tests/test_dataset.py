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
