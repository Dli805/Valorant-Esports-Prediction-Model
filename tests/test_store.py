import sqlite3

from valpred.parse import parse_match
from valpred.store import Store

MATCH_URL = "/793744/wildcard-vs-shopify-rebellion-black"


def test_roundtrip_and_idempotent_upsert(tmp_path, match_html):
    match = parse_match(match_html, url=MATCH_URL)
    db = tmp_path / "test.sqlite"

    with Store(db) as store:
        store.upsert_match(match)
        store.upsert_match(match)  # re-ingesting must not duplicate anything
        counts = store.counts()
        assert counts["matches"] == 1
        assert counts["maps"] == len(match.maps)
        assert counts["odds"] == len(match.odds)
        assert counts["teams"] == 2
        assert counts["events"] == 1
        assert store.has_match(match.match_id) is True
        assert store.has_match(1) is False
        assert store.summary()["first_match"] == "2026-12-02 20:30:00"

    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM matches").fetchone()
    assert row["team1_name"] == "Wildcard"
    assert row["winner"] == 2
    assert row["ingested_at"] is not None
    maps = conn.execute("SELECT * FROM maps ORDER BY map_order").fetchall()
    assert [m["map_name"] for m in maps] == ["Abyss", "Bind"]


def test_updated_match_replaces_old_maps(tmp_path, match_html):
    """A match re-ingested after more maps were played keeps no stale rows."""
    match = parse_match(match_html, url=MATCH_URL)
    partial = parse_match(match_html, url=MATCH_URL)
    partial.maps = partial.maps[:1]
    partial.team1_score, partial.team2_score, partial.winner = 0, 1, None

    with Store(tmp_path / "t.sqlite") as store:
        store.upsert_match(partial)
        assert store.counts()["maps"] == 1
        store.upsert_match(match)
        assert store.counts()["maps"] == 2
        assert store.counts()["matches"] == 1


def test_export_csv(tmp_path, match_html):
    with Store(tmp_path / "t.sqlite") as store:
        store.upsert_match(parse_match(match_html, url=MATCH_URL))
        written = store.export_csv(tmp_path / "exports")
    names = {p.name for p in written}
    assert names == {
            "matches.csv",
            "maps.csv",
            "odds.csv",
            "player_stats.csv",
            "players.csv",
            "teams.csv",
            "events.csv",
            "event_backfill.csv",
        }
    header, first = (tmp_path / "exports" / "maps.csv").read_text().splitlines()[:2]
    assert header.startswith("match_id,map_order")
    assert "Abyss" in first


def test_merge_from_combines_two_parallel_backfills(tmp_path):
    """Season windows are scraped in parallel into separate files, then merged."""
    from valpred.models import MapResult, Match

    def match(mid, date, maps=()):
        return Match(
            match_id=mid,
            url=f"https://www.vlr.gg/{mid}",
            scheduled_at=date,
            status="final",
            best_of=3,
            patch=None,
            event_id=mid,
            event_series=None,
            event_name=f"Champions Tour: Event {mid}",
            team1_id=1,
            team2_id=2,
            team1_name="Alpha",
            team2_name="Beta",
            team1_score=2,
            team2_score=0,
            winner=1,
            maps=maps,
        )

    one = Store(tmp_path / "a.sqlite")
    one.upsert_match(match(1, "2024-05-01 10:00:00"))
    one.close()
    two = Store(tmp_path / "b.sqlite")
    two.upsert_match(
        match(
            2,
            "2025-05-01 10:00:00",
            maps=[
                MapResult(
                    game_id=None,
                    match_id=2,
                    map_order=1,
                    map_name="Ascent",
                    team1_score=13,
                    team2_score=7,
                    winner=1,
                    picked_by=1,
                )
            ],
        )
    )
    two.record_event_backfill(event_id=2, name="Event 2", state="done")
    two.close()

    main = Store(tmp_path / "main.sqlite")
    added = main.merge_from(tmp_path / "a.sqlite")
    assert added["matches"] == 1
    main.merge_from(tmp_path / "b.sqlite")
    assert main.counts()["matches"] == 2
    assert main.counts()["maps"] == 1
    assert main.event_backfill_state(2) == "done"
    # Idempotent: merging the same file again changes nothing.
    assert main.merge_from(tmp_path / "b.sqlite")["matches"] == 0
    main.close()


# -- player scoreboards ------------------------------------------------------


def test_player_rows_round_trip_and_stay_idempotent(tmp_path, match_html):
    match = parse_match(match_html, url=MATCH_URL)
    with Store(tmp_path / "t.sqlite") as store:
        store.upsert_match(match)
        store.upsert_match(match)
        assert store.counts()["player_stats"] == 30
        assert store.counts()["players"] == 10
        rows = store.conn.execute(
            "SELECT player_name, acs, rating2 FROM player_stats "
            "WHERE map_order = 1 AND player_name = 'zerona'"
        ).fetchall()
        assert len(rows) == 1
        assert rows[0]["acs"] == 240.0 and rows[0]["rating2"] == 1.24


def test_a_shrinking_scoreboard_does_not_leave_stale_rows(tmp_path, match_html):
    match = parse_match(match_html, url=MATCH_URL)
    with Store(tmp_path / "t.sqlite") as store:
        store.upsert_match(match)
        match.players = [p for p in match.players if p.map_order == 0]
        store.upsert_match(match)
        assert store.counts()["player_stats"] == 10


def test_merge_carries_the_player_tables(tmp_path, match_html):
    match = parse_match(match_html, url=MATCH_URL)
    with Store(tmp_path / "src.sqlite") as source:
        source.upsert_match(match)
    with Store(tmp_path / "dst.sqlite") as dest:
        dest.merge_from(tmp_path / "src.sqlite")
        assert dest.counts()["player_stats"] == 30
        # Merging twice changes nothing: every table is keyed and replaced.
        dest.merge_from(tmp_path / "src.sqlite")
        assert dest.counts()["player_stats"] == 30
