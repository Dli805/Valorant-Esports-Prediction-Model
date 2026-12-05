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
            "teams.csv",
            "events.csv",
            "event_backfill.csv",
        }
    header, first = (tmp_path / "exports" / "maps.csv").read_text().splitlines()[:2]
    assert header.startswith("match_id,map_order")
    assert "Abyss" in first
